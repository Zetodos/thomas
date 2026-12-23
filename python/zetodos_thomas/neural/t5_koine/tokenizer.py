# SPDX-License-Identifier: Apache-2.0
"""Pure-Python Unigram Viterbi tokenizer for bowphs/PhilTa + Coptic extension.

Preserves all 64,103 original PhilTa token IDs verbatim (0..64002 Unigram vocab
and 64003..64102 ``<extra_id_0>..<extra_id_99>``) and appends Sahidic Coptic
subword pieces trained via SentencePiece Unigram starting at ID 64103.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import sentencepiece as spm

# Reuse pretrained PhilTa <extra_id_N> sentinel slots for task & RAG framing.
TASK_COP_TO_GRC = "<extra_id_0>"
TASK_GRC_TO_COP = "<extra_id_1>"
TASK_COP_TO_ENG = "<extra_id_2>"
TASK_ENG_TO_GRC = "<extra_id_3>"
RAG_EXAMPLE_SEP = "<extra_id_4>"
RAG_ARROW = "<extra_id_5>"
RAG_QUERY_SEP = "<extra_id_6>"
LOAN_MARKER = "<extra_id_7>"
# Surgical grammatical disambiguation sentinels (zero vocab growth!)
GRAM_NEG_EXIST = "<extra_id_8>"  # ⲙⲛ (EXIST "there is not") vs PREP ("with")
GRAM_NEG = "<extra_id_9>"  # NEG / ANEGAOR / ANEGJUS / ANEGOPT (e.g. ⲙⲉⲣⲉ)
GRAM_VSTAT = "<extra_id_10>"  # VSTAT stative verbs (e.g. ⲟⲛϩ, ϣⲏⲡ, ϩⲏⲡ)
GRAM_NPROP = "<extra_id_11>"  # NPROP proper names (e.g. ⲥⲁⲗⲱⲙⲏ, ⲓⲁⲕⲱⲃⲟⲥ)
GRAM_CREL = "<extra_id_12>"  # CREL relative converters (ⲉⲧ, ⲉⲛⲧ)
GRAM_NOM_HOMO = "<extra_id_13>"  # High-ambiguity N homographs (ⲡⲉ, ϣⲉ, ϣⲱⲧⲉ)
TASK_UNACC_TO_GRC = "<extra_id_14>"  # Unaccented lowercase Greek -> polytonic Koine
TASK_LEX_COP_TO_GRC = "<extra_id_15>"  # Single-word Coptic -> Greek lexical anchor
DIALECT_BOH = "<extra_id_16>"  # Cross-dialect Bohairic source marker (forward only)
# Unattested lowercase Coptic Akhmimic khei (U+2CC9) isolating Bohairic false
# friends from Sahidic embeddings (zero occurrences in Sahidic/Bohairic/Greek).
BOH_FALSE_FRIEND_PREFIX = "\u2cc9"

_DEMOTIC_RE = re.compile(r"[ϣϥϧϩϫϭϯ]")

_METASPACE = "\u2581"
_MULTI_SPACE_RE = re.compile(r" {2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_SPECIAL_TOK_RE = re.compile(r"(<extra_id_\d+>|<pad>|</s>|<unk>)")

# Coptic Unicode ranges (main Coptic block + Greek-and-Coptic Demotic letters).
_COPTIC_RE = re.compile(r"[\u2c80-\u2cff\u03e2-\u03ef]")


def _is_hf_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _nmt_clean(text: str) -> str:
    """Match HuggingFace Nmt normalizer control/whitespace cleanup."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in (0x0000, 0xFFFD):
            continue
        if (
            (0x0001 <= cp <= 0x0008)
            or cp == 0x000B
            or (0x000E <= cp <= 0x001F)
            or cp == 0x007F
            or (0x0080 <= cp <= 0x009F)
        ):
            continue
        if ch in (
            "\t\n\r\f\v\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
            "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
        ):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_philta_text(text: str) -> str:
    """Exact PhilTa normalizer: Nmt -> NFKC -> collapse spaces -> lowercase."""
    cleaned = _nmt_clean(text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned.lower()


def pretokenize_philta(norm_text: str) -> list[str]:
    """Exact PhilTa pre-tokenizer: Metaspace -> individual Digits -> isolated Punct."""
    if not norm_text:
        return []
    # Metaspace(replacement="▁", add_prefix_space=True) splits on spaces and
    # prefixes every word (including the first) with "▁".
    raw_chunks = [f"{_METASPACE}{w}" for w in norm_text.split(" ") if w]
    out: list[str] = []
    for chunk in raw_chunks:
        buf: list[str] = []
        for ch in chunk:
            if ch.isdigit() or _is_hf_punctuation(ch):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
    return out


class PhilTaTokenizer:
    """Fast Unigram Viterbi tokenizer compatible with ``bowphs/PhilTa``."""

    def __init__(
        self,
        *,
        pieces: Sequence[tuple[str, float]],
        special_tokens: dict[str, int],
        base_vocab_size: int = 64103,
        pad_id: int = 0,
        eos_id: int = 1,
        unk_id: int = 2,
    ) -> None:
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.base_vocab_size = base_vocab_size
        self.special_tokens: dict[str, int] = dict(special_tokens)

        # Build dense id -> piece and piece -> (id, score) tables.
        # Reserve base_vocab_size slots so <extra_id_0..99> keep exact IDs 64003..64102.
        max_special_id = max(special_tokens.values(), default=-1)
        total_slots = max(base_vocab_size, len(pieces), max_special_id + 1)
        id_to_piece: list[str] = [""] * total_slots
        id_to_score: list[float] = [-25.0] * total_slots
        piece_to_id: dict[str, int] = {}
        piece_to_score: dict[str, float] = {}

        # Populate regular Unigram pieces (skipping special IDs).
        special_id_set = set(special_tokens.values())
        for idx, (tok, score) in enumerate(pieces):
            if idx in special_id_set:
                continue
            if idx >= len(id_to_piece):
                id_to_piece.append(tok)
                id_to_score.append(float(score))
            else:
                id_to_piece[idx] = tok
                id_to_score[idx] = float(score)
            if tok and tok not in piece_to_id:
                piece_to_id[tok] = idx
                piece_to_score[tok] = float(score)

        for tok, idx in special_tokens.items():
            id_to_piece[idx] = tok
            id_to_score[idx] = 0.0
            piece_to_id[tok] = idx

        self._id_to_piece: list[str] = id_to_piece
        self._id_to_score: list[float] = id_to_score
        self._piece_to_id: dict[str, int] = piece_to_id
        self._piece_to_score: dict[str, float] = piece_to_score
        self._max_piece_len: int = max((len(p) for p in piece_to_score), default=1)
        # Penalty for unknown single characters (strictly below min vocab logp).
        min_score = min(piece_to_score.values(), default=-20.0)
        self._unk_score: float = min_score - 10.0
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_piece)

    def id_to_piece(self, idx: int) -> str:
        return self._id_to_piece[idx]

    def piece_to_id(self, piece: str) -> int | None:
        return self._piece_to_id.get(piece)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        n = len(chunk)
        best_score = [-math.inf] * (n + 1)
        best_prev = [0] * (n + 1)
        best_id = [self.unk_id] * (n + 1)
        best_score[0] = 0.0

        p2s = self._piece_to_score
        p2i = self._piece_to_id
        max_l = self._max_piece_len
        unk_sc = self._unk_score
        unk_id = self.unk_id

        for i in range(n):
            cur = best_score[i]
            if cur == -math.inf:
                continue
            matched_any = False
            end_lim = min(n, i + max_l)
            for j in range(i + 1, end_lim + 1):
                sub = chunk[i:j]
                sc = p2s.get(sub)
                if sc is not None:
                    matched_any = True
                    cand = cur + sc
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_id[j] = p2i[sub]
            if not matched_any:
                cand = cur + unk_sc
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_id[i + 1] = unk_id

        rev_ids: list[int] = []
        pos = n
        while pos > 0:
            rev_ids.append(best_id[pos])
            pos = best_prev[pos]
        rev_ids.reverse()

        # Collapse consecutive <unk> tokens (SentencePiece Unigram convention).
        out: list[int] = []
        for tid in rev_ids:
            if tid == unk_id and out and out[-1] == unk_id:
                continue
            out.append(tid)
        res = tuple(out)
        if len(self._chunk_cache) < 200_000:
            self._chunk_cache[chunk] = res
        return res

    def encode(self, text: str, *, add_eos: bool = True) -> list[int]:
        """Encode text (supporting inline ``<extra_id_N>`` special tokens)."""
        ids: list[int] = []
        parts = _SPECIAL_TOK_RE.split(text)
        for part in parts:
            if not part:
                continue
            sp_id = self.special_tokens.get(part)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            norm = normalize_philta_text(part)
            if not norm:
                continue
            for chunk in pretokenize_philta(norm):
                ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to NFC string."""
        special_ids = (
            set(self.special_tokens.values()) if skip_special_tokens else set()
        )
        pieces: list[str] = []
        for idx in ids:
            if idx == self.eos_id and skip_special_tokens:
                break
            if idx in special_ids or idx < 0 or idx >= len(self._id_to_piece):
                continue
            pieces.append(self._id_to_piece[idx])
        text = "".join(pieces).replace(_METASPACE, " ")
        text = _WHITESPACE_RE.sub(" ", text).strip()
        return unicodedata.normalize("NFC", text)

    @classmethod
    def from_hf_tokenizer_json(cls, path: Path) -> PhilTaTokenizer:
        """Load the exact base tokenizer from HuggingFace ``tokenizer.json``."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        vocab_rows = raw["model"]["vocab"]
        pieces = [(str(w), float(s)) for w, s in vocab_rows]
        special_tokens: dict[str, int] = {}
        for row in raw.get("added_tokens", []):
            special_tokens[str(row["content"])] = int(row["id"])
        # GreTa's tokenizer.json omits <extra_id_0..99> even though config.json has
        # vocab_size = len(pieces) + 100 and model.safetensors includes those 100 rows!
        cfg_path = path.parent / "config.json"
        if "<extra_id_0>" not in special_tokens and cfg_path.is_file():
            cfg_v = int(
                json.loads(cfg_path.read_text(encoding="utf-8")).get("vocab_size", 0)
            )
            if cfg_v >= len(pieces) + 100:
                base_n = len(pieces)
                for k in range(100):
                    special_tokens[f"<extra_id_{k}>"] = base_n + k
        return cls(
            pieces=pieces,
            special_tokens=special_tokens,
            base_vocab_size=max(
                len(pieces), max(special_tokens.values(), default=0) + 1
            ),
            pad_id=special_tokens.get("<pad>", 0),
            eos_id=special_tokens.get("</s>", 1),
            unk_id=special_tokens.get("<unk>", 2),
        )

    def extend_with_coptic_corpus(
        self,
        coptic_texts: Iterable[str],
        *,
        num_coptic_pieces: int = 3500,
        character_coverage: float = 1.0,
    ) -> tuple[PhilTaTokenizer, list[tuple[int, str]]]:
        """Train a clean Sahidic Coptic Unigram vocab and append after base IDs.

        Returns ``(extended_tokenizer, added_pieces)`` where ``added_pieces``
        is a list of ``(new_token_id, piece_string)`` pairs for semantic
        embedding initialization.
        """
        lines = [normalize_philta_text(t) for t in coptic_texts if t and t.strip()]
        if not lines:
            msg = "extend_with_coptic_corpus requires non-empty Coptic texts"
            raise ValueError(msg)

        with tempfile.TemporaryDirectory(prefix="philta_cop_sp_") as tmpdir:
            corpus_path = Path(tmpdir) / "coptic.txt"
            corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            prefix = Path(tmpdir) / "cop_unigram"
            spm.SentencePieceTrainer.train(
                input=str(corpus_path),
                model_prefix=str(prefix),
                vocab_size=num_coptic_pieces,
                model_type="unigram",
                character_coverage=character_coverage,
                pad_id=0,
                eos_id=1,
                unk_id=2,
                bos_id=-1,
                max_sentence_length=8192,
                input_sentence_size=200000,
                shuffle_input_sentence=True,
            )
            sp = spm.SentencePieceProcessor()
            sp.load(f"{prefix}.model")

            # Collect base pieces in exact ID order (0..base_vocab_size-1)
            merged_pieces: list[tuple[str, float]] = [
                (self._id_to_piece[i], self._id_to_score[i])
                for i in range(self.vocab_size)
            ]
            existing = set(self._piece_to_id.keys())
            added: list[tuple[int, str]] = []

            # Ensure all 31 lowercase Sahidic letters exist standalone & ▁-prefixed
            for idx in range(sp.get_piece_size()):
                piece = sp.id_to_piece(idx)
                score = float(sp.get_score(idx))
                if not piece or piece in {"<pad>", "</s>", "<unk>", "<s>"}:
                    continue
                if not _COPTIC_RE.search(piece):
                    continue
                if piece in existing:
                    # Boost existing single-letter Coptic pieces slightly? No,
                    # keep base PhilTa scores intact; new multi-char Coptic pieces
                    # naturally win Viterbi because their unigram scores are ~-6..-11
                    # vs single-letter scores ~-14!
                    continue
                new_id = len(merged_pieces)
                # Shift score gently if needed so multi-char Coptic pieces beat
                # character-by-character splits (-14 * len).
                merged_pieces.append((piece, score))
                existing.add(piece)
                added.append((new_id, piece))

            # Guarantee every individual Sahidic letter has a fallback token
            for ch in "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱϣϥϩϫϭϯ":
                for variant in (ch, f"{_METASPACE}{ch}"):
                    if variant not in existing:
                        new_id = len(merged_pieces)
                        merged_pieces.append((variant, -14.5))
                        existing.add(variant)
                        added.append((new_id, variant))

        ext = PhilTaTokenizer(
            pieces=merged_pieces,
            special_tokens=self.special_tokens,
            base_vocab_size=self.base_vocab_size,
            pad_id=self.pad_id,
            eos_id=self.eos_id,
            unk_id=self.unk_id,
        )
        return ext, added

    def extend_with_unified_coptic_corpus(
        self,
        unified_coptic_texts: Iterable[str],
        *,
        min_count: int = 8,
        max_added: int = 2400,
        exclude_greek_words: Iterable[str] = (),
        extra_coptic_lemmas: Iterable[str] = (),
        keep_native_words: Iterable[str] = (),
        bohairic_coptic_texts: Iterable[str] = (),
        max_bohairic_added: int = 0,
        bohairic_min_count: int = 8,
        ensure_extra_pieces: Iterable[str] = (),
        skip_extra_words: Iterable[str] = (),
    ) -> tuple[PhilTaTokenizer, list[tuple[int, str]]]:
        """Extend tokenizer cleanly for Greekified Coptic (24 Greek + 7 Demotic).

        Preserves every pretrained Greek stem in the base vocabulary so Greek
        loanwords (including Nag Hammadi light-verb prefixed verbs) reuse the
        exact same subword representations as Ancient Greek text without
        special-casing. Adds only:
          1. Standalone and ``▁``-prefixed fallback tokens for the 7 Demotic letters,
          2. High-frequency whole native Coptic morphemes (``▁word``) that are NOT
             attested Greek words (``exclude_greek_words``), ensuring native words
             like ``μουι`` ("lion") get clean dedicated tokens while Greek words
             like ``δυναμις`` / ``χρημα`` / ``μερος`` stay in base Greek vocab,
             with ``keep_native_words`` preventing native Egyptian words ending in
             Greek-like suffixes (e.g. ``μεευε``, ``τουνος``, ``ροεις``, ``ουοει``)
             from being falsely skipped by the Greek-suffix heuristic,
          3. Optional attested native CCL lemmas (``extra_coptic_lemmas``) so rare
             concrete Coptic nouns (e.g. ``βαϣορ``, ``αβω``, ``ϭλμαι``) receive
             dedicated unshattered tokens with Day-0 semantic initialization.
        """
        from collections import Counter

        greek_set = {
            normalize_philta_text(w) for w in exclude_greek_words if w and w.strip()
        }
        native_set = {
            normalize_philta_text(w) for w in keep_native_words if w and w.strip()
        }
        skip_extra_set = {
            normalize_philta_text(w) for w in skip_extra_words if w and w.strip()
        }
        word_counts: Counter[str] = Counter()
        total_words = 0
        for line in unified_coptic_texts:
            norm = normalize_philta_text(line)
            if not norm:
                continue
            for w in norm.split(" "):
                if w:
                    word_counts[w] += 1
                    total_words += 1
        if total_words == 0:
            msg = "extend_with_unified_coptic_corpus requires non-empty Coptic texts"
            raise ValueError(msg)

        merged_pieces: list[tuple[str, float]] = [
            (self._id_to_piece[i], self._id_to_score[i]) for i in range(self.vocab_size)
        ]
        existing = set(self._piece_to_id.keys())
        added: list[tuple[int, str]] = []

        # 1. Guarantee all 7 Demotic letters + Coptic sou (ⲋ) + isolation prefix (ⳉ)
        for ch in f"ϣϥϧϩϫϭϯⲋ{BOH_FALSE_FRIEND_PREFIX}":
            for variant in (ch, f"{_METASPACE}{ch}"):
                if variant not in existing:
                    new_id = len(merged_pieces)
                    merged_pieces.append((variant, -11.5))
                    existing.add(variant)
                    added.append((new_id, variant))

        for raw_req in ensure_extra_pieces:
            req_w = normalize_philta_text(raw_req)
            if not req_w or " " in req_w:
                continue
            piece = f"{_METASPACE}{req_w}"
            if piece not in existing:
                new_id = len(merged_pieces)
                merged_pieces.append((piece, -7.5))
                existing.add(piece)
                added.append((new_id, piece))

        def _should_skip_word(word: str) -> bool:
            if word.startswith(BOH_FALSE_FRIEND_PREFIX):
                return False
            has_demotic = _DEMOTIC_RE.search(word) is not None
            if not has_demotic and word in greek_set:
                return True
            if not has_demotic and word.startswith("ρ") and len(word) <= 3:
                return True
            if not has_demotic and word in native_set:
                return False
            if (
                not has_demotic
                and len(word) >= 5
                and word.endswith(
                    (
                        "ει",
                        "αζε",
                        "ιζε",
                        "ευε",
                        "ος",
                        "ης",
                        "ον",
                        "ια",
                        "ις",
                        "μα",
                        "ας",
                    )
                )
            ):
                base_ids = self.encode(word, add_eos=False)
                if base_ids and self.unk_id not in base_ids and len(base_ids) <= 4:
                    return True
            return False

        # 2. Add frequent complete native Coptic morphemes without shadowing Greek words
        # Reserve headroom for explicit attested rare lemmas (extra_coptic_lemmas)
        # and optional cross-dialect Bohairic whole words so Sahidic slots stay intact.
        sah_budget = max(len(added), max_added - max(0, max_bohairic_added))
        extra_list = [w for w in extra_coptic_lemmas if w and w.strip()]
        reserved_extra = min(len(extra_list), sah_budget // 3) if extra_list else 0
        corpus_cap = max(len(added), sah_budget - reserved_extra)
        denom = float(max(total_words, 1))
        for word, cnt in word_counts.most_common():
            if cnt < min_count or len(added) >= corpus_cap:
                break
            piece = f"{_METASPACE}{word}"
            if piece in existing or _should_skip_word(word):
                continue
            score = max(-10.5, min(-5.5, math.log(cnt / denom)))
            new_id = len(merged_pieces)
            merged_pieces.append((piece, score))
            existing.add(piece)
            added.append((new_id, piece))

        # 3. Add rare attested native CCL lemmas (unshattered whole-word tokens)
        for raw_lem in extra_list:
            if len(added) >= sah_budget:
                break
            word = normalize_philta_text(raw_lem)
            if not word or " " in word or len(word) < 2 or word in skip_extra_set:
                continue
            piece = f"{_METASPACE}{word}"
            if piece in existing or _should_skip_word(word):
                continue
            new_id = len(merged_pieces)
            merged_pieces.append((piece, -10.2))
            existing.add(piece)
            added.append((new_id, piece))

        # 4. Optional high-frequency Bohairic whole words (never displacing Sahidic)
        if max_bohairic_added > 0:
            boh_counts: Counter[str] = Counter()
            boh_total = 0
            for line in bohairic_coptic_texts:
                norm = normalize_philta_text(line)
                if not norm:
                    continue
                for w in norm.split(" "):
                    if w:
                        boh_counts[w] += 1
                        boh_total += 1
            boh_denom = float(max(boh_total, 1))
            boh_added = 0
            for word, cnt in boh_counts.most_common():
                if (
                    cnt < bohairic_min_count
                    or boh_added >= max_bohairic_added
                    or len(added) >= max_added
                ):
                    break
                piece = f"{_METASPACE}{word}"
                if piece in existing or _should_skip_word(word):
                    continue
                score = max(-10.5, min(-6.0, math.log(cnt / boh_denom)))
                new_id = len(merged_pieces)
                merged_pieces.append((piece, score))
                existing.add(piece)
                added.append((new_id, piece))
                boh_added += 1

        ext = PhilTaTokenizer(
            pieces=merged_pieces,
            special_tokens=self.special_tokens,
            base_vocab_size=self.base_vocab_size,
            pad_id=self.pad_id,
            eos_id=self.eos_id,
            unk_id=self.unk_id,
        )
        return ext, added

    def save_json(self, path: Path) -> Path:
        """Persist extended tokenizer to a single self-contained JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": "1",
            "base_vocab_size": self.base_vocab_size,
            "pad_id": self.pad_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "special_tokens": self.special_tokens,
            "pieces": [
                [self._id_to_piece[i], round(self._id_to_score[i], 6)]
                for i in range(self.vocab_size)
            ],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: Path) -> PhilTaTokenizer:
        """Load a persisted extended ``PhilTaTokenizer`` JSON file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        pieces = [(str(w), float(s)) for w, s in data["pieces"]]
        specials = {str(k): int(v) for k, v in data["special_tokens"].items()}
        return cls(
            pieces=pieces,
            special_tokens=specials,
            base_vocab_size=int(data["base_vocab_size"]),
            pad_id=int(data["pad_id"]),
            eos_id=int(data["eos_id"]),
            unk_id=int(data["unk_id"]),
        )
