# SPDX-License-Identifier: Apache-2.0
"""Accent-safe Unigram tokenizer for v2 PhilTa / GreTa Coptic->Koine MT.

Fixes the legacy vocabulary leaks where Greek loanwords (``▁παραγε``,
``▁ϩολως``, ``▁ϩυβριζε``, ``▁ϩερμηνεια``) were accidentally added as brand-new
ungrounded Coptic tokens, severing them from pretrained Greek subwords.

Guarantees:
1. Preserves 100% of pretrained polytonic/Greek/English Unigram vocabulary.
2. Adds compact task tags + the 5 v2 atomic POS markers (``<V>``, ``<VS>``,
   ``<NUM>``, ``<NEG>``, ``<EX>``) + 7 Demotic letters.
3. Extends ONLY with verified native Coptic tokens rejected by
   ``is_greek_loan_token()`` (strictly blocking Greek & rough-breathing ``ϩ``
   loanwords).
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from zetodos_thomas.coptic.representation import MORPH_SPECIAL_TOKENS
from zetodos_thomas.greek.text import greekify_coptic
from zetodos_thomas.lexicon.koine_loan_gen import (
    CORE_NATIVE_COPTIC_WORDS,
    fold_greek_itacism,
    is_greek_loan_token,
)

# Reuse pretrained PhilTa/GreTa T5 <extra_id_N> sentinel slots for task framing!
TASK_COP2GRC = "<extra_id_0>"
TASK_GRC2COP = "<extra_id_1>"
TASK_COP2EN = "<extra_id_2>"
TASK_EN2GRC = "<extra_id_3>"
TASK_UNACC2GRC = "<extra_id_14>"
TASK_LEX2GRC = "<extra_id_15>"

V2_TASK_TOKENS: tuple[str, ...] = (
    TASK_COP2GRC,
    TASK_GRC2COP,
    TASK_COP2EN,
    TASK_EN2GRC,
    TASK_UNACC2GRC,
    TASK_LEX2GRC,
)
DEMOTIC_LETTERS: tuple[str, ...] = ("ϣ", "ϥ", "ϧ", "ϩ", "ϫ", "ϭ", "ϯ")
_METASPACE = "▁"
_ALLOWED_SUBWORD_PREFIXES: frozenset[str] = frozenset(
    {
        _METASPACE + "ρεϥ",
        _METASPACE + "μντ",
        _METASPACE + "ϭιν",
        _METASPACE + "ατ",
        _METASPACE + "ρμ",
    }
)
_CORE_COPTIC_WHOLE_WORDS: frozenset[str] = frozenset(
    _METASPACE + w
    for w in (
        *CORE_NATIVE_COPTIC_WORDS,
        "αυω",
        "ϫε",
        "εβολ",
        "μμο",
        "ερο",
        "νϭι",
        "ϣα",
        "ρεϥ",
        "μντ",
        "ϭιν",
        "ατ",
        "ρμ",
    )
)


class V2UnigramTokenizer:
    """Fast pure-Python Unigram Viterbi tokenizer compatible with PhilTa/GreTa."""

    def __init__(
        self,
        *,
        pieces: Sequence[tuple[str, float]],
        special_tokens: Sequence[str],
        pad_id: int = 0,
        eos_id: int = 1,
        unk_id: int = 2,
        base_vocab_size: int | None = None,
        pretrained_vocab_size: int | None = None,
    ) -> None:
        self.pieces: list[tuple[str, float]] = [(p, float(s)) for p, s in pieces]
        self.itos: list[str] = [p for p, _ in self.pieces]
        self.stoi: dict[str, int] = {p: i for i, p in enumerate(self.itos)}
        self.scores: dict[str, float] = {p: s for p, s in self.pieces}
        self.special_set: set[str] = set(special_tokens)
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.base_vocab_size = (
            base_vocab_size if base_vocab_size is not None else len(self.pieces)
        )
        self.pretrained_vocab_size = (
            pretrained_vocab_size
            if pretrained_vocab_size is not None
            else len(self.pieces)
        )
        self._max_piece_len = max(
            (len(p) for p in self.itos if p not in self.special_set), default=1
        )
        self._viterbi_cache: dict[str, list[int]] = {}
        self._viterbi_cache_base: dict[str, list[int]] = {}
        self._rebuild_whole_word_guards()

    def _rebuild_whole_word_guards(self) -> None:
        """Compute whole-word-only guards for added Coptic tokens."""
        dem_pieces = {ch for ch in DEMOTIC_LETTERS} | {
            _METASPACE + ch for ch in DEMOTIC_LETTERS
        }
        self._whole_word_only_ids: frozenset[int] = frozenset(
            tid
            for tid in range(self.pretrained_vocab_size, len(self.itos))
            if self.itos[tid] not in self.special_set
            and self.itos[tid] not in dem_pieces
            and self.itos[tid] not in _ALLOWED_SUBWORD_PREFIXES
        )
        self._whole_word_preferred: dict[str, int] = {
            piece: self.stoi[piece]
            for piece in _CORE_COPTIC_WHOLE_WORDS
            if piece in self.stoi and piece not in self.special_set
        }

    def __len__(self) -> int:
        return len(self.pieces)

    @classmethod
    def from_pretrained_json(
        cls,
        tokenizer_json: Path,
        *,
        config_vocab_size: int | None = None,
    ) -> V2UnigramTokenizer:
        """Load pretrained PhilTa or GreTa ``tokenizer.json`` without HF runtime.

        Preserves exact HuggingFace ID alignment with ``model.safetensors`` by
        including any ``added_tokens`` at ``id >= len(model.vocab)`` (e.g. T5
        ``<extra_id_0..99>``) and padding up to ``config.json`` ``vocab_size``
        while keeping ``base_vocab_size = len(model.vocab)`` so Greek decoding
        never emits sentinel or Coptic tokens.
        """
        raw = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        vocab_list = raw["model"]["vocab"]
        pieces = [(str(tok), float(sc)) for tok, sc in vocab_list]
        base_vocab_size = len(pieces)
        specials = [
            str(a["content"])
            for a in raw.get("added_tokens", [])
            if a.get("special", False) or str(a.get("content", "")).startswith("<")
        ]
        for s in ("<pad>", "</s>", "<unk>"):
            if s not in specials:
                specials.append(s)

        # Preserve added_tokens beyond base vocab (e.g., PhilTa <extra_id_0..99>)
        extra_added = sorted(
            (
                (int(a["id"]), str(a["content"]))
                for a in raw.get("added_tokens", [])
                if int(a.get("id", -1)) >= len(pieces)
            ),
            key=lambda x: x[0],
        )
        for tid, content in extra_added:
            while len(pieces) < tid:
                filler = f"<unused_{len(pieces)}>"
                pieces.append((filler, 0.0))
                specials.append(filler)
            if len(pieces) == tid:
                pieces.append((content, 0.0))
                if content not in specials:
                    specials.append(content)

        target_size = config_vocab_size
        if target_size is None:
            cfg_path = tokenizer_json.parent / "config.json"
            if cfg_path.is_file():
                cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                if "vocab_size" in cfg_raw:
                    target_size = int(cfg_raw["vocab_size"])
        if target_size is not None and target_size > len(pieces):
            k = 0
            while len(pieces) < target_size:
                tok_name = f"<extra_id_{k}>"
                while tok_name in specials:
                    k += 1
                    tok_name = f"<extra_id_{k}>"
                pieces.append((tok_name, 0.0))
                specials.append(tok_name)
                k += 1

        stoi = {p: i for i, (p, _) in enumerate(pieces)}
        return cls(
            pieces=pieces,
            special_tokens=specials,
            pad_id=stoi.get("<pad>", 0),
            eos_id=stoi.get("</s>", 1),
            unk_id=stoi.get("<unk>", 2),
            base_vocab_size=base_vocab_size,
            pretrained_vocab_size=len(pieces),
        )

    def extend_with_v2_coptic(
        self,
        *,
        native_coptic_texts: Iterable[str],
        known_greek_bare_words: Collection[str],
        max_native_tokens: int = 2600,
        min_freq: int = 5,
        extra_native_lemmas: Iterable[str] = (),
        known_ccl_loan_forms: Collection[str] = (),
    ) -> list[str]:
        """Extend vocab with v2 task/POS tags + verified corpus-attested Coptic ONLY."""
        added: list[str] = []
        known_greek_itacism = frozenset(
            fold_greek_itacism(w) for w in known_greek_bare_words if len(w) >= 5
        )
        ccl_loans = frozenset(known_ccl_loan_forms)

        def _is_clean_word(w: str) -> bool:
            return bool(w) and all(ch.isalpha() and not ch.isascii() for ch in w)

        def _append(tok: str, score: float, *, is_special: bool = False) -> None:
            if tok in self.stoi:
                if is_special:
                    self.special_set.add(tok)
                return
            idx = len(self.pieces)
            self.pieces.append((tok, score))
            self.itos.append(tok)
            self.stoi[tok] = idx
            self.scores[tok] = score
            if is_special:
                self.special_set.add(tok)
            elif len(tok) > self._max_piece_len:
                self._max_piece_len = len(tok)
            added.append(tok)

        def _is_blocked_loan(w: str) -> bool:
            if w in CORE_NATIVE_COPTIC_WORDS:
                return False
            if w in ccl_loans:
                return True
            return is_greek_loan_token(
                w,
                known_greek_bare_words=known_greek_bare_words,
                known_greek_itacism=known_greek_itacism,
            )

        # 1. Atomic task & v2 POS markers
        for tok in (*V2_TASK_TOKENS, *MORPH_SPECIAL_TOKENS):
            _append(tok, 0.0, is_special=True)

        # 2. All 7 Demotic letters (bare + word-initial metaspace) + core Coptic
        #    function morphemes & productive prefixes. NEVER mutate pretrained base
        #    token scores (exact standalone matching is handled via
        #    `_whole_word_preferred` without corrupting subword Viterbi!).
        for ch in DEMOTIC_LETTERS:
            _append(ch, -9.5)
            _append(_METASPACE + ch, -9.0)
        for req_tok in (
            "ρεϥ",
            "μντ",
            "ϭιν",
            "ατ",
            "ρμ",
            "μμν",
            "μμντ",
            *sorted(CORE_NATIVE_COPTIC_WORDS),
            "αυω",
            "ϫε",
            "εβολ",
            "μμο",
            "ερο",
            "νϭι",
            "ϣα",
        ):
            piece = _METASPACE + req_tok
            if piece not in self.stoi:
                _append(piece, -5.8)

        # 3. Frequent purely-native Coptic words (STRICTLY excluding Greek & itacisms!)
        word_counts: Counter[str] = Counter()
        for text in native_coptic_texts:
            for raw_w in text.split():
                w = raw_w.strip().lower()
                if not w or w.startswith("<") or len(w) < 2 or not _is_clean_word(w):
                    continue
                if _is_blocked_loan(w):
                    continue
                word_counts[w] += 1

        # Prefer frequent corpus-attested native Coptic words; optionally reserve a
        # small slot for caller-supplied extra lemmas (empty by default in v2.3).
        dem_set = set(DEMOTIC_LETTERS)
        extra_clean_raw = {
            w.strip().lower()
            for w in extra_native_lemmas
            if w
            and w.strip()
            and len(w.strip()) >= 2
            and " " not in w.strip()
            and _is_clean_word(w.strip().lower())
        }
        extra_clean = sorted(
            extra_clean_raw,
            key=lambda w: (
                0 if any(ch in dem_set for ch in w) else 1,
                len(w),
                w,
            ),
        )
        reserved_extra = min(len(extra_clean), max_native_tokens // 4)
        corpus_cap = max(0, max_native_tokens - reserved_extra)
        selected = 0
        for w, cnt in word_counts.most_common():
            if cnt < min_freq or selected >= corpus_cap:
                break
            piece = _METASPACE + w
            if piece in self.stoi:
                continue
            if _is_blocked_loan(w):
                continue
            lp = -5.2 - max(0.0, 2.5 - 0.35 * math.log1p(cnt))
            _append(piece, round(lp, 4))
            selected += 1

        for w in extra_clean:
            if selected >= max_native_tokens:
                break
            if w.startswith("<"):
                continue
            piece = _METASPACE + w
            if piece in self.stoi:
                continue
            if _is_blocked_loan(w):
                continue
            _append(piece, -7.2)
            selected += 1

        self._viterbi_cache.clear()
        self._viterbi_cache_base.clear()
        self._rebuild_whole_word_guards()
        return added

    def _viterbi_segment(
        self, word_with_meta: str, *, base_only: bool = False
    ) -> list[int]:
        if not base_only:
            pref_tid = self._whole_word_preferred.get(word_with_meta)
            if pref_tid is not None:
                return [pref_tid]
        cache = self._viterbi_cache_base if base_only else self._viterbi_cache
        cached = cache.get(word_with_meta)
        if cached is not None:
            return cached
        n = len(word_with_meta)
        dp = [-1e18] * (n + 1)
        back: list[tuple[int, int]] = [(0, self.unk_id)] * (n + 1)
        dp[0] = 0.0
        max_l = self._max_piece_len
        stoi = self.stoi
        scores = self.scores
        base_lim = self.base_vocab_size
        whole_only = self._whole_word_only_ids
        unk_pen = -25.0

        for i in range(n):
            if dp[i] <= -1e17:
                continue
            hi = min(n, i + max_l)
            matched_any = False
            for j in range(i + 1, hi + 1):
                sub = word_with_meta[i:j]
                tid = stoi.get(sub)
                if tid is None or sub in self.special_set:
                    continue
                if base_only and tid >= base_lim:
                    continue
                if not base_only and tid in whole_only and not (i == 0 and j == n):
                    continue
                cand = dp[i] + scores[sub]
                if cand > dp[j]:
                    dp[j] = cand
                    back[j] = (i, tid)
                matched_any = True
            if not matched_any:
                cand = dp[i] + unk_pen
                if cand > dp[i + 1]:
                    dp[i + 1] = cand
                    back[i + 1] = (i, self.unk_id)

        out: list[int] = []
        pos = n
        while pos > 0:
            prev, tid = back[pos]
            out.append(tid)
            pos = prev
        out.reverse()
        if len(cache) < 200_000:
            cache[word_with_meta] = out
        return out

    @staticmethod
    def _pretokenize_word(word: str) -> list[str]:
        """Split punctuation & digits cleanly to match PhilTa/GreTa pretokenization."""
        chunk = _METASPACE + word
        out: list[str] = []
        buf: list[str] = []
        for ch in chunk:
            cp = ord(ch)
            is_punct = (
                (33 <= cp <= 47)
                or (58 <= cp <= 64)
                or (91 <= cp <= 96)
                or (123 <= cp <= 126)
                or unicodedata.category(ch).startswith("P")
            )
            if ch.isdigit() or is_punct:
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def encode(
        self,
        text: str,
        *,
        add_eos: bool = True,
        max_length: int | None = None,
        base_only: bool = False,
    ) -> list[int]:
        """Encode text into Unigram IDs (NFKC, preserving atomic special tokens).

        Set ``base_only=True`` for Greek or English text so Viterbi strictly uses
        ``tid < base_vocab_size`` (guaranteeing zero added-Coptic token leaks).
        """
        norm = unicodedata.normalize("NFKC", text).strip()
        ids: list[int] = []
        for tok in norm.split():
            if tok in self.special_set and tok in self.stoi:
                ids.append(self.stoi[tok])
            else:
                low = tok.lower()
                for piece_chunk in self._pretokenize_word(low):
                    ids.extend(self._viterbi_segment(piece_chunk, base_only=base_only))
        if max_length is not None:
            limit = max_length - (1 if add_eos else 0)
            ids = ids[: max(0, limit)]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to space-separated text."""
        parts: list[str] = []
        for tid in ids:
            if tid == self.eos_id and skip_special_tokens:
                break
            if tid < 0 or tid >= len(self.itos):
                continue
            tok = self.itos[tid]
            if skip_special_tokens and (
                tok in self.special_set or tid in {self.pad_id, self.eos_id}
            ):
                continue
            if tok in self.special_set:
                parts.append(" " + tok + " ")
            else:
                parts.append(tok)
        joined = "".join(parts).replace(_METASPACE, " ")
        return " ".join(joined.split())

    def tokenize(self, text: str, *, base_only: bool = False) -> list[str]:
        """Return visible piece strings (useful for accent/loanword diagnostics)."""
        return [
            self.itos[i] for i in self.encode(text, add_eos=False, base_only=base_only)
        ]

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pad_id": self.pad_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "base_vocab_size": self.base_vocab_size,
            "pretrained_vocab_size": self.pretrained_vocab_size,
            "special_tokens": sorted(self.special_set),
            "pieces": self.pieces,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: Path) -> V2UnigramTokenizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        base_v = int(data.get("base_vocab_size", len(data["pieces"])))
        return cls(
            pieces=[(str(p), float(s)) for p, s in data["pieces"]],
            special_tokens=[str(t) for t in data["special_tokens"]],
            pad_id=int(data["pad_id"]),
            eos_id=int(data["eos_id"]),
            unk_id=int(data["unk_id"]),
            base_vocab_size=base_v,
            pretrained_vocab_size=int(data.get("pretrained_vocab_size", base_v)),
        )


def build_semantic_embedding_inits(
    *,
    tokenizer: V2UnigramTokenizer,
    base_embeddings: object,
    old_vocab_size: int,
    coptic_to_greek_glosses: Mapping[str, Sequence[str]] | None = None,
    coptic_to_english_glosses: Mapping[str, Sequence[str]] | None = None,
    empirical_cop_grc: Mapping[str, Sequence[tuple[str, float]]] | None = None,
) -> dict[int, object]:
    """Compute cross-lingual semantic init vectors for newly added v2 tokens.

    Grounds added native Coptic words (``tid >= old_vocab_size``) in the
    pretrained Greek/English embedding space via probability-weighted combination:
    1. Empirical NT+OT aligned Greek lemmas (highest priority & weight; grounds
       core native & construct forms like ``μουι->λέων``, ``πεϫα->εἶπεν``,
       ``ϩοβς->κεκαλυμμένον`` with zero English-keyword hallucinations).
    2. Direct Greek glosses (e.g. verified DDGLC / fallback Greek lemmas).
    3. CCL English glosses (for multilingual PhilTa).
    """
    import torch

    assert isinstance(base_embeddings, torch.Tensor)
    emb_f = base_embeddings.detach().float().cpu()
    inits: dict[int, object] = {}

    def _mean_vec_for_words(words: Sequence[str]) -> torch.Tensor | None:
        ids: list[int] = []
        for w in words:
            for tid in tokenizer.encode(w, add_eos=False, base_only=True):
                if 3 <= tid < tokenizer.base_vocab_size:
                    ids.append(tid)
        if not ids:
            return None
        return emb_f[ids].mean(dim=0)

    # Grammatical class prototypes for atomic v2 tags & Demotic `ϩ`
    proto_map: dict[str, tuple[str, ...]] = {
        "<V>": ("λέγει", "ποιεῖ", "ἔρχεται", "δίδωσιν", "ἀκούει"),
        "<VS>": ("γέγραπται", "κεῖται", "ἕστηκεν", "πεπλήρωται"),
        "<NUM>": ("εἷς", "δύο", "τρεῖς", "πέντε", "ἑπτά"),
        "<NEG>": ("οὐ", "οὐκ", "μή", "οὐδείς", "μηδείς"),
        "<EX>": ("ἔστιν", "εἰσίν", "ὑπάρχει", "οὐκ ἔστιν"),
        "ϩ": ("ὁ", "ἡ", "ὅτι", "ὑπέρ", "ὥρα", "ὕδωρ"),
        _METASPACE + "ϩ": ("ὁ", "ἡ", "ὅτι", "ὑπέρ", "ὥρα", "ὕδωρ"),
    }
    for tok_s, seeds in proto_map.items():
        tid = tokenizer.stoi.get(tok_s)
        if tid is not None and tid >= old_vocab_size:
            vec = _mean_vec_for_words(seeds)
            if vec is not None:
                inits[tid] = vec

    # Build lookups keyed by lowercase Greekified Coptic orthography
    emp_by_gorth: dict[str, list[tuple[str, float]]] = {}
    if empirical_cop_grc:
        for orth, weighted in empirical_cop_grc.items():
            g_o = greekify_coptic(orth).lower()
            emp_by_gorth.setdefault(g_o, []).extend(weighted)
    grc_by_gorth: dict[str, list[str]] = {}
    if isinstance(coptic_to_greek_glosses, Mapping):
        for orth, gls in coptic_to_greek_glosses.items():
            g_o = greekify_coptic(orth).lower()
            grc_by_gorth.setdefault(g_o, []).extend(gls)
    en_by_gorth: dict[str, list[str]] = {}
    if coptic_to_english_glosses:
        for orth, els in coptic_to_english_glosses.items():
            g_o = greekify_coptic(orth).lower()
            en_by_gorth.setdefault(g_o, []).extend(els)

    for tid in range(old_vocab_size, len(tokenizer)):
        if tid in inits:
            continue
        piece = tokenizer.itos[tid]
        if piece in tokenizer.special_set:
            continue
        bare = piece.lstrip(_METASPACE).lower()
        weighted_vecs: list[tuple[torch.Tensor, float]] = []

        # 1. Empirical NT+OT aligned Greek lemmas (top 3 with prob >= 0.08)
        for g_lem, prob in emp_by_gorth.get(bare, ())[:3]:
            if prob >= 0.08:
                v = _mean_vec_for_words((g_lem,))
                if v is not None:
                    weighted_vecs.append((v, float(prob) * 3.0))

        # 2. Direct Greek glosses (only if no empirical alignment matched)
        if not weighted_vecs and bare in grc_by_gorth:
            v = _mean_vec_for_words(grc_by_gorth[bare][:4])
            if v is not None:
                weighted_vecs.append((v, 1.5))

        # 3. CCL English glosses (for PhilTa multilingual grounding)
        if bare in en_by_gorth:
            v = _mean_vec_for_words(en_by_gorth[bare][:4])
            if v is not None:
                weighted_vecs.append((v, 0.8))

        if weighted_vecs:
            tot_w = sum(w for _, w in weighted_vecs)
            acc = sum(v * (w / tot_w) for v, w in weighted_vecs)
            assert isinstance(acc, torch.Tensor)
            inits[tid] = acc
    return inits
