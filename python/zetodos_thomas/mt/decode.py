# SPDX-License-Identifier: Apache-2.0
"""Clean v2 clause-aligned joint decoder with morph-aware noisy-channel reranking.

Replaces the legacy 6-model whole-chunk (72ms) sequence patchwork with:
1. Natural Coptic clause-boundary chunking (~16-32 morphemes per clause) so a
   local error in clause 2 never discards a clean translation of clause 1.
2. KV-cached beam search (single model OR true joint logit-level ensemble).
3. Morph-aware reverse noisy-channel reranking: the reverse ``<GRC2COP>`` model
   scores ``P(cop_v2 | grc)`` with explicit ``<V>/<VS>/<NUM>/<NEG>/<EX>`` cues,
   heavily penalizing homograph swaps, dropped source words, and NT hallucinations.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

import torch

from zetodos_thomas.coptic.representation import V2CopticFormatter, clean_coptic_token
from zetodos_thomas.greek.text import (
    format_greek_natural_text,
    normalize_greek_target,
    strip_greek_to_bare,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.mt.model import PhilTaT5Model
from zetodos_thomas.mt.tokenizer import (
    TASK_COP2GRC,
    TASK_GRC2COP,
    V2UnigramTokenizer,
)
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)

# Natural Sahidic Coptic clause-opener tokens for safe clause-boundary splitting
_CLAUSE_OPENERS: frozenset[str] = frozenset(
    {
        "ⲁⲩⲱ",
        "ⲁⲗⲗⲁ",
        "ⲡⲉϫⲉ",
        "ⲡⲉϫⲁ",
        "ϩⲟⲧⲁⲛ",
        "ⲉϣⲱⲡⲉ",
        "ⲉϣϫⲉ",
        "ⲧⲟⲧⲉ",
        "ⲉⲓⲉ",
        "ⲡⲗⲏⲛ",
        "ⲇⲓⲁⲧⲟⲩⲧⲟ",
        "ⲟⲩⲇⲉ",
        "ⲟⲩⲧⲉ",
    }
)
_MAIN_CLAUSE_HEAD_POS: frozenset[str] = frozenset(
    {"APST", "ANEGPST", "CPRET", "TEMP", "AJUS", "AOPT", "COND"}
)
_PRE_HEAD_BRIDGE_POS: frozenset[str] = frozenset(
    {"CONJ", "PREP", "CREL", "CCIRC", "CFOC", "C", "NEG"}
)
_FORBIDDEN_SPLIT_BEFORE_POS: frozenset[str] = frozenset(
    {"PREP", "ART", "PPERO", "PPERS", "PPOSS", "PTC", "COP"}
)
_SPEECH_VERBS: frozenset[str] = frozenset({"ϫⲱ", "ϫⲟⲟ", "ϫⲉ", "ⲡⲉϫⲉ", "ⲡⲉϫⲁ"})
_SENTENCE_PUNCT: frozenset[str] = frozenset({".", "·", ";", ";", "?", "!"})


_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_GREEK_ACCENTS: frozenset[str] = frozenset({"\u0301", "\u0300", "\u0342"})
_GREEK_BREATHINGS: frozenset[str] = frozenset({"\u0313", "\u0314"})
_GREEK_DIPHTHONG_FIRST: frozenset[str] = frozenset({"α", "ε", "ο", "υ", "η", "ω"})
_GREEK_VOWELS_BARE: frozenset[str] = frozenset({"α", "ε", "η", "ι", "ο", "υ", "ω"})


def _count_greek_accents(word: str) -> int:
    return sum(1 for ch in unicodedata.normalize("NFD", word) if ch in _GREEK_ACCENTS)


def _has_greek_breathing(ch: str) -> bool:
    return any(c in _GREEK_BREATHINGS for c in unicodedata.normalize("NFD", ch))


def split_glued_greek_words(text: str, inflector: GreekInflector) -> str:
    """Repair rare SentencePiece missing-space merges via Greek orthographic rules.

    Never splits a valid single Greek word; only splits unambiguous Greek
    word-boundary violations: internal final sigma ``ς``, internal breathing
    past initial vowel/diphthong (``ἐγώεἰμι`` -> ``ἐγώ εἰμι``), or two accents
    in an unknown token whose halves are both valid inflected words
    (``οὐδέβρῶσις`` -> ``οὐδέ βρῶσις``).
    """
    pre_split: list[str] = []
    for raw_w in text.split():
        cur = raw_w
        while "ς" in cur[:-1]:
            idx = cur.index("ς")
            pre_split.append(cur[: idx + 1])
            cur = cur[idx + 1 :]
        if cur:
            pre_split.append(cur)

    out: list[str] = []
    for w in pre_split:
        ana = inflector.analyze_surface(w)
        if (ana and ana[0][1].pos != "UNK") or len(w) < 5:
            out.append(w)
            continue

        # Internal breathing mark past initial vowel/diphthong
        breath_split: int | None = None
        for idx in range(2, len(w)):
            if _has_greek_breathing(w[idx]):
                prev_bare = strip_greek_to_bare(w[idx - 1])
                cur_bare = strip_greek_to_bare(w[idx])
                if (
                    idx >= 3
                    and prev_bare in _GREEK_DIPHTHONG_FIRST
                    and cur_bare in {"ι", "υ"}
                ):
                    breath_split = idx - 1
                else:
                    breath_split = idx
                break
        if breath_split is not None and breath_split >= 2:
            left, right = w[:breath_split], w[breath_split:]
            la = inflector.analyze_surface(left)
            if (la and la[0][1].pos != "UNK") or _count_greek_accents(left) >= 1:
                out.extend((left, right))
                continue

        # Proclitic negation (`οὐκ`/`οὐχ`) glued onto a consonant-initial known word
        # (e.g. `οὐκβλέπεις` -> `οὐκ βλέπεις`). In Greek phonology `οὐκ`/`οὐχ`
        # never precedes a consonant inside a single word.
        w_nfc = unicodedata.normalize("NFC", w)
        if w_nfc.startswith(("οὐκ", "οὐχ")) and len(w_nfc) >= 6:
            left, right = w_nfc[:3], w_nfc[3:]
            first_bare = strip_greek_to_bare(right[0])
            if first_bare and first_bare not in _GREEK_VOWELS_BARE:
                ra = inflector.analyze_surface(right)
                if ra and ra[0][1].pos != "UNK":
                    out.extend((left, right))
                    continue

        # Two separate accents inside an unknown token
        if _count_greek_accents(w) < 2:
            out.append(w)
            continue

        best_split: tuple[str, str] | None = None
        best_score = -math.inf
        for k in range(2, len(w) - 1):
            left, right = w[:k], w[k:]
            if _count_greek_accents(left) < 1 or _count_greek_accents(right) < 1:
                continue
            la = inflector.analyze_surface(left)
            if not la or la[0][1].pos == "UNK":
                continue
            ra = inflector.analyze_surface(right)
            if not ra or ra[0][1].pos == "UNK":
                continue
            sc = float(la[0][2]) + float(ra[0][2])
            if sc > best_score:
                best_score = sc
                best_split = (left, right)
        if best_split is not None:
            out.extend(best_split)
        else:
            out.append(w)
    return " ".join(out)


def _build_non_greek_forbidden_mask(
    tok: V2UnigramTokenizer, vocab_size: int, device: torch.device
) -> torch.Tensor:
    """Block ASCII Latin/digit pieces during Koine Greek generation (zero EN leaks)."""
    mask = torch.zeros((1, vocab_size), dtype=torch.bool, device=device)
    lim = min(tok.base_vocab_size, vocab_size, len(tok.itos))
    for tid in range(3, lim):
        piece = tok.itos[tid]
        if _ASCII_ALNUM_RE.search(piece):
            mask[0, tid] = True
    return mask


def split_coptic_into_clauses(
    morphemes: Sequence[CopticMorpheme],
    *,
    target_max_morphs: int = 28,
    max_whole_morphs: int = 48,
    min_clause_morphs: int = 8,
    hard_max_morphs: int = 40,
) -> list[list[CopticMorpheme]]:
    """Split a long Coptic saying cleanly at punctuation or syntactic clause heads.

    Keeps single-sentence units up to ``max_whole_morphs`` intact so 29-48 morph
    verses are never chopped into short stubs, while splitting genuinely
    multi-sentence units into balanced ``~target_max_morphs`` clauses matching
    the training length distribution.

    Never discards sentence punctuation before boundary scoring, and never chops
    mid-clause between a verb and its object (`α ϥ σωτπ | μ π νοϭ ν τβτ`),
    between a subject and its verb (`α π μααϫε μ π ϭελμαι | ουωϭπ`), or between
    a speech verb and its `ϫⲉ` complement.
    """
    non_punct: list[CopticMorpheme] = []
    after_punct: set[int] = set()
    pending_punct = False
    for m in morphemes:
        if m.pos == "PUNCT":
            if any(ch in _SENTENCE_PUNCT for ch in (m.norm or m.orig or "")):
                pending_punct = True
            continue
        if pending_punct and non_punct:
            after_punct.add(len(non_punct))
        pending_punct = False
        non_punct.append(m)

    n = len(non_punct)
    if n == 0:
        return []
    if hard_max_morphs < 40:
        whole_lim = max(target_max_morphs, min(max_whole_morphs, hard_max_morphs))
    else:
        whole_lim = max(target_max_morphs, max_whole_morphs)
    if n <= whole_lim:
        return [non_punct]

    def _boundary_priority(idx: int) -> int:
        """Return boundary quality: 3=punct, 2=main clause head, 1=soft, 0=avoid."""
        m = non_punct[idx]
        prev = non_punct[idx - 1]
        # Never break inside a bound group
        if m.group_seq == prev.group_seq:
            return -1
        norm = clean_coptic_token(m.norm)
        # Never split right before prepositions/direct-object markers (`μ`/`ν`),
        # articles, pronouns, or bare verbs following a subject NP — EVEN if a
        # manuscript has a raised dot `·` (`PUNCT`) before `μ π νοϭ ν τβτ`!
        if m.pos in _FORBIDDEN_SPLIT_BEFORE_POS or m.pos in {"V", "VSTAT"}:
            return 0
        # Never split right after a subordinating/coordinating particle or prep
        if prev.pos in _PRE_HEAD_BRIDGE_POS:
            return 0
        # Never split right before `ϫⲉ` introducing speech after `ϫⲱ/ⲡⲉϫⲉ` (+ obj/neg)
        if norm == "ϫⲉ":
            win_norms = {
                clean_coptic_token(non_punct[k].norm)
                for k in range(max(0, idx - 4), idx)
            }
            if win_norms & _SPEECH_VERBS:
                return 0
        if idx in after_punct:
            return 3
        # Tier 2: explicit clause openers & main verbal clause heads
        if norm in _CLAUSE_OPENERS or (m.pos == "VBD" and norm.startswith("ⲡⲉϫ")):
            return 2
        if m.pos in _MAIN_CLAUSE_HEAD_POS and prev.pos not in {"ART", "PDEM"}:
            # Avoid splitting between a fronted subject NP (`αυω ϩεν κοουε`) and
            # its immediately following tense auxiliary (`α υ ϩε`): split at `αυω`!
            if idx >= 3 and clean_coptic_token(non_punct[idx - 3].norm) in {
                "ⲁⲩⲱ",
                "ⲁⲗⲗⲁ",
            }:
                return 0
            if idx >= 2 and clean_coptic_token(non_punct[idx - 2].norm) in {
                "ⲁⲩⲱ",
                "ⲁⲗⲗⲁ",
            }:
                return 0
            return 2
        if m.pos == "CONJ" and norm in {"ϩⲓⲛⲁ", "ϫⲉⲕⲁⲁⲥ"}:
            return 2
        return 1

    clauses: list[list[CopticMorpheme]] = []
    start = 0
    tail_lim = min(hard_max_morphs, target_max_morphs + 6)
    while start < n:
        rem = n - start
        if rem <= tail_lim:
            clauses.append(non_punct[start:])
            break
        # If remaining is slightly above target and <= hard_max with no punct/tier-2
        # boundary, keep it whole rather than chopping mid-sentence!
        lo = start + min_clause_morphs
        hi = min(n - min_clause_morphs, start + hard_max_morphs)
        best_idx: int | None = None
        best_key: tuple[int, float] = (-1, -1e9)
        for cand in range(lo, hi + 1):
            prio = _boundary_priority(cand)
            if prio <= 0:
                continue
            dist = abs((cand - start) - target_max_morphs)
            key = (prio, -float(dist))
            if key > best_key:
                best_key = key
                best_idx = cand
        if best_idx is None:
            if rem <= hard_max_morphs + 12:
                clauses.append(non_punct[start:])
                break
            # Search wider window for any clean tier>=2 boundary before fallback
            ext_hi = min(n - min_clause_morphs, start + hard_max_morphs + 16)
            for cand in range(hi + 1, ext_hi + 1):
                if _boundary_priority(cand) >= 2:
                    best_idx = cand
                    break
            if best_idx is None:
                # Last resort: nearest bound-group start near hard_max
                for cand in range(hi, lo - 1, -1):
                    if non_punct[cand].group_seq != non_punct[cand - 1].group_seq:
                        best_idx = cand
                        break
            if best_idx is None:
                clauses.append(non_punct[start:])
                break
        clauses.append(non_punct[start:best_idx])
        start = best_idx

    if len(clauses) >= 2 and len(clauses[-1]) < 5:
        clauses[-2].extend(clauses[-1])
        clauses.pop()
    return clauses


class V2ClauseDecoder:
    """Clean v2 clause-aligned decoder implementing ``DecoderProtocol``."""

    def __init__(
        self,
        *,
        fwd_model: PhilTaT5Model,
        tokenizer: V2UnigramTokenizer,
        formatter: V2CopticFormatter,
        inflector: GreekInflector,
        rev_model: PhilTaT5Model | None = None,
        rev_tokenizer: V2UnigramTokenizer | None = None,
        extra_fwd_models: Sequence[tuple[PhilTaT5Model, V2UnigramTokenizer]] = (),
        extra_rev_models: Sequence[tuple[PhilTaT5Model, V2UnigramTokenizer]] = (),
        rev_weight: float = 0.40,
        beam_size: int = 6,
        length_penalty: float = 0.85,
        target_max_morphs: int = 28,
        max_whole_morphs: int = 48,
        no_repeat_ngram_size: int = 7,
        use_token_ensemble: bool = False,
        hybrid_pool: bool = False,
        device: str = "cpu",
    ) -> None:
        self.fwd_model = fwd_model.to(device).eval()
        self.rev_model = rev_model.to(device).eval() if rev_model is not None else None
        self.tokenizer = tokenizer
        self.rev_tokenizer = rev_tokenizer or tokenizer
        self.extra_fwd_models = [(m.to(device).eval(), t) for m, t in extra_fwd_models]
        self.extra_rev_models = [(m.to(device).eval(), t) for m, t in extra_rev_models]
        self.formatter = formatter
        self.inflector = inflector
        self.rev_weight = rev_weight
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.target_max_morphs = target_max_morphs
        self.max_whole_morphs = max_whole_morphs
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.use_token_ensemble = use_token_ensemble
        self.hybrid_pool = hybrid_pool
        self.device = torch.device(device)
        self._fwd_forbidden_masks: list[torch.Tensor] = [
            _build_non_greek_forbidden_mask(t, m.config.vocab_size, self.device)
            for m, t in ((self.fwd_model, self.tokenizer), *self.extra_fwd_models)
        ]

    def _score_fwd_candidates(
        self,
        model: PhilTaT5Model,
        tok: V2UnigramTokenizer,
        cop_v2: str,
        candidates: Sequence[str],
    ) -> list[float]:
        """Per-model max-centered forward log-prob across pooled candidates."""
        src_ids = tok.encode(f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=256)
        tgt_list = [
            tok.encode(grc, add_eos=True, max_length=192, base_only=True)
            for grc in candidates
        ]
        max_t = max(len(x) for x in tgt_list)
        src_t = torch.tensor(
            [src_ids] * len(candidates), dtype=torch.long, device=self.device
        )
        mask_t = torch.ones_like(src_t)
        labels = torch.full(
            (len(candidates), max_t), -100, dtype=torch.long, device=self.device
        )
        for i, tids in enumerate(tgt_list):
            labels[i, : len(tids)] = torch.tensor(
                tids, dtype=torch.long, device=self.device
            )
        use_bf16 = self.device.type == "cuda"
        if use_bf16:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                logps = model.sequence_log_probs(
                    input_ids=src_t, attention_mask=mask_t, labels=labels
                ).tolist()
        else:
            logps = model.sequence_log_probs(
                input_ids=src_t, attention_mask=mask_t, labels=labels
            ).tolist()
        normed = [
            float(lp) / (max(len(tids), 1) ** self.length_penalty)
            for lp, tids in zip(logps, tgt_list, strict=True)
        ]
        m_sc = max(normed)
        return [sc - m_sc for sc in normed]

    def _score_rev_candidates(
        self,
        model: PhilTaT5Model,
        tok: V2UnigramTokenizer,
        cop_v2: str,
        candidates: Sequence[str],
    ) -> list[float]:
        """Per-model max-centered reverse ``P(cop_v2 | grc)`` log-prob."""
        cop_tgt_ids = tok.encode(cop_v2, add_eos=True, max_length=256)
        rev_src_list = [
            tok.encode(
                f"{TASK_GRC2COP} {grc}", add_eos=True, max_length=256, base_only=True
            )
            for grc in candidates
        ]
        max_rs = max(len(x) for x in rev_src_list)
        r_src = torch.full(
            (len(candidates), max_rs),
            tok.pad_id,
            dtype=torch.long,
            device=self.device,
        )
        r_mask = torch.zeros_like(r_src)
        for i, ids in enumerate(rev_src_list):
            r_src[i, : len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=self.device
            )
            r_mask[i, : len(ids)] = 1
        r_labels = torch.tensor(
            [cop_tgt_ids] * len(candidates), dtype=torch.long, device=self.device
        )
        use_bf16 = self.device.type == "cuda"
        if use_bf16:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                rev_logps = model.sequence_log_probs(
                    input_ids=r_src, attention_mask=r_mask, labels=r_labels
                ).tolist()
        else:
            rev_logps = model.sequence_log_probs(
                input_ids=r_src, attention_mask=r_mask, labels=r_labels
            ).tolist()
        cop_denom = max(len(cop_tgt_ids), 1) ** self.length_penalty
        normed = [float(lp) / cop_denom for lp in rev_logps]
        m_sc = max(normed)
        return [sc - m_sc for sc in normed]

    @torch.inference_mode()
    def _decode_clause_natural(self, cop_v2: str) -> str:
        """Translate one v2 Coptic clause into natural-grave Koine (internal form)."""
        if not cop_v2.strip():
            return ""
        use_bf16 = self.device.type == "cuda"
        all_fwd: list[tuple[PhilTaT5Model, V2UnigramTokenizer]] = [
            (self.fwd_model, self.tokenizer),
            *self.extra_fwd_models,
        ]
        cand_texts: list[str] = []
        cand_scores_single: list[float] = []
        seen_txt: set[str] = set()

        if self.use_token_ensemble and len(all_fwd) > 1:
            # Group models sharing exact tokenizer pieces for token-level logit
            # averaging, while pooling across distinct backbones (PhilTa + GreTa).
            groups: list[
                tuple[list[PhilTaT5Model], V2UnigramTokenizer, torch.Tensor]
            ] = []
            for (model, tok), forb_mask in zip(
                all_fwd, self._fwd_forbidden_masks, strict=True
            ):
                placed = False
                for g_models, g_tok, _g_mask in groups:
                    if (
                        len(g_tok) == len(tok)
                        and g_tok.base_vocab_size == tok.base_vocab_size
                        and g_tok.itos == tok.itos
                    ):
                        g_models.append(model)
                        placed = True
                        break
                if not placed:
                    groups.append(([model], tok, forb_mask))
            for g_models, tok, forb_mask in groups:
                src_ids = tok.encode(
                    f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=256
                )
                src_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
                mask_t = torch.ones_like(src_t)
                beams = PhilTaT5Model.ensemble_beam_search(
                    g_models,
                    input_ids=src_t,
                    attention_mask=mask_t,
                    beam_size=self.beam_size,
                    max_new_tokens=160,
                    length_penalty=self.length_penalty,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    allowed_vocab_limit=tok.base_vocab_size,
                    forbidden_token_mask=forb_mask,
                )[0]
                for tok_ids, fwd_sc in beams:
                    txt = format_greek_natural_text(
                        tok.decode(tok_ids, skip_special_tokens=True)
                    )
                    if txt and txt not in seen_txt:
                        seen_txt.add(txt)
                        cand_texts.append(txt)
                        cand_scores_single.append(float(fwd_sc))
                if self.hybrid_pool and len(g_models) > 1:
                    ind_beam = min(4, self.beam_size)
                    for model in g_models:
                        if use_bf16:
                            with torch.autocast(
                                device_type=self.device.type, dtype=torch.bfloat16
                            ):
                                ind_beams = model.beam_search(
                                    input_ids=src_t,
                                    attention_mask=mask_t,
                                    beam_size=ind_beam,
                                    max_new_tokens=160,
                                    length_penalty=self.length_penalty,
                                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                                    allowed_vocab_limit=tok.base_vocab_size,
                                    forbidden_token_mask=forb_mask,
                                )[0]
                        else:
                            ind_beams = model.beam_search(
                                input_ids=src_t,
                                attention_mask=mask_t,
                                beam_size=ind_beam,
                                max_new_tokens=160,
                                length_penalty=self.length_penalty,
                                no_repeat_ngram_size=self.no_repeat_ngram_size,
                                allowed_vocab_limit=tok.base_vocab_size,
                                forbidden_token_mask=forb_mask,
                            )[0]
                        for tok_ids, fwd_sc in ind_beams:
                            txt = format_greek_natural_text(
                                tok.decode(tok_ids, skip_special_tokens=True)
                            )
                            if txt and txt not in seen_txt:
                                seen_txt.add(txt)
                                cand_texts.append(txt)
                                cand_scores_single.append(float(fwd_sc))
        else:
            for (model, tok), forb_mask in zip(
                all_fwd, self._fwd_forbidden_masks, strict=True
            ):
                src_ids = tok.encode(
                    f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=256
                )
                src_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
                mask_t = torch.ones_like(src_t)
                if use_bf16:
                    with torch.autocast(
                        device_type=self.device.type, dtype=torch.bfloat16
                    ):
                        beams = model.beam_search(
                            input_ids=src_t,
                            attention_mask=mask_t,
                            beam_size=self.beam_size,
                            max_new_tokens=160,
                            length_penalty=self.length_penalty,
                            no_repeat_ngram_size=self.no_repeat_ngram_size,
                            allowed_vocab_limit=tok.base_vocab_size,
                            forbidden_token_mask=forb_mask,
                        )[0]
                else:
                    beams = model.beam_search(
                        input_ids=src_t,
                        attention_mask=mask_t,
                        beam_size=self.beam_size,
                        max_new_tokens=160,
                        length_penalty=self.length_penalty,
                        no_repeat_ngram_size=self.no_repeat_ngram_size,
                        allowed_vocab_limit=tok.base_vocab_size,
                        forbidden_token_mask=forb_mask,
                    )[0]
                for tok_ids, fwd_sc in beams:
                    txt = format_greek_natural_text(
                        tok.decode(tok_ids, skip_special_tokens=True)
                    )
                    if txt and txt not in seen_txt:
                        seen_txt.add(txt)
                        cand_texts.append(txt)
                        cand_scores_single.append(float(fwd_sc))

        if not cand_texts:
            return ""
        if len(cand_texts) == 1:
            return cand_texts[0]

        # When multiple forward backbones are active, score every pooled candidate
        # symmetrically with per-model max-centering so PhilTa (64k) + GreTa (32k)
        # vote on identical relative log-prob scales.
        if len(all_fwd) > 1:
            fwd_matrix = [
                self._score_fwd_candidates(m, t, cop_v2, cand_texts) for m, t in all_fwd
            ]
            fwd_scores = [
                sum(row[i] for row in fwd_matrix) / float(len(all_fwd))
                for i in range(len(cand_texts))
            ]
        else:
            m_f = max(cand_scores_single)
            fwd_scores = [sc - m_f for sc in cand_scores_single]

        all_rev: list[tuple[PhilTaT5Model, V2UnigramTokenizer]] = []
        if self.rev_model is not None:
            all_rev.append((self.rev_model, self.rev_tokenizer))
        all_rev.extend(self.extra_rev_models)

        if not all_rev or self.rev_weight <= 0.0:
            best_i = max(range(len(cand_texts)), key=lambda i: fwd_scores[i])
            return cand_texts[best_i]

        # Symmetric multi-backbone noisy-channel reranking:
        #   score = avg_m log P_m(grc | cop) + rev_weight * avg_r log P_r(cop | grc)
        rev_matrix = [
            self._score_rev_candidates(m, t, cop_v2, cand_texts) for m, t in all_rev
        ]
        rev_scores = [
            sum(row[i] for row in rev_matrix) / float(len(all_rev))
            for i in range(len(cand_texts))
        ]

        best_idx = 0
        best_score = -1e18
        for i in range(len(cand_texts)):
            combined = fwd_scores[i] + self.rev_weight * rev_scores[i]
            if combined > best_score:
                best_score = combined
                best_idx = i
        return cand_texts[best_idx]

    def decode_clause_text(self, cop_v2: str) -> str:
        """Translate one v2 Coptic clause to acute-NFC polytonic Koine Greek."""
        raw = self._decode_clause_natural(cop_v2)
        if not raw:
            return ""
        return split_glued_greek_words(normalize_greek_target(raw), self.inflector)

    @torch.inference_mode()
    def _align_clause_cross_attention(
        self,
        clause_morphs: Sequence[CopticMorpheme],
        grc_nat: str,
    ) -> list[list[int]]:
        """Align each output Greek word to its attended Coptic morpheme ``seq``s."""
        words = grc_nat.split()
        if not words or not clause_morphs:
            return [[] for _ in words]
        tok = self.tokenizer
        # Build exact token spans per Coptic morpheme in the encoded source sequence
        src_ids: list[int] = tok.encode(TASK_COP2GRC, add_eos=False)
        morph_spans: list[tuple[int, int, int]] = []  # (m.seq, s_lo, s_hi)
        for m in clause_morphs:
            m_toks = self.formatter.format_morpheme(m)
            if not m_toks:
                continue
            s_lo = len(src_ids)
            for mt in m_toks:
                src_ids.extend(tok.encode(mt, add_eos=False))
            s_hi = len(src_ids)
            if s_hi > s_lo:
                morph_spans.append((m.seq, s_lo, s_hi))
        src_ids.append(tok.eos_id)

        # Build exact token spans per Greek word in the target sequence
        tgt_ids: list[int] = []
        word_spans: list[tuple[int, int]] = []
        for w in words:
            t_lo = len(tgt_ids)
            tgt_ids.extend(tok.encode(w, add_eos=False, base_only=True))
            t_hi = len(tgt_ids)
            word_spans.append((t_lo, max(t_hi, t_lo + 1)))
        tgt_ids.append(tok.eos_id)

        if not morph_spans or len(src_ids) > 256 or len(tgt_ids) > 256:
            c_seqs = [m.seq for m in clause_morphs]
            n_w, n_c = len(words), len(c_seqs)
            return [
                c_seqs[
                    (j * n_c) // n_w : min(
                        max((j * n_c) // n_w + 1, ((j + 1) * n_c + n_w - 1) // n_w), n_c
                    )
                ]
                for j in range(n_w)
            ]

        src_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=self.device)
        attn = self.fwd_model.extract_cross_attention(
            input_ids=src_t, labels=tgt_t, layer_start=4
        ).cpu()  # [T, S]
        col_mean = attn.mean(dim=0)  # [S] — full column-mean sink subtraction
        # Standalone metaspace `▁` tokens act as T5 attention sinks; exclude them
        non_sink_mask = torch.tensor(
            [tok.itos[tid] != "\u2581" for tid in src_ids], dtype=torch.bool
        )

        n_m = len(morph_spans)
        n_w = len(words)
        aligned: list[list[int]] = []
        for j, (t_lo, t_hi) in enumerate(word_spans):
            w_frac = (j + 0.5) / max(n_w, 1)
            if t_lo >= attn.shape[0]:
                aligned.append([morph_spans[min(n_m - 1, (j * n_m) // n_w)][0]])
                continue
            w_attn = attn[t_lo : min(t_hi, attn.shape[0])].mean(dim=0)  # [S]
            excess = torch.clamp(w_attn - col_mean, min=0.0)
            scored: list[tuple[float, int]] = []
            for k, (m_seq, s_lo, s_hi) in enumerate(morph_spans):
                if s_lo >= excess.shape[0]:
                    continue
                s_end = min(s_hi, excess.shape[0])
                span_vals = excess[s_lo:s_end]
                span_valid = non_sink_mask[s_lo:s_end]
                if span_valid.any():
                    mass = float(span_vals[span_valid].max().item())
                else:
                    mass = float(span_vals.max().item())
                s_frac = (k + 0.5) / max(n_m, 1)
                mono_w = math.exp(-0.5 * ((s_frac - w_frac) / 0.35) ** 2)
                scored.append((mass * mono_w, m_seq))
            scored.sort(key=lambda x: (-x[0], x[1]))
            if not scored or scored[0][0] <= 0.0:
                aligned.append([morph_spans[min(n_m - 1, (j * n_m) // n_w)][0]])
            else:
                aligned.append([scored[0][1]])
        return aligned

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        """Decode a full ``CopticUnit`` clause-by-clause into a ``GeneratedUnit``."""
        clauses = split_coptic_into_clauses(
            unit.morphemes,
            target_max_morphs=self.target_max_morphs,
            max_whole_morphs=self.max_whole_morphs,
        )
        clause_outputs: list[str] = []
        gen_tokens: list[GeneratedToken] = []
        seq_cursor = 0

        for clause_morphs in clauses:
            cop_v2 = self.formatter.format_morphemes(clause_morphs)
            grc_nat = self._decode_clause_natural(cop_v2)
            if not grc_nat:
                continue
            grc_nat = split_glued_greek_words(grc_nat, self.inflector)
            grc_norm = normalize_greek_target(grc_nat)
            if not grc_norm:
                continue
            clause_outputs.append(grc_norm)
            nat_words = grc_nat.split()
            norm_words = grc_norm.split()
            word_cseqs = self._align_clause_cross_attention(clause_morphs, grc_nat)
            if len(word_cseqs) != len(norm_words):
                c_seqs = [m.seq for m in clause_morphs]
                n_w, n_c = len(norm_words), len(c_seqs)
                word_cseqs = [
                    c_seqs[
                        (j * n_c) // n_w : min(
                            max((j * n_c) // n_w + 1, ((j + 1) * n_c + n_w - 1) // n_w),
                            n_c,
                        )
                    ]
                    if n_c > 0
                    else []
                    for j in range(n_w)
                ]
            _ = nat_words
            for surf, tok_cseqs in zip(norm_words, word_cseqs, strict=True):
                analyses = self.inflector.analyze_surface(surf)
                if analyses:
                    lem, mf, _lp = analyses[0]
                else:
                    lem, mf = surf, GreekMorphFeatures(pos="N-")
                gen_tokens.append(
                    GeneratedToken(
                        seq=seq_cursor,
                        surface=surf,
                        lemma=lem,
                        morph=mf,
                        coptic_seqs=tok_cseqs,
                    )
                )
                seq_cursor += 1

        greek_text = " ".join(clause_outputs).strip()
        return GeneratedUnit(
            unit_id=unit.unit_id,
            coptic_source_id=unit.source_id,
            coptic_text=unit.normalized_text or unit.original_text,
            greek_text=greek_text,
            tokens=gen_tokens,
        )
