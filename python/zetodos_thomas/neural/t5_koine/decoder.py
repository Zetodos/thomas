# SPDX-License-Identifier: Apache-2.0
"""Sealed T5-Koine inference adapters & cross-architecture Noisy-Channel MBR decoder.

This module lives inside the sealed ``zetodos_thomas.neural`` package and never
imports evaluation or fragment witness modules.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.neural.constrained_beam import assign_bound_group_coptic_seqs
from zetodos_thomas.neural.corpus import (
    resolve_morpheme_loan_hint,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.t5_koine.corpus_builder import (
    CopticLemmaRetriever,
    build_trilingual_philta_dataset,
    format_coptic_for_philta,
    format_rag_source,
    restore_greek_casing_and_acute,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import (
    TASK_COP_TO_GRC,
    TASK_GRC_TO_COP,
    PhilTaTokenizer,
)
from zetodos_thomas.schemas.generated import (
    GeneratedCorpus,
    GeneratedToken,
    GeneratedUnit,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)

_LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")


def _strip_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    out = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    return out[:-1] + "ς" if len(out) > 1 and out.endswith("σ") else out


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]


def _char_ngrams(text: str, n: int = 4) -> Counter[str]:
    clean = " ".join(text.split())
    if len(clean) < n:
        return Counter([clean]) if clean else Counter()
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def _koine_pair_utility(
    a_lems: Sequence[str],
    a_ng: Counter[str],
    b_lems: Sequence[str],
    b_ng: Counter[str],
) -> float:
    """Symmetric Koine MBR utility combining ordered lemma F1 & char 4-gram F1."""
    if not a_lems or not b_lems:
        return 0.0
    m_l = _lcs_len(a_lems, b_lems)
    lf1 = (2.0 * m_l) / float(len(a_lems) + len(b_lems))
    overlap = sum((a_ng & b_ng).values())
    na = sum(a_ng.values())
    nb = sum(b_ng.values())
    cf1 = (2.0 * overlap / (na + nb)) if (na + nb) > 0 else 0.0
    return 0.65 * lf1 + 0.35 * cf1


def build_greek_forbidden_mask(
    tokenizer: PhilTaTokenizer, device: torch.device
) -> torch.Tensor:
    """Boolean mask ``[vocab_size]`` forbidding English/Latin, Coptic, and specials."""
    mask = torch.zeros(tokenizer.vocab_size, dtype=torch.bool)
    mask[tokenizer.base_vocab_size :] = True
    special_ids = set(tokenizer.special_tokens.values())
    for i in range(tokenizer.base_vocab_size):
        if i == tokenizer.eos_id or i == 3:  # keep </s> and standalone ▁ space
            continue
        if i in special_ids or i == tokenizer.pad_id or i == tokenizer.unk_id:
            mask[i] = True
            continue
        piece = tokenizer.id_to_piece(i)
        if _LATIN_OR_DIGIT_RE.search(piece):
            mask[i] = True
    return mask.to(device)


def split_glued_greek_words(text: str, inflector: GreekInflector) -> str:
    """Repair rare SentencePiece missing-space merges (e.g. ``τήνἑρμηνείαν``)."""
    out: list[str] = []
    for w in text.split():
        _, mf, _ = inflector.analyze_surface(w)[0]
        if mf.pos != "UNK" or len(w) < 5:
            out.append(w)
            continue
        best_split: tuple[str, str] | None = None
        best_score = -1.0
        for k in range(2, len(w) - 1):
            left, right = w[:k], w[k:]
            _, lmf, llp = inflector.analyze_surface(left)[0]
            if lmf.pos == "UNK":
                continue
            _, rmf, rlp = inflector.analyze_surface(right)[0]
            if rmf.pos == "UNK":
                continue
            nfd_r0 = unicodedata.normalize("NFD", right[0])
            has_br = any(ch in ("\u0313", "\u0314") for ch in nfd_r0)
            sc = float(llp) + float(rlp) + (5.0 if has_br else 0.0)
            if sc > best_score:
                best_score = sc
                best_split = (left, right)
        if best_split is not None:
            out.extend(best_split)
        else:
            out.append(w)
    return " ".join(out)


class PhilTaDecoderAdapter:
    """Single-model ``DecoderProtocol`` adapter wrapping ``PhilTaT5Model``."""

    def __init__(
        self,
        *,
        model: PhilTaT5Model,
        tokenizer: PhilTaTokenizer,
        analyzer_inflector: GreekInflector,
        ccl_lexicon: CclLexicon | None = None,
        proper_bare_lemmas: set[str] | None = None,
        retriever: CopticLemmaRetriever | None = None,
        verifier: BidirectionalSemanticVerifier | None = None,
        device: torch.device | str = "cpu",
        beam_size: int = 6,
        length_penalty: float = 0.85,
        repetition_penalty: float = 1.05,
        no_repeat_ngram_size: int = 4,
        use_rag: bool = True,
        rag_top_k: int = 2,
        use_reverse_rerank: bool = False,
        w_rev: float = 0.35,
        w_verifier: float = 0.0,
        max_morphemes: int = 72,
        min_tail_morphemes: int = 12,
        use_gram_sentinels: bool = False,
        rag_min_score: float = 0.24,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.inflector = analyzer_inflector
        self.ccl_lexicon = ccl_lexicon
        self.proper_bare_lemmas: set[str] = set(proper_bare_lemmas or ())
        self.retriever = retriever
        self.verifier = verifier
        self.device = torch.device(device)
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.use_rag = use_rag
        self.rag_top_k = rag_top_k
        self.use_reverse_rerank = use_reverse_rerank
        self.w_rev = w_rev
        self.w_verifier = w_verifier
        self.max_morphemes = max_morphemes
        self.min_tail_morphemes = min_tail_morphemes
        self.use_gram_sentinels = use_gram_sentinels
        self.rag_min_score = rag_min_score
        self._greek_forbidden_mask = build_greek_forbidden_mask(tokenizer, self.device)

    def _decode_chunk_text(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        exclude_unit_id: str | None = None,
    ) -> tuple[str, list[str]]:
        c_str = format_coptic_for_philta(
            morphemes,
            ccl_lexicon=self.ccl_lexicon,
            drop_punct=False,
            use_gram_sentinels=self.use_gram_sentinels,
        )
        if not c_str:
            return "", []

        prompts: list[str] = []
        if self.use_rag and self.retriever is not None:
            demos = self.retriever.retrieve(
                morphemes,
                top_k=self.rag_top_k,
                exclude_unit_id=exclude_unit_id,
                min_score=self.rag_min_score,
            )
            prompts.append(format_rag_source(c_str, demos))
            if (self.use_reverse_rerank or self.w_verifier > 0.0) and demos:
                prompts.append(format_rag_source(c_str, ()))
        else:
            prompts.append(format_rag_source(c_str, ()))

        n_non_punct = sum(1 for m in morphemes if m.pos != "PUNCT")
        max_new = min(160, max(28, int(n_non_punct * 2.2) + 20))

        enc_seqs = [self.tokenizer.encode(p, add_eos=True) for p in prompts]
        max_l = max(len(s) for s in enc_seqs)
        inp = torch.full(
            (len(enc_seqs), max_l),
            self.tokenizer.pad_id,
            dtype=torch.long,
            device=self.device,
        )
        for i, seq in enumerate(enc_seqs):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
        mask = inp.ne(self.tokenizer.pad_id).long()

        use_amp = self.device.type in {"mps", "cuda"}
        if use_amp:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                hyps_per_prompt = self.model.beam_search(
                    input_ids=inp,
                    attention_mask=mask,
                    beam_size=self.beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=1,
                    length_penalty=self.length_penalty,
                    repetition_penalty=self.repetition_penalty,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    allowed_vocab_limit=self.tokenizer.base_vocab_size,
                    forbidden_token_mask=self._greek_forbidden_mask,
                )
        else:
            hyps_per_prompt = self.model.beam_search(
                input_ids=inp,
                attention_mask=mask,
                beam_size=self.beam_size,
                max_new_tokens=max_new,
                min_new_tokens=1,
                length_penalty=self.length_penalty,
                repetition_penalty=self.repetition_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
                allowed_vocab_limit=self.tokenizer.base_vocab_size,
                forbidden_token_mask=self._greek_forbidden_mask,
            )

        cands: dict[str, float] = {}
        for hyps in hyps_per_prompt:
            for toks, sc in hyps:
                raw_g = self.tokenizer.decode(toks, skip_special_tokens=True)
                if not raw_g:
                    continue
                if raw_g not in cands or sc > cands[raw_g]:
                    cands[raw_g] = sc
        if not cands:
            return "", []

        cand_cap = max(self.beam_size, 8)
        cand_items = sorted(cands.items(), key=lambda kv: -kv[1])[:cand_cap]

        if not self.use_reverse_rerank and self.w_verifier <= 0.0:
            alts = [
                split_glued_greek_words(
                    restore_greek_casing_and_acute(
                        g, proper_bare_lemmas=self.proper_bare_lemmas
                    ),
                    self.inflector,
                )
                for g, _ in cand_items[:4]
            ]
            return alts[0], alts

        rev_scores: list[float] = [0.0] * len(cand_items)
        if self.use_reverse_rerank:
            c_plain = format_coptic_for_philta(
                morphemes, ccl_lexicon=None, drop_punct=True
            )
            tgt_ids = self.tokenizer.encode(c_plain, add_eos=True)
            rev_srcs = [
                self.tokenizer.encode(f"{TASK_GRC_TO_COP} {g}", add_eos=True)
                for g, _ in cand_items
            ]
            max_rs = max(len(s) for s in rev_srcs)
            r_inp = torch.full(
                (len(rev_srcs), max_rs),
                self.tokenizer.pad_id,
                dtype=torch.long,
                device=self.device,
            )
            for i, s in enumerate(rev_srcs):
                r_inp[i, : len(s)] = torch.tensor(
                    s, dtype=torch.long, device=self.device
                )
            r_mask = r_inp.ne(self.tokenizer.pad_id).long()
            r_lbl = (
                torch.tensor(tgt_ids, dtype=torch.long, device=self.device)
                .unsqueeze(0)
                .expand(len(rev_srcs), -1)
                .contiguous()
            )
            if use_amp:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    lps = self.model.sequence_log_probs(
                        input_ids=r_inp, attention_mask=r_mask, labels=r_lbl
                    )
            else:
                lps = self.model.sequence_log_probs(
                    input_ids=r_inp, attention_mask=r_mask, labels=r_lbl
                )
            norm_len = max(len(tgt_ids), 1) ** self.length_penalty
            rev_scores = [float(x) / norm_len for x in lps.tolist()]

        scored: list[tuple[float, str]] = []
        for (raw_g, fwd_sc), rev_sc in zip(cand_items, rev_scores, strict=True):
            cased_g = split_glued_greek_words(
                restore_greek_casing_and_acute(
                    raw_g, proper_bare_lemmas=self.proper_bare_lemmas
                ),
                self.inflector,
            )
            tot = fwd_sc + self.w_rev * rev_sc
            if self.w_verifier > 0.0 and self.verifier is not None:
                rep = self.verifier.verify(morphemes, cased_g)
                tot += self.w_verifier * float(rep.composite_semantic_score)
            scored.append((tot, cased_g))

        scored.sort(key=lambda kv: -kv[0])
        alts = [g for _, g in scored[:4]]
        return alts[0], alts

    def _align_words_via_cross_attention(
        self,
        morphemes: Sequence[CopticMorpheme],
        words: Sequence[str],
    ) -> list[int | None]:
        """De-sinked upper-layer T5 cross-attention -> top-1 Coptic seq/word."""
        if not words or not morphemes:
            return [None] * len(words)
        from zetodos_thomas.ingest.normalize import normalize_coptic

        src_ids: list[int] = list(self.tokenizer.encode(TASK_COP_TO_GRC, add_eos=False))
        tok_to_seq: list[int | None] = [None] * len(src_ids)
        non_punct_seqs: list[int] = []
        for m in morphemes:
            if m.pos == "PUNCT":
                if m.norm.strip():
                    p_ids = self.tokenizer.encode(m.norm.strip(), add_eos=False)
                    src_ids.extend(p_ids)
                    tok_to_seq.extend([None] * len(p_ids))
                continue
            norm = normalize_coptic(m.norm).replace("\u2cff", "").strip()
            if not norm:
                continue
            non_punct_seqs.append(m.seq)
            m_ids = self.tokenizer.encode(norm, add_eos=False)
            src_ids.extend(m_ids)
            tok_to_seq.extend([m.seq] * len(m_ids))
        src_ids.append(self.tokenizer.eos_id)
        tok_to_seq.append(None)

        if not non_punct_seqs:
            return [None] * len(words)

        tgt_ids: list[int] = []
        word_spans: list[tuple[int, int]] = []
        for w in words:
            w_ids = self.tokenizer.encode(w.lower(), add_eos=False)
            start = len(tgt_ids)
            tgt_ids.extend(w_ids)
            word_spans.append((start, len(tgt_ids)))
        tgt_ids.append(self.tokenizer.eos_id)

        s_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        l_t = torch.tensor([tgt_ids], dtype=torch.long, device=self.device)
        use_amp = self.device.type in {"mps", "cuda"}
        if use_amp:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                attn = self.model.extract_cross_attention(input_ids=s_t, labels=l_t)
        else:
            attn = self.model.extract_cross_attention(input_ids=s_t, labels=l_t)
        attn_cpu = attn.float().cpu()
        col_mean = attn_cpu.mean(dim=0).tolist()
        attn_rows = attn_cpu.tolist()

        n_np = max(len(non_punct_seqs), 1)
        seq_to_rel = {sq: (i + 0.5) / n_np for i, sq in enumerate(non_punct_seqs)}
        n_words = max(len(words), 1)

        out: list[int | None] = []
        for w_idx, (st, en) in enumerate(word_spans):
            w_frac = (w_idx + 0.5) / n_words
            seq_mass: dict[int, float] = {}
            for t_pos in range(st, min(en, len(attn_rows))):
                row = attn_rows[t_pos]
                for s_pos, weight in enumerate(row):
                    if s_pos < len(tok_to_seq):
                        c_sq = tok_to_seq[s_pos]
                        if c_sq is not None:
                            excess = max(0.0, float(weight) - 0.75 * col_mean[s_pos])
                            if excess <= 0.0:
                                continue
                            s_frac = seq_to_rel.get(c_sq, w_frac)
                            mono_w = math.exp(-0.5 * ((s_frac - w_frac) / 0.30) ** 2)
                            seq_mass[c_sq] = seq_mass.get(c_sq, 0.0) + excess * mono_w
            if seq_mass:
                out.append(
                    sorted(seq_mass.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                )
            else:
                out.append(None)
        return out

    def _build_chunk_tokens(
        self,
        morphemes: Sequence[CopticMorpheme],
        greek_text: str,
    ) -> list[GeneratedToken]:
        words = greek_text.split()
        if not words:
            return []
        chunk_seqs = [m.seq for m in morphemes if m.pos != "PUNCT"] or [
            m.seq for m in morphemes
        ]
        attn_seqs = self._align_words_via_cross_attention(morphemes, words)
        loan_anchors: list[tuple[int, str, str]] = []
        loan_bare_set: set[str] = set()
        if self.ccl_lexicon is not None:
            for m in morphemes:
                lg = resolve_morpheme_loan_hint(
                    m, self.ccl_lexicon, v6_compound_rules=True
                )
                if lg:
                    bl = _strip_bare(lg)
                    loan_anchors.append((m.seq, bl, lg))
                    loan_bare_set.add(bl)

        used_loan_idxs: set[int] = set()
        n_words = max(len(words), 1)
        out_tokens: list[GeneratedToken] = []
        for w_idx, word in enumerate(words):
            lem, mf, _lp = self.inflector.analyze_surface(word)[0]
            bl = _strip_bare(lem)
            bs = _strip_bare(word)
            if mf.pos == "UNK":
                matched_loan_g: str | None = None
                for _sq, l_bare, l_orig in loan_anchors:
                    if l_bare == bs or (
                        len(l_bare) >= 4 and len(bs) >= 4 and l_bare[:4] == bs[:4]
                    ):
                        matched_loan_g = l_orig
                        break
                if matched_loan_g is not None:
                    lem = matched_loan_g
                    mf = GreekMorphFeatures(pos="N-")
                    bl = _strip_bare(lem)
                else:
                    lem = word.lower()
                    mf = GreekMorphFeatures(pos="UNK")

            primary_seq: int | None = None
            for la_i, (m_seq, l_bare, _l_orig) in enumerate(loan_anchors):
                if la_i in used_loan_idxs:
                    continue
                if l_bare == bl or (
                    len(l_bare) >= 4 and len(bl) >= 4 and l_bare[:4] == bl[:4]
                ):
                    primary_seq = m_seq
                    used_loan_idxs.add(la_i)
                    break
            if primary_seq is None and w_idx < len(attn_seqs):
                primary_seq = attn_seqs[w_idx]
            if primary_seq is None:
                frac_idx = min(
                    len(chunk_seqs) - 1,
                    int((w_idx / n_words) * len(chunk_seqs)),
                )
                primary_seq = chunk_seqs[frac_idx]

            prov = "L" if bl in loan_bare_set else "N"
            out_tokens.append(
                GeneratedToken(
                    seq=w_idx,
                    surface=word,
                    lemma=lem,
                    morph=mf,
                    coptic_seqs=[primary_seq],
                    provenance=prov,
                    confidence=0.8,
                )
            )

        if out_tokens:
            prim = [t.coptic_seqs[0] for t in out_tokens if t.coptic_seqs]
            if len(prim) == len(out_tokens):
                spans = assign_bound_group_coptic_seqs(prim, morphemes)
                out_tokens = [
                    tok.model_copy(update={"coptic_seqs": sp})
                    for tok, sp in zip(out_tokens, spans, strict=True)
                ]
        return out_tokens

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        """Decode one ``CopticUnit`` into ``GeneratedUnit``."""
        chunks = split_coptic_unit_for_neural(
            unit,
            max_morphemes=self.max_morphemes,
            min_tail_morphemes=self.min_tail_morphemes,
            enhanced_unpunctuated_splits=True,
        )
        all_tokens: list[GeneratedToken] = []
        all_alts: list[str] = []
        for ch_ms in chunks:
            g_txt, ch_alts = self._decode_chunk_text(
                ch_ms, exclude_unit_id=unit.unit_id
            )
            if ch_alts:
                all_alts.append(ch_alts[0])
            for tok in self._build_chunk_tokens(ch_ms, g_txt):
                all_tokens.append(tok.model_copy(update={"seq": len(all_tokens)}))

        full_text = " ".join(t.surface for t in all_tokens)
        return GeneratedUnit(
            unit_id=unit.unit_id,
            coptic_source_id=unit.source_id,
            coptic_text=unit.normalized_text,
            greek_text=full_text,
            tokens=all_tokens,
            clause_alternatives=all_alts[:4],
        )

    def decode_corpus(
        self,
        units: Sequence[CopticUnit],
        *,
        model_id: str = "model-v6",
    ) -> GeneratedCorpus:
        """Reconstruct a full sequence of ``CopticUnit`` into ``GeneratedCorpus``."""
        return GeneratedCorpus(
            id="thomas-generated-v6",
            title=(
                "Generated Koine Greek for Gospel of Thomas "
                f"({model_id} PhilTa+GreTa Noisy-Channel MBR, Cat C)"
            ),
            model_id=model_id,
            units=[self.decode_unit(u) for u in units],
        )


@dataclass(frozen=True)
class RerankWeights:
    """Calibrated Symmetric Noisy-Channel + Koine MBR reranking weights."""

    w_fwd: float = 1.0
    w_rev: float = 0.90
    w_mbr: float = 0.30
    w_ver: float = 0.50
    w_agree: float = 0.0


def _score_candidates_forward(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    prompt: str,
    candidates: Sequence[str],
    device: torch.device,
    length_penalty: float,
) -> list[float]:
    """Per-model max-centered forward log-prob across pooled candidates."""
    if not candidates:
        return []
    src_ids = tokenizer.encode(prompt, add_eos=True)
    tgt_seqs = [tokenizer.encode(g, add_eos=True) for g in candidates]
    max_t = max(len(t) for t in tgt_seqs)
    bsz = len(candidates)
    s_t = (
        torch.tensor(src_ids, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(bsz, -1)
        .contiguous()
    )
    s_mask = s_t.ne(tokenizer.pad_id).long()
    lbl = torch.full((bsz, max_t), -100, dtype=torch.long, device=device)
    for i, t_ids in enumerate(tgt_seqs):
        lbl[i, : len(t_ids)] = torch.tensor(t_ids, dtype=torch.long, device=device)

    use_amp = device.type in {"mps", "cuda"}
    if use_amp:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            lps = model.sequence_log_probs(
                input_ids=s_t, attention_mask=s_mask, labels=lbl
            )
    else:
        lps = model.sequence_log_probs(input_ids=s_t, attention_mask=s_mask, labels=lbl)

    normed = [
        float(lp) / (max(len(t_ids), 1) ** length_penalty)
        for lp, t_ids in zip(lps.tolist(), tgt_seqs, strict=True)
    ]
    m_sc = max(normed)
    return [sc - m_sc for sc in normed]


def _score_candidates_reverse(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    coptic_plain: str,
    candidates: Sequence[str],
    device: torch.device,
    length_penalty: float,
) -> list[float]:
    """Per-model max-centered reverse ``grc -> cop`` log-prob across candidates."""
    if not candidates:
        return []
    tgt_ids = tokenizer.encode(coptic_plain, add_eos=True)
    rev_srcs = [
        tokenizer.encode(f"{TASK_GRC_TO_COP} {g}", add_eos=True) for g in candidates
    ]
    max_rs = max(len(s) for s in rev_srcs)
    r_inp = torch.full(
        (len(rev_srcs), max_rs), tokenizer.pad_id, dtype=torch.long, device=device
    )
    for i, s in enumerate(rev_srcs):
        r_inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    r_mask = r_inp.ne(tokenizer.pad_id).long()
    r_lbl = (
        torch.tensor(tgt_ids, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(len(rev_srcs), -1)
        .contiguous()
    )
    use_amp = device.type in {"mps", "cuda"}
    if use_amp:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            lps = model.sequence_log_probs(
                input_ids=r_inp, attention_mask=r_mask, labels=r_lbl
            )
    else:
        lps = model.sequence_log_probs(
            input_ids=r_inp, attention_mask=r_mask, labels=r_lbl
        )
    norm_len = max(len(tgt_ids), 1) ** length_penalty
    normed = [float(x) / norm_len for x in lps.tolist()]
    m_sc = max(normed)
    return [sc - m_sc for sc in normed]


def interleave_model_candidates(
    per_model_ranked: Sequence[Sequence[str]],
    *,
    max_pool: int = 20,
) -> list[str]:
    """Round-robin pool top candidates across heterogeneous architectures fairly."""
    pooled: list[str] = []
    seen: set[str] = set()
    max_depth = max((len(c) for c in per_model_ranked), default=0)
    for rank in range(max_depth):
        for cands in per_model_ranked:
            if rank < len(cands):
                g = cands[rank]
                if g and g not in seen:
                    seen.add(g)
                    pooled.append(g)
                    if len(pooled) >= max_pool:
                        return pooled
    return pooled


class MultiModePhilTaMBRDecoder:
    """Cross-architecture Symmetric Noisy-Channel + Koine MBR decoder."""

    def __init__(
        self,
        *,
        models: Sequence[tuple[PhilTaT5Model, PhilTaTokenizer]],
        reverse_model: PhilTaT5Model | None = None,
        reverse_tokenizer: PhilTaTokenizer | None = None,
        reverse_models: Sequence[tuple[PhilTaT5Model, PhilTaTokenizer]] | None = None,
        analyzer_inflector: GreekInflector,
        ccl_lexicon: CclLexicon,
        proper_bare_lemmas: set[str],
        retriever: CopticLemmaRetriever,
        verifier: BidirectionalSemanticVerifier,
        device: torch.device,
        weights: RerankWeights = RerankWeights(),
        beam_size: int = 6,
        length_penalty: float = 1.0,
        rag_ks: tuple[int, ...] = (2, 0),
        max_morphemes: int = 72,
        min_tail_morphemes: int = 12,
        model_use_gram: Sequence[bool] | None = None,
        rag_min_score: float = 0.24,
        max_pool: int = 20,
    ) -> None:
        self.models = list(models)
        self.model_use_gram = (
            list(model_use_gram)
            if model_use_gram is not None
            else [False] * len(self.models)
        )
        self.rag_min_score = rag_min_score
        self.max_pool = max_pool
        if reverse_models is not None:
            self.reverse_models = list(reverse_models)
        elif reverse_model is not None and reverse_tokenizer is not None:
            self.reverse_models = [(reverse_model, reverse_tokenizer)]
        else:
            self.reverse_models = list(self.models)
        self.reverse_model = self.reverse_models[0][0]
        self.reverse_tokenizer = self.reverse_models[0][1]
        self.inflector = analyzer_inflector
        self.ccl_lexicon = ccl_lexicon
        self.proper_bare_lemmas = set(proper_bare_lemmas)
        self.retriever = retriever
        self.verifier = verifier
        self.critic = KoineAgreementCritic(analyzer_inflector, analyzer_inflector)
        self.device = device
        self.weights = weights
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.rag_ks = rag_ks
        self.max_morphemes = max_morphemes
        self.min_tail_morphemes = min_tail_morphemes
        self._greek_masks = [
            build_greek_forbidden_mask(tok, device) for _, tok in self.models
        ]
        self._tok_helper = PhilTaDecoderAdapter(
            model=self.models[0][0],
            tokenizer=self.models[0][1],
            analyzer_inflector=analyzer_inflector,
            ccl_lexicon=ccl_lexicon,
            proper_bare_lemmas=proper_bare_lemmas,
            device=device,
            use_gram_sentinels=self.model_use_gram[0],
        )

    def _pool_and_score_features(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        exclude_unit_id: str | None = None,
    ) -> list[tuple[str, float, float, float, float, float]]:
        """Return ``[(cased_g, fwd, rev, mbr, ver, agree_pen), ...]``."""
        c_plain_q = format_coptic_for_philta(
            morphemes,
            ccl_lexicon=self.ccl_lexicon,
            drop_punct=False,
            use_gram_sentinels=False,
        )
        c_gram_q = format_coptic_for_philta(
            morphemes,
            ccl_lexicon=self.ccl_lexicon,
            drop_punct=False,
            use_gram_sentinels=True,
        )
        if not c_plain_q:
            return []

        retrieved_demos_by_k: dict[int, list[Any]] = {}
        for k in self.rag_ks:
            retrieved_demos_by_k[k] = (
                self.retriever.retrieve(
                    morphemes,
                    top_k=k,
                    exclude_unit_id=exclude_unit_id,
                    min_score=self.rag_min_score,
                )
                if k > 0
                else []
            )

        n_non_punct = sum(1 for m in morphemes if m.pos != "PUNCT")
        max_new = min(160, max(28, int(n_non_punct * 2.2) + 20))
        use_amp = self.device.type in {"mps", "cuda"}

        per_model_ranked: list[list[str]] = []
        per_model_prompts: list[list[str]] = []
        for (mdl, tok), g_mask, use_g in zip(
            self.models, self._greek_masks, self.model_use_gram, strict=True
        ):
            q_str = c_gram_q if use_g else c_plain_q
            prompts: list[str] = []
            seen_p: set[str] = set()
            for k in self.rag_ks:
                demos = retrieved_demos_by_k[k]
                if demos and use_g:
                    f_demos = [
                        d
                        if "<extra_id_" in d.coptic_clean
                        else type(d)(
                            unit_id=d.unit_id,
                            domain=d.domain,
                            morphemes=d.morphemes,
                            coptic_clean=format_coptic_for_philta(
                                d.morphemes,
                                ccl_lexicon=None,
                                use_gram_sentinels=True,
                            ),
                            greek_natural=d.greek_natural,
                            greek_ref_acute=d.greek_ref_acute,
                        )
                        for d in demos
                    ]
                else:
                    f_demos = demos
                p_str = format_rag_source(q_str, f_demos)
                if p_str not in seen_p:
                    seen_p.add(p_str)
                    prompts.append(p_str)
            per_model_prompts.append(prompts)
            enc_seqs = [tok.encode(p, add_eos=True) for p in prompts]
            max_l = max(len(s) for s in enc_seqs)
            inp = torch.full(
                (len(enc_seqs), max_l), tok.pad_id, dtype=torch.long, device=self.device
            )
            for i, seq in enumerate(enc_seqs):
                inp[i, : len(seq)] = torch.tensor(
                    seq, dtype=torch.long, device=self.device
                )
            mask = inp.ne(tok.pad_id).long()
            if use_amp:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    hyps_batch = mdl.beam_search(
                        input_ids=inp,
                        attention_mask=mask,
                        beam_size=self.beam_size,
                        max_new_tokens=max_new,
                        min_new_tokens=1,
                        length_penalty=self.length_penalty,
                        repetition_penalty=1.05,
                        no_repeat_ngram_size=4,
                        allowed_vocab_limit=tok.base_vocab_size,
                        forbidden_token_mask=g_mask,
                    )
            else:
                hyps_batch = mdl.beam_search(
                    input_ids=inp,
                    attention_mask=mask,
                    beam_size=self.beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=1,
                    length_penalty=self.length_penalty,
                    repetition_penalty=1.05,
                    no_repeat_ngram_size=4,
                    allowed_vocab_limit=tok.base_vocab_size,
                    forbidden_token_mask=g_mask,
                )
            mdl_best: dict[str, float] = {}
            for hyps in hyps_batch:
                for toks, sc in hyps:
                    raw_g = tok.decode(toks, skip_special_tokens=True)
                    if raw_g and (raw_g not in mdl_best or sc > mdl_best[raw_g]):
                        mdl_best[raw_g] = sc
            per_model_ranked.append(
                [g for g, _ in sorted(mdl_best.items(), key=lambda kv: -kv[1])]
            )

        pooled_raw = interleave_model_candidates(
            per_model_ranked, max_pool=self.max_pool
        )
        if not pooled_raw:
            return []

        n_cands = len(pooled_raw)
        fwd_sum = [0.0] * n_cands
        for (mdl, tok), p_list in zip(self.models, per_model_prompts, strict=True):
            m_sum = [0.0] * n_cands
            for p_str in p_list:
                rel_f = _score_candidates_forward(
                    model=mdl,
                    tokenizer=tok,
                    prompt=p_str,
                    candidates=pooled_raw,
                    device=self.device,
                    length_penalty=self.length_penalty,
                )
                for i, v in enumerate(rel_f):
                    m_sum[i] += v
            inv_p = 1.0 / float(max(len(p_list), 1))
            for i in range(n_cands):
                fwd_sum[i] += m_sum[i] * inv_p
        n_m = float(max(len(self.models), 1))
        fwd_scores = [x / n_m for x in fwd_sum]

        c_plain = format_coptic_for_philta(morphemes, ccl_lexicon=None, drop_punct=True)
        rev_sum = [0.0] * n_cands
        for r_mdl, r_tok in self.reverse_models:
            rel_r = _score_candidates_reverse(
                model=r_mdl,
                tokenizer=r_tok,
                coptic_plain=c_plain,
                candidates=pooled_raw,
                device=self.device,
                length_penalty=self.length_penalty,
            )
            for i, v in enumerate(rel_r):
                rev_sum[i] += v
        n_rm = float(max(len(self.reverse_models), 1))
        rev_scores = [x / n_rm for x in rev_sum]

        max_f = max(fwd_scores)
        exp_w = [math.exp(max(-15.0, (s - max_f) * 2.0)) for s in fwd_scores]
        z = sum(exp_w) or 1.0
        probs = [w / z for w in exp_w]

        cased_list = [
            split_glued_greek_words(
                restore_greek_casing_and_acute(
                    g, proper_bare_lemmas=self.proper_bare_lemmas
                ),
                self.inflector,
            )
            for g in pooled_raw
        ]
        lem_seqs = [
            [_strip_bare(self.inflector.analyze_surface(w)[0][0]) for w in cg.split()]
            for cg in cased_list
        ]
        ng_list = [_char_ngrams(cg.lower(), n=4) for cg in cased_list]

        rows: list[tuple[str, float, float, float, float, float]] = []
        for i, (cg, f_sc, r_sc) in enumerate(
            zip(cased_list, fwd_scores, rev_scores, strict=True)
        ):
            mbr = sum(
                probs[j]
                * _koine_pair_utility(lem_seqs[i], ng_list[i], lem_seqs[j], ng_list[j])
                for j in range(len(cased_list))
            )
            ver = float(self.verifier.verify(morphemes, cg).composite_semantic_score)
            agree_p = float(self.critic.agreement_penalty(cg.split()))
            rows.append((cg, f_sc, r_sc, mbr, ver, agree_p))
        return rows

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        chunks = split_coptic_unit_for_neural(
            unit,
            max_morphemes=self.max_morphemes,
            min_tail_morphemes=self.min_tail_morphemes,
            enhanced_unpunctuated_splits=True,
        )
        w = self.weights
        all_tokens: list[GeneratedToken] = []
        all_alts: list[str] = []
        for ch_ms in chunks:
            feats = self._pool_and_score_features(ch_ms, exclude_unit_id=unit.unit_id)
            if not feats:
                continue
            scored = [
                (
                    w.w_fwd * f
                    + w.w_rev * r
                    + w.w_mbr * m
                    + w.w_ver * v
                    - w.w_agree * a,
                    cg,
                )
                for cg, f, r, m, v, a in feats
            ]
            scored.sort(key=lambda kv: -kv[0])
            best_g = scored[0][1]
            all_alts.append(best_g)
            for tok in self._tok_helper._build_chunk_tokens(ch_ms, best_g):
                all_tokens.append(tok.model_copy(update={"seq": len(all_tokens)}))

        full_text = " ".join(t.surface for t in all_tokens)
        return GeneratedUnit(
            unit_id=unit.unit_id,
            coptic_source_id=unit.source_id,
            coptic_text=unit.normalized_text,
            greek_text=full_text,
            tokens=all_tokens,
            clause_alternatives=all_alts[:4],
        )

    def decode_corpus(
        self,
        units: Sequence[CopticUnit],
        *,
        model_id: str = "model-v6",
    ) -> GeneratedCorpus:
        """Reconstruct a full sequence of ``CopticUnit`` into ``GeneratedCorpus``."""
        return GeneratedCorpus(
            id="thomas-generated-v6",
            title=(
                "Generated Koine Greek for Gospel of Thomas "
                f"({model_id} PhilTa+GreTa Noisy-Channel MBR, Cat C)"
            ),
            model_id=model_id,
            units=[self.decode_unit(u) for u in units],
        )


def resolve_default_v6_model_dirs(repo_root: Path) -> list[Path]:
    """Locate local v6 PhilTa+GreTa checkpoints under ``data/local``."""
    root = repo_root.resolve()
    local_root = root / "data/local/model-v6"
    if local_root.is_dir():
        found = sorted(
            p.parent for p in local_root.glob("*/model.safetensors") if p.is_file()
        )
        if found:
            return found
    exp_candidates = [
        root / "data/experiments/philta_v3/best",
        root / "data/experiments/greta_v3/best",
        root / "data/experiments/philta_v2/best",
        root / "data/experiments/greta_v2/best",
    ]
    return [p for p in exp_candidates if (p / "model.safetensors").is_file()]


def load_v6_ensemble_decoder(
    *,
    repo_root: Path,
    model_dirs: Sequence[Path] | None = None,
    device: str = "auto",
    weights: RerankWeights = RerankWeights(),
    beam_size: int = 6,
    length_penalty: float = 1.0,
    max_morphemes: int = 72,
) -> MultiModePhilTaMBRDecoder:
    """Load the sealed ``model-v6`` PhilTa+GreTa Cross-Arch MBR decoder offline."""
    root = repo_root.resolve()
    dirs = (
        [Path(d).resolve() for d in model_dirs]
        if model_dirs
        else resolve_default_v6_model_dirs(root)
    )
    if not dirs:
        msg = (
            "No local model-v6 checkpoints found under data/local/model-v6/ "
            "or data/experiments/{philta,greta}_v{2,3}/best"
        )
        raise FileNotFoundError(msg)

    if device == "auto":
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    v5_dir = root / "data/mappings/model-v5"
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    analyzer_inflector = load_analyzer_inflector(v5_dir)
    lexical_model = LexicalTranslationModel.load_shards(v5_dir)
    tagger = KoineMorphTagger.load_shards(v5_dir)
    idioms = IdiomAndValencyTable.load_json(
        root / "data/mappings/model-v1/idiom-valency.json"
    )
    verifier = BidirectionalSemanticVerifier(
        tagger=tagger,
        lexical_model=lexical_model,
        ccl_lexicon=ccl_lexicon,
        idiom_table=idioms,
    )
    ds = build_trilingual_philta_dataset(
        repo_root=root,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        analyzer_inflector=analyzer_inflector,
        use_blind_policy=True,
    )
    retriever = CopticLemmaRetriever([*ds.nt_train, *ds.ot_train])

    loaded: list[tuple[PhilTaT5Model, PhilTaTokenizer]] = []
    model_use_gram: list[bool] = []
    for p in dirs:
        tok = PhilTaTokenizer.load_json(p / "philta-tokenizer.json")
        mdl = PhilTaT5Model.from_pretrained_safetensors(
            p, device=dev, dtype=torch.float32
        )
        mdl.eval()
        loaded.append((mdl, tok))
        meta_p = p / "philta-meta.json"
        ug = (
            bool(
                json.loads(meta_p.read_text(encoding="utf-8")).get(
                    "use_gram_sentinels", False
                )
            )
            if meta_p.is_file()
            else False
        )
        model_use_gram.append(ug)

    return MultiModePhilTaMBRDecoder(
        models=loaded,
        reverse_models=loaded,
        analyzer_inflector=analyzer_inflector,
        ccl_lexicon=ccl_lexicon,
        proper_bare_lemmas=ds.proper_bare_lemmas,
        retriever=retriever,
        verifier=verifier,
        device=dev,
        weights=weights,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_morphemes=max_morphemes,
        rag_ks=(2, 0),
        model_use_gram=model_use_gram,
    )


T5KoineDecoder = PhilTaDecoderAdapter
CrossArchKoineMBRDecoder = MultiModePhilTaMBRDecoder
