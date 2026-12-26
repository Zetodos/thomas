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

import re
from collections.abc import Sequence

import torch

from zetodos_thomas.coptic.representation import V2CopticFormatter, clean_coptic_token
from zetodos_thomas.greek.text import format_greek_natural_text, normalize_greek_target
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
        "ⲉⲧⲃⲉ",
        "ⲟⲩⲇⲉ",
        "ⲟⲩⲧⲉ",
    }
)


_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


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
    min_clause_morphs: int = 8,
    hard_max_morphs: int = 40,
) -> list[list[CopticMorpheme]]:
    """Split a long Coptic saying cleanly at natural clause boundaries."""
    non_punct = [m for m in morphemes if m.pos != "PUNCT"]
    if len(non_punct) <= target_max_morphs:
        return [list(non_punct)] if non_punct else []

    clauses: list[list[CopticMorpheme]] = []
    cur: list[CopticMorpheme] = []
    for i, m in enumerate(non_punct):
        norm = clean_coptic_token(m.norm)
        is_opener = (
            norm in _CLAUSE_OPENERS
            or (m.pos == "VBD" and norm.startswith("ⲡⲉϫ"))
            or (
                m.pos == "CONJ"
                and norm in {"ϫⲉ", "ϩⲓⲛⲁ", "ϫⲉⲕⲁⲁⲥ"}
                and len(cur) >= target_max_morphs - 6
            )
        )
        # Never split inside a bound group (`group_seq == prev.group_seq`)
        at_group_start = not cur or m.group_seq != cur[-1].group_seq
        remaining = len(non_punct) - i
        if (
            at_group_start
            and len(cur) >= min_clause_morphs
            and remaining >= min_clause_morphs
            and (
                (len(cur) >= target_max_morphs - 6 and is_opener)
                or len(cur) >= hard_max_morphs
            )
        ):
            clauses.append(cur)
            cur = [m]
        else:
            cur.append(m)
    if cur:
        if clauses and len(cur) < 5:
            clauses[-1].extend(cur)
        else:
            clauses.append(cur)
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
        rev_weight: float = 0.40,
        beam_size: int = 6,
        length_penalty: float = 0.7,
        target_max_morphs: int = 28,
        device: str = "cpu",
    ) -> None:
        self.fwd_model = fwd_model.to(device).eval()
        self.rev_model = rev_model.to(device).eval() if rev_model is not None else None
        self.tokenizer = tokenizer
        self.rev_tokenizer = rev_tokenizer or tokenizer
        self.extra_fwd_models = [(m.to(device).eval(), t) for m, t in extra_fwd_models]
        self.formatter = formatter
        self.inflector = inflector
        self.rev_weight = rev_weight
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.target_max_morphs = target_max_morphs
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
        src_ids = tok.encode(f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=192)
        tgt_list = [tok.encode(grc, add_eos=True, max_length=192) for grc in candidates]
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
        return [
            float(lp) / (max(len(tids), 1) ** self.length_penalty)
            for lp, tids in zip(logps, tgt_list, strict=True)
        ]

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

        for (model, tok), forb_mask in zip(
            all_fwd, self._fwd_forbidden_masks, strict=True
        ):
            src_ids = tok.encode(
                f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=256
            )
            src_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
            mask_t = torch.ones_like(src_t)
            if use_bf16:
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    beams = model.beam_search(
                        input_ids=src_t,
                        attention_mask=mask_t,
                        beam_size=self.beam_size,
                        max_new_tokens=160,
                        length_penalty=self.length_penalty,
                        no_repeat_ngram_size=3,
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
                    no_repeat_ngram_size=3,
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
        # symmetrically under ALL forward models so PhilTa + GreTa vote jointly!
        if len(all_fwd) > 1:
            fwd_matrix = [
                self._score_fwd_candidates(m, t, cop_v2, cand_texts) for m, t in all_fwd
            ]
            fwd_scores = [
                sum(row[i] for row in fwd_matrix) / float(len(all_fwd))
                for i in range(len(cand_texts))
            ]
        else:
            fwd_scores = cand_scores_single

        if self.rev_model is None or self.rev_weight <= 0.0:
            best_i = max(range(len(cand_texts)), key=lambda i: fwd_scores[i])
            return cand_texts[best_i]

        # Morph-aware reverse noisy-channel reranking: score P(cop_v2 | grc_cand)
        # using symmetric length exponent (`cop_len ** length_penalty`).
        rtok = self.rev_tokenizer
        cop_tgt_ids = rtok.encode(cop_v2, add_eos=True, max_length=256)
        rev_src_list = [
            rtok.encode(f"{TASK_GRC2COP} {grc}", add_eos=True, max_length=256)
            for grc in cand_texts
        ]
        max_rs = max(len(x) for x in rev_src_list)
        r_src = torch.full(
            (len(cand_texts), max_rs),
            rtok.pad_id,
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
            [cop_tgt_ids] * len(cand_texts), dtype=torch.long, device=self.device
        )
        if use_bf16:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                rev_logps = self.rev_model.sequence_log_probs(
                    input_ids=r_src, attention_mask=r_mask, labels=r_labels
                ).tolist()
        else:
            rev_logps = self.rev_model.sequence_log_probs(
                input_ids=r_src, attention_mask=r_mask, labels=r_labels
            ).tolist()
        cop_denom = max(len(cop_tgt_ids), 1) ** self.length_penalty

        best_idx = 0
        best_score = -1e18
        for i in range(len(cand_texts)):
            rev_norm = float(rev_logps[i]) / cop_denom
            combined = (1.0 - self.rev_weight) * fwd_scores[
                i
            ] + self.rev_weight * rev_norm
            if combined > best_score:
                best_score = combined
                best_idx = i
        return cand_texts[best_idx]

    def decode_clause_text(self, cop_v2: str) -> str:
        """Translate one v2 Coptic clause to acute-NFC polytonic Koine Greek."""
        raw = self._decode_clause_natural(cop_v2)
        return normalize_greek_target(raw) if raw else ""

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
            tgt_ids.extend(tok.encode(w, add_eos=False))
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
            input_ids=src_t, labels=tgt_t, layer_start=6
        ).cpu()  # [T, S]

        n_m = len(morph_spans)
        n_w = len(words)
        aligned: list[list[int]] = []
        for j, (t_lo, t_hi) in enumerate(word_spans):
            if t_lo >= attn.shape[0]:
                aligned.append([morph_spans[min(n_m - 1, (j * n_m) // n_w)][0]])
                continue
            w_attn = attn[t_lo : min(t_hi, attn.shape[0])].mean(dim=0)  # [S]
            scored: list[tuple[float, int]] = []
            rel_j = j / max(n_w - 1, 1)
            for k, (m_seq, s_lo, s_hi) in enumerate(morph_spans):
                if s_lo >= w_attn.shape[0]:
                    continue
                mass = float(w_attn[s_lo : min(s_hi, w_attn.shape[0])].sum().item())
                rel_k = k / max(n_m - 1, 1)
                # Gentle monotone prior breaks ties cleanly on repeated function words
                score = mass * (1.0 - 0.15 * abs(rel_j - rel_k))
                scored.append((score, m_seq))
            scored.sort(key=lambda x: -x[0])
            if not scored:
                aligned.append([])
            else:
                top_sc, top_seq = scored[0]
                picked = [top_seq]
                if len(scored) > 1 and scored[1][0] >= 0.45 * top_sc:
                    picked.append(scored[1][1])
                aligned.append(sorted(set(picked)))
        return aligned

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        """Decode a full ``CopticUnit`` clause-by-clause into a ``GeneratedUnit``."""
        clauses = split_coptic_into_clauses(
            unit.morphemes, target_max_morphs=self.target_max_morphs
        )
        clause_outputs: list[str] = []
        gen_tokens: list[GeneratedToken] = []
        seq_cursor = 0

        for clause_morphs in clauses:
            cop_v2 = self.formatter.format_morphemes(clause_morphs)
            grc_nat = self._decode_clause_natural(cop_v2)
            if not grc_nat:
                continue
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
