# SPDX-License-Identifier: Apache-2.0
"""Scratch PyTorch Contextual Bound-Group Neural Sahidic Analyzer.

100% self-contained, zero external checkpoints, zero Thomas/holdout leakage.
Given a sentence of raw Coptic bound groups ``[g_0, ..., g_{n-1}]``, predicts
for every bound group ``g_i`` (using ±3 neighboring bound groups as context)
its exact morpheme segmentation, normalized forms, POS tags, and lemmas:

    Input :  g_{i-3} g_{i-2} g_{i-1} <TGT> g_i </TGT> g_{i+1} g_{i+2} g_{i+3}
    Output:  m_1 <POS:p_1> [=lem_1] <SEP> m_2 <POS:p_2> [=lem_2] ...

Because each input bound group is decoded independently with ±3 context:
- 1-to-1 ``group_seq`` alignment is guaranteed by construction.
- Decoding is ultra-short (~10-16 output symbols per bound group), analyzing
  all 105k Horner NT bound groups in ~15-20s on Apple Silicon MPS.
"""

from __future__ import annotations

import difflib
import json
import math
import random
import re
import time
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from zetodos_thomas.coptic.horner_norm import (
    apply_greek_loan_slot_augmentation,
    apply_horner_noise_to_sentence,
    extract_horner_bound_groups,
)
from zetodos_thomas.greek.text import greekify_coptic
from zetodos_thomas.ingest.scriptorium_lit import BoundGroupRecord, ScriptoriumSentence
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit
from zetodos_thomas.schemas.source import TextUnit

PAD_TOK = "<PAD>"
BOS_TOK = "<BOS>"
EOS_TOK = "<EOS>"
UNK_TOK = "<UNK>"
SPC_TOK = "<SPC>"
TGT_START_TOK = "<TGT>"
TGT_END_TOK = "</TGT>"
SEP_TOK = "<SEP>"
LEM_TOK = "<LEM>"
SENT_START_TOK = "<S>"
SENT_END_TOK = "</S>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOK,
    BOS_TOK,
    EOS_TOK,
    UNK_TOK,
    SPC_TOK,
    TGT_START_TOK,
    TGT_END_TOK,
    SEP_TOK,
    LEM_TOK,
    SENT_START_TOK,
    SENT_END_TOK,
)

_DEMOTIC_NON_H_RE = re.compile(r"[ϣϥϧϫϭϯ]")
_GREEK_ALPHA_ONLY_RE = re.compile(r"^[α-ως]+$")
_NEG_POS_SET: frozenset[str] = frozenset(
    {"NEG", "ANEGPST", "ANEGJUS", "ANEGOPT", "ANEGAOR", "ANEGCOND"}
)
_VERB_POS_SET: frozenset[str] = frozenset({"V", "VSTAT", "VIMP", "VBD"})


def _fold_sahidic_orth(text: str) -> str:
    """Fold symmetric Horner/Sahidic orthographic variants for char conservation."""
    s = text.lower()
    s = s.replace("ⲙⲛⲧⲉⲣⲟ", "ⲙⲛⲧⲣⲣⲟ")
    s = s.replace("ⲙⲛⲧⲉⲣⲱⲟⲩ", "ⲙⲛⲧⲣⲣⲱⲟⲩ")
    s = s.replace("ⲧⲏⲃⲧ", "ⲧⲃⲧ")
    s = s.replace("ⲛⲁⲉⲓ", "ⲛⲁⲓ")
    s = s.replace("ⲡⲁⲉⲓ", "ⲡⲁⲓ")
    s = s.replace("ⲧⲁⲉⲓ", "ⲧⲁⲓ")
    s = s.replace("ⲛⲏⲟⲩ", "ⲛⲏⲩ")
    s = s.replace("ⲙⲙⲛ", "ⲙⲛ")
    s = s.replace("ⲛⲙ", "ⲙⲛ")
    s = s.replace("ⲉⲓ", "ⲓ")
    return s


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def normalized_char_edit_distance(raw_group: str, joined_norm: str) -> int:
    """Character edit distance after folding legitimate Sahidic normalizations."""
    return _levenshtein(_fold_sahidic_orth(raw_group), _fold_sahidic_orth(joined_norm))


def is_known_greek_loan_morpheme(
    norm: str, known_greek_bare_words: Collection[str], *, min_len: int = 5
) -> bool:
    """Return True iff ``norm`` (>= ``min_len`` chars) matches a Koine Greek stem."""
    if len(norm) < min_len or _DEMOTIC_NON_H_RE.search(norm):
        return False
    grk = greekify_coptic(norm).lower().strip()
    if not grk:
        return False
    if grk.startswith("ϩ"):
        tail = grk[1:]
        if len(tail) < min_len or not _GREEK_ALPHA_ONLY_RE.match(tail):
            return False
        grk = tail
    elif not _GREEK_ALPHA_ONLY_RE.match(grk):
        return False
    return (
        grk in known_greek_bare_words
        or (grk.endswith("ε") and (grk[:-1] + "ω") in known_greek_bare_words)
        or (grk.endswith("ει") and (grk[:-2] + "εω") in known_greek_bare_words)
        or (grk.endswith("ει") and (grk[:-2] + "εομαι") in known_greek_bare_words)
        or (grk.endswith("α") and (grk[:-1] + "αω") in known_greek_bare_words)
        or (grk.endswith("ω") and (grk[:-1] + "αω") in known_greek_bare_words)
        or (grk.endswith("ι") and (grk[:-1] + "εω") in known_greek_bare_words)
        or (grk.endswith("ι") and (grk[:-1] + "εομαι") in known_greek_bare_words)
        or (grk.endswith("ου") and (grk[:-2] + "οω") in known_greek_bare_words)
    )


def align_orig_to_morphemes(raw_group: str, norms: Sequence[str]) -> list[str]:
    """Partition ``raw_group`` across ``norms`` with 100% character conservation."""
    k = len(norms)
    if k == 0:
        return []
    if k == 1:
        return [raw_group]
    joined = "".join(norms)
    if joined == raw_group:
        return list(norms)
    if not raw_group or not joined:
        return [raw_group if i == 0 else "" for i in range(k)]

    blocks = difflib.SequenceMatcher(None, joined, raw_group).get_matching_blocks()

    def _map_pos(pos_a: int) -> int:
        if pos_a <= 0:
            return 0
        if pos_a >= len(joined):
            return len(raw_group)
        prev_a = 0
        prev_b = 0
        for blk in blocks:
            if blk.a <= pos_a <= blk.a + blk.size:
                return blk.b + (pos_a - blk.a)
            if pos_a < blk.a:
                span_a = max(blk.a - prev_a, 1)
                span_b = blk.b - prev_b
                return prev_b + round((pos_a - prev_a) * span_b / span_a)
            prev_a = blk.a + blk.size
            prev_b = blk.b + blk.size
        return len(raw_group)

    cuts: list[int] = [0]
    acc = 0
    for norm in norms[:-1]:
        acc += len(norm)
        mapped = max(cuts[-1], min(len(raw_group), _map_pos(acc)))
        cuts.append(mapped)
    cuts.append(len(raw_group))
    return [raw_group[cuts[i] : cuts[i + 1]] for i in range(k)]


def rerank_beam_candidates(
    raw_group: str,
    candidates: Sequence[tuple[float, list[tuple[str, str, str]]]],
    *,
    known_greek_bare_words: frozenset[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Rerank beam hypotheses for character conservation & intact Greek loanwords."""
    if not candidates:
        return [(raw_group, raw_group, "N")]
    if len(candidates) == 1:
        return candidates[0][1]

    best_morphs = candidates[0][1]
    best_score = -1e18
    for log_prob, morphs in candidates:
        joined = "".join(m[0] for m in morphs)
        dist = normalized_char_edit_distance(raw_group, joined)
        char_pen = 0.75 * max(0, dist - 1)
        loan_adj = 0.0
        if known_greek_bare_words:
            for m in morphs:
                if is_known_greek_loan_morpheme(
                    m[0], known_greek_bare_words, min_len=5
                ):
                    loan_adj += 1.25
            for i in range(len(morphs) - 1):
                prev_n = morphs[i][0]
                cur_n = morphs[i + 1][0]
                if (
                    len(prev_n) >= 2
                    and len(cur_n) >= 5
                    and not _DEMOTIC_NON_H_RE.search(cur_n)
                    and not is_known_greek_loan_morpheme(
                        cur_n, known_greek_bare_words, min_len=3
                    )
                    and is_known_greek_loan_morpheme(
                        prev_n[-1] + cur_n, known_greek_bare_words, min_len=6
                    )
                ):
                    loan_adj -= 1.75
        total = log_prob - char_pen + loan_adj
        if total > best_score:
            best_score = total
            best_morphs = morphs
    return best_morphs


class CharPosVocab:
    """Compact character + atomic POS tag vocabulary for the neural analyzer."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos: list[str] = list(tokens)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOK]
        self.bos_id = self.stoi[BOS_TOK]
        self.eos_id = self.stoi[EOS_TOK]
        self.unk_id = self.stoi[UNK_TOK]
        self.spc_id = self.stoi[SPC_TOK]
        self.tgt_start_id = self.stoi[TGT_START_TOK]
        self.tgt_end_id = self.stoi[TGT_END_TOK]
        self.sep_id = self.stoi[SEP_TOK]
        self.lem_id = self.stoi[LEM_TOK]
        # Optional sentence-boundary tokens (absent in legacy v21 checkpoints)
        self.sent_start_id: int | None = self.stoi.get(SENT_START_TOK)
        self.sent_end_id: int | None = self.stoi.get(SENT_END_TOK)

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build_from_sentences(
        cls, sentences: Sequence[ScriptoriumSentence], min_char_freq: int = 3
    ) -> CharPosVocab:
        char_counts: dict[str, int] = {}
        pos_set: set[str] = set()
        for sent in sentences:
            for grp in sent.groups:
                for ch in grp.orig_group:
                    char_counts[ch] = char_counts.get(ch, 0) + 1
                for norm, lem, pos, _lang in grp.morphemes:
                    pos_set.add(pos)
                    for ch in norm:
                        char_counts[ch] = char_counts.get(ch, 0) + 1
                    for ch in lem:
                        char_counts[ch] = char_counts.get(ch, 0) + 1
        chars = sorted(
            ch
            for ch, cnt in char_counts.items()
            if cnt >= min_char_freq and ch.strip() and ch not in SPECIAL_TOKENS
        )
        pos_toks = [f"<POS:{p}>" for p in sorted(pos_set)]
        return cls([*SPECIAL_TOKENS, *chars, *pos_toks])

    def encode_window(
        self,
        groups: Sequence[str],
        idx: int,
        *,
        ctx_radius: int = 3,
        max_len: int = 128,
    ) -> list[int]:
        ids: list[int] = [self.bos_id]
        lo = max(0, idx - ctx_radius)
        hi = min(len(groups), idx + ctx_radius + 1)
        if lo == 0 and self.sent_start_id is not None:
            ids.append(self.sent_start_id)
        for j in range(lo, hi):
            if j == idx:
                ids.append(self.tgt_start_id)
                for ch in groups[j]:
                    ids.append(self.stoi.get(ch, self.unk_id))
                ids.append(self.tgt_end_id)
            else:
                if j > lo and j != idx + 1:
                    ids.append(self.spc_id)
                for ch in groups[j]:
                    ids.append(self.stoi.get(ch, self.unk_id))
        if hi == len(groups) and self.sent_end_id is not None:
            ids.append(self.sent_end_id)
        ids.append(self.eos_id)
        if len(ids) > max_len:
            # Always preserve target span in center by trimming outer context
            ts = ids.index(self.tgt_start_id)
            te = ids.index(self.tgt_end_id)
            budget = max_len - 2 - (te - ts + 1)
            if budget <= 0:
                ids = [self.bos_id, *ids[ts : ts + max_len - 2], self.eos_id]
            else:
                left_b = budget // 2
                right_b = budget - left_b
                l_start = max(1, ts - left_b)
                r_end = min(len(ids) - 1, te + 1 + right_b)
                ids = [self.bos_id, *ids[l_start:r_end], self.eos_id]
        return ids

    def encode_target(
        self,
        morphemes: Sequence[tuple[str, str, str, str | None]],
        *,
        max_len: int = 64,
    ) -> list[int]:
        ids: list[int] = [self.bos_id]
        for m_idx, (norm, lem, pos, _lang) in enumerate(morphemes):
            if m_idx > 0:
                ids.append(self.sep_id)
            for ch in norm:
                ids.append(self.stoi.get(ch, self.unk_id))
            pos_tok = f"<POS:{pos}>"
            ids.append(
                self.stoi.get(pos_tok, self.stoi.get("<POS:UNKNOWN>", self.unk_id))
            )
            if lem and lem != norm:
                ids.append(self.lem_id)
                for ch in lem:
                    ids.append(self.stoi.get(ch, self.unk_id))
        ids.append(self.eos_id)
        return ids[:max_len]

    def decode_target(
        self, ids: Sequence[int], *, fallback_group: str
    ) -> list[tuple[str, str, str]]:
        """Decode token IDs back into ``[(norm, lemma, pos), ...]``."""
        out: list[tuple[str, str, str]] = []
        norm_chars: list[str] = []
        lem_chars: list[str] = []
        cur_pos = "N"
        in_lem = False

        def _commit() -> None:
            nonlocal norm_chars, lem_chars, cur_pos, in_lem
            norm_s = "".join(norm_chars).strip()
            lem_s = "".join(lem_chars).strip() if in_lem else norm_s
            if norm_s:
                out.append((norm_s, lem_s or norm_s, cur_pos))
            norm_chars = []
            lem_chars = []
            cur_pos = "N"
            in_lem = False

        for tid in ids:
            if tid in {self.pad_id, self.bos_id}:
                continue
            if tid == self.eos_id:
                break
            tok = self.itos[tid] if 0 <= tid < len(self.itos) else ""
            if tok == SEP_TOK:
                _commit()
            elif tok == LEM_TOK:
                in_lem = True
            elif tok.startswith("<POS:") and tok.endswith(">"):
                cur_pos = tok[5:-1]
            elif tok in SPECIAL_TOKENS or not tok:
                continue
            else:
                if in_lem:
                    lem_chars.append(tok)
                else:
                    norm_chars.append(tok)
        _commit()
        if not out:
            return [(fallback_group, fallback_group, "N")]
        return out

    def to_dict(self) -> dict[str, object]:
        return {"tokens": self.itos}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CharPosVocab:
        raw = data["tokens"]
        assert isinstance(raw, list)
        return cls([str(x) for x in raw])


@dataclass(frozen=True, slots=True)
class NeuralAnalyzerConfig:
    vocab_size: int
    d_model: int = 256
    nhead: int = 4
    num_encoder_layers: int = 4
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    ctx_radius: int = 3
    max_src_len: int = 128
    max_tgt_len: int = 64


class _SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        buf = self.pe
        assert isinstance(buf, Tensor)
        return x + buf[:, : x.size(1)]


class BoundGroupTransformer(nn.Module):
    """Compact scratch Encoder-Decoder Transformer for Coptic bound groups."""

    def __init__(self, cfg: NeuralAnalyzerConfig, pad_id: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.pad_id = pad_id
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=pad_id)
        self.pe = _SinusoidalPE(
            cfg.d_model, max_len=max(cfg.max_src_len, cfg.max_tgt_len) + 16
        )
        self.drop = nn.Dropout(cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.num_encoder_layers,
            norm=nn.LayerNorm(cfg.d_model),
            enable_nested_tensor=False,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer, num_layers=cfg.num_decoder_layers, norm=nn.LayerNorm(cfg.d_model)
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=cfg.d_model**-0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.lm_head.weight = self.emb.weight
        self._scale = math.sqrt(cfg.d_model)

    def encode(self, src_ids: Tensor) -> tuple[Tensor, Tensor]:
        src_pad = src_ids.eq(self.pad_id)
        h = self.drop(self.pe(self.emb(src_ids) * self._scale))
        mem = self.encoder(h, src_key_padding_mask=src_pad)
        return mem, src_pad

    def decode_step(self, tgt_ids: Tensor, memory: Tensor, src_pad: Tensor) -> Tensor:
        t_len = tgt_ids.size(1)
        causal = torch.triu(
            torch.ones(t_len, t_len, device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        tgt_pad = tgt_ids.eq(self.pad_id)
        h = self.drop(self.pe(self.emb(tgt_ids) * self._scale))
        dec = self.decoder(
            h,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.lm_head(dec)

    def forward(self, src_ids: Tensor, tgt_in: Tensor) -> Tensor:
        mem, src_pad = self.encode(src_ids)
        return self.decode_step(tgt_in, mem, src_pad)


@dataclass(frozen=True, slots=True)
class AnalyzerMetrics:
    bound_group_count: int
    exact_seg_match: float
    exact_norm_pos_match: float
    exact_full_match: float
    morpheme_f1: float
    neg_norm_pos: float = 0.0
    exist_norm_pos: float = 0.0
    verb_norm_pos: float = 0.0
    composite_gate_score: float = 0.0


class NeuralCopticAnalyzer:
    """Inference wrapper implementing ``CopticAnalyzerProtocol``."""

    def __init__(
        self,
        model: BoundGroupTransformer,
        vocab: CharPosVocab,
        cfg: NeuralAnalyzerConfig,
        device: str = "cpu",
        known_greek_bare_words: Collection[str] | None = None,
        extra_models: Sequence[BoundGroupTransformer] = (),
    ) -> None:
        self.model = model.to(device).eval()
        self.extra_models: tuple[BoundGroupTransformer, ...] = tuple(
            m.to(device).eval() for m in extra_models
        )
        self.vocab = vocab
        self.cfg = cfg
        self.device = device
        self.known_greek_bare_words: frozenset[str] | None = (
            frozenset(known_greek_bare_words)
            if known_greek_bare_words is not None
            else None
        )

    @torch.inference_mode()
    def analyze_group_sequences(
        self,
        sentences: Sequence[Sequence[str]],
        *,
        batch_size: int = 512,
        beam_size: int = 1,
        known_greek_bare_words: Collection[str] | None = None,
    ) -> list[list[list[tuple[str, str, str]]]]:
        """Analyze a list of bound-group sequences -> per-group ``(norm, lem, pos)``."""
        eff_greek: frozenset[str] | None
        if known_greek_bare_words is not None:
            eff_greek = (
                known_greek_bare_words
                if isinstance(known_greek_bare_words, frozenset)
                else frozenset(known_greek_bare_words)
            )
        else:
            eff_greek = self.known_greek_bare_words
        flat_windows: list[list[int]] = []
        flat_raw: list[str] = []
        sent_lens: list[int] = []
        for groups in sentences:
            sent_lens.append(len(groups))
            for idx in range(len(groups)):
                flat_windows.append(
                    self.vocab.encode_window(
                        groups,
                        idx,
                        ctx_radius=self.cfg.ctx_radius,
                        max_len=self.cfg.max_src_len,
                    )
                )
                flat_raw.append(groups[idx])

        if not flat_windows:
            return [[] for _ in sentences]

        # Sort by source length for minimal padding during batched decode
        order = sorted(range(len(flat_windows)), key=lambda i: len(flat_windows[i]))
        decoded_flat: list[list[tuple[str, str, str]]] = [[] for _ in flat_windows]

        dev = torch.device(self.device)
        pad_id = self.vocab.pad_id
        bos_id = self.vocab.bos_id
        eos_id = self.vocab.eos_id
        use_bf16 = self.device in {"cuda", "mps"}
        eff_bsz = max(32, batch_size // max(1, beam_size))

        models = (self.model, *self.extra_models)
        n_models = len(models)

        for start in range(0, len(order), eff_bsz):
            batch_idxs = order[start : start + eff_bsz]
            bsz = len(batch_idxs)
            max_s = max(len(flat_windows[i]) for i in batch_idxs)
            src = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=dev)
            for b, orig_i in enumerate(batch_idxs):
                w = flat_windows[orig_i]
                src[b, : len(w)] = torch.tensor(w, dtype=torch.long, device=dev)

            mems: list[tuple[Tensor, Tensor]] = []
            for mdl in models:
                if use_bf16:
                    with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                        mems.append(mdl.encode(src))
                else:
                    mems.append(mdl.encode(src))
            max_steps = min(self.cfg.max_tgt_len, max_s + 20)

            if beam_size <= 1:
                ys = torch.full((bsz, 1), bos_id, dtype=torch.long, device=dev)
                finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
                for _ in range(max_steps):
                    logp_sum: Tensor | None = None
                    for mdl, (mem, src_pad) in zip(models, mems, strict=True):
                        if use_bf16:
                            with torch.autocast(
                                device_type=self.device, dtype=torch.bfloat16
                            ):
                                logits = mdl.decode_step(ys, mem, src_pad)[:, -1, :]
                        else:
                            logits = mdl.decode_step(ys, mem, src_pad)[:, -1, :]
                        lp = (
                            F.log_softmax(logits.float(), dim=-1)
                            if n_models > 1
                            else logits.float()
                        )
                        logp_sum = lp if logp_sum is None else (logp_sum + lp)
                    assert logp_sum is not None
                    nxt = logp_sum.argmax(dim=-1)
                    nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
                    ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
                    finished = finished | nxt.eq(eos_id)
                    if bool(finished.all().item()):
                        break
                ys_cpu = ys.cpu().tolist()
                for b, orig_i in enumerate(batch_idxs):
                    decoded_flat[orig_i] = self.vocab.decode_target(
                        ys_cpu[b], fallback_group=flat_raw[orig_i]
                    )
            else:
                k = beam_size
                vocab_sz = len(self.vocab)
                mems_k = [
                    (m.repeat_interleave(k, dim=0), sp.repeat_interleave(k, dim=0))
                    for m, sp in mems
                ]
                ys = torch.full((bsz * k, 1), bos_id, dtype=torch.long, device=dev)
                scores = torch.full((bsz, k), -1e9, dtype=torch.float32, device=dev)
                scores[:, 0] = 0.0
                scores = scores.view(-1)
                finished = torch.zeros(bsz * k, dtype=torch.bool, device=dev)

                for _ in range(max_steps):
                    logp_acc: Tensor | None = None
                    for mdl, (mem_k, spad_k) in zip(models, mems_k, strict=True):
                        if use_bf16:
                            with torch.autocast(
                                device_type=self.device, dtype=torch.bfloat16
                            ):
                                logits = mdl.decode_step(ys, mem_k, spad_k)[:, -1, :]
                        else:
                            logits = mdl.decode_step(ys, mem_k, spad_k)[:, -1, :]
                        lp = F.log_softmax(logits.float(), dim=-1)
                        logp_acc = lp if logp_acc is None else (logp_acc + lp)
                    assert logp_acc is not None
                    logp = logp_acc / float(n_models) if n_models > 1 else logp_acc
                    # Keep finished beams emitting PAD with 0 delta score
                    if bool(finished.any().item()):
                        pad_lp = torch.full_like(logp, -1e9)
                        pad_lp[:, pad_id] = 0.0
                        logp = torch.where(finished.unsqueeze(1), pad_lp, logp)

                    cand = (scores.unsqueeze(1) + logp).view(bsz, k * vocab_sz)
                    top_sc, top_idx = cand.topk(k, dim=-1)
                    parent_beam = top_idx // vocab_sz
                    nxt_tok = top_idx % vocab_sz
                    base_off = torch.arange(bsz, device=dev).unsqueeze(1) * k
                    gather_rows = (base_off + parent_beam).view(-1)
                    ys = torch.cat(
                        [ys.index_select(0, gather_rows), nxt_tok.view(-1, 1)], dim=1
                    )
                    scores = top_sc.view(-1)
                    finished = finished.index_select(0, gather_rows) | nxt_tok.view(
                        -1
                    ).eq(eos_id)
                    if bool(finished.all().item()):
                        break

                all_ys = ys.view(bsz, k, -1).cpu().tolist()
                all_sc = scores.view(bsz, k).cpu().tolist()
                for b, orig_i in enumerate(batch_idxs):
                    raw_g = flat_raw[orig_i]
                    cands: list[tuple[float, list[tuple[str, str, str]]]] = []
                    for beam_idx in range(k):
                        sc_val = float(all_sc[b][beam_idx])
                        if sc_val <= -1e8:
                            continue
                        morphs_k = self.vocab.decode_target(
                            all_ys[b][beam_idx], fallback_group=raw_g
                        )
                        cands.append((sc_val, morphs_k))
                    decoded_flat[orig_i] = rerank_beam_candidates(
                        raw_g,
                        cands,
                        known_greek_bare_words=eff_greek,
                    )

        # Unflatten back to per-sentence lists
        results: list[list[list[tuple[str, str, str]]]] = []
        cursor = 0
        for slen in sent_lens:
            results.append(decoded_flat[cursor : cursor + slen])
            cursor += slen
        return results

    def analyze_units(
        self,
        units: Sequence[CopticUnit | TextUnit],
        *,
        batch_size: int = 512,
        beam_size: int = 5,
        known_greek_bare_words: Collection[str] | None = None,
    ) -> list[CopticUnit]:
        """Re-segment raw Coptic units (e.g., Horner NT) using the neural analyzer."""
        group_seqs: list[list[str]] = [
            extract_horner_bound_groups(u.original_text or u.normalized_text)
            for u in units
        ]
        preds = self.analyze_group_sequences(
            group_seqs,
            batch_size=batch_size,
            beam_size=beam_size,
            known_greek_bare_words=known_greek_bare_words,
        )
        out: list[CopticUnit] = []
        for u, raw_groups, pred_groups in zip(units, group_seqs, preds, strict=True):
            morphs: list[CopticMorpheme] = []
            for g_seq, (raw_g, g_morphs) in enumerate(
                zip(raw_groups, pred_groups, strict=True)
            ):
                orig_slices = align_orig_to_morphemes(raw_g, [m[0] for m in g_morphs])
                for (norm, lem, pos), orig_s in zip(g_morphs, orig_slices, strict=True):
                    morphs.append(
                        CopticMorpheme(
                            group_seq=g_seq,
                            orig=orig_s or norm,
                            norm=norm,
                            lemma=lem,
                            pos=pos,
                        )
                    )
            norm_text = " ".join(m.norm for m in morphs)
            if isinstance(u, CopticUnit):
                out.append(
                    u.model_copy(
                        update={
                            "normalized_text": norm_text,
                            "morphemes": morphs,
                        }
                    )
                )
            else:
                out.append(
                    CopticUnit(
                        unit_id=u.unit_id,
                        source_id=u.source_id,
                        book=u.book,
                        chapter=u.chapter,
                        verse=u.verse,
                        original_text=u.original_text,
                        normalized_text=norm_text,
                        kind=u.kind,
                        morphemes=morphs,
                    )
                )
        return out

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "vocab.json").write_text(
            json.dumps(self.vocab.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        torch.save(self.model.state_dict(), out_dir / "weights.pt")
        if self.known_greek_bare_words:
            (out_dir / "greek_loan_vocab.json").write_text(
                json.dumps(sorted(self.known_greek_bare_words), ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

    @classmethod
    def load(
        cls,
        model_dir: Path,
        *,
        device: str = "cpu",
        known_greek_bare_words: Collection[str] | None = None,
    ) -> NeuralCopticAnalyzer:
        cfg_d = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        cfg = NeuralAnalyzerConfig(**cfg_d)
        vocab = CharPosVocab.from_dict(
            json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        )
        model = BoundGroupTransformer(cfg, pad_id=vocab.pad_id)
        state = torch.load(
            model_dir / "weights.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state)
        greek_vocab: Collection[str] | None = known_greek_bare_words
        if greek_vocab is None:
            loan_path = model_dir / "greek_loan_vocab.json"
            if loan_path.is_file():
                greek_vocab = json.loads(loan_path.read_text(encoding="utf-8"))
        return cls(
            model=model,
            vocab=vocab,
            cfg=cfg,
            device=device,
            known_greek_bare_words=greek_vocab,
        )

    @classmethod
    def load_ensemble(
        cls,
        model_dirs: Sequence[Path],
        *,
        device: str = "cpu",
        known_greek_bare_words: Collection[str] | None = None,
    ) -> NeuralCopticAnalyzer:
        """Load 1+ shared-vocab analyzers as a log-probability decoding ensemble."""
        if not model_dirs:
            msg = "load_ensemble requires at least one model directory"
            raise ValueError(msg)
        primary = cls.load(
            model_dirs[0],
            device=device,
            known_greek_bare_words=known_greek_bare_words,
        )
        extras: list[BoundGroupTransformer] = []
        for mdir in model_dirs[1:]:
            other = cls.load(mdir, device=device)
            if other.vocab.itos != primary.vocab.itos:
                msg = f"vocab mismatch between {model_dirs[0]} and {mdir}"
                raise ValueError(msg)
            if other.cfg.ctx_radius != primary.cfg.ctx_radius:
                msg = f"ctx_radius mismatch between {model_dirs[0]} and {mdir}"
                raise ValueError(msg)
            extras.append(other.model)
        return cls(
            model=primary.model,
            vocab=primary.vocab,
            cfg=primary.cfg,
            device=device,
            known_greek_bare_words=primary.known_greek_bare_words,
            extra_models=extras,
        )


def evaluate_analyzer_on_sentences(
    analyzer: NeuralCopticAnalyzer,
    sentences: Sequence[ScriptoriumSentence],
    *,
    use_orig_group: bool = True,
    batch_size: int = 512,
    beam_size: int = 1,
) -> AnalyzerMetrics:
    """Evaluate exact bound-group segmentation, POS, lemma, and high-impact accuracy."""
    seqs = [
        [g.orig_group if use_orig_group else g.norm_group for g in s.groups]
        for s in sentences
    ]
    preds = analyzer.analyze_group_sequences(
        seqs, batch_size=batch_size, beam_size=beam_size
    )
    tot_bg = 0
    seg_ok = 0
    np_ok = 0
    full_ok = 0
    gold_m = 0
    pred_m = 0
    match_m = 0
    neg_tot = neg_ok = 0
    ex_tot = ex_ok = 0
    verb_tot = verb_ok = 0

    for sent, pred_sent in zip(sentences, preds, strict=True):
        for g_rec, p_morphs in zip(sent.groups, pred_sent, strict=True):
            tot_bg += 1
            g_norms = [m[0] for m in g_rec.morphemes]
            g_np = [(m[0], m[2]) for m in g_rec.morphemes]
            g_full = [(m[0], m[1], m[2]) for m in g_rec.morphemes]
            p_norms = [m[0] for m in p_morphs]
            p_np = [(m[0], m[2]) for m in p_morphs]
            if p_norms == g_norms:
                seg_ok += 1
            is_np = p_np == g_np
            if is_np:
                np_ok += 1
            if p_morphs == g_full:
                full_ok += 1
            g_pos_set = {m[2] for m in g_rec.morphemes}
            if g_pos_set & _NEG_POS_SET:
                neg_tot += 1
                if is_np:
                    neg_ok += 1
            if "EXIST" in g_pos_set:
                ex_tot += 1
                if is_np:
                    ex_ok += 1
            if g_pos_set & _VERB_POS_SET:
                verb_tot += 1
                if is_np:
                    verb_ok += 1
            # Multiset morpheme F1 on norms
            gold_m += len(g_norms)
            pred_m += len(p_norms)
            rem = list(g_norms)
            for pn in p_norms:
                if pn in rem:
                    rem.remove(pn)
                    match_m += 1

    denom = max(tot_bg, 1)
    seg_r = seg_ok / denom
    np_r = np_ok / denom
    full_r = full_ok / denom
    neg_r = (neg_ok / neg_tot) if neg_tot else np_r
    ex_r = (ex_ok / ex_tot) if ex_tot else np_r
    verb_r = (verb_ok / verb_tot) if verb_tot else np_r
    gate = 0.25 * seg_r + 0.35 * full_r + 0.15 * neg_r + 0.15 * ex_r + 0.10 * verb_r
    f1 = (2.0 * match_m / (gold_m + pred_m)) if (gold_m + pred_m) else 0.0
    return AnalyzerMetrics(
        bound_group_count=tot_bg,
        exact_seg_match=round(seg_r, 5),
        exact_norm_pos_match=round(np_r, 5),
        exact_full_match=round(full_r, 5),
        morpheme_f1=round(f1, 5),
        neg_norm_pos=round(neg_r, 5),
        exist_norm_pos=round(ex_r, 5),
        verb_norm_pos=round(verb_r, 5),
        composite_gate_score=round(gate, 5),
    )


def _collate_examples(
    batch: Sequence[tuple[list[int], list[int]]], pad_id: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    bsz = len(batch)
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    src = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    tgt = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src.to(device), tgt[:, :-1].to(device), tgt[:, 1:].to(device)


def _build_base_items(
    sentences: Sequence[ScriptoriumSentence],
    *,
    gold_repeat: int,
    gold_checked_repeat: int,
    checked_repeat: int,
    silver_repeat: int,
) -> list[tuple[list[str], list[str], list[BoundGroupRecord]]]:
    items: list[tuple[list[str], list[str], list[BoundGroupRecord]]] = []
    for sent in sentences:
        tier = sent.quality_tier
        if tier == "gold":
            reps = gold_repeat
        elif tier == "gold_checked":
            reps = gold_checked_repeat
        elif tier == "checked":
            reps = checked_repeat
        else:
            reps = silver_repeat
        if reps <= 0:
            continue
        orig_g = [g.orig_group for g in sent.groups]
        norm_g = [g.norm_group for g in sent.groups]
        for _ in range(reps):
            items.append((orig_g, norm_g, list(sent.groups)))
    return items


def train_neural_analyzer(
    *,
    train_sentences: Sequence[ScriptoriumSentence],
    val_sentences: Sequence[ScriptoriumSentence],
    out_dir: Path,
    device: str = "cpu",
    epochs: int = 14,
    stage2_polish_epochs: int = 0,
    stage2_silver_sample_frac: float = 0.12,
    batch_size: int = 256,
    lr: float = 8e-4,
    stage2_lr: float = 2e-4,
    d_model: int = 384,
    nhead: int = 6,
    num_encoder_layers: int = 6,
    num_decoder_layers: int = 4,
    dim_feedforward: int = 1536,
    ctx_radius: int = 6,
    max_src_len: int = 192,
    gold_repeat: int = 4,
    gold_checked_repeat: int = 3,
    checked_repeat: int = 2,
    silver_repeat: int = 1,
    horner_noise_prob: float = 0.40,
    horner_fuse_prob: float = 0.25,
    norm_group_prob: float = 0.65,
    init_from: Path | None = None,
    known_greek_bare_words: Collection[str] | None = None,
    greek_loan_nouns: Sequence[str] = (),
    greek_loan_verbs: Sequence[str] = (),
    greek_loan_nprops: Sequence[str] = (),
    greek_loan_sub_prob: float = 0.25,
    seed: int = 42,
) -> tuple[NeuralCopticAnalyzer, AnalyzerMetrics]:
    """Train scratch PyTorch NeuralCopticAnalyzer with tier-aware two-stage schedule."""
    rng = random.Random(seed)
    torch.manual_seed(seed)

    dev = torch.device(device)
    if init_from is not None:
        loaded = NeuralCopticAnalyzer.load(init_from, device=device)
        vocab = loaded.vocab
        cfg = loaded.cfg
        model = loaded.model
    else:
        vocab = CharPosVocab.build_from_sentences(train_sentences)
        cfg = NeuralAnalyzerConfig(
            vocab_size=len(vocab),
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            ctx_radius=ctx_radius,
            max_src_len=max_src_len,
        )
        model = BoundGroupTransformer(cfg, pad_id=vocab.pad_id).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    greek_set = frozenset(known_greek_bare_words) if known_greek_bare_words else None
    print(
        f"[analyzer] vocab={len(vocab)} params={n_params / 1e6:.2f}M "
        f"device={device} ctx=+-{cfg.ctx_radius} train_sents={len(train_sentences)} "
        f"val_sents={len(val_sentences)} stage1_ep={epochs} "
        f"stage2_polish_ep={stage2_polish_epochs} init_from={init_from}",
        flush=True,
    )

    stages: list[
        tuple[
            str,
            list[tuple[list[str], list[str], list[BoundGroupRecord]]],
            list[tuple[list[str], list[str], list[BoundGroupRecord]]],
            int,
            float,
        ]
    ] = []
    if epochs > 0:
        s1_items = _build_base_items(
            train_sentences,
            gold_repeat=gold_repeat,
            gold_checked_repeat=gold_checked_repeat,
            checked_repeat=checked_repeat,
            silver_repeat=silver_repeat,
        )
        if s1_items:
            stages.append(("stage1_broad", s1_items, [], epochs, lr))
    if stage2_polish_epochs > 0:
        human_sents = [s for s in train_sentences if s.is_human_verified]
        silver_sents = [s for s in train_sentences if not s.is_human_verified]
        s2_items = _build_base_items(
            human_sents,
            gold_repeat=gold_repeat,
            gold_checked_repeat=gold_checked_repeat,
            checked_repeat=checked_repeat,
            silver_repeat=0,
        )
        s2_silver_pool = (
            _build_base_items(
                silver_sents,
                gold_repeat=0,
                gold_checked_repeat=0,
                checked_repeat=0,
                silver_repeat=1,
            )
            if stage2_silver_sample_frac > 0.0 and silver_sents
            else []
        )
        if s2_items:
            stages.append(
                (
                    "stage2_human_polish",
                    s2_items,
                    s2_silver_pool,
                    stage2_polish_epochs,
                    stage2_lr,
                )
            )

    best_score = -1.0
    best_metrics = AnalyzerMetrics(0, 0.0, 0.0, 0.0, 0.0)
    use_amp = device in {"cuda", "mps"}
    amp_dtype = torch.bfloat16

    t0 = time.perf_counter()
    for stage_idx, (
        stage_name,
        base_items,
        silver_pool,
        stage_epochs,
        stage_lr,
    ) in enumerate(stages):
        # Reload best Stage 1 checkpoint cleanly before entering Stage 2 polish
        if stage_idx > 0 and (out_dir / "weights.pt").is_file():
            best_state = torch.load(
                out_dir / "weights.pt", map_location=dev, weights_only=True
            )
            model.load_state_dict(best_state)
            print(
                f"[analyzer] Entering {stage_name} from best checkpoint "
                f"(score={best_score:.5f}, items={len(base_items)}, "
                f"silver_pool={len(silver_pool)}x{stage2_silver_sample_frac:.2f}, "
                f"lr={stage_lr:.1e})",
                flush=True,
            )

        encoded_targets: list[list[list[int]]] = [
            [vocab.encode_target(g.morphemes, max_len=cfg.max_tgt_len) for g in recs]
            for _, _, recs in base_items
        ]
        silver_encoded_targets: list[list[list[int]]] = [
            [vocab.encode_target(g.morphemes, max_len=cfg.max_tgt_len) for g in recs]
            for _, _, recs in silver_pool
        ]
        n_silver_ep = (
            round(len(silver_pool) * stage2_silver_sample_frac) if silver_pool else 0
        )
        avg_silver_bgs = (
            sum(len(recs) for _, _, recs in silver_pool) / max(len(silver_pool), 1)
            if silver_pool
            else 0.0
        )
        total_examples = sum(len(recs) for _, _, recs in base_items) + round(
            n_silver_ep * avg_silver_bgs
        )
        steps_per_epoch = max(1, (total_examples + batch_size - 1) // batch_size)
        total_steps = steps_per_epoch * stage_epochs

        opt = torch.optim.AdamW(model.parameters(), lr=stage_lr, weight_decay=0.01)

        def _lr_lambda(step: int, _tot: int = total_steps) -> float:
            warmup = min(800, max(50, _tot // 20))
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = (step - warmup) / max(1, _tot - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        for ep in range(1, stage_epochs + 1):
            model.train()
            # Anneal synthetic Horner noise in final 30% of each stage
            eff_noise = (
                horner_noise_prob * 0.5
                if ep > int(stage_epochs * 0.70)
                else horner_noise_prob
            )
            base_loan_p = (
                greek_loan_sub_prob * 0.6 if stage_idx > 0 else greek_loan_sub_prob
            )
            eff_loan_p = (
                base_loan_p * 0.5 if ep > int(stage_epochs * 0.70) else base_loan_p
            )
            has_loan_pools = bool(
                greek_loan_nouns or greek_loan_verbs or greek_loan_nprops
            )

            ep_pairs: list[
                tuple[
                    tuple[list[str], list[str], list[BoundGroupRecord]],
                    list[list[int]],
                ]
            ] = list(zip(base_items, encoded_targets, strict=True))
            if n_silver_ep > 0 and silver_pool:
                s_idxs = rng.sample(
                    range(len(silver_pool)), min(n_silver_ep, len(silver_pool))
                )
                for si in s_idxs:
                    ep_pairs.append((silver_pool[si], silver_encoded_targets[si]))

            examples: list[tuple[list[int], list[int]]] = []
            for (orig_g, norm_g, recs), tgts in ep_pairs:
                base_g = norm_g if rng.random() < norm_group_prob else orig_g
                do_noise = eff_noise > 0.0 and rng.random() < eff_noise
                do_loan = (
                    has_loan_pools
                    and eff_loan_p > 0.0
                    and any(
                        m[3] == "Greek" or m[2] == "NPROP"
                        for r in recs
                        for m in r.morphemes
                    )
                )
                if do_noise or do_loan:
                    cur_g = list(base_g)
                    cur_ms = [r.morphemes for r in recs]
                    if do_loan:
                        cur_g, cur_ms = apply_greek_loan_slot_augmentation(
                            cur_g,
                            cur_ms,
                            rng,
                            greek_nouns=greek_loan_nouns,
                            greek_verbs=greek_loan_verbs,
                            greek_nprops=greek_loan_nprops,
                            sub_prob=eff_loan_p,
                        )
                    if do_noise:
                        cur_g, cur_ms = apply_horner_noise_to_sentence(
                            cur_g,
                            cur_ms,
                            rng,
                            fuse_prob=horner_fuse_prob,
                        )
                    for idx, ms_i in enumerate(cur_ms):
                        src_ids = vocab.encode_window(
                            cur_g,
                            idx,
                            ctx_radius=cfg.ctx_radius,
                            max_len=cfg.max_src_len,
                        )
                        tgt_ids = vocab.encode_target(ms_i, max_len=cfg.max_tgt_len)
                        examples.append((src_ids, tgt_ids))
                else:
                    for idx, tgt_ids in enumerate(tgts):
                        src_ids = vocab.encode_window(
                            base_g,
                            idx,
                            ctx_radius=cfg.ctx_radius,
                            max_len=cfg.max_src_len,
                        )
                        examples.append((src_ids, tgt_ids))

            rng.shuffle(examples)
            bucket_sz = batch_size * 16
            buckets: list[list[tuple[list[int], list[int]]]] = []
            for b_start in range(0, len(examples), bucket_sz):
                chunk = examples[b_start : b_start + bucket_sz]
                chunk.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
                for s in range(0, len(chunk), batch_size):
                    buckets.append(chunk[s : s + batch_size])
            rng.shuffle(buckets)

            ep_loss = 0.0
            n_batches = 0
            ep_t0 = time.perf_counter()
            for batch in buckets:
                src, tgt_in, tgt_out = _collate_examples(batch, vocab.pad_id, dev)
                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.autocast(device_type=device, dtype=amp_dtype):
                        logits = model(src, tgt_in)
                        loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            tgt_out.reshape(-1),
                            ignore_index=vocab.pad_id,
                            label_smoothing=0.02,
                        )
                else:
                    logits = model(src, tgt_in)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_out.reshape(-1),
                        ignore_index=vocab.pad_id,
                        label_smoothing=0.02,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())
                n_batches += 1

            avg_loss = ep_loss / max(n_batches, 1)
            ep_dt = time.perf_counter() - ep_t0

            wrapper = NeuralCopticAnalyzer(
                model=model,
                vocab=vocab,
                cfg=cfg,
                device=device,
                known_greek_bare_words=greek_set,
            )
            val_orig = evaluate_analyzer_on_sentences(
                wrapper, val_sentences, use_orig_group=True, batch_size=512, beam_size=1
            )
            val_norm = evaluate_analyzer_on_sentences(
                wrapper,
                val_sentences,
                use_orig_group=False,
                batch_size=512,
                beam_size=1,
            )
            score = (
                0.5 * val_orig.composite_gate_score
                + 0.5 * val_norm.composite_gate_score
            )
            marker = ""
            if score > best_score:
                best_score = score
                best_metrics = val_orig
                wrapper.save(out_dir)
                marker = " *BEST*"
            print(
                f"[analyzer:{stage_name}] ep={ep:02d}/{stage_epochs} "
                f"loss={avg_loss:.4f} gate={score:.4f} "
                f"orig(seg={val_orig.exact_seg_match:.4f} "
                f"full={val_orig.exact_full_match:.4f} "
                f"NEG={val_orig.neg_norm_pos:.3f} "
                f"EX={val_orig.exist_norm_pos:.3f} "
                f"V={val_orig.verb_norm_pos:.3f}) "
                f"norm(seg={val_norm.exact_seg_match:.4f} "
                f"full={val_norm.exact_full_match:.4f}) "
                f"({ep_dt:.1f}s, tot={(time.perf_counter() - t0) / 60:.1f}m){marker}",
                flush=True,
            )

    best_analyzer = NeuralCopticAnalyzer.load(
        out_dir, device=device, known_greek_bare_words=greek_set
    )
    return best_analyzer, best_metrics
