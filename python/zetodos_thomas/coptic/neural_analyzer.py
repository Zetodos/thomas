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

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from zetodos_thomas.coptic.horner_norm import (
    apply_horner_noise_to_sentence,
    extract_horner_bound_groups,
)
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
)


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


class NeuralCopticAnalyzer:
    """Inference wrapper implementing ``CopticAnalyzerProtocol``."""

    def __init__(
        self,
        model: BoundGroupTransformer,
        vocab: CharPosVocab,
        cfg: NeuralAnalyzerConfig,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.cfg = cfg
        self.device = device

    @torch.inference_mode()
    def analyze_group_sequences(
        self,
        sentences: Sequence[Sequence[str]],
        *,
        batch_size: int = 512,
        beam_size: int = 1,
    ) -> list[list[list[tuple[str, str, str]]]]:
        """Analyze a list of bound-group sequences -> per-group ``(norm, lem, pos)``."""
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

        for start in range(0, len(order), eff_bsz):
            batch_idxs = order[start : start + eff_bsz]
            bsz = len(batch_idxs)
            max_s = max(len(flat_windows[i]) for i in batch_idxs)
            src = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=dev)
            for b, orig_i in enumerate(batch_idxs):
                w = flat_windows[orig_i]
                src[b, : len(w)] = torch.tensor(w, dtype=torch.long, device=dev)

            if use_bf16:
                with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                    mem, src_pad = self.model.encode(src)
            else:
                mem, src_pad = self.model.encode(src)
            max_steps = min(self.cfg.max_tgt_len, max_s + 20)

            if beam_size <= 1:
                ys = torch.full((bsz, 1), bos_id, dtype=torch.long, device=dev)
                finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
                for _ in range(max_steps):
                    if use_bf16:
                        with torch.autocast(
                            device_type=self.device, dtype=torch.bfloat16
                        ):
                            logits = self.model.decode_step(ys, mem, src_pad)[:, -1, :]
                    else:
                        logits = self.model.decode_step(ys, mem, src_pad)[:, -1, :]
                    nxt = logits.argmax(dim=-1)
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
                mem_k = mem.repeat_interleave(k, dim=0)
                spad_k = src_pad.repeat_interleave(k, dim=0)
                ys = torch.full((bsz * k, 1), bos_id, dtype=torch.long, device=dev)
                scores = torch.full((bsz, k), -1e9, dtype=torch.float32, device=dev)
                scores[:, 0] = 0.0
                scores = scores.view(-1)
                finished = torch.zeros(bsz * k, dtype=torch.bool, device=dev)

                for _ in range(max_steps):
                    if use_bf16:
                        with torch.autocast(
                            device_type=self.device, dtype=torch.bfloat16
                        ):
                            logits = self.model.decode_step(ys, mem_k, spad_k)[:, -1, :]
                    else:
                        logits = self.model.decode_step(ys, mem_k, spad_k)[:, -1, :]
                    logp = F.log_softmax(logits.float(), dim=-1)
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

                best_ys = ys.view(bsz, k, -1)[:, 0, :].cpu().tolist()
                for b, orig_i in enumerate(batch_idxs):
                    decoded_flat[orig_i] = self.vocab.decode_target(
                        best_ys[b], fallback_group=flat_raw[orig_i]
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
        beam_size: int = 3,
    ) -> list[CopticUnit]:
        """Re-segment raw Coptic units (e.g., Horner NT) using the neural analyzer."""
        group_seqs: list[list[str]] = [
            extract_horner_bound_groups(u.original_text or u.normalized_text)
            for u in units
        ]
        preds = self.analyze_group_sequences(
            group_seqs, batch_size=batch_size, beam_size=beam_size
        )
        out: list[CopticUnit] = []
        for u, pred_groups in zip(units, preds, strict=True):
            morphs: list[CopticMorpheme] = []
            for g_seq, g_morphs in enumerate(pred_groups):
                for norm, lem, pos in g_morphs:
                    morphs.append(
                        CopticMorpheme(
                            group_seq=g_seq,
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

    @classmethod
    def load(cls, model_dir: Path, *, device: str = "cpu") -> NeuralCopticAnalyzer:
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
        return cls(model=model, vocab=vocab, cfg=cfg, device=device)


def evaluate_analyzer_on_sentences(
    analyzer: NeuralCopticAnalyzer,
    sentences: Sequence[ScriptoriumSentence],
    *,
    use_orig_group: bool = True,
    batch_size: int = 512,
    beam_size: int = 1,
) -> AnalyzerMetrics:
    """Evaluate exact bound-group segmentation, POS, and lemma accuracy."""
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
            if p_np == g_np:
                np_ok += 1
            if p_morphs == g_full:
                full_ok += 1
            # Multiset morpheme F1 on norms
            gold_m += len(g_norms)
            pred_m += len(p_norms)
            rem = list(g_norms)
            for pn in p_norms:
                if pn in rem:
                    rem.remove(pn)
                    match_m += 1

    denom = max(tot_bg, 1)
    f1 = (2.0 * match_m / (gold_m + pred_m)) if (gold_m + pred_m) else 0.0
    return AnalyzerMetrics(
        bound_group_count=tot_bg,
        exact_seg_match=round(seg_ok / denom, 5),
        exact_norm_pos_match=round(np_ok / denom, 5),
        exact_full_match=round(full_ok / denom, 5),
        morpheme_f1=round(f1, 5),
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


def train_neural_analyzer(
    *,
    train_sentences: Sequence[ScriptoriumSentence],
    val_sentences: Sequence[ScriptoriumSentence],
    out_dir: Path,
    device: str = "cpu",
    epochs: int = 14,
    batch_size: int = 256,
    lr: float = 8e-4,
    d_model: int = 384,
    nhead: int = 6,
    num_encoder_layers: int = 6,
    num_decoder_layers: int = 4,
    dim_feedforward: int = 1536,
    ctx_radius: int = 5,
    max_src_len: int = 160,
    gold_repeat: int = 3,
    horner_noise_prob: float = 0.35,
    horner_fuse_prob: float = 0.25,
    norm_group_prob: float = 0.65,
    init_from: Path | None = None,
    seed: int = 42,
) -> tuple[NeuralCopticAnalyzer, AnalyzerMetrics]:
    """Train scratch PyTorch NeuralCopticAnalyzer with Horner noise augmentation."""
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
    print(
        f"[analyzer] vocab={len(vocab)} params={n_params / 1e6:.2f}M "
        f"device={device} ctx=+-{cfg.ctx_radius} train_sents={len(train_sentences)} "
        f"val_sents={len(val_sentences)} init_from={init_from}",
        flush=True,
    )

    # Pre-build base sentence tuples (keeping both orig_group and norm_group)
    base_items: list[tuple[list[str], list[str], list[BoundGroupRecord]]] = []
    for sent in train_sentences:
        orig_g = [g.orig_group for g in sent.groups]
        norm_g = [g.norm_group for g in sent.groups]
        reps = gold_repeat if (sent.is_gold_seg and sent.is_gold_tag) else 1
        for _ in range(reps):
            base_items.append((orig_g, norm_g, list(sent.groups)))

    # Pre-encode targets once (targets never change under input orthographic noise!)
    encoded_targets: list[list[list[int]]] = [
        [vocab.encode_target(g.morphemes, max_len=cfg.max_tgt_len) for g in recs]
        for _, _, recs in base_items
    ]
    total_examples = sum(len(recs) for _, _, recs in base_items)
    steps_per_epoch = max(1, (total_examples + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def _lr_lambda(step: int) -> float:
        warmup = min(800, max(50, total_steps // 20))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    best_score = -1.0
    best_metrics = AnalyzerMetrics(0, 0.0, 0.0, 0.0, 0.0)
    use_amp = device in {"cuda", "mps"}
    amp_dtype = torch.bfloat16

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        # Anneal synthetic Horner noise in final 30% of epochs for crisp convergence
        eff_noise = (
            horner_noise_prob * 0.5 if ep > int(epochs * 0.70) else horner_noise_prob
        )
        examples: list[tuple[list[int], list[int]]] = []
        for (orig_g, norm_g, recs), tgts in zip(
            base_items, encoded_targets, strict=True
        ):
            base_g = norm_g if rng.random() < norm_group_prob else orig_g
            if eff_noise > 0.0 and rng.random() < eff_noise:
                raw_ms = [r.morphemes for r in recs]
                noisy_g, noisy_ms = apply_horner_noise_to_sentence(
                    base_g,
                    raw_ms,
                    rng,
                    fuse_prob=horner_fuse_prob,
                )
                for idx, ms_i in enumerate(noisy_ms):
                    src_ids = vocab.encode_window(
                        noisy_g,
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

        # Length-bucketed shuffling: ~2.5x faster on MPS with negligible randomness loss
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

        # Evaluate on held-out gold validation set (both orig_group and norm_group)
        wrapper = NeuralCopticAnalyzer(model=model, vocab=vocab, cfg=cfg, device=device)
        val_m = evaluate_analyzer_on_sentences(
            wrapper, val_sentences, use_orig_group=True, batch_size=512, beam_size=1
        )
        val_norm = evaluate_analyzer_on_sentences(
            wrapper, val_sentences, use_orig_group=False, batch_size=512, beam_size=1
        )
        score = 0.4 * val_norm.exact_seg_match + 0.6 * val_norm.exact_full_match
        marker = ""
        if score > best_score:
            best_score = score
            best_metrics = val_norm
            wrapper.save(out_dir)
            marker = " *BEST*"
        print(
            f"[analyzer] ep={ep:02d}/{epochs} loss={avg_loss:.4f} "
            f"orig_seg={val_m.exact_seg_match:.4f} "
            f"norm_seg={val_norm.exact_seg_match:.4f} "
            f"norm_np={val_norm.exact_norm_pos_match:.4f} "
            f"norm_full={val_norm.exact_full_match:.4f} "
            f"norm_f1={val_norm.morpheme_f1:.4f} "
            f"({ep_dt:.1f}s, tot={(time.perf_counter() - t0) / 60:.1f}m){marker}",
            flush=True,
        )

    best_analyzer = NeuralCopticAnalyzer.load(out_dir, device=device)
    return best_analyzer, best_metrics
