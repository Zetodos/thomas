# SPDX-License-Identifier: Apache-2.0
"""Offline Greek fluency scoring protocol, local Koine LM baseline, and HF T5 wrapper.

Provides:
- ``GreekFluencyScorer`` protocol for length-normalized Greek fluency scoring.
- ``LocalKoineLMScorer`` wrapping our zero-leakage 6-layer ``koine-lm.safetensors``
  strictly on CPU by default (safe while GPU/MPS training runs).
- ``HFSeq2SeqPseudoPPLScorer`` optional-import offline wrapper for audited
  T5-family classical Greek models (``bowphs/PhilTa``, ``bowphs/GreTa``) using
  exact T5 span-corruption pseudo-log-likelihood.
- ``ChunkTrace`` JSONL batch scoring and benchmarking utilities.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from zetodos_thomas.experiments.external_models.audit import (
    ModelAuditRecord,
    ModelTask,
    assert_model_permitted,
)
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineCausalLM, KoineCausalLMConfig
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate

_EMPTY_FALLBACK_LP = -20.0
_MAX_NEG_LP_FOR_PPL = 50.0


def _safe_ppl(mean_log_prob: float) -> float:
    """Compute overflow-safe perplexity ``exp(-mean_log_prob)``."""
    return math.exp(min(max(-mean_log_prob, 0.0), _MAX_NEG_LP_FOR_PPL))


class FluencyScore(BaseModel):
    """Length-normalized Greek fluency score for one candidate string."""

    text: str
    total_log_prob: float
    mean_log_prob: float
    pseudo_ppl: float
    num_scored_tokens: int


class ChunkFluencySummary(BaseModel):
    """Fluency ranking summary for one ``ChunkTrace`` candidate pool."""

    unit_id: str
    chunk_idx: int
    model_id: str
    num_candidates: int
    selected_text: str
    selected_score: FluencyScore
    top_fluency_text: str
    top_fluency_score: FluencyScore
    selected_rank_by_fluency: int
    mean_candidate_ppl: float
    candidate_scores: list[FluencyScore] = Field(default_factory=list)


class _HFTokenizerProtocol(Protocol):
    """Minimal protocol for a HuggingFace T5/SentencePiece tokenizer."""

    def convert_tokens_to_ids(self, token: str) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


class _HFSeq2SeqModelProtocol(Protocol):
    """Minimal protocol for a HuggingFace T5 seq2seq model."""

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> object: ...


@runtime_checkable
class GreekFluencyScorer(Protocol):
    """Protocol for offline Greek fluency scorers."""

    @property
    def model_id(self) -> str:
        """Canonical audited model identifier."""
        ...

    @property
    def audit_record(self) -> ModelAuditRecord:
        """Provenance and leakage audit record for this scorer."""
        ...

    def score_text(self, text: str) -> FluencyScore:
        """Return length-normalized fluency score for a single Greek text."""
        ...

    def score_batch(self, texts: Sequence[str]) -> list[FluencyScore]:
        """Return length-normalized fluency scores for a batch of Greek texts."""
        ...


class LocalKoineLMScorer:
    """Zero-leakage baseline Greek fluency scorer wrapping ``koine-lm.safetensors``."""

    def __init__(
        self,
        *,
        koine_lm: KoineCausalLM,
        tokenizer: BilingualTokenizer,
        device: torch.device | str = "cpu",
        batch_size: int = 32,
        model_id: str = "local/model-v5-koine-lm",
    ) -> None:
        self._audit_record = assert_model_permitted(
            model_id,
            task=ModelTask.BLIND_NT_FLUENCY,
        )
        self._model_id = self._audit_record.model_id
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.tokenizer = tokenizer
        self.koine_lm = koine_lm.to(self.device)
        self.koine_lm.eval()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def audit_record(self) -> ModelAuditRecord:
        return self._audit_record

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        device: torch.device | str = "cpu",
        batch_size: int = 32,
    ) -> LocalKoineLMScorer:
        """Load frozen ``koine-lm.safetensors`` and ``tokenizer.model`` offline."""
        lm_path = model_dir / "koine-lm.safetensors"
        lm_cfg_path = model_dir / "koine-lm-config.json"
        tok_path = model_dir / "tokenizer.model"
        for req in (lm_path, lm_cfg_path, tok_path):
            if not req.is_file():
                raise FileNotFoundError(
                    f"Missing required local Koine LM artifact: {req}"
                )

        lm_cfg = KoineCausalLMConfig.model_validate(
            json.loads(lm_cfg_path.read_text(encoding="utf-8"))
        )
        tokenizer = BilingualTokenizer.load(tok_path)
        resolved_device = torch.device(device)
        koine_lm = KoineCausalLM.load_safetensors(
            lm_path,
            lm_cfg,
            device=resolved_device,
        )
        return cls(
            koine_lm=koine_lm,
            tokenizer=tokenizer,
            device=resolved_device,
            batch_size=batch_size,
        )

    def score_text(self, text: str) -> FluencyScore:
        return self.score_batch([text])[0]

    @torch.no_grad()
    def score_batch(self, texts: Sequence[str]) -> list[FluencyScore]:
        """Compute exact causal-LM log-prob and perplexity for each Greek string."""
        if not texts:
            return []

        results: list[FluencyScore | None] = [None] * len(texts)
        valid_indices: list[int] = []
        valid_seqs: list[list[int]] = []
        max_len = int(self.koine_lm.config.max_len)

        for idx, raw_text in enumerate(texts):
            norm = normalize_greek_target(raw_text)
            if not norm:
                results[idx] = FluencyScore(
                    text=raw_text,
                    total_log_prob=_EMPTY_FALLBACK_LP,
                    mean_log_prob=_EMPTY_FALLBACK_LP,
                    pseudo_ppl=_safe_ppl(_EMPTY_FALLBACK_LP),
                    num_scored_tokens=0,
                )
                continue
            seq = self.tokenizer.encode(norm, add_bos=True, add_eos=True)
            if len(seq) > max_len:
                seq = [*seq[: max_len - 1], self.tokenizer.eos_id]
            valid_indices.append(idx)
            valid_seqs.append(seq)

        for start in range(0, len(valid_seqs), self.batch_size):
            end = start + self.batch_size
            batch_seqs = valid_seqs[start:end]
            batch_totals = self.koine_lm.score_token_seqs(
                batch_seqs,
                device=self.device,
            )
            for offset, (seq, total_lp) in enumerate(
                zip(batch_seqs, batch_totals, strict=True)
            ):
                orig_idx = valid_indices[start + offset]
                n_scored = max(len(seq) - 1, 1)
                mean_lp = float(total_lp) / float(n_scored)
                results[orig_idx] = FluencyScore(
                    text=texts[orig_idx],
                    total_log_prob=float(total_lp),
                    mean_log_prob=mean_lp,
                    pseudo_ppl=_safe_ppl(mean_lp),
                    num_scored_tokens=n_scored,
                )

        return [r for r in results if r is not None]


class HFSeq2SeqPseudoPPLScorer:
    """Offline T5 span-corruption pseudo-log-likelihood scorer (GreTa / PhilTa).

    Scores each Greek string ``x = (x_1, ..., x_N)`` by partitioning ``x`` into
    non-overlapping spans ``S_j`` of length ``span_size`` (default 1, exact
    leave-one-token-out pseudo-LL) and computing:

        encoder input:  x_{<start} || <extra_id_0> || x_{>=end} || <eos>
        decoder labels: <extra_id_0> || x_{start:end} || <extra_id_1> || <eos>

    Only the masked Greek content token positions ``x_{start:end}`` (decoder
    positions ``1 .. span_len``) contribute to the summed pseudo-log-likelihood,
    excluding sentinel and EOS boilerplate tokens.
    """

    def __init__(
        self,
        *,
        model_id: str,
        tokenizer: _HFTokenizerProtocol,
        model: _HFSeq2SeqModelProtocol,
        task: ModelTask | str = ModelTask.THOMAS_FLUENCY,
        allow_conditional: bool = False,
        require_nt_blind: bool = False,
        device: torch.device | str = "cpu",
        span_size: int = 1,
        batch_size: int = 16,
        max_source_tokens: int = 480,
    ) -> None:
        self._audit_record = assert_model_permitted(
            model_id,
            task=task,
            allow_conditional=allow_conditional,
            require_nt_blind=require_nt_blind,
        )
        self._model_id = self._audit_record.model_id
        self.tokenizer: _HFTokenizerProtocol = tokenizer
        self.device = torch.device(device)
        to_fn = getattr(model, "to", None)
        self.model: _HFSeq2SeqModelProtocol = (
            to_fn(self.device) if callable(to_fn) else model
        )
        eval_fn = getattr(self.model, "eval", None)
        if callable(eval_fn):
            eval_fn()
        self.span_size = max(1, int(span_size))
        self.batch_size = max(1, int(batch_size))
        self.max_source_tokens = max(8, int(max_source_tokens))

        self._sentinel_0_id = self._resolve_sentinel_id("<extra_id_0>")
        self._sentinel_1_id = self._resolve_sentinel_id("<extra_id_1>")
        self._eos_id = self._resolve_special_id("eos_token_id", fallback=1)
        self._pad_id = self._resolve_special_id("pad_token_id", fallback=0)

    def _resolve_sentinel_id(self, token: str) -> int:
        tid = self.tokenizer.convert_tokens_to_ids(token)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if tid is None or not isinstance(tid, int) or tid < 0 or tid == unk_id:
            raise ValueError(
                f"Tokenizer for {self._model_id!r} does not define T5 sentinel "
                f"token {token!r} (got {tid!r})."
            )
        return int(tid)

    def _resolve_special_id(self, attr: str, *, fallback: int) -> int:
        val = getattr(self.tokenizer, attr, None)
        if val is None and hasattr(self.model, "config"):
            val = getattr(self.model.config, attr, None)
        return int(val) if val is not None else fallback

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def audit_record(self) -> ModelAuditRecord:
        return self._audit_record

    @classmethod
    def from_pretrained_offline(
        cls,
        model_id: str,
        *,
        task: ModelTask | str = ModelTask.THOMAS_FLUENCY,
        allow_conditional: bool = False,
        require_nt_blind: bool = False,
        local_files_only: bool = True,
        cache_dir: Path | None = None,
        device: torch.device | str = "cpu",
        span_size: int = 1,
        batch_size: int = 16,
    ) -> HFSeq2SeqPseudoPPLScorer:
        """Load an audited HuggingFace T5 checkpoint strictly from local cache.

        Provenance policy enforcement runs BEFORE optional-dependency import or
        filesystem access, guaranteeing disqualified models are always refused.
        """
        rec = assert_model_permitted(
            model_id,
            task=task,
            allow_conditional=allow_conditional,
            require_nt_blind=require_nt_blind,
        )
        if not local_files_only:
            raise ValueError(
                "HFSeq2SeqPseudoPPLScorer enforces strictly offline execution "
                "(local_files_only=True is mandatory; pre-stage weights explicitly)."
            )

        try:
            transformers_mod = importlib.import_module("transformers")
        except ImportError as exc:
            raise ImportError(
                f"Cannot load offline seq2seq model {rec.model_id!r}: optional "
                "dependency 'transformers' is not installed in the active Python "
                "environment. Install transformers + huggingface_hub in an "
                "approved environment and pre-stage local weights before scoring."
            ) from exc

        auto_tok = transformers_mod.AutoTokenizer
        auto_model = transformers_mod.AutoModelForSeq2SeqLM
        load_kwargs: dict[str, Any] = {"local_files_only": True}
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(cache_dir)

        try:
            tokenizer = auto_tok.from_pretrained(rec.model_id, **load_kwargs)
            model = auto_model.from_pretrained(rec.model_id, **load_kwargs)
        except OSError as exc:
            cache_hint = (
                str(cache_dir) if cache_dir is not None else "~/.cache/huggingface/hub"
            )
            raise FileNotFoundError(
                f"Offline weights for audited model {rec.model_id!r} were not "
                f"found in local cache ({cache_hint}). Pre-download the "
                "Apache-2.0 snapshot before running offline fluency scoring."
            ) from exc

        return cls(
            model_id=rec.model_id,
            tokenizer=tokenizer,
            model=model,
            task=task,
            allow_conditional=allow_conditional,
            require_nt_blind=require_nt_blind,
            device=device,
            span_size=span_size,
            batch_size=batch_size,
        )

    def score_text(self, text: str) -> FluencyScore:
        return self.score_batch([text])[0]

    @torch.no_grad()
    def score_batch(self, texts: Sequence[str]) -> list[FluencyScore]:
        """Score Greek strings via batched T5 span-corruption pseudo-log-likelihood."""
        if not texts:
            return []

        totals = [0.0 for _ in texts]
        counts = [0 for _ in texts]
        # Each job: (text_idx, encoder_ids, label_ids, masked_span_len)
        jobs: list[tuple[int, list[int], list[int], int]] = []

        for idx, raw_text in enumerate(texts):
            norm = normalize_greek_target(raw_text)
            if not norm:
                continue
            token_ids = [
                int(t)
                for t in self.tokenizer.encode(norm, add_special_tokens=False)
                if int(t) not in {self._eos_id, self._pad_id}
            ][: self.max_source_tokens]
            if not token_ids:
                continue

            for pos in range(0, len(token_ids), self.span_size):
                span_end = min(pos + self.span_size, len(token_ids))
                span_tokens = token_ids[pos:span_end]
                enc_ids = [
                    *token_ids[:pos],
                    self._sentinel_0_id,
                    *token_ids[span_end:],
                    self._eos_id,
                ]
                label_ids = [
                    self._sentinel_0_id,
                    *span_tokens,
                    self._sentinel_1_id,
                    self._eos_id,
                ]
                jobs.append((idx, enc_ids, label_ids, len(span_tokens)))

        for start in range(0, len(jobs), self.batch_size):
            batch_jobs = jobs[start : start + self.batch_size]
            bsz = len(batch_jobs)
            max_enc = max(len(j[1]) for j in batch_jobs)
            max_lab = max(len(j[2]) for j in batch_jobs)

            enc_batch = torch.full(
                (bsz, max_enc),
                self._pad_id,
                dtype=torch.long,
                device=self.device,
            )
            attn_mask = torch.zeros(
                (bsz, max_enc),
                dtype=torch.long,
                device=self.device,
            )
            label_batch = torch.full(
                (bsz, max_lab),
                -100,
                dtype=torch.long,
                device=self.device,
            )
            for row, (_, enc_ids, label_ids, _) in enumerate(batch_jobs):
                enc_batch[row, : len(enc_ids)] = torch.tensor(
                    enc_ids,
                    dtype=torch.long,
                    device=self.device,
                )
                attn_mask[row, : len(enc_ids)] = 1
                label_batch[row, : len(label_ids)] = torch.tensor(
                    label_ids,
                    dtype=torch.long,
                    device=self.device,
                )

            outputs = self.model(
                input_ids=enc_batch,
                attention_mask=attn_mask,
                labels=label_batch,
            )
            logits_obj = getattr(outputs, "logits", None)
            if isinstance(logits_obj, torch.Tensor):
                logits = logits_obj
            elif isinstance(outputs, tuple) and isinstance(outputs[0], torch.Tensor):
                logits = outputs[0]
            else:
                raise TypeError(
                    f"Unexpected model output type {type(outputs).__name__!r}; "
                    "expected '.logits' tensor or tensor tuple."
                )
            log_probs = F.log_softmax(logits.float(), dim=-1)

            for row, (text_idx, _, label_ids, span_len) in enumerate(batch_jobs):
                # Positions 1 .. span_len correspond to the masked content tokens
                # immediately following <extra_id_0> in label_ids.
                span_lp = 0.0
                for tok_offset in range(span_len):
                    dec_pos = 1 + tok_offset
                    target_tok = label_ids[dec_pos]
                    span_lp += float(log_probs[row, dec_pos, target_tok].item())
                totals[text_idx] += span_lp
                counts[text_idx] += span_len

        scores: list[FluencyScore] = []
        for idx, raw_text in enumerate(texts):
            n_tok = counts[idx]
            if n_tok <= 0:
                scores.append(
                    FluencyScore(
                        text=raw_text,
                        total_log_prob=_EMPTY_FALLBACK_LP,
                        mean_log_prob=_EMPTY_FALLBACK_LP,
                        pseudo_ppl=_safe_ppl(_EMPTY_FALLBACK_LP),
                        num_scored_tokens=0,
                    )
                )
            else:
                mean_lp = totals[idx] / float(n_tok)
                scores.append(
                    FluencyScore(
                        text=raw_text,
                        total_log_prob=totals[idx],
                        mean_log_prob=mean_lp,
                        pseudo_ppl=_safe_ppl(mean_lp),
                        num_scored_tokens=n_tok,
                    )
                )
        return scores


def load_chunk_traces_jsonl(path: Path) -> list[ChunkTrace]:
    """Read newline-delimited ``ChunkTrace`` records from ``path``."""
    traces: list[ChunkTrace] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                traces.append(ChunkTrace.model_validate_json(stripped))
    return traces


def write_chunk_traces_jsonl(traces: Sequence[ChunkTrace], path: Path) -> None:
    """Write ``ChunkTrace`` records as deterministic UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for trace in traces:
            fh.write(trace.model_dump_json() + "\n")


def score_chunk_traces(
    traces: Sequence[ChunkTrace],
    scorer: GreekFluencyScorer,
    *,
    feature_key: str | None = None,
) -> tuple[list[ChunkTrace], list[ChunkFluencySummary]]:
    """Score every candidate and selected text across a sequence of ``ChunkTrace``s.

    Deduplicates identical Greek candidate strings across the entire trace list
    so scoring is fast even with overlapping beams.
    """
    fkey = feature_key or f"fluency_mean_lp:{scorer.model_id}"
    ppl_key = f"fluency_ppl:{scorer.model_id}"

    unique_texts: list[str] = []
    seen: set[str] = set()
    for trace in traces:
        for txt in [trace.selected_text, *(c.text for c in trace.candidates)]:
            if txt not in seen:
                seen.add(txt)
                unique_texts.append(txt)

    scored_list = scorer.score_batch(unique_texts)
    by_text = dict(zip(unique_texts, scored_list, strict=True))

    annotated_traces: list[ChunkTrace] = []
    summaries: list[ChunkFluencySummary] = []

    for trace in traces:
        new_cands: list[ScoredCandidate] = []
        cand_scores: list[FluencyScore] = []
        for cand in trace.candidates:
            sc = by_text[cand.text]
            cand_scores.append(sc)
            merged_features = dict(cand.features)
            merged_features[fkey] = sc.mean_log_prob
            merged_features[ppl_key] = sc.pseudo_ppl
            new_cands.append(cand.model_copy(update={"features": merged_features}))

        annotated = trace.model_copy(update={"candidates": new_cands})
        annotated_traces.append(annotated)

        sel_score = by_text[trace.selected_text]
        if cand_scores:
            ranked = sorted(
                cand_scores,
                key=lambda s: s.mean_log_prob,
                reverse=True,
            )
            top_score = ranked[0]
            # 1-indexed fluency rank of selected_text (optimistic tie-break)
            higher_count = sum(
                1
                for s in cand_scores
                if s.mean_log_prob > sel_score.mean_log_prob + 1e-12
            )
            sel_rank = higher_count + 1
            mean_cand_ppl = sum(s.pseudo_ppl for s in cand_scores) / float(
                len(cand_scores)
            )
        else:
            top_score = sel_score
            sel_rank = 1
            mean_cand_ppl = sel_score.pseudo_ppl

        summaries.append(
            ChunkFluencySummary(
                unit_id=trace.unit_id,
                chunk_idx=trace.chunk_idx,
                model_id=scorer.model_id,
                num_candidates=len(cand_scores),
                selected_text=trace.selected_text,
                selected_score=sel_score,
                top_fluency_text=top_score.text,
                top_fluency_score=top_score,
                selected_rank_by_fluency=sel_rank,
                mean_candidate_ppl=mean_cand_ppl,
                candidate_scores=cand_scores,
            )
        )

    return annotated_traces, summaries


def benchmark_chunk_traces_jsonl(
    path: Path,
    scorer: GreekFluencyScorer,
    *,
    out_path: Path | None = None,
    feature_key: str | None = None,
) -> dict[str, Any]:
    """Benchmark an offline ``GreekFluencyScorer`` over a ``ChunkTrace`` JSONL file."""
    t0 = time.perf_counter()
    traces = load_chunk_traces_jsonl(path)
    annotated, summaries = score_chunk_traces(
        traces,
        scorer,
        feature_key=feature_key,
    )
    if out_path is not None:
        write_chunk_traces_jsonl(annotated, out_path)
    elapsed = time.perf_counter() - t0

    n_traces = len(summaries)
    n_cands = sum(s.num_candidates for s in summaries)
    if n_traces > 0:
        mean_sel_lp = sum(s.selected_score.mean_log_prob for s in summaries) / n_traces
        mean_sel_ppl = sum(s.selected_score.pseudo_ppl for s in summaries) / n_traces
        mean_top1_ppl = (
            sum(s.top_fluency_score.pseudo_ppl for s in summaries) / n_traces
        )
        top1_agree = (
            sum(1 for s in summaries if s.selected_rank_by_fluency == 1) / n_traces
        )
        mean_rank = sum(s.selected_rank_by_fluency for s in summaries) / n_traces
    else:
        mean_sel_lp = 0.0
        mean_sel_ppl = 0.0
        mean_top1_ppl = 0.0
        top1_agree = 0.0
        mean_rank = 0.0

    return {
        "input_path": str(path),
        "model_id": scorer.model_id,
        "nt_exposed": scorer.audit_record.nt_exposed,
        "thomas_blind": scorer.audit_record.thomas_blind,
        "num_traces": n_traces,
        "num_candidates": n_cands,
        "mean_selected_mean_lp": mean_sel_lp,
        "mean_selected_ppl": mean_sel_ppl,
        "mean_top1_fluency_ppl": mean_top1_ppl,
        "selected_is_top1_fluency_rate": top1_agree,
        "mean_selected_fluency_rank": mean_rank,
        "elapsed_seconds": elapsed,
        "sample_summaries": [
            {
                "unit_id": s.unit_id,
                "chunk_idx": s.chunk_idx,
                "selected_mean_lp": round(s.selected_score.mean_log_prob, 4),
                "selected_ppl": round(s.selected_score.pseudo_ppl, 2),
                "top1_ppl": round(s.top_fluency_score.pseudo_ppl, 2),
                "selected_rank_by_fluency": s.selected_rank_by_fluency,
            }
            for s in summaries[:5]
        ],
    }
