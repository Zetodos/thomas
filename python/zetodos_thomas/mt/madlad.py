# SPDX-License-Identifier: Apache-2.0
"""Clean MADLAD-400-3B-MT (Apache-2.0) training, decoding, and full evaluation.

Implements full bf16 fine-tuning on Apple Silicon (M4 Max 48 GB MPS) or CUDA
via ``StochasticBF16Adafactor`` (fp32 factored second moments + unbiased
stochastic rounding back to bf16, ~11.5 GB weights+grads for 2.94B params).

Supports controlled single-variable comparisons across Coptic input views:
- ``r2``: Structured morphemes + ``|`` bound-group boundaries (Step 4A baseline)
- ``r3_dual_v2``: Lossless ``<RAW> ... <MORPH> ...`` dual view with stochastic
  ``<MORPH>`` dropout (Step 4B controlled test)
- ``r0``: Flat morphemes (legacy reference)

Uses lazy ``importlib.import_module("transformers")`` so core library imports,
CI type-checking, and fast unit tests require zero HuggingFace dependencies.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from torch.optim.optimizer import ParamsT

from zetodos_thomas.coptic.representation import (
    V2CopticFormatter,
    format_dual_coptic,
    format_raw_bound_groups_from_unit,
)
from zetodos_thomas.greek.text import (
    format_greek_natural_lower,
    has_greek_ocr_defect,
    is_clean_greek_sentence,
    normalize_greek_target,
)
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.bohairic_bible import (
    load_bohairic_nt_pairs,
    load_bohairic_ot_pairs,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs
from zetodos_thomas.ingest.paths import (
    BLIND_SPLIT_V6_REL,
    resolve_nt_split_path,
)
from zetodos_thomas.lexicon.koine_loan_gen import harvest_koine_loan_inventory
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.mt.dataset import _ASCII_OCR_RE, load_resegmented_horner_nt
from zetodos_thomas.mt.decode import split_coptic_into_clauses
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekUnit,
)

MADLAD_3B_MODEL_ID = "google/madlad400-3b-mt"

# Precomposed rare Greek-Extended grave/OCR characters that collide with
# MADLAD-400's SentencePiece eos_token_id=2 (</s>) mid-word. Mapping them to
# standard polytonic equivalents guarantees 0 mid-string EOS/UNK tokens across
# all 25,577 MorphGNT + Swete LXX verses while preserving MADLAD's native
# high-frequency grave-accented <2grc> target distribution.
_MADLAD_SAFE_GREEK_TABLE = str.maketrans(
    {
        "\u1fe2": "\u03b0",  # ῢ -> ΰ (e.g. πραΰς in Matt 21:5)
        "\u1fd2": "\u0390",  # ῒ -> ΐ
        "\u1ff2": "\u1ff4",  # ῲ -> ῴ
        "\u1fc2": "\u1fc4",  # ῂ -> ῄ
        "\u1fb2": "\u1fb4",  # ᾲ -> ᾴ
        "\u1f82": "\u1f84",  # ᾂ -> ᾄ
        "\u1f83": "\u1f85",  # ᾃ -> ᾅ
        "\u1f87": "\u1f85",  # ᾇ -> ᾅ
        "\u1f92": "\u1f94",  # ᾒ -> ᾔ
        "\u1f93": "\u1f25",  # ᾓ -> ἥ
        "\u1f95": "\u1f25",  # ᾕ -> ἥ
        "\u1fa2": "\u1fa4",  # ᾢ -> ᾤ
        "\u1fa3": "\u1f65",  # ᾣ -> ὥ
        "\u1fa5": "\u1f65",  # ᾥ -> ὥ
        "\u1fa1": "\u1fa0",  # ᾡ -> ᾠ (Swete OCR typo for ᾠδῆς)
    }
)


def sanitize_madlad_greek_target(text: str) -> str:
    """Replace rare Greek codepoints that collide with MADLAD's EOS token."""
    return " ".join(text.translate(_MADLAD_SAFE_GREEK_TABLE).split())


def format_coptic_for_madlad(
    unit: CopticUnit,
    *,
    mode: str,
    formatter: V2CopticFormatter,
    dialect: str = "sah",
    prefer_original_text: bool = False,
    drop_morph_view: bool = False,
) -> str:
    """Render one CopticUnit with MADLAD's native ``<2grc>`` & dialect prefix."""
    if mode == "r2":
        body = formatter.format_unit_structured(unit, group_sep="|")
    elif mode == "r3_dual_v2":
        raw_s = format_raw_bound_groups_from_unit(
            unit, prefer_original_text=prefer_original_text
        )
        if drop_morph_view:
            body = format_dual_coptic(raw_s, None)
        else:
            morph_s = formatter.format_unit_structured(unit, group_sep="|")
            body = format_dual_coptic(raw_s, morph_s)
    elif mode == "r0":
        body = formatter.format_unit(unit)
    else:
        msg = f"unsupported MADLAD representation mode: {mode}"
        raise ValueError(msg)

    if not body.strip():
        return ""
    if dialect == "boh":
        return f"<2grc> [boh] {body}"
    return f"<2grc> {body}"


def _copy_stochastic_bf16_(
    target_bf16: torch.Tensor, source_fp32: torch.Tensor
) -> None:
    """Unbiased stochastic rounding from fp32 -> bf16 in-place (zero extra RAM)."""
    rand_bits = torch.randint(
        0,
        1 << 16,
        size=source_fp32.shape,
        device=source_fp32.device,
        dtype=torch.int32,
    )
    src_i32 = source_fp32.view(torch.int32)
    rounded_i32 = (src_i32 + rand_bits) & (-65536)
    target_bf16.copy_(rounded_i32.view(torch.float32).to(torch.bfloat16))


class _BatchEncodingLike(Protocol):
    """Minimal duck-typed interface for HuggingFace BatchEncoding."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor

    def to(self, device: torch.device) -> _BatchEncodingLike: ...


class _EncodeTokenizerLike(Protocol):
    """Minimal interface needed to scan target IDs for UNK/EOS collisions."""

    @property
    def eos_token_id(self) -> int | None: ...
    @property
    def unk_token_id(self) -> int | None: ...

    def encode(self, text: str, /, *, add_special_tokens: bool = ...) -> list[int]: ...


class _TokenizerLike(_EncodeTokenizerLike, Protocol):
    """Minimal duck-typed interface satisfied by HuggingFace T5Tokenizer."""

    @property
    def pad_token_id(self) -> int | None: ...

    def decode(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        skip_special_tokens: bool = ...,
    ) -> str: ...
    def batch_decode(
        self, sequences: torch.Tensor, *, skip_special_tokens: bool = ...
    ) -> list[str]: ...
    def save_pretrained(self, save_directory: Path | str) -> object: ...
    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool = ...,
        pad_to_multiple_of: int | None = ...,
        truncation: bool = ...,
        max_length: int = ...,
        return_tensors: str = ...,
    ) -> _BatchEncodingLike: ...


class _Seq2SeqConfigLike(Protocol):
    """Minimal duck-typed interface for HuggingFace T5Config."""

    use_cache: bool
    tie_word_embeddings: bool


class _Seq2SeqOutputLike(Protocol):
    """Minimal duck-typed interface for HuggingFace Seq2SeqLMOutput."""

    logits: torch.Tensor


class _Seq2SeqModelLike(Protocol):
    """Minimal duck-typed interface for HuggingFace T5ForConditionalGeneration."""

    config: _Seq2SeqConfigLike

    def to(self, device: torch.device | str) -> _Seq2SeqModelLike: ...
    def eval(self) -> _Seq2SeqModelLike: ...
    def train(self, mode: bool = ...) -> _Seq2SeqModelLike: ...
    def state_dict(self) -> dict[str, torch.Tensor]: ...
    def parameters(self) -> Iterable[torch.nn.Parameter]: ...
    def named_parameters(self) -> Iterable[tuple[str, torch.nn.Parameter]]: ...
    def gradient_checkpointing_enable(self) -> None: ...
    def _shift_right(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def save_pretrained(
        self,
        save_directory: Path | str,
        *,
        state_dict: dict[str, torch.Tensor] | None = ...,
        safe_serialization: bool = ...,
    ) -> None: ...
    def generate(self, **kwargs: object) -> torch.Tensor: ...
    def __call__(self, **kwargs: object) -> _Seq2SeqOutputLike: ...


class StochasticBF16Adafactor(torch.optim.Optimizer):
    """Memory-minimal Adafactor with fp32 factored moments & bf16 stochastic rounding.

    Keeps weights and gradients in bf16 (~11.5 GB total for 2.94B MADLAD-400)
    while computing exact fp32 RMS-scaled updates and stochastically rounding
    back to bf16 so small LR updates (down to 1e-5) never stagnate from
    round-to-nearest underflow.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 2e-4,
        eps: tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {
            "lr": lr,
            "eps": eps,
            "clip_threshold": clip_threshold,
            "decay_rate": decay_rate,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @staticmethod
    def _rms(t: torch.Tensor) -> torch.Tensor:
        return t.norm(2) / (t.numel() ** 0.5)

    @torch.no_grad()
    def step(  # ty: ignore[incompatible-method-override]
        self, closure: Callable[[], float] | None = None
    ) -> None:
        if closure is not None:
            with torch.enable_grad():
                closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            eps1, _eps2 = group["eps"]
            clip_thr = float(group["clip_threshold"])
            decay_rate = float(group["decay_rate"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if not torch.isfinite(grad).all():
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if grad.ndim >= 2:
                        state["exp_avg_sq_row"] = torch.zeros(
                            grad.shape[:-1], dtype=torch.float32, device=p.device
                        )
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad.shape[:-2] + grad.shape[-1:],
                            dtype=torch.float32,
                            device=p.device,
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(
                            grad, dtype=torch.float32
                        )

                state["step"] += 1
                beta2t = 1.0 - math.pow(state["step"], decay_rate)

                update = grad.pow(2).add_(eps1)
                if grad.ndim >= 2:
                    exp_r = state["exp_avg_sq_row"]
                    exp_c = state["exp_avg_sq_col"]
                    exp_r.mul_(beta2t).add_(update.mean(dim=-1), alpha=1.0 - beta2t)
                    exp_c.mul_(beta2t).add_(update.mean(dim=-2), alpha=1.0 - beta2t)
                    r_factor = (
                        (exp_r / exp_r.mean(dim=-1, keepdim=True).clamp(min=1e-30))
                        .rsqrt_()
                        .unsqueeze(-1)
                    )
                    c_factor = exp_c.unsqueeze(-2).rsqrt()
                    update = grad * r_factor * c_factor
                else:
                    exp_v = state["exp_avg_sq"]
                    exp_v.mul_(beta2t).add_(update, alpha=1.0 - beta2t)
                    update = grad * exp_v.rsqrt()

                rms_u = self._rms(update)
                update.div_((rms_u / clip_thr).clamp(min=1.0))

                p_fp32 = p.float()
                if wd > 0.0:
                    p_fp32.mul_(1.0 - lr * wd)
                p_fp32.add_(update, alpha=-lr)

                if p.dtype == torch.bfloat16:
                    _copy_stochastic_bf16_(p, p_fp32)
                else:
                    p.copy_(p_fp32)


def build_length_grouped_batches(
    rows: Sequence[Mapping[str, str]],
    batch_size: int,
    rng: random.Random,
    megabatch_mult: int = 64,
) -> list[list[dict[str, str]]]:
    """Shuffle globally, length-sort inside megabatches, then shuffle batches."""
    shuffled = [dict(r) for r in rows]
    rng.shuffle(shuffled)
    mega_size = batch_size * megabatch_mult
    batches: list[list[dict[str, str]]] = []
    for i in range(0, len(shuffled), mega_size):
        chunk = shuffled[i : i + mega_size]
        chunk.sort(key=lambda r: len(r["src"]) + len(r["tgt"]))
        for j in range(0, len(chunk), batch_size):
            b = chunk[j : j + batch_size]
            if len(b) == batch_size:
                batches.append(b)
    rng.shuffle(batches)
    return batches


def cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup + cosine learning-rate schedule."""
    if step < warmup_steps:
        return peak_lr * max(0.05, float(step + 1) / max(1, warmup_steps))
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _filter_clean_ot_pairs(
    raw_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    blind_policy: BlindExclusionPolicy,
) -> list[tuple[CopticUnit, GreekUnit]]:
    """Strict OT alignment-confidence & OCR filter (drops [0.70, 3.0] outliers)."""
    clean: list[tuple[CopticUnit, GreekUnit]] = []
    for cu, gu in raw_pairs:
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in cu.morphemes
            if m.pos != "PUNCT"
        ):
            continue
        g_txt = sanitize_madlad_greek_target(format_greek_natural_lower(gu))
        if (
            not g_txt
            or not is_clean_greek_sentence(g_txt, strict_v6=True)
            or has_greek_ocr_defect(g_txt)
        ):
            continue
        if blind_policy.should_exclude_coptic_unit(cu):
            continue
        if blind_policy.should_exclude_greek_text(g_txt, unit_id=gu.unit_id):
            continue
        n_gw = len(g_txt.split())
        n_cm = sum(1 for m in cu.morphemes if m.pos != "PUNCT")
        if n_gw >= 4 and (n_cm / max(n_gw, 1) < 0.70 or n_cm / max(n_gw, 1) > 3.0):
            continue
        clean.append((cu, gu))
    return clean


@dataclass(slots=True)
class MadladTrainConfig:
    """Reproducible training configuration for MADLAD-400-3B-MT."""

    init_from: str = MADLAD_3B_MODEL_ID
    mode: str = "r2"
    horner_jsonl: str = "data/experiments/v31_neural_analyzer/horner_nt_v3_ens.jsonl"
    epochs: float = 3.0
    batch_size: int = 8
    grad_accum: int = 4
    lr: float = 2.0e-4
    min_lr: float = 2.0e-5
    embed_lr_mult: float = 1.0
    warmup_updates: int = 200
    label_smoothing: float = 0.05
    max_src_len: int = 256
    max_tgt_len: int = 160
    morph_dropout_prob: float = 0.15
    sah_nt_repeat: int = 2
    eval_every: int = 450
    log_every: int = 25
    max_updates: int = 0
    seed: int = 42


@dataclass(slots=True)
class MadladDatasetBundle:
    """Strictly zero-leakage authentic parallel dataset bundle for MADLAD-3B."""

    epoch_rows: list[list[dict[str, str]]]
    valid_rows: list[dict[str, str]]
    formatter: V2CopticFormatter
    raw_horner_by_id: dict[str, str]
    horner_units_by_id: dict[str, CopticUnit]
    corpus_counts: dict[str, int]


def build_madlad_authentic_dataset(
    *,
    repo_root: Path,
    horner_jsonl: Path,
    mode: str = "r2",
    num_epochs: int = 3,
    sah_nt_repeat: int = 2,
    morph_dropout_prob: float = 0.15,
    seed: int = 42,
) -> MadladDatasetBundle:
    """Build strictly zero-leakage authentic parallel dataset (zero synthetic data)."""
    dl = repo_root / "data" / "downloads"
    policy = resolve_blind_exclusion_policy(
        repo_root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    split = load_nt_split(resolve_nt_split_path(repo_root))
    nt_train_ids = clean_nt_train_ids(split)
    nt_hold_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    nt_dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    assert not (nt_train_ids & nt_hold_ids)
    assert not (nt_train_ids & nt_dev_ids)

    inv = harvest_koine_loan_inventory(repo_root=repo_root, blind_policy=policy)
    raw_horner_pairs = pair_horner_morphgnt(
        sword_root=dl / "sword", morphgnt_dir=dl / "morphgnt-sblgnt"
    )
    raw_horner_by_id = {c.unit_id: c.original_text for c, _ in raw_horner_pairs}
    horner_by_id = load_resegmented_horner_nt(horner_jsonl)
    mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")

    ot_raw = load_ot_swete_pairs(
        tt_zip=dl / "sahidic-ot" / "sahidic.ot_TT.zip",
        swete_dir=dl / "lxx-swete",
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=policy,
    )
    ot_clean = _filter_clean_ot_pairs(ot_raw, policy)
    rng = random.Random(seed)
    rng.shuffle(ot_clean)
    ot_dev_units = ot_clean[:150]
    ot_train_units = ot_clean[150:]
    ot_dev_keys = {(c.book, c.chapter, c.verse) for c, _ in ot_dev_units}

    nt_train_units: list[tuple[CopticUnit, GreekUnit]] = []
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    hydrated_horner: dict[str, CopticUnit] = {}
    for uid in sorted(horner_by_id):
        cu = horner_by_id[uid]
        if uid in raw_horner_by_id:
            cu = cu.model_copy(update={"original_text": raw_horner_by_id[uid]})
        hydrated_horner[uid] = cu
        gu = mg.get(uid)
        if gu is None:
            continue
        if uid in nt_train_ids:
            assert_clean_training_unit(
                uid, source_id="copsahhorner", blind_policy=policy
            )
            nt_train_units.append((cu, gu))
        elif uid in nt_dev_ids:
            nt_dev_units.append((cu, gu))

    boh_nt_raw = load_bohairic_nt_pairs(
        dl / "bohairic-bible" / "bohairic.nt_TT.zip",
        mg,
        allowed_nt_ids=nt_train_ids,
        blind_policy=policy,
    )
    for cu, _ in boh_nt_raw:
        nt_uid = cu.unit_id.removeprefix("boh.nt.")
        if nt_uid in nt_hold_ids or nt_uid in nt_dev_ids:
            msg = f"Bohairic NT cross-dialect leakage detected: {cu.unit_id}"
            raise AssertionError(msg)

    boh_ot_raw = load_bohairic_ot_pairs(
        dl / "bohairic-bible" / "bohairic.ot_TT.zip",
        dl / "lxx-swete",
        blind_policy=policy,
        excluded_ot_keys=ot_dev_keys,
    )
    boh_ot_clean = _filter_clean_ot_pairs(boh_ot_raw, policy)

    formatter = V2CopticFormatter.fit(
        [c for c, _ in nt_train_units] + [c for c, _ in ot_train_units],
        greek_verb_stems=inv.coptic_verb_stems,
        use_pos_tags=False,
    )

    def _encode_pair(
        cu: CopticUnit,
        gu: GreekUnit,
        *,
        domain: str,
        dialect: str,
        prefer_orig: bool,
        drop_morph: bool,
    ) -> dict[str, str] | None:
        src = format_coptic_for_madlad(
            cu,
            mode=mode,
            formatter=formatter,
            dialect=dialect,
            prefer_original_text=prefer_orig,
            drop_morph_view=drop_morph,
        )
        tgt = sanitize_madlad_greek_target(format_greek_natural_lower(gu))
        if not src or not tgt or not is_clean_greek_sentence(tgt, strict_v6=True):
            return None
        return {"unit_id": cu.unit_id, "domain": domain, "src": src, "tgt": tgt}

    epoch_rows: list[list[dict[str, str]]] = []
    for ep in range(max(1, num_epochs)):
        ep_rng = random.Random(seed + 1009 * ep)
        rows: list[dict[str, str]] = []
        for _ in range(sah_nt_repeat):
            for cu, gu in nt_train_units:
                drop_m = mode == "r3_dual_v2" and ep_rng.random() < morph_dropout_prob
                r = _encode_pair(
                    cu,
                    gu,
                    domain="sah_nt",
                    dialect="sah",
                    prefer_orig=True,
                    drop_morph=drop_m,
                )
                if r is not None:
                    rows.append(r)
        for cu, gu in ot_train_units:
            drop_m = mode == "r3_dual_v2" and ep_rng.random() < morph_dropout_prob
            r = _encode_pair(
                cu,
                gu,
                domain="sah_ot",
                dialect="sah",
                prefer_orig=False,
                drop_morph=drop_m,
            )
            if r is not None:
                rows.append(r)
        for cu, gu in boh_nt_raw:
            drop_m = mode == "r3_dual_v2" and ep_rng.random() < morph_dropout_prob
            r = _encode_pair(
                cu,
                gu,
                domain="boh_nt",
                dialect="boh",
                prefer_orig=False,
                drop_morph=drop_m,
            )
            if r is not None:
                rows.append(r)
        for cu, gu in boh_ot_clean:
            drop_m = mode == "r3_dual_v2" and ep_rng.random() < morph_dropout_prob
            r = _encode_pair(
                cu,
                gu,
                domain="boh_ot",
                dialect="boh",
                prefer_orig=False,
                drop_morph=drop_m,
            )
            if r is not None:
                rows.append(r)
        epoch_rows.append(rows)

    valid_rows: list[dict[str, str]] = []
    for cu, gu in nt_dev_units:
        r = _encode_pair(
            cu,
            gu,
            domain="nt_dev",
            dialect="sah",
            prefer_orig=True,
            drop_morph=False,
        )
        if r is not None:
            valid_rows.append(r)
    for cu, gu in ot_dev_units:
        r = _encode_pair(
            cu,
            gu,
            domain="ot_dev",
            dialect="sah",
            prefer_orig=False,
            drop_morph=False,
        )
        if r is not None:
            valid_rows.append(r)

    return MadladDatasetBundle(
        epoch_rows=epoch_rows,
        valid_rows=valid_rows,
        formatter=formatter,
        raw_horner_by_id=raw_horner_by_id,
        horner_units_by_id=hydrated_horner,
        corpus_counts={
            "sah_nt": len(nt_train_units),
            "sah_ot": len(ot_train_units),
            "boh_nt": len(boh_nt_raw),
            "boh_ot": len(boh_ot_clean),
            "nt_dev": len(nt_dev_units),
            "ot_dev": len(ot_dev_units),
            "ep_rows": len(epoch_rows[0]) if epoch_rows else 0,
        },
    )


def _import_transformers() -> ModuleType:
    """Lazy import of optional HuggingFace transformers library."""
    return importlib.import_module("transformers")


def verify_tokenizer_targets_clean(
    tok: _EncodeTokenizerLike, rows: Sequence[Mapping[str, str]]
) -> None:
    """Fail closed if any target encodes unk_token_id or mid-string eos_token_id."""
    bad: list[tuple[str, str]] = []
    unk_id = tok.unk_token_id
    eos_id = tok.eos_token_id
    for r in rows:
        ids = tok.encode(r["tgt"], add_special_tokens=False)
        if (unk_id is not None and unk_id in ids) or (
            eos_id is not None and eos_id in ids
        ):
            bad.append((r.get("unit_id", "?"), r["tgt"][:80]))
            if len(bad) >= 5:
                break
    if bad:
        msg = f"MADLAD target tokenizer collision (UNK/EOS in target): {bad}"
        raise ValueError(msg)


DevScorerFn = Callable[[list[str], list[str]], tuple[float, float]]


@torch.no_grad()
def evaluate_madlad_dev(
    model: _Seq2SeqModelLike,
    tok: _TokenizerLike,
    valid_rows: Sequence[Mapping[str, str]],
    device: torch.device,
    *,
    max_src_len: int = 256,
    max_tgt_len: int = 160,
    val_bs: int = 8,
    dev_scorer: DevScorerFn | None = None,
) -> dict[str, object]:
    """Compute sealed NT_DEV + OT_DEV loss and optional chrF++/BLEU-4."""
    model.eval()
    model.config.use_cache = True
    tot_nll = 0.0
    tot_toks = 0
    for i in range(0, len(valid_rows), val_bs):
        batch = valid_rows[i : i + val_bs]
        enc = tok(
            [r["src"] for r in batch],
            padding=True,
            pad_to_multiple_of=16,
            truncation=True,
            max_length=max_src_len,
            return_tensors="pt",
        ).to(device)
        lab = tok(
            [r["tgt"] for r in batch],
            padding=True,
            pad_to_multiple_of=16,
            truncation=True,
            max_length=max_tgt_len,
            return_tensors="pt",
        ).input_ids.to(device)
        lab[lab == tok.pad_token_id] = -100
        dec_inp = model._shift_right(lab)
        out = model(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            decoder_input_ids=dec_inp,
        )
        logits = out.logits
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            lab.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        tot_nll += float(nll.item())
        tot_toks += int((lab != -100).sum().item())
    val_loss = tot_nll / max(1, tot_toks)

    nt_dev_rows = [r for r in valid_rows if r.get("domain") == "nt_dev"]
    ot_dev_rows = [r for r in valid_rows if r.get("domain") == "ot_dev"][:30]

    def _greedy(
        sub_rows: Sequence[Mapping[str, str]],
    ) -> tuple[float, float, list[str]]:
        refs = [normalize_greek_target(r["tgt"]) for r in sub_rows]
        hyps: list[str] = []
        for i in range(0, len(sub_rows), val_bs):
            batch = sub_rows[i : i + val_bs]
            enc = tok(
                [r["src"] for r in batch],
                padding=True,
                pad_to_multiple_of=16,
                truncation=True,
                max_length=max_src_len,
                return_tensors="pt",
            ).to(device)
            gen_ids = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=128,
                num_beams=1,
                do_sample=False,
            )
            for g in tok.batch_decode(gen_ids, skip_special_tokens=True):
                hyps.append(normalize_greek_target(g))
        if hyps and dev_scorer is not None:
            chrf, bleu = dev_scorer(refs, hyps)
        else:
            chrf, bleu = 0.0, 0.0
        return float(chrf), float(bleu), hyps

    nt_chrf, nt_bleu, nt_hyps = _greedy(nt_dev_rows)
    ot_chrf, ot_bleu, _ = _greedy(ot_dev_rows)

    model.config.use_cache = False
    model.train()
    return {
        "val_loss": round(val_loss, 4),
        "val_ppl": round(math.exp(min(20.0, val_loss)), 3),
        "nt_dev_chrf": round(nt_chrf, 4),
        "nt_dev_bleu": round(nt_bleu, 4),
        "ot_dev30_chrf": round(ot_chrf, 4),
        "ot_dev30_bleu": round(ot_bleu, 4),
        "sample_0": nt_hyps[0] if len(nt_hyps) > 0 else "",
        "sample_1": nt_hyps[1] if len(nt_hyps) > 1 else "",
    }


def save_bf16_checkpoint(
    model: _Seq2SeqModelLike, tok: _TokenizerLike, out_dir: Path
) -> None:
    """Save MADLAD-400-3B-MT weights cleanly in bf16 safetensors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.tie_word_embeddings = False
    state_bf16 = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu")
        for k, v in model.state_dict().items()
    }
    model.save_pretrained(out_dir, state_dict=state_bf16, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del state_bf16
    gc.collect()


def train_madlad_seq2seq(
    *,
    bundle: MadladDatasetBundle,
    cfg: MadladTrainConfig,
    out_dir: Path,
    device_str: str = "mps",
    dev_scorer: DevScorerFn | None = None,
) -> dict[str, object]:
    """Train MADLAD-400-3B-MT full bf16 with StochasticBF16Adafactor."""
    t0 = time.perf_counter()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(device_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle.formatter.save_json(out_dir / "coptic_formatter.json")
    (out_dir / "train_config.json").write_text(
        json.dumps(
            {"config": asdict(cfg), "corpus_counts": bundle.corpus_counts},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    tf = _import_transformers()
    tok = cast(
        _TokenizerLike,
        tf.AutoTokenizer.from_pretrained(cfg.init_from, local_files_only=True),
    )
    verify_tokenizer_targets_clean(tok, bundle.epoch_rows[0])
    verify_tokenizer_targets_clean(tok, bundle.valid_rows)
    print(
        f"[madlad] Pre-flight verified: 0 UNK/EOS target collisions | "
        f"counts={bundle.corpus_counts}",
        flush=True,
    )

    model = cast(
        _Seq2SeqModelLike,
        tf.AutoModelForSeq2SeqLM.from_pretrained(
            cfg.init_from, dtype=torch.bfloat16, local_files_only=True
        ),
    )
    model.config.tie_word_embeddings = False
    model.config.use_cache = False
    model.to(device)
    model.gradient_checkpointing_enable()
    model.train()

    embed_params = []
    body_params = []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if (
            "shared.weight" in name
            or "embed_tokens.weight" in name
            or "lm_head.weight" in name
        ):
            embed_params.append(p)
        else:
            body_params.append(p)
    param_groups: list[dict[str, object]] = [
        {"params": body_params, "lr": cfg.lr, "lr_mult": 1.0},
        {
            "params": embed_params,
            "lr": cfg.lr * cfg.embed_lr_mult,
            "lr_mult": cfg.embed_lr_mult,
        },
    ]
    opt = StochasticBF16Adafactor(
        param_groups, lr=cfg.lr, clip_threshold=1.0, weight_decay=0.0
    )

    rng = random.Random(cfg.seed)
    micro_batches: list[list[dict[str, str]]] = []
    full_epochs = int(cfg.epochs)
    frac_epoch = cfg.epochs - full_epochs
    for ep_idx in range(full_epochs):
        ds_ep = bundle.epoch_rows[ep_idx % len(bundle.epoch_rows)]
        micro_batches.extend(build_length_grouped_batches(ds_ep, cfg.batch_size, rng))
    if frac_epoch > 1e-6:
        ds_ep = bundle.epoch_rows[full_epochs % len(bundle.epoch_rows)]
        extra = build_length_grouped_batches(ds_ep, cfg.batch_size, rng)
        micro_batches.extend(extra[: int(len(extra) * frac_epoch)])

    total_updates = len(micro_batches) // cfg.grad_accum
    if cfg.max_updates > 0:
        total_updates = min(total_updates, cfg.max_updates)
    warmup = min(cfg.warmup_updates, max(1, total_updates // 10))
    print(
        f"[madlad] init={cfg.init_from} mode={cfg.mode} device={device} "
        f"loaded={time.perf_counter() - t0:.1f}s total_updates={total_updates} "
        f"warmup={warmup} eff_bs={cfg.batch_size * cfg.grad_accum}",
        flush=True,
    )

    is_local = Path(cfg.init_from).exists()
    v0 = evaluate_madlad_dev(
        model,
        tok,
        bundle.valid_rows,
        device,
        max_src_len=cfg.max_src_len,
        max_tgt_len=cfg.max_tgt_len,
        dev_scorer=dev_scorer,
    )
    best_val_loss = float(cast(float, v0["val_loss"])) if is_local else float("inf")
    best_dev_chrf = (
        0.5
        * (
            float(cast(float, v0["nt_dev_chrf"]))
            + float(cast(float, v0["ot_dev30_chrf"]))
        )
        if is_local
        else -1.0
    )
    history: list[dict[str, object]] = [{"update": 0, **v0}]
    print(
        f"  [VALID] upd=    0 val_loss={v0['val_loss']:.4f} ppl={v0['val_ppl']:.2f} "
        f"nt_chrF++={v0['nt_dev_chrf']:.4f} ot_chrF++={v0['ot_dev30_chrf']:.4f}",
        flush=True,
    )
    if device.type == "mps":
        torch.mps.empty_cache()

    running_loss = 0.0
    running_n = 0
    ex_since_log = 0
    t_log = time.perf_counter()

    for upd in range(1, total_updates + 1):
        lr_now = cosine_lr(upd - 1, total_updates, warmup, cfg.lr, cfg.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

        opt.zero_grad(set_to_none=True)
        upd_loss = 0.0
        base_idx = (upd - 1) * cfg.grad_accum
        for ga in range(cfg.grad_accum):
            batch = micro_batches[base_idx + ga]
            enc = tok(
                [r["src"] for r in batch],
                padding=True,
                pad_to_multiple_of=16,
                truncation=True,
                max_length=cfg.max_src_len,
                return_tensors="pt",
            ).to(device)
            lab = tok(
                [r["tgt"] for r in batch],
                padding=True,
                pad_to_multiple_of=16,
                truncation=True,
                max_length=cfg.max_tgt_len,
                return_tensors="pt",
            ).input_ids.to(device)
            lab[lab == tok.pad_token_id] = -100
            dec_inp = model._shift_right(lab)
            out = model(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                decoder_input_ids=dec_inp,
            )
            logits = out.logits
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                lab.reshape(-1),
                ignore_index=-100,
                label_smoothing=cfg.label_smoothing,
            )
            (loss / cfg.grad_accum).backward()
            upd_loss += float(loss.item()) / cfg.grad_accum
            ex_since_log += len(batch)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += upd_loss
        running_n += 1

        if device.type == "mps" and (
            upd % 10 == 0 or (torch.mps.driver_allocated_memory() / 1024**3) > 26.0
        ):
            torch.mps.empty_cache()

        if upd % cfg.log_every == 0 or upd == total_updates:
            if device.type == "mps":
                torch.mps.synchronize()
                alloc_gb = torch.mps.current_allocated_memory() / 1024**3
                drv_gb = torch.mps.driver_allocated_memory() / 1024**3
                mem_s = f" alloc={alloc_gb:.1f}GB drv={drv_gb:.1f}GB"
            else:
                mem_s = ""
            dt = max(1e-6, time.perf_counter() - t_log)
            eta_h = ((total_updates - upd) * (dt / max(1, running_n))) / 3600.0
            print(
                f"  [train] upd={upd:5d}/{total_updates} "
                f"loss={running_loss / running_n:.4f} lr={lr_now:.2e} "
                f"ex/s={ex_since_log / dt:.2f}{mem_s} ETA={eta_h:.2f}h",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0
            ex_since_log = 0
            t_log = time.perf_counter()

        if upd % cfg.eval_every == 0 or upd == total_updates:
            vt0 = time.perf_counter()
            vm = evaluate_madlad_dev(
                model,
                tok,
                bundle.valid_rows,
                device,
                max_src_len=cfg.max_src_len,
                max_tgt_len=cfg.max_tgt_len,
                dev_scorer=dev_scorer,
            )
            vm_loss = float(cast(float, vm["val_loss"]))
            vm_nt_chrf = float(cast(float, vm["nt_dev_chrf"]))
            vm_ot_chrf = float(cast(float, vm["ot_dev30_chrf"]))
            is_best = vm_loss < best_val_loss
            dev_chrf = 0.5 * (vm_nt_chrf + vm_ot_chrf)
            is_best_chrf = dev_chrf > best_dev_chrf
            if is_best:
                best_val_loss = vm_loss
                save_bf16_checkpoint(model, tok, out_dir / "best")
            if is_best_chrf:
                best_dev_chrf = dev_chrf
                save_bf16_checkpoint(model, tok, out_dir / "best_chrf")
            history.append(
                {"update": upd, "best": is_best, "best_chrf": is_best_chrf, **vm}
            )
            (out_dir / "val_history.json").write_text(
                json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tags = " ".join(
                t for t, fl in [("*BEST*", is_best), ("*CHRF*", is_best_chrf)] if fl
            )
            print(
                f"  [VALID] upd={upd:5d} val_loss={vm['val_loss']:.4f} "
                f"ppl={vm['val_ppl']:.2f} nt_chrF++={vm['nt_dev_chrf']:.4f} "
                f"nt_BLEU={vm['nt_dev_bleu']:.4f} ot_chrF++={vm['ot_dev30_chrf']:.4f} "
                f"({time.perf_counter() - vt0:.1f}s) {tags}",
                flush=True,
            )
            print(f"    sample_0 -> {vm['sample_0']}", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()

    elapsed_h = round((time.perf_counter() - t0) / 3600.0, 3)
    return {
        "best_val_loss": best_val_loss,
        "best_dev_chrf": round(best_dev_chrf, 4),
        "total_updates": total_updates,
        "elapsed_hours": elapsed_h,
    }


def _should_use_original_raw_text(
    unit: CopticUnit,
    *,
    is_horner: bool,
    raw_groups: Sequence[str],
    unique_group_seqs: Sequence[int],
) -> bool:
    """Return True when ``unit.original_text`` holds genuine raw bound groups.

    Uses raw manuscript bound groups for Horner NT, Acts of Pilate, Scriptorium
    OT, Thomas, and any newly ingested Coptic manuscript so ``<RAW>`` in
    ``r3_dual_v2`` can recover words dropped or mangled by an upstream segmenter,
    while keeping morpheme-spaced synthetic probes (``original_text ==
    normalized_text``) reconstructed cleanly via ``group_seq``.
    """
    if is_horner:
        return True
    orig_s = unit.original_text.strip()
    if not orig_s or not raw_groups:
        return False
    if orig_s == unit.normalized_text.strip() and len(raw_groups) > len(
        unique_group_seqs
    ):
        return False
    return len(raw_groups) <= len(unique_group_seqs) + 2


def _slice_clause_original_text(
    clause_morphs: Sequence[CopticMorpheme],
    *,
    raw_groups: Sequence[str],
    unique_group_seqs: Sequence[int],
) -> tuple[str, bool]:
    """Slice exact raw bound groups aligned to a clause's ``group_seq`` span."""
    if not raw_groups or len(raw_groups) != len(unique_group_seqs):
        return "", False
    gseq_to_idx = {gs: idx for idx, gs in enumerate(unique_group_seqs)}
    cl_gseqs: list[int] = []
    seen: set[int] = set()
    for m in clause_morphs:
        if m.pos != "PUNCT" and m.group_seq in gseq_to_idx and m.group_seq not in seen:
            seen.add(m.group_seq)
            cl_gseqs.append(m.group_seq)
    if not cl_gseqs:
        return "", False
    lo = gseq_to_idx[cl_gseqs[0]]
    hi = gseq_to_idx[cl_gseqs[-1]]
    return " ".join(raw_groups[lo : hi + 1]), True


class MadladDecoder:
    """Deterministic beam decoder wrapping a trained MADLAD-400-3B-MT checkpoint."""

    def __init__(
        self,
        *,
        model: _Seq2SeqModelLike,
        tokenizer: _TokenizerLike,
        formatter: V2CopticFormatter,
        inflector: GreekInflector,
        mode: str = "r2",
        raw_horner_by_id: dict[str, str] | None = None,
        drop_morph_at_infer: bool = False,
        device: str = "mps",
        beam_size: int = 4,
        max_src_len: int = 256,
        max_new_tokens: int = 160,
        length_penalty: float = 0.85,
        no_repeat_ngram_size: int = 6,
    ) -> None:
        self.model = model.to(device).eval()
        self.model.config.use_cache = True
        self.tok = tokenizer
        self.formatter = formatter
        self.inflector = inflector
        self.mode = mode
        self.raw_horner_by_id = raw_horner_by_id or {}
        self.drop_morph_at_infer = drop_morph_at_infer
        self.device = torch.device(device)
        self.beam_size = beam_size
        self.max_src_len = max_src_len
        self.max_new_tokens = max_new_tokens
        self.length_penalty = length_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size

    @classmethod
    def from_checkpoint(
        cls,
        *,
        checkpoint_dir: Path,
        formatter_path: Path,
        inflector: GreekInflector,
        mode: str = "r2",
        raw_horner_by_id: dict[str, str] | None = None,
        drop_morph_at_infer: bool = False,
        device: str = "mps",
        beam_size: int = 4,
        max_src_len: int = 256,
    ) -> MadladDecoder:
        tf = _import_transformers()
        tok = tf.AutoTokenizer.from_pretrained(
            str(checkpoint_dir), local_files_only=True
        )
        model = tf.AutoModelForSeq2SeqLM.from_pretrained(
            str(checkpoint_dir), dtype=torch.bfloat16, local_files_only=True
        )
        fmt = V2CopticFormatter.load_json(formatter_path)
        return cls(
            model=model,
            tokenizer=tok,
            formatter=fmt,
            inflector=inflector,
            mode=mode,
            raw_horner_by_id=raw_horner_by_id,
            drop_morph_at_infer=drop_morph_at_infer,
            device=device,
            beam_size=beam_size,
            max_src_len=max_src_len,
        )

    @torch.inference_mode()
    def _decode_src(self, src: str) -> str:
        if not src.strip():
            return ""
        enc = self.tok(
            [src],
            truncation=True,
            max_length=self.max_src_len,
            return_tensors="pt",
        ).to(self.device)
        gen = self.model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            num_beams=self.beam_size,
            max_new_tokens=self.max_new_tokens,
            length_penalty=self.length_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            early_stopping=True,
            do_sample=False,
        )
        raw = self.tok.decode(gen[0], skip_special_tokens=True)
        return normalize_greek_target(raw)

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        from zetodos_thomas.coptic.horner_norm import extract_horner_bound_groups

        is_horner = unit.unit_id in self.raw_horner_by_id
        work_unit = unit
        if is_horner and not unit.original_text.strip():
            work_unit = unit.model_copy(
                update={"original_text": self.raw_horner_by_id[unit.unit_id]}
            )
        raw_groups = (
            extract_horner_bound_groups(work_unit.original_text)
            if work_unit.original_text.strip()
            else []
        )
        unique_gseqs = sorted(
            {m.group_seq for m in work_unit.morphemes if m.pos != "PUNCT"}
        )
        use_orig_raw = _should_use_original_raw_text(
            work_unit,
            is_horner=is_horner,
            raw_groups=raw_groups,
            unique_group_seqs=unique_gseqs,
        )
        clauses = split_coptic_into_clauses(
            work_unit.morphemes,
            target_max_morphs=28,
            max_whole_morphs=48,
        )
        if len(clauses) <= 1:
            src = format_coptic_for_madlad(
                work_unit,
                mode=self.mode,
                formatter=self.formatter,
                dialect="sah",
                prefer_original_text=use_orig_raw,
                drop_morph_view=self.drop_morph_at_infer,
            )
            greek_txt = self._decode_src(src)
        else:
            parts: list[str] = []
            for cl in clauses:
                cl_orig, cl_pref_orig = (
                    _slice_clause_original_text(
                        cl,
                        raw_groups=raw_groups,
                        unique_group_seqs=unique_gseqs,
                    )
                    if use_orig_raw
                    else ("", False)
                )
                cl_unit = work_unit.model_copy(
                    update={"original_text": cl_orig, "morphemes": list(cl)}
                )
                src = format_coptic_for_madlad(
                    cl_unit,
                    mode=self.mode,
                    formatter=self.formatter,
                    dialect="sah",
                    prefer_original_text=cl_pref_orig,
                    drop_morph_view=self.drop_morph_at_infer,
                )
                parts.append(self._decode_src(src))
            greek_txt = " ".join(p for p in parts if p)

        words = [w for w in greek_txt.split() if w]
        n_m = max(len(work_unit.morphemes), 1)
        n_w = max(len(words), 1)
        toks: list[GeneratedToken] = []
        for i, w in enumerate(words):
            ana = self.inflector.analyze_surface(w)
            lem, mf = (
                (ana[0][0], ana[0][1]) if ana else (w, GreekMorphFeatures(pos="UNK"))
            )
            lo = int(i * n_m / n_w)
            hi = max(lo + 1, int((i + 1) * n_m / n_w))
            seqs = [
                work_unit.morphemes[k].seq
                for k in range(lo, min(hi, len(work_unit.morphemes)))
            ]
            toks.append(
                GeneratedToken(
                    seq=i,
                    surface=w,
                    lemma=lem,
                    morph=mf,
                    coptic_seqs=seqs or [0],
                )
            )
        return GeneratedUnit(
            unit_id=unit.unit_id,
            coptic_source_id=unit.unit_id,
            coptic_text=work_unit.normalized_text or work_unit.original_text,
            greek_text=greek_txt,
            tokens=toks,
        )
