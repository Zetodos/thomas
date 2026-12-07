# SPDX-License-Identifier: Apache-2.0
"""Fast exact fp16 kNN-MT datastore over frozen model-v5 decoder hidden states.

Zero-leakage guarantees:
  - Indexes ONLY clean NT train (canonical 7,782 verses; optional Synoptic-Thomas
    exclusion at build time AND O(1) masking at query time) and clean Sahidic OT
    x Swete LXX train matching ``model-v5`` provenance.
  - Calls ``assert_clean_training_unit(...)`` on every single indexed unit.
  - Explicitly refuses NT dev (51), NT holdout (41), Gospel of Thomas, P.Oxy.
    fragments, and every unit/Greek target in Wave 1B's ``blind_corpus.json``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import Tensor

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.holdouts import (
    SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
    BlindExclusionPolicy,
    HoldoutValidationError,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.corpus import (
    _ASCII_OCR_RE,
    _is_clean_greek_sentence,
    normalize_greek_for_model,
    normalize_greek_sentence_casing,
    normalize_greek_unit_target,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme

DOMAIN_NT = 0
DOMAIN_OT = 1

DEFAULT_BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")


def resolve_safe_torch_device(requested: str | torch.device = "auto") -> torch.device:
    """Resolve Torch device, probing MPS/CUDA with a tiny tensor before committing."""
    if isinstance(requested, torch.device):
        return requested
    req = str(requested).strip().lower()

    def _probe(dev_str: str) -> bool:
        try:
            a = torch.ones((2, 2), dtype=torch.float32, device=dev_str)
            b = torch.ones((2, 2), dtype=torch.float32, device=dev_str)
            out = (a @ b).cpu()
            return bool(out.shape == (2, 2) and float(out[0, 0].item()) == 2.0)
        except Exception:
            return False

    if req in {"auto", "mps"}:
        if torch.backends.mps.is_available() and _probe("mps"):
            return torch.device("mps")
        if req == "auto" and torch.cuda.is_available() and _probe("cuda"):
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "cuda":
        if torch.cuda.is_available() and _probe("cuda"):
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


def hash_unit_ids(unit_ids: Iterable[str]) -> str:
    """Deterministic SHA-256 digest matching ``holdouts._hash_unit_ids``."""
    payload = "\n".join(sorted(set(unit_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_blind_corpus_exclusions(
    blind_corpus_path: Path,
) -> tuple[set[str], set[str]]:
    """Load Wave 1B blind corpus unit IDs and bare Greek targets for exclusion."""
    if not blind_corpus_path.is_file():
        return set(), set()
    raw = json.loads(blind_corpus_path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    greek_bare: set[str] = set()
    for item in raw.get("items", []):
        uid = str(item.get("unit_id", "")).strip()
        if uid:
            ids.add(uid)
            ids.add(uid.lower())
        g_ref = str(item.get("greek_reference", "")).strip()
        if g_ref:
            b = strip_greek_to_bare(g_ref)
            if b:
                greek_bare.add(b)
    return ids, greek_bare


class DatastoreMetadata(BaseModel):
    """Serializable provenance and size metadata for a kNN-MT datastore."""

    schema_version: str = "1"
    model_id: str = "model-v5"
    anchor_checkpoint: str = "forward-0.safetensors"
    d_model: int = 384
    vocab_size: int = 8000
    total_keys: int = 0
    nt_keys: int = 0
    nt_synoptic_keys: int = 0
    ot_keys: int = 0
    nt_unit_count: int = 0
    nt_synoptic_unit_count: int = 0
    ot_unit_count: int = 0
    exclude_synoptic_at_build: bool = False
    nt_train_unit_ids_sha256: str = ""
    ot_train_unit_ids_sha256: str = ""
    v5_nt_provenance_match: bool = False
    v5_ot_provenance_match: bool = False
    verified_zero_overlap_dev: bool = False
    verified_zero_overlap_holdout: bool = False
    verified_zero_overlap_thomas: bool = False
    verified_zero_overlap_poxy: bool = False
    verified_zero_overlap_blind: bool = False
    blind_excluded_count: int = 0
    build_seconds: float = 0.0
    device: str = "cpu"


@dataclass(frozen=True)
class DatastoreSourceExample:
    """One validated training pair to be teacher-forced into datastore keys."""

    unit_id: str
    source_id: str
    domain_id: int
    domain_tag: str
    is_synoptic: bool
    morphemes: tuple[CopticMorpheme, ...]
    greek_target: str


@dataclass(frozen=True)
class KnnSearchResult:
    """Output of a batched exact top-K cosine similarity search."""

    probs: Tensor  # [B, vocab_size] float32 valid probability distribution
    max_cos: Tensor  # [B] float32 raw max cosine similarity (pre-domain-bonus)
    mean_top_cos: Tensor  # [B] float32 mean raw cosine similarity over top-K
    nt_neighbor_frac: Tensor  # [B] float32 fraction of top-K keys from NT (domain=0)


def validate_datastore_example(
    ex: DatastoreSourceExample,
    *,
    excluded_ids: Collection[str] = (),
    excluded_greek_bare: Collection[str] = (),
    blind_policy: BlindExclusionPolicy | None = None,
) -> None:
    """Enforce zero-leakage boundaries on one datastore candidate unit."""
    assert_clean_training_unit(
        ex.unit_id,
        source_id=ex.source_id,
        excluded_ids=excluded_ids,
        blind_policy=blind_policy,
    )
    uid_low = ex.unit_id.lower()
    if uid_low in excluded_ids:
        msg = f"Refusing excluded unit_id={ex.unit_id!r} in kNN datastore"
        raise HoldoutValidationError(msg)
    if excluded_greek_bare:
        g_bare = strip_greek_to_bare(ex.greek_target)
        if g_bare and g_bare in excluded_greek_bare:
            msg = (
                f"Refusing unit_id={ex.unit_id!r}: Greek target overlaps excluded/"
                "blind evaluation text"
            )
            raise HoldoutValidationError(msg)
    if blind_policy is not None and blind_policy.should_exclude_greek_text(
        ex.greek_target, unit_id=ex.unit_id
    ):
        msg = (
            f"Refusing unit_id={ex.unit_id!r}: Greek target overlaps locked "
            "blind evaluation exclusion policy"
        )
        raise HoldoutValidationError(msg)


class KnnDatastore:
    """In-memory exact fp16 key-value datastore supporting fast cosine top-K search."""

    def __init__(
        self,
        *,
        keys: Tensor,
        vals: Tensor,
        domains: Tensor,
        is_synoptic: Tensor,
        metadata: DatastoreMetadata,
    ) -> None:
        if keys.ndim != 2:
            msg = f"Expected keys shape [N, D], got {tuple(keys.shape)}"
            raise ValueError(msg)
        n_keys, d_model = keys.shape
        if vals.shape != (n_keys,):
            msg = f"Expected vals shape ({n_keys},), got {tuple(vals.shape)}"
            raise ValueError(msg)
        if domains.shape != (n_keys,):
            msg = f"Expected domains shape ({n_keys},), got {tuple(domains.shape)}"
            raise ValueError(msg)
        if is_synoptic.shape != (n_keys,):
            msg = (
                f"Expected is_synoptic shape ({n_keys},), "
                f"got {tuple(is_synoptic.shape)}"
            )
            raise ValueError(msg)

        # Ensure keys are strictly L2-normalized fp16 on CPU by default
        normed = F.normalize(keys.detach().float(), p=2, dim=-1).to(torch.float16)
        self.keys: Tensor = normed.contiguous()
        self.vals: Tensor = vals.detach().to(torch.int16).contiguous()
        self.domains: Tensor = domains.detach().to(torch.uint8).contiguous()
        self.is_synoptic: Tensor = is_synoptic.detach().to(torch.bool).contiguous()
        self.metadata: DatastoreMetadata = metadata.model_copy(
            update={
                "d_model": int(d_model),
                "total_keys": int(n_keys),
                "nt_keys": int(self.domains.eq(DOMAIN_NT).sum().item()),
                "nt_synoptic_keys": int(
                    (self.domains.eq(DOMAIN_NT) & self.is_synoptic).sum().item()
                ),
                "ot_keys": int(self.domains.eq(DOMAIN_OT).sum().item()),
            }
        )
        self.vocab_size: int = int(self.metadata.vocab_size)
        self.d_model: int = int(d_model)

        # Contiguous 3-block fast-path detection:
        #   [0 : n_nt_nonsyn)           -> NT, is_synoptic=False
        #   [n_nt_nonsyn : n_nt)        -> NT, is_synoptic=True
        #   [n_nt : N)                  -> OT, is_synoptic=False
        self._contiguous_blocks: bool = False
        self._n_nt_nonsyn: int = 0
        self._n_nt: int = 0
        self._detect_contiguous_blocks()

        # Lazily materialized search tensors on target compute device
        self._search_device: torch.device | None = None
        self._keys_compute: Tensor | None = None
        self._vals_compute: Tensor | None = None
        self._domains_compute: Tensor | None = None
        self._syn_compute: Tensor | None = None

    def _detect_contiguous_blocks(self) -> None:
        n_total = int(self.keys.size(0))
        if n_total == 0:
            self._contiguous_blocks = True
            self._n_nt_nonsyn = 0
            self._n_nt = 0
            return
        n_nt = int(self.domains.eq(DOMAIN_NT).sum().item())
        n_nt_nonsyn = int(
            (self.domains.eq(DOMAIN_NT) & (~self.is_synoptic)).sum().item()
        )
        ok_b0 = bool(
            (self.domains[:n_nt_nonsyn].eq(DOMAIN_NT).all().item())
            and ((~self.is_synoptic[:n_nt_nonsyn]).all().item())
        )
        ok_b1 = bool(
            (self.domains[n_nt_nonsyn:n_nt].eq(DOMAIN_NT).all().item())
            and (self.is_synoptic[n_nt_nonsyn:n_nt].all().item())
        )
        ok_b2 = bool(
            (self.domains[n_nt:].eq(DOMAIN_OT).all().item())
            and ((~self.is_synoptic[n_nt:]).all().item())
        )
        if ok_b0 and ok_b1 and ok_b2:
            self._contiguous_blocks = True
            self._n_nt_nonsyn = n_nt_nonsyn
            self._n_nt = n_nt
        else:
            self._contiguous_blocks = False

    def __len__(self) -> int:
        return int(self.keys.size(0))

    def prepare_search_device(self, device: torch.device | str) -> None:
        """Materialize optimal compute-precision key matrix on ``device``."""
        dev = resolve_safe_torch_device(device)
        if self._search_device == dev and self._keys_compute is not None:
            return
        # On CPU, fp32 BLAS/Accelerate GEMM is ~3x faster than casting fp16 per step;
        # on MPS/CUDA, native fp16 GEMM is fastest and halves memory bandwidth.
        compute_dtype = torch.float16 if dev.type in {"mps", "cuda"} else torch.float32
        self._keys_compute = self.keys.to(device=dev, dtype=compute_dtype).contiguous()
        self._vals_compute = self.vals.to(device=dev)
        self._domains_compute = self.domains.to(device=dev)
        self._syn_compute = self.is_synoptic.to(device=dev)
        self._search_device = dev

    @torch.no_grad()
    def search(
        self,
        queries: Tensor,
        *,
        k: int = 16,
        temperature: float = 0.05,
        domain_bonus_nt: float = 0.0,
        exclude_synoptic: bool = False,
        nt_only: bool = False,
        query_chunk_size: int = 128,
    ) -> KnnSearchResult:
        """Exact batched cosine top-K search returning ``P_kNN(y_t | h_t)``."""
        if k <= 0:
            msg = f"k must be positive, got {k}"
            raise ValueError(msg)
        if temperature <= 0.0:
            msg = f"temperature must be positive, got {temperature}"
            raise ValueError(msg)
        if len(self) == 0:
            msg = "Cannot search an empty KnnDatastore"
            raise ValueError(msg)

        squeeze_out = False
        if queries.ndim == 1:
            q_in = queries.unsqueeze(0)
            squeeze_out = True
        elif queries.ndim == 2:
            q_in = queries
        else:
            msg = f"Expected queries shape [B, D] or [D], got {tuple(queries.shape)}"
            raise ValueError(msg)

        if int(q_in.size(-1)) != self.d_model:
            msg = (
                f"Query dimension {q_in.size(-1)} does not match "
                f"datastore d_model={self.d_model}"
            )
            raise ValueError(msg)

        orig_device = q_in.device
        if self._search_device is None:
            self.prepare_search_device(orig_device)
        assert self._search_device is not None
        assert self._keys_compute is not None
        assert self._vals_compute is not None
        assert self._domains_compute is not None
        assert self._syn_compute is not None
        dev = self._search_device

        # Choose active slice (fast contiguous zero-copy path vs general mask)
        mask_syn_range: tuple[int, int] | None = None
        nt_bonus_end: int | None = None
        general_invalid_mask: Tensor | None = None
        general_nt_mask: Tensor | None = None

        if self._contiguous_blocks:
            if nt_only:
                end_idx = self._n_nt_nonsyn if exclude_synoptic else self._n_nt
                if end_idx <= 0:
                    msg = (
                        "No active NT keys available "
                        f"(exclude_synoptic={exclude_synoptic})"
                    )
                    raise ValueError(msg)
                k_act = self._keys_compute[:end_idx]
                v_act = self._vals_compute[:end_idx]
                d_act = self._domains_compute[:end_idx]
                valid_count = end_idx
            else:
                k_act = self._keys_compute
                v_act = self._vals_compute
                d_act = self._domains_compute
                if exclude_synoptic and self._n_nt > self._n_nt_nonsyn:
                    mask_syn_range = (self._n_nt_nonsyn, self._n_nt)
                    valid_count = int(k_act.size(0)) - (self._n_nt - self._n_nt_nonsyn)
                else:
                    valid_count = int(k_act.size(0))
                if valid_count <= 0:
                    msg = (
                        "No active datastore keys available "
                        f"(exclude_synoptic={exclude_synoptic})"
                    )
                    raise ValueError(msg)
                if domain_bonus_nt != 0.0 and self._n_nt > 0:
                    nt_bonus_end = self._n_nt
        else:
            k_act = self._keys_compute
            v_act = self._vals_compute
            d_act = self._domains_compute
            valid_mask = torch.ones(len(self), dtype=torch.bool, device=dev)
            if nt_only:
                valid_mask = valid_mask & d_act.eq(DOMAIN_NT)
            if exclude_synoptic:
                valid_mask = valid_mask & (~self._syn_compute)
            valid_count = int(valid_mask.sum().item())
            if valid_count <= 0:
                msg = (
                    "No active datastore keys available "
                    f"(nt_only={nt_only}, exclude_synoptic={exclude_synoptic})"
                )
                raise ValueError(msg)
            if valid_count < len(self):
                general_invalid_mask = ~valid_mask
            if domain_bonus_nt != 0.0 and not nt_only:
                general_nt_mask = d_act.eq(DOMAIN_NT)

        eff_k = min(k, valid_count)
        q_norm = F.normalize(q_in.to(device=dev, dtype=torch.float32), p=2, dim=-1)
        q_mat = q_norm.to(dtype=k_act.dtype)

        bsz = int(q_mat.size(0))
        probs_chunks: list[Tensor] = []
        max_cos_chunks: list[Tensor] = []
        mean_cos_chunks: list[Tensor] = []
        nt_frac_chunks: list[Tensor] = []

        inv_temp = 1.0 / float(temperature)
        for start in range(0, bsz, query_chunk_size):
            q_blk = q_mat[start : start + query_chunk_size]
            blk_b = int(q_blk.size(0))
            cos_sims = torch.matmul(q_blk, k_act.T)
            if cos_sims.dtype != torch.float32:
                cos_sims = cos_sims.float()

            if mask_syn_range is not None:
                cos_sims[:, mask_syn_range[0] : mask_syn_range[1]] = -1e4
            elif general_invalid_mask is not None:
                cos_sims.masked_fill_(general_invalid_mask.unsqueeze(0), -1e4)

            if nt_bonus_end is not None:
                adj_sims = cos_sims.clone()
                adj_sims[:, :nt_bonus_end].add_(domain_bonus_nt)
                if mask_syn_range is not None:
                    adj_sims[:, mask_syn_range[0] : mask_syn_range[1]] = -1e4
            elif general_nt_mask is not None:
                adj_sims = cos_sims.clone()
                adj_sims[:, general_nt_mask] = (
                    adj_sims[:, general_nt_mask] + domain_bonus_nt
                )
                if general_invalid_mask is not None:
                    adj_sims.masked_fill_(general_invalid_mask.unsqueeze(0), -1e4)
            else:
                adj_sims = cos_sims

            top_adj, top_idx = torch.topk(adj_sims, k=eff_k, dim=-1)
            raw_top_cos = (
                cos_sims.gather(1, top_idx) if adj_sims is not cos_sims else top_adj
            )
            max_cos = raw_top_cos.max(dim=-1).values
            mean_cos = raw_top_cos.mean(dim=-1)
            weights = F.softmax(top_adj * inv_temp, dim=-1)

            top_vals = v_act[top_idx].long()
            probs = torch.zeros(
                (blk_b, self.vocab_size), dtype=torch.float32, device=dev
            )
            probs.scatter_add_(1, top_vals, weights)

            top_doms = d_act[top_idx]
            nt_frac = top_doms.eq(DOMAIN_NT).float().mean(dim=-1)

            probs_chunks.append(probs)
            max_cos_chunks.append(max_cos)
            mean_cos_chunks.append(mean_cos)
            nt_frac_chunks.append(nt_frac)

        probs_all = torch.cat(probs_chunks, dim=0).to(device=orig_device)
        max_cos_all = torch.cat(max_cos_chunks, dim=0).to(device=orig_device)
        mean_cos_all = torch.cat(mean_cos_chunks, dim=0).to(device=orig_device)
        nt_frac_all = torch.cat(nt_frac_chunks, dim=0).to(device=orig_device)

        if squeeze_out:
            return KnnSearchResult(
                probs=probs_all.squeeze(0),
                max_cos=max_cos_all.squeeze(0),
                mean_top_cos=mean_cos_all.squeeze(0),
                nt_neighbor_frac=nt_frac_all.squeeze(0),
            )
        return KnnSearchResult(
            probs=probs_all,
            max_cos=max_cos_all,
            mean_top_cos=mean_cos_all,
            nt_neighbor_frac=nt_frac_all,
        )

    def save(self, path: Path) -> Path:
        """Persist datastore compactly as uncompressed ``.npz`` (zero pickle)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = self.metadata.model_dump_json(indent=2).encode("utf-8")
        meta_arr = np.frombuffer(meta_bytes, dtype=np.uint8)
        np.savez(
            path,
            keys=self.keys.detach().cpu().numpy(),
            vals=self.vals.detach().cpu().numpy(),
            domains=self.domains.detach().cpu().numpy(),
            is_synoptic=self.is_synoptic.detach().cpu().numpy(),
            metadata_json=meta_arr,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> KnnDatastore:
        """Load datastore safely from ``.npz`` with ``allow_pickle=False``."""
        with np.load(path, allow_pickle=False) as data:
            keys = torch.from_numpy(np.array(data["keys"], copy=True))
            vals = torch.from_numpy(np.array(data["vals"], copy=True))
            domains = torch.from_numpy(np.array(data["domains"], copy=True))
            is_synoptic = torch.from_numpy(np.array(data["is_synoptic"], copy=True))
            meta_bytes = bytes(data["metadata_json"].tobytes())
        meta = DatastoreMetadata.model_validate_json(meta_bytes.decode("utf-8"))
        return cls(
            keys=keys,
            vals=vals,
            domains=domains,
            is_synoptic=is_synoptic,
            metadata=meta,
        )


@torch.no_grad()
def extract_datastore_from_examples(
    *,
    model: KoineSeq2SeqTransformer,
    tokenizer: BilingualTokenizer,
    examples: Sequence[DatastoreSourceExample],
    ccl_lexicon: CclLexicon | None = None,
    native_gloss_hints: Mapping[str, str] | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    excluded_ids: Collection[str] = (),
    excluded_greek_bare: Collection[str] = (),
    blind_policy: BlindExclusionPolicy | None = None,
    max_len: int = 384,
    max_batch: int = 64,
    max_tokens: int = 4096,
    device: torch.device | str = "cpu",
    metadata_overrides: Mapping[str, Any] | None = None,
) -> KnnDatastore:
    """Teacher-force ``model`` over validated examples and pack an fp16 datastore."""
    t0 = time.perf_counter()
    dev = resolve_safe_torch_device(device)
    model.to(dev)
    model.eval()
    cfg = model.config
    target_tag = "<TGT_GRC>" if cfg.use_target_lang_tag else None
    pad_id = tokenizer.pad_id
    bos_id = tokenizer.bos_id
    unk_id = tokenizer.unk_id

    # 1. Validate EVERY single unit before any tokenization or extraction
    for ex in examples:
        validate_datastore_example(
            ex,
            excluded_ids=excluded_ids,
            excluded_greek_bare=excluded_greek_bare,
            blind_policy=blind_policy,
        )

    # 2. Group into 3 contiguous blocks: (0) NT non-syn, (1) NT syn, (2) OT
    block_items: list[list[tuple[list[int], list[int], int, bool]]] = [[], [], []]
    nt_unit_ids: set[str] = set()
    nt_syn_unit_ids: set[str] = set()
    ot_unit_ids: set[str] = set()

    for ex in examples:
        if not ex.morphemes:
            continue
        tgt_norm = normalize_greek_for_model(
            ex.greek_target, unaccented=cfg.unaccented_target
        )
        if not tgt_norm:
            continue
        src_text, _ = serialize_coptic_morphemes(
            ex.morphemes,
            ccl_lexicon=ccl_lexicon,
            domain_tag=ex.domain_tag,
            greekify=cfg.greekify_source,
            unaccented_hints=cfg.unaccented_target,
            native_gloss_hints=native_gloss_hints,
            target_tag=target_tag,
            canonicalize_preps=cfg.canonicalize_preps,
            explicit_morph_cues=cfg.explicit_morph_cues,
            decompose_compounds=cfg.decompose_compounds,
            known_coptic_lemmas=known_coptic_lemmas,
        )
        src_ids = tokenizer.encode(src_text)
        tgt_ids = tokenizer.encode(tgt_norm)
        if len(src_ids) > max_len:
            src_ids = [*src_ids[: max_len - 1], tokenizer.eos_id]
        if len(tgt_ids) > max_len:
            tgt_ids = [*tgt_ids[: max_len - 1], tokenizer.eos_id]
        if len(tgt_ids) < 2:
            continue

        if ex.domain_id == DOMAIN_NT:
            nt_unit_ids.add(ex.unit_id)
            if ex.is_synoptic:
                nt_syn_unit_ids.add(ex.unit_id)
                block_idx = 1
            else:
                block_idx = 0
        else:
            ot_unit_ids.add(ex.unit_id)
            block_idx = 2
        block_items[block_idx].append((src_ids, tgt_ids, ex.domain_id, ex.is_synoptic))

    key_chunks: list[Tensor] = []
    val_chunks: list[Tensor] = []
    dom_chunks: list[Tensor] = []
    syn_chunks: list[Tensor] = []

    for blk in block_items:
        if not blk:
            continue
        # Length-sort within each contiguous block for minimal padding waste
        blk.sort(key=lambda item: len(item[0]) + len(item[1]))

        batches: list[list[tuple[list[int], list[int], int, bool]]] = []
        cur: list[tuple[list[int], list[int], int, bool]] = []
        cur_max_s = 0
        cur_max_t = 0
        for row in blk:
            ns = max(cur_max_s, len(row[0]))
            nt = max(cur_max_t, len(row[1]))
            if cur and (
                (len(cur) + 1) * (ns + nt) > max_tokens or len(cur) >= max_batch
            ):
                batches.append(cur)
                cur = []
                cur_max_s = 0
                cur_max_t = 0
            cur.append(row)
            cur_max_s = max(cur_max_s, len(row[0]))
            cur_max_t = max(cur_max_t, len(row[1]))
        if cur:
            batches.append(cur)

        for batch in batches:
            bsz = len(batch)
            ms = max(len(r[0]) for r in batch)
            mt = max(len(r[1]) for r in batch)
            src_t = torch.full((bsz, ms), pad_id, dtype=torch.long, device=dev)
            tgt_t = torch.full((bsz, mt), pad_id, dtype=torch.long, device=dev)
            dom_row = torch.empty((bsz,), dtype=torch.uint8)
            syn_row = torch.empty((bsz,), dtype=torch.bool)
            for i, (s_ids, t_ids, dom_id, is_syn) in enumerate(batch):
                src_t[i, : len(s_ids)] = torch.tensor(
                    s_ids, dtype=torch.long, device=dev
                )
                tgt_t[i, : len(t_ids)] = torch.tensor(
                    t_ids, dtype=torch.long, device=dev
                )
                dom_row[i] = dom_id
                syn_row[i] = is_syn

            tgt_in = tgt_t[:, :-1]
            tgt_out = tgt_t[:, 1:]
            memory, src_pad_mask = model.encode(src_t)
            _logits, hidden = model.decode_with_hidden(tgt_in, memory, src_pad_mask)

            valid = tgt_out.ne(pad_id) & tgt_out.ne(bos_id)
            if unk_id >= 0:
                valid = valid & tgt_out.ne(unk_id)

            valid_cpu = valid.cpu()
            if not bool(valid_cpu.any()):
                continue
            h_flat = hidden[valid].float()
            h_norm = F.normalize(h_flat, p=2, dim=-1).to(torch.float16).cpu()
            v_flat = tgt_out[valid].to(torch.int16).cpu()

            counts_per_row = valid_cpu.sum(dim=1)
            d_flat = torch.repeat_interleave(dom_row, counts_per_row)
            s_flat = torch.repeat_interleave(syn_row, counts_per_row)

            key_chunks.append(h_norm)
            val_chunks.append(v_flat)
            dom_chunks.append(d_flat)
            syn_chunks.append(s_flat)

    if key_chunks:
        all_keys = torch.cat(key_chunks, dim=0)
        all_vals = torch.cat(val_chunks, dim=0)
        all_doms = torch.cat(dom_chunks, dim=0)
        all_syns = torch.cat(syn_chunks, dim=0)
    else:
        all_keys = torch.empty((0, cfg.d_model), dtype=torch.float16)
        all_vals = torch.empty((0,), dtype=torch.int16)
        all_doms = torch.empty((0,), dtype=torch.uint8)
        all_syns = torch.empty((0,), dtype=torch.bool)

    elapsed = time.perf_counter() - t0
    meta_dict: dict[str, Any] = {
        "d_model": int(cfg.d_model),
        "vocab_size": int(tokenizer.vocab_size),
        "total_keys": int(all_keys.size(0)),
        "nt_keys": int(all_doms.eq(DOMAIN_NT).sum().item()),
        "nt_synoptic_keys": int((all_doms.eq(DOMAIN_NT) & all_syns).sum().item()),
        "ot_keys": int(all_doms.eq(DOMAIN_OT).sum().item()),
        "nt_unit_count": len(nt_unit_ids),
        "nt_synoptic_unit_count": len(nt_syn_unit_ids),
        "ot_unit_count": len(ot_unit_ids),
        "nt_train_unit_ids_sha256": hash_unit_ids(nt_unit_ids) if nt_unit_ids else "",
        "ot_train_unit_ids_sha256": hash_unit_ids(ot_unit_ids) if ot_unit_ids else "",
        "build_seconds": round(elapsed, 2),
        "device": str(dev),
    }
    if metadata_overrides:
        meta_dict.update(metadata_overrides)
    meta = DatastoreMetadata.model_validate(meta_dict)
    return KnnDatastore(
        keys=all_keys,
        vals=all_vals,
        domains=all_doms,
        is_synoptic=all_syns,
        metadata=meta,
    )


def build_v5_datastore(
    *,
    repo_root: Path,
    model_dir: Path | None = None,
    blind_corpus_path: Path | None = None,
    blind_policy: BlindExclusionPolicy | None = None,
    v6_hygiene: bool = False,
    exclude_synoptic_thomas: bool = False,
    include_ot: bool = True,
    device: str = "auto",
    max_len: int = 384,
    max_batch: int = 64,
    max_tokens: int = 4096,
    verbose: bool = True,
) -> KnnDatastore:
    """Build exact fp16 kNN datastore over frozen ``model-v5/forward-0.safetensors``.

    Strictly indexes clean NT train (7,782 verses; optionally excluding
    Synoptic-Thomas parallels) + clean OT x Swete train matching ``model-v5``
    provenance, with programmatic zero-overlap assertions against NT dev (51),
    NT holdout (41), Thomas, P.Oxy., and Wave 1B's ``blind_corpus.json``.
    """
    t0 = time.perf_counter()
    root = repo_root.resolve()
    v5_dir = (
        model_dir.resolve()
        if model_dir is not None
        else (root / "data/mappings/model-v5").resolve()
    )
    downloads = root / "data/downloads"
    split_path = resolve_nt_split_path(root)
    blind_path = (
        blind_corpus_path
        if blind_corpus_path is not None
        else root / DEFAULT_BLIND_CORPUS_REL
    )

    dev = resolve_safe_torch_device(device)
    if verbose:
        print(f"[knn_mt] Building model-v5 datastore on device={dev}...", flush=True)

    # 1. Load model-v5 config, tokenizer, anchor seed (forward-0), and auxiliary tables
    cfg = Seq2SeqConfig.model_validate(
        json.loads((v5_dir / "seq2seq-config.json").read_text(encoding="utf-8"))
    )
    tokenizer = BilingualTokenizer.load(v5_dir / "tokenizer.model")
    anchor_path = v5_dir / "forward-0.safetensors"
    model = KoineSeq2SeqTransformer.load_safetensors(anchor_path, cfg, device=dev)

    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    native_gloss_hints: dict[str, str] | None = None
    gloss_path = v5_dir / "native-gloss-hints.json"
    if cfg.use_gloss_hints and gloss_path.is_file():
        raw_gh = json.loads(gloss_path.read_text(encoding="utf-8"))
        if isinstance(raw_gh, dict):
            native_gloss_hints = {str(k): str(v) for k, v in raw_gh.items()}

    known_coptic_lemmas: frozenset[str] = frozenset()
    if any(v5_dir.glob("lemma-align-*.json")):
        lex_model = LexicalTranslationModel.load_shards(v5_dir)
        known_coptic_lemmas = frozenset(lex_model._by_lemma.keys())

    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    analyzer_inf = load_analyzer_inflector(v5_dir)

    prov_path = v5_dir / "training-provenance.json"
    prov_v5: dict[str, Any] = (
        json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    )

    # 2. Load splits & exclusion sets (NT dev, NT holdout, omissions, blind corpus)
    split = load_nt_split(split_path)
    nt_train_ids = clean_nt_train_ids(
        split, exclude_synoptic_thomas=exclude_synoptic_thomas
    )
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    witness_excl_ids = {
        uid for ex_w in split.evaluation_witness_exclusions for uid in ex_w.unit_ids
    }
    blind_ids, blind_greek_bare = load_blind_corpus_exclusions(blind_path)

    excluded_ids: set[str] = (
        set(dev_ids) | set(holdout_ids) | set(witness_excl_ids) | set(blind_ids)
    )
    if exclude_synoptic_thomas:
        excluded_ids |= set(SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS)

    # 3. Clean NT train examples (matching model-v5 corpus.py filtering)
    morphgnt_dir = downloads / "morphgnt-sblgnt"
    morphgnt_all = load_morphgnt_nt(morphgnt_dir)
    proper_bare_lemmas: set[str] = set()
    for uid, gu in morphgnt_all.items():
        if uid in nt_train_ids:
            for tok in gu.tokens:
                if tok.morph.pos == "N-" and tok.lemma and tok.lemma[0].isupper():
                    proper_bare_lemmas.add(strip_greek_to_bare(tok.lemma))
                    if tok.normalized:
                        proper_bare_lemmas.add(strip_greek_to_bare(tok.normalized))
    for bk, (kl_lem, kl_pos) in analyzer_inf._known_lemmas.items():
        if kl_pos in {"N-", "NPROP"} and kl_lem and kl_lem[0].isupper():
            proper_bare_lemmas.add(bk)
            proper_bare_lemmas.add(strip_greek_to_bare(kl_lem))

    raw_nt = pair_horner_morphgnt(
        sword_root=downloads / "sword",
        morphgnt_dir=morphgnt_dir,
    )
    train_raw = [
        (c, g)
        for c, g in raw_nt
        if g.unit_id in nt_train_ids
        and (
            blind_policy is None
            or not (
                blind_policy.should_exclude_coptic_unit(c)
                or blind_policy.should_exclude_greek_text(
                    g.normalized_text, unit_id=g.unit_id
                )
            )
        )
    ]
    analyzed_train_c = coptic_analyzer.analyze_units([c for c, _ in train_raw])

    examples: list[DatastoreSourceExample] = []
    nt_kept_ids: set[str] = set()
    for c_u, (_, g_u) in zip(analyzed_train_c, train_raw, strict=True):
        if blind_policy is not None and blind_policy.should_exclude_coptic_unit(c_u):
            continue
        assert_clean_training_unit(
            c_u.unit_id,
            source_id=c_u.source_id,
            excluded_ids=excluded_ids,
            blind_policy=blind_policy,
        )
        assert_clean_training_unit(
            g_u.unit_id,
            source_id=g_u.source_id,
            excluded_ids=excluded_ids,
            blind_policy=blind_policy,
        )
        g_txt = normalize_greek_unit_target(g_u)
        if not c_u.morphemes or not g_txt:
            continue
        if blind_policy is not None and blind_policy.should_exclude_greek_text(
            g_txt, unit_id=g_u.unit_id
        ):
            continue
        if len(c_u.morphemes) <= 3 and len(g_txt.split()) >= 10:
            continue
        nt_kept_ids.add(g_u.unit_id)
        examples.append(
            DatastoreSourceExample(
                unit_id=g_u.unit_id,
                source_id=g_u.source_id,
                domain_id=DOMAIN_NT,
                domain_tag="<DOM_NT>",
                is_synoptic=g_u.unit_id in SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
                morphemes=tuple(c_u.morphemes),
                greek_target=g_txt,
            )
        )

    # 4. Clean OT x Swete train examples (exact model-v5 clean OT filter)
    ot_kept_ids: set[str] = set()
    if include_ot:
        ot_zip = next((downloads / "sahidic-ot").rglob("*.zip"))
        swete_dir = downloads / "lxx-swete"
        ot_pairs = load_ot_swete_pairs(
            tt_zip=ot_zip,
            swete_dir=swete_dir,
            recover_versification=True,
            v6_hygiene=v6_hygiene,
            blind_policy=blind_policy,
        )
        for c_u, g_u in ot_pairs:
            g_txt = normalize_greek_sentence_casing(
                normalize_greek_unit_target(g_u),
                proper_bare_lemmas=proper_bare_lemmas,
            )
            if not c_u.morphemes or not g_txt:
                continue
            if any(
                "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
                for m in c_u.morphemes
                if m.pos != "PUNCT"
            ):
                continue
            if not _is_clean_greek_sentence(g_txt):
                continue
            n_gw = len(g_txt.split())
            n_cm = sum(1 for m in c_u.morphemes if m.pos != "PUNCT")
            if n_gw >= 6 and (n_cm / max(n_gw, 1) < 0.45 or n_cm / max(n_gw, 1) > 4.5):
                continue
            # Explicitly guard against any blind-corpus unit or Greek text entering
            if g_u.unit_id in blind_ids or g_u.unit_id.lower() in blind_ids:
                continue
            g_bare = strip_greek_to_bare(g_txt)
            if g_bare and g_bare in blind_greek_bare:
                continue
            if blind_policy is not None and (
                blind_policy.should_exclude_coptic_unit(c_u)
                or blind_policy.should_exclude_greek_text(g_txt, unit_id=g_u.unit_id)
            ):
                continue
            assert_clean_training_unit(
                c_u.unit_id,
                source_id=c_u.source_id,
                excluded_ids=excluded_ids,
                blind_policy=blind_policy,
            )
            assert_clean_training_unit(
                g_u.unit_id,
                source_id=g_u.source_id,
                excluded_ids=excluded_ids,
                blind_policy=blind_policy,
            )
            ot_kept_ids.add(g_u.unit_id)
            examples.append(
                DatastoreSourceExample(
                    unit_id=g_u.unit_id,
                    source_id=g_u.source_id,
                    domain_id=DOMAIN_OT,
                    domain_tag="<DOM_OT>",
                    is_synoptic=False,
                    morphemes=tuple(c_u.morphemes),
                    greek_target=g_txt,
                )
            )

    # 5. Programmatic zero-overlap verification across every protected split
    all_indexed_ids = nt_kept_ids | ot_kept_ids
    all_indexed_low = {uid.lower() for uid in all_indexed_ids}
    overlap_dev = all_indexed_ids & dev_ids
    overlap_holdout = all_indexed_ids & holdout_ids
    overlap_thomas = {
        uid for uid in all_indexed_low if "thomas" in uid or uid.startswith("logion")
    }
    overlap_poxy = {uid for uid in all_indexed_low if "poxy" in uid or "dclp" in uid}
    overlap_blind = (all_indexed_ids & blind_ids) | (all_indexed_low & blind_ids)
    if (
        overlap_dev
        or overlap_holdout
        or overlap_thomas
        or overlap_poxy
        or overlap_blind
    ):
        msg = (
            "Zero-leakage check failed! Overlaps: "
            f"dev={len(overlap_dev)}, holdout={len(overlap_holdout)}, "
            f"thomas={len(overlap_thomas)}, poxy={len(overlap_poxy)}, "
            f"blind={len(overlap_blind)}"
        )
        raise HoldoutValidationError(msg)

    nt_canonical_sha = hash_unit_ids(nt_train_ids)
    ot_kept_sha = hash_unit_ids(ot_kept_ids) if ot_kept_ids else ""
    v5_nt_match = bool(
        prov_v5
        and not exclude_synoptic_thomas
        and len(nt_train_ids) == prov_v5.get("nt_train_unit_count")
        and nt_canonical_sha == prov_v5.get("nt_train_unit_ids_sha256")
    )
    v5_ot_match = bool(
        prov_v5
        and include_ot
        and len(ot_kept_ids) == prov_v5.get("ot_train_unit_count")
        and ot_kept_sha == prov_v5.get("ot_train_unit_ids_sha256")
    )

    if verbose:
        print(
            f"[knn_mt] Validated clean units: NT={len(nt_kept_ids)} "
            f"(canonical={len(nt_train_ids)}, prov_match={v5_nt_match}), "
            f"OT={len(ot_kept_ids)} (prov_match={v5_ot_match}), "
            f"blind_excluded={len(blind_ids) // 2 if blind_ids else 0}, "
            "overlaps=0",
            flush=True,
        )

    ds = extract_datastore_from_examples(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        ccl_lexicon=ccl_lexicon,
        native_gloss_hints=native_gloss_hints,
        known_coptic_lemmas=known_coptic_lemmas or None,
        excluded_ids=excluded_ids,
        excluded_greek_bare=blind_greek_bare,
        blind_policy=blind_policy,
        max_len=max_len,
        max_batch=max_batch,
        max_tokens=max_tokens,
        device=dev,
        metadata_overrides={
            "model_id": "model-v5",
            "anchor_checkpoint": "forward-0.safetensors",
            "exclude_synoptic_at_build": exclude_synoptic_thomas,
            "v5_nt_provenance_match": v5_nt_match,
            "v5_ot_provenance_match": v5_ot_match,
            "verified_zero_overlap_dev": True,
            "verified_zero_overlap_holdout": True,
            "verified_zero_overlap_thomas": True,
            "verified_zero_overlap_poxy": True,
            "verified_zero_overlap_blind": True,
            "blind_excluded_count": len(blind_greek_bare),
            "build_seconds": round(time.perf_counter() - t0, 2),
        },
    )
    if verbose:
        print(
            f"[knn_mt] Extracted {len(ds):,} keys "
            f"(NT={ds.metadata.nt_keys:,}, NT-syn={ds.metadata.nt_synoptic_keys:,}, "
            f"OT={ds.metadata.ot_keys:,}) in {ds.metadata.build_seconds:.1f}s",
            flush=True,
        )
    return ds
