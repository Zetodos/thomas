# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001, RUF002, RUF003
"""Decoded round-trip Coptic verification via frozen ``model-v5/reverse.safetensors``.

Wave 1A demonstrated that raw teacher-forced reverse log-probability ``rev_n``
penalizes the oracle on 76.9% of NT gap pairs and 100% of P.Oxy. gap pairs.
This module instead *decodes* each Greek candidate back to pure serialized
Coptic via fast batched greedy KV-cached ``decode_step`` and directly compares
recovered Coptic content lemmas and polarity markers against the original input.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch
from pydantic import BaseModel, Field

from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.neural.constrained_beam import (
    CONTENT_COPTIC_POS,
    extract_coptic_negation_events,
)
from zetodos_thomas.neural.corpus import (
    greekify_coptic,
    normalize_greek_target,
    serialize_coptic_morphemes,
)
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme

if TYPE_CHECKING:
    from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder


class _ReverseModelProtocol(Protocol):
    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def precompute_cross_kv(
        self, memory: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]: ...

    def decode_step(
        self,
        next_tok_ids: torch.Tensor,
        *,
        step_idx: int,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        src_pad_mask: torch.Tensor | None,
        past_self_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]: ...


class _TokenizerProtocol(Protocol):
    @property
    def pad_id(self) -> int: ...

    @property
    def bos_id(self) -> int: ...

    @property
    def eos_id(self) -> int: ...

    @property
    def unk_id(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def id_to_piece(self, tid: int) -> str: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


_EXPLICIT_CONTENT_POS: frozenset[str] = frozenset({"VSTAT", "VIMP", "NPROP"})
_EXPLICIT_FUNC_POS: frozenset[str] = frozenset(
    {
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "FUT",
        "ACOND",
        "ACOND_PPERS",
        "APST",
        "AAOR",
        "AOPT",
        "AOPT_PPERS",
        "AJUS",
    }
)
_NEG_CONJ_POS: frozenset[str] = frozenset({"ANEGPST", "ANEGAOR", "ANEGJUS", "ANEGOPT"})

# Closed-class Sahidic Coptic function words in Greekified form (final sigma -> σ)
_SAHIDIC_FUNC_GREEKIFIED: frozenset[str] = frozenset(
    {
        # Definite / indefinite / possessive / demonstrative articles & determiners
        "π",
        "τ",
        "ν",
        "ου",
        "ϩεν",
        "πε",
        "τε",
        "νε",
        "πει",
        "τει",
        "νει",
        "παι",
        "ται",
        "ναι",
        "πη",
        "τη",
        "νη",
        "πα",
        "τα",
        "να",
        "πεκ",
        "τεκ",
        "νεκ",
        "πεϥ",
        "τεϥ",
        "νεϥ",
        "πεσ",
        "τεσ",
        "νεσ",
        "πεν",
        "τεν",
        "νεν",
        "πετν",
        "τετν",
        "νετν",
        "πευ",
        "τευ",
        "νευ",
        "πετ",
        "νετ",
        "κε",
        # Personal / subject / object / independent / interrogative pronouns
        "ανοκ",
        "ντοκ",
        "ντο",
        "ντοϥ",
        "ντοσ",
        "ανον",
        "ντωτν",
        "ντοου",
        "ϥ",
        "σ",
        "κ",
        "ι",
        "υ",
        "τν",
        "σε",
        "τηυτν",
        "γ",
        "νιμ",
        "αϣ",
        "ουηρ",
        "τηρ",
        "ϩωω",
        # Prepositions (including bound/pronominal forms)
        "ε",
        "μ",
        "ντε",
        "ντα",
        "μμο",
        "μμω",
        "ερο",
        "ερω",
        "ϩν",
        "ϩμ",
        "ϩι",
        "ϩα",
        "μν",
        "νμμα",
        "εϫν",
        "εϫμ",
        "εϫω",
        "ϩιϫν",
        "ϩιϫμ",
        "ϩιϫω",
        "ϩιτν",
        "ϩιτμ",
        "ϩιτοοτ",
        "ϩατν",
        "ϩατμ",
        "νσα",
        "νσω",
        "νϩητ",
        "ετβε",
        "ετβηητ",
        "ϣα",
        "ϣαρο",
        "ϫιν",
        "κατα",
        "παρα",
        "προσ",
        "εϩουε",
        "χαρισ",
        "χωρισ",
        "ουβε",
        # Conjunctions, discourse particles, clause markers
        "αυω",
        "ϫε",
        "δε",
        "γαρ",
        "ουν",
        "μεν",
        "αλλα",
        "η",
        "ουδε",
        "ουτε",
        "μηδε",
        "μητε",
        "νϭι",
        "ϭε",
        "ρω",
        "εισ",
        "ϩηητε",
        "ϫεκασ",
        "ϫεκαασ",
        "ϩινα",
        "εϣϫε",
        "εϣωπε",
        "ϩοταν",
        "ϩωστε",
        "ϩωσ",
        "ειμητι",
        "ειμη",
        "μηπωσ",
        "επει",
        "επειδη",
        "ειε",
        "αρα",
        "μη",
        "μητι",
        # Converters, verbal conjugation prefixes, negations, existentials
        "α",
        "ετ",
        "εντ",
        "ντ",
        "ετε",
        "ετερε",
        "ερε",
        "νερε",
        "ντερε",
        "ντερ",
        "ϣαρε",
        "με",
        "μερε",
        "μπε",
        "μπ",
        "μπατε",
        "ννε",
        "ερϣαν",
        "ϣαντε",
        "τρε",
        "μαρε",
        "μα",
        "αν",
        "μπρ",
        "μπερ",
        "μπωρ",
        "τμ",
        "μμν",
        "ουντε",
        "μντε",
        "μντα",
        "μμντε",
        "μμντα",
        "εϥε",
        "ευε",
        "ετετ",
        "ερε_ντοϥ",
        "ερε_ντοου",
    }
)

_NEG_EXIST_GREEKIFIED: frozenset[str] = frozenset(
    {"μν", "μμν", "μντε", "μντα", "μμντε", "μμντα"}
)
_NEG_COORD_GREEKIFIED: frozenset[str] = frozenset({"ουδε", "ουτε", "μηδε", "μητε"})
_NEG_SUB_GREEKIFIED: frozenset[str] = frozenset({"ειμητι", "ειμη", "μηπωσ"})
_NEG_DIRECT_GREEKIFIED: frozenset[str] = frozenset({"μπρ", "μπερ", "μπωρ", "τμ"})

_BANNED_RT_SPECIAL_PIECES: frozenset[str] = frozenset(
    {
        "<REV_COPTIC>",
        "<V1>",
        "<LOAN>",
        "<GLOSS>",
        "<MASK>",
        "<TGT_GRC>",
        "<TGT_ENG>",
    }
)


def _norm_coptic_token(raw: str) -> str:
    """Normalize a Coptic or Greekified-Coptic morpheme to canonical Greekified form."""
    clean = normalize_coptic(raw).replace("\u2cff", "").strip()
    if not clean:
        return ""
    return greekify_coptic(clean).replace("ς", "σ")


def _lcs_len(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    m = len(seq_a)
    n = len(seq_b)
    if m == 0 or n == 0:
        return 0
    if m < n:
        seq_a, seq_b = seq_b, seq_a
        m, n = n, m
    prev = [0] * (n + 1)
    for x in seq_a:
        cur = [0] * (n + 1)
        for j, y in enumerate(seq_b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                a = prev[j]
                b = cur[j - 1]
                cur[j] = a if a >= b else b
        prev = cur
    return prev[n]


def _char_chrf_coptic(a: Sequence[str], b: Sequence[str]) -> float:
    """Compact symmetric char 1..5 F1 over concatenated Coptic content lemmas."""
    sa = "".join(a)
    sb = "".join(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    scores: list[float] = []
    for n in range(1, 6):
        ca = Counter(sa[i : i + n] for i in range(max(0, len(sa) - n + 1)))
        cb = Counter(sb[i : i + n] for i in range(max(0, len(sb) - n + 1)))
        ta = sum(ca.values())
        tb = sum(cb.values())
        if ta == 0 and tb == 0:
            continue
        if ta == 0 or tb == 0:
            scores.append(0.0)
            continue
        matched = sum((ca & cb).values())
        scores.append((2.0 * matched) / (ta + tb))
    return sum(scores) / len(scores) if scores else 0.0


def parse_serialized_coptic(
    text: str,
) -> list[tuple[str, str | None, str | None]]:
    """Parse serialized pure-Coptic text into ``(surface, lemma, explicit_pos)``."""
    raw_toks = text.strip().split()
    out: list[tuple[str, str | None, str | None]] = []
    i = 0
    n = len(raw_toks)
    while i < n:
        tok = raw_toks[i]
        if tok == "<LEM>":
            if i + 1 < n and out:
                lem_norm = _norm_coptic_token(raw_toks[i + 1])
                surf, _prev_l, prev_p = out[-1]
                if lem_norm:
                    out[-1] = (surf, lem_norm, prev_p)
            i += 2
            continue
        if tok.startswith("<POS_") and tok.endswith(">"):
            pos = tok[5:-1]
            if out:
                surf, prev_l, _prev_p = out[-1]
                out[-1] = (surf, prev_l, pos)
            i += 1
            continue
        if tok == "<PUNCT>":
            out.append(("<PUNCT>", None, "PUNCT"))
            i += 1
            continue
        if tok.startswith("<") and tok.endswith(">"):
            # Skip <DOM_*>, <LOAN>, <GLOSS>, etc.
            if tok in {"<LOAN>", "<GLOSS>"}:
                i += 2
            else:
                i += 1
            continue
        norm_s = _norm_coptic_token(tok)
        if norm_s:
            out.append((norm_s, None, None))
        i += 1
    return out


def extract_serialized_coptic_content_lemmas(text: str) -> list[str]:
    """Extract ordered normalized Coptic content lemmas from serialized Coptic."""
    parsed = parse_serialized_coptic(text)
    lemmas: list[str] = []
    for surf, exp_lem, exp_pos in parsed:
        if exp_pos == "PUNCT" or surf == "<PUNCT>":
            continue
        if exp_pos in _EXPLICIT_FUNC_POS:
            continue
        if exp_pos in _EXPLICIT_CONTENT_POS or exp_lem is not None:
            cand = exp_lem or surf
            if cand and cand not in _SAHIDIC_FUNC_GREEKIFIED:
                lemmas.append(cand)
            elif exp_pos in _EXPLICIT_CONTENT_POS and cand:
                lemmas.append(cand)
            continue
        if surf in _SAHIDIC_FUNC_GREEKIFIED:
            continue
        if len(surf) <= 1 and surf != "ϯ":
            continue
        lemmas.append(surf)
    return lemmas


def count_serialized_coptic_negations(text: str) -> int:
    """Count distinct Coptic negation events in serialized pure-Coptic text.

    Mirrors ``constrained_beam.extract_coptic_negation_events`` circumfix and
    reinforcing-``αν`` collapse rules so original and round-trip counts match.
    """
    parsed = parse_serialized_coptic(text)
    count = 0
    last_neg_conj_idx = -100
    last_neg_coord_idx = -100
    last_an_idx = -100

    for idx, (surf, exp_lem, exp_pos) in enumerate(parsed):
        if exp_pos == "PUNCT" or surf == "<PUNCT>":
            last_neg_conj_idx = -100
            last_neg_coord_idx = -100
            last_an_idx = -100
            continue
        lem = exp_lem or surf
        if exp_pos in _NEG_CONJ_POS or lem in {"μπε", "με", "μερε", "ννε", "μπατε"}:
            if (exp_pos == "ANEGPST" or lem == "μπε") and idx - last_an_idx == 1:
                continue
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            count += 1
        elif lem in _NEG_EXIST_GREEKIFIED:
            # Distinguish negative existential `μν` ("there is not") from prep `μν`
            # ("with") when unmarked: if followed by ϭομ/verb or at clause start
            # count as neg; when tagged POS_NEG always count.
            is_neg_exist = (
                exp_pos == "NEG"
                or lem != "μν"
                or (
                    idx + 1 < len(parsed)
                    and parsed[idx + 1][0] in {"ϭομ", "λααυ", "οου", "ϣϭομ"}
                )
            )
            if is_neg_exist:
                last_neg_conj_idx = idx
                if idx - last_neg_coord_idx <= 2:
                    continue
                count += 1
        elif exp_pos == "NEG" or lem in _NEG_DIRECT_GREEKIFIED or lem == "αν":
            if lem == "ν":
                continue
            if lem == "αν":
                last_an_idx = idx
                if idx - last_neg_conj_idx <= 6 or idx - last_neg_coord_idx <= 5:
                    continue
            count += 1
        elif lem in _NEG_COORD_GREEKIFIED:
            count += 1
            last_neg_coord_idx = idx
        elif lem in _NEG_SUB_GREEKIFIED:
            count += 1
            last_neg_conj_idx = idx
    return count


class RoundTripFeatures(BaseModel):
    """Per-candidate decoded round-trip Coptic verification features."""

    rt_coptic_content_recall: float
    rt_coptic_content_prec: float
    rt_coptic_content_f1: float
    rt_neg_diff: float
    rt_coptic_bag_f1: float = 0.0
    rt_coptic_chrf: float = 0.0
    orig_coptic_negs: int = 0
    rt_coptic_negs: int = 0
    orig_content_count: int = 0
    rt_content_count: int = 0

    def to_feature_dict(self) -> dict[str, float]:
        return {
            "rt_coptic_content_recall": self.rt_coptic_content_recall,
            "rt_coptic_content_prec": self.rt_coptic_content_prec,
            "rt_coptic_content_f1": self.rt_coptic_content_f1,
            "rt_neg_diff": self.rt_neg_diff,
            "rt_coptic_bag_f1": self.rt_coptic_bag_f1,
            "rt_coptic_chrf": self.rt_coptic_chrf,
        }


def compute_roundtrip_features(
    orig_coptic_serialized: str,
    rt_coptic_text: str,
    *,
    orig_content_lemmas: Sequence[str] | None = None,
    orig_neg_count: int | None = None,
) -> tuple[RoundTripFeatures, list[str], list[str]]:
    """Compare decoded round-trip Coptic against the original Coptic input.

    Returns ``(features, orig_lemmas, rt_lemmas)``.
    """
    orig_lems = (
        list(orig_content_lemmas)
        if orig_content_lemmas is not None
        else extract_serialized_coptic_content_lemmas(orig_coptic_serialized)
    )
    rt_lems = extract_serialized_coptic_content_lemmas(rt_coptic_text)

    if not orig_lems and not rt_lems:
        recall = 1.0
        prec = 1.0
        ord_f1 = 1.0
        bag_f1 = 1.0
    elif not orig_lems or not rt_lems:
        recall = 0.0
        prec = 0.0
        ord_f1 = 0.0
        bag_f1 = 0.0
    else:
        bag_matched = sum((Counter(orig_lems) & Counter(rt_lems)).values())
        recall = bag_matched / len(orig_lems)
        prec = bag_matched / len(rt_lems)
        bag_f1 = (2.0 * bag_matched) / (len(orig_lems) + len(rt_lems))
        lcs = _lcs_len(orig_lems, rt_lems)
        ord_f1 = (2.0 * lcs) / (len(orig_lems) + len(rt_lems))

    orig_negs = (
        orig_neg_count
        if orig_neg_count is not None
        else count_serialized_coptic_negations(orig_coptic_serialized)
    )
    rt_negs = count_serialized_coptic_negations(rt_coptic_text)
    neg_diff = float(abs(rt_negs - orig_negs))
    chrf_c = _char_chrf_coptic(orig_lems, rt_lems)

    feats = RoundTripFeatures(
        rt_coptic_content_recall=round(recall, 6),
        rt_coptic_content_prec=round(prec, 6),
        rt_coptic_content_f1=round(ord_f1, 6),
        rt_neg_diff=neg_diff,
        rt_coptic_bag_f1=round(bag_f1, 6),
        rt_coptic_chrf=round(chrf_c, 6),
        orig_coptic_negs=orig_negs,
        rt_coptic_negs=rt_negs,
        orig_content_count=len(orig_lems),
        rt_content_count=len(rt_lems),
    )
    return feats, orig_lems, rt_lems


@torch.no_grad()
def batched_greedy_reverse_decode_with_model(
    reverse_model: _ReverseModelProtocol,
    tokenizer: _TokenizerProtocol,
    cands_txt: Sequence[str],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 24,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Fast batched greedy KV-cached decoding ``Greek -> serialized pure Coptic``."""
    if not cands_txt:
        return []

    dev = torch.device(device)
    pad_id = tokenizer.pad_id
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id

    banned_ids: set[int] = {pad_id, bos_id}
    if tokenizer.unk_id >= 0:
        banned_ids.add(tokenizer.unk_id)
    for tid in range(tokenizer.vocab_size):
        if tid in {pad_id, bos_id, eos_id}:
            continue
        piece = tokenizer.id_to_piece(tid)
        if piece in _BANNED_RT_SPECIAL_PIECES:
            banned_ids.add(tid)
    banned_t = torch.tensor(sorted(banned_ids), dtype=torch.long, device=dev)

    outputs: list[str] = ["" for _ in cands_txt]
    valid_entries: list[tuple[int, list[int]]] = []
    for idx, g_txt in enumerate(cands_txt):
        norm_g = normalize_greek_target(g_txt)
        if not norm_g:
            continue
        src_ids = tokenizer.encode(f"<REV_COPTIC> {norm_g}")
        valid_entries.append((idx, src_ids))

    if not valid_entries:
        return outputs

    eff_bs = max(1, batch_size)
    for start in range(0, len(valid_entries), eff_bs):
        batch = valid_entries[start : start + eff_bs]
        bsz = len(batch)
        max_s = max(len(seq) for _, seq in batch)
        src_batch = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=dev)
        for row_i, (_orig_i, seq) in enumerate(batch):
            src_batch[row_i, : len(seq)] = torch.tensor(
                seq, dtype=torch.long, device=dev
            )

        mem, src_pad_mask = reverse_model.encode(src_batch)
        cross_kv = reverse_model.precompute_cross_kv(mem)
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        cur_toks = torch.full((bsz,), bos_id, dtype=torch.long, device=dev)
        finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
        gen_seqs: list[list[int]] = [[bos_id] for _ in range(bsz)]

        for step in range(max_new_tokens):
            logits, _hidden, past_kv = reverse_model.decode_step(
                cur_toks,
                step_idx=step,
                cross_kv=cross_kv,
                src_pad_mask=src_pad_mask,
                past_self_kv=past_kv,
            )
            logits[:, banned_t] = -1e9
            if step == 0:
                logits[:, eos_id] = -1e9

            # Anti-loop guard: suppress immediate 3-token repeats or 2-token cycles
            for row_i in range(bsz):
                if bool(finished[row_i]):
                    continue
                seq = gen_seqs[row_i]
                if len(seq) >= 3 and seq[-1] == seq[-2]:
                    logits[row_i, seq[-1]] = -1e9
                if len(seq) >= 5 and seq[-1] == seq[-3] and seq[-2] == seq[-4]:
                    logits[row_i, seq[-2]] = -1e9

            next_toks = logits.argmax(dim=-1)
            next_toks = torch.where(
                finished, torch.full_like(next_toks, eos_id), next_toks
            )
            next_list = next_toks.cpu().tolist()
            for row_i, tid in enumerate(next_list):
                if not bool(finished[row_i]):
                    gen_seqs[row_i].append(int(tid))
            finished = finished | next_toks.eq(eos_id)
            if bool(finished.all()):
                break
            cur_toks = next_toks

        for row_i, (orig_i, _seq) in enumerate(batch):
            seq = gen_seqs[row_i]
            if seq[-1] != eos_id:
                seq.append(eos_id)
            outputs[orig_i] = tokenizer.decode(seq).strip()

    return outputs


def batched_greedy_reverse_decode(
    decoder: NeuralKoineDecoder,
    cands_txt: Sequence[str],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 24,
) -> list[str]:
    """Decode Greek candidates back to Coptic with ``decoder.reverse_model``."""
    if decoder.reverse_model is None:
        return ["" for _ in cands_txt]
    return batched_greedy_reverse_decode_with_model(
        decoder.reverse_model,
        decoder.tokenizer,
        cands_txt,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        device=decoder.device,
    )


class RoundTripCandidateRecord(BaseModel):
    """Serializable per-candidate round-trip Coptic verification record."""

    text: str
    norm_text: str
    source_generator: str = "v5_beam"
    rt_coptic_text: str
    rt_coptic_content_lemmas: list[str] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)


class RoundTripChunkRecord(BaseModel):
    """Serializable per-chunk round-trip Coptic verification record (JSONL row)."""

    unit_id: str
    chunk_idx: int
    coptic_seqs: list[int] = Field(default_factory=list)
    orig_coptic_serialized: str = ""
    orig_coptic_content_lemmas: list[str] = Field(default_factory=list)
    orig_coptic_negs: int = 0
    candidates: list[RoundTripCandidateRecord] = Field(default_factory=list)


def verify_chunk_roundtrip(
    *,
    unit_id: str,
    chunk_idx: int,
    morphemes: Sequence[CopticMorpheme],
    candidates: Sequence[ScoredCandidate],
    decoder: NeuralKoineDecoder,
    domain_tag: str = "<DOM_NT>",
    batch_size: int = 24,
) -> RoundTripChunkRecord:
    """Decode all unique candidates in a chunk back to Coptic and score round-trip."""
    coptic_only_text, _ = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=None if decoder._reverse_pure_coptic else decoder.ccl_lexicon,
        domain_tag=domain_tag,
        greekify=decoder._greekify,
        unaccented_hints=decoder._unaccented,
        native_gloss_hints=(
            None if decoder._reverse_pure_coptic else decoder.native_gloss_hints
        ),
        canonicalize_preps=decoder._canonicalize_preps,
        explicit_morph_cues=decoder._explicit_morph_cues,
        decompose_compounds=decoder._decompose_compounds,
        known_coptic_lemmas=decoder._known_coptic_lemmas or None,
        legacy_engine=decoder._inference_generation != "v5",
    )

    # Use symmetric serialized Coptic parser on orig_coptic_serialized so identical
    # round-trip always scores 1.0, and fallback to morpheme POS if empty.
    orig_content_lems = extract_serialized_coptic_content_lemmas(coptic_only_text)
    if not orig_content_lems:
        orig_content_lems = [
            _norm_coptic_token(m.lemma or m.norm)
            for m in morphemes
            if m.pos in CONTENT_COPTIC_POS and _norm_coptic_token(m.lemma or m.norm)
        ]
    orig_negs = len(extract_coptic_negation_events(morphemes))

    # Deduplicate candidate texts for fast batched reverse decoding
    unique_cands: list[tuple[str, str, str]] = []
    seen_norms: set[str] = set()
    for c in candidates:
        norm_g = normalize_greek_target(c.text)
        if not norm_g or norm_g in seen_norms:
            continue
        seen_norms.add(norm_g)
        unique_cands.append((c.text, norm_g, c.source_generator))

    orig_bpe_len = len(decoder.tokenizer.encode(coptic_only_text))
    max_new = min(140, max(32, int(orig_bpe_len * 1.55) + 18))
    rt_texts = batched_greedy_reverse_decode(
        decoder,
        [norm_g for _raw, norm_g, _gen in unique_cands],
        max_new_tokens=max_new,
        batch_size=batch_size,
    )

    cand_records: list[RoundTripCandidateRecord] = []
    for (raw_g, norm_g, gen), rt_txt in zip(unique_cands, rt_texts, strict=True):
        rt_feats, _orig_l, rt_l = compute_roundtrip_features(
            coptic_only_text,
            rt_txt,
            orig_content_lemmas=orig_content_lems,
            orig_neg_count=orig_negs,
        )
        cand_records.append(
            RoundTripCandidateRecord(
                text=raw_g,
                norm_text=norm_g,
                source_generator=gen,
                rt_coptic_text=rt_txt,
                rt_coptic_content_lemmas=rt_l,
                features=rt_feats.to_feature_dict(),
            )
        )

    return RoundTripChunkRecord(
        unit_id=unit_id,
        chunk_idx=chunk_idx,
        coptic_seqs=[m.seq for m in morphemes],
        orig_coptic_serialized=coptic_only_text,
        orig_coptic_content_lemmas=orig_content_lems,
        orig_coptic_negs=orig_negs,
        candidates=cand_records,
    )


def save_roundtrip_jsonl(records: Sequence[RoundTripChunkRecord], path: Path) -> Path:
    """Persist per-chunk round-trip Coptic verification records to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return path


def load_roundtrip_jsonl(path: Path) -> list[RoundTripChunkRecord]:
    """Load persisted round-trip Coptic verification records from JSONL."""
    out: list[RoundTripChunkRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(RoundTripChunkRecord.model_validate(json.loads(line)))
    return out


class GapPairDeltaRow(BaseModel):
    """Oracle − Selected feature comparison row (matching Wave 1A oracle table)."""

    feature: str
    higher_is_better: bool
    n_gap_pairs: int
    mean_oracle: float
    mean_selected: float
    delta_oracle_minus_selected: float
    pct_oracle_gt_selected: float
    pct_oracle_lt_selected: float
    pct_helps_oracle: float
    pct_hurts_oracle: float
    mean_within_chunk_pearson: float
    mean_within_chunk_spearman: float


def _rank_average_ties(vals: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return num / (dx * dy)


def compute_roundtrip_gap_deltas(
    chunk_items: Sequence[
        tuple[
            str,
            Sequence[tuple[str, float, Mapping[str, float]]],
            str,
        ]
    ],
    *,
    feature_specs: Sequence[tuple[str, bool]] = (
        ("rev_n", True),
        ("fwd_n", True),
        ("lm_n", True),
        ("rt_coptic_content_f1", True),
        ("rt_coptic_content_recall", True),
        ("rt_coptic_content_prec", True),
        ("rt_coptic_bag_f1", True),
        ("rt_coptic_chrf", True),
        ("rt_neg_diff", False),
    ),
    min_f1_gap: float = 0.02,
) -> dict[str, object]:
    """Compare ``(oracle - selected)`` deltas and within-chunk correlations.

    ``chunk_items`` is a sequence of ``(item_id, [(cand_norm, gold_f1, features), ...],
    selected_norm)``.
    """
    gap_pairs: list[
        tuple[str, float, float, Mapping[str, float], Mapping[str, float]]
    ] = []
    for item_id, cands, sel_norm in chunk_items:
        if not cands:
            continue
        sel_match = next((c for c in cands if c[0] == sel_norm), None)
        if sel_match is None:
            continue
        best = max(cands, key=lambda c: c[1])
        if best[1] > sel_match[1] + min_f1_gap:
            gap_pairs.append((item_id, best[1], sel_match[1], best[2], sel_match[2]))

    rows: list[GapPairDeltaRow] = []
    for feat, higher_better in feature_specs:
        o_vals: list[float] = []
        s_vals: list[float] = []
        gt = lt = 0
        for _iid, _of1, _sf1, o_f, s_f in gap_pairs:
            if feat not in o_f or feat not in s_f:
                continue
            ov = float(o_f[feat])
            sv = float(s_f[feat])
            o_vals.append(ov)
            s_vals.append(sv)
            if ov > sv + 1e-9:
                gt += 1
            elif ov < sv - 1e-9:
                lt += 1

        n_g = len(o_vals)
        mean_o = sum(o_vals) / n_g if n_g else 0.0
        mean_s = sum(s_vals) / n_g if n_g else 0.0
        pct_gt = (100.0 * gt / n_g) if n_g else 0.0
        pct_lt = (100.0 * lt / n_g) if n_g else 0.0
        pct_helps = pct_gt if higher_better else pct_lt
        pct_hurts = pct_lt if higher_better else pct_gt

        pearsons: list[float] = []
        spearmans: list[float] = []
        for _iid, cands, _sel in chunk_items:
            xs: list[float] = []
            ys: list[float] = []
            for _cn, f1, fdict in cands:
                if feat in fdict:
                    xs.append(float(fdict[feat]))
                    ys.append(float(f1))
            r_p = _pearson(xs, ys)
            if r_p is not None:
                pearsons.append(r_p)
            if len(xs) >= 2:
                r_s = _pearson(_rank_average_ties(xs), _rank_average_ties(ys))
                if r_s is not None:
                    spearmans.append(r_s)

        rows.append(
            GapPairDeltaRow(
                feature=feat,
                higher_is_better=higher_better,
                n_gap_pairs=n_g,
                mean_oracle=round(mean_o, 4),
                mean_selected=round(mean_s, 4),
                delta_oracle_minus_selected=round(mean_o - mean_s, 4),
                pct_oracle_gt_selected=round(pct_gt, 1),
                pct_oracle_lt_selected=round(pct_lt, 1),
                pct_helps_oracle=round(pct_helps, 1),
                pct_hurts_oracle=round(pct_hurts, 1),
                mean_within_chunk_pearson=round(
                    sum(pearsons) / len(pearsons) if pearsons else 0.0, 4
                ),
                mean_within_chunk_spearman=round(
                    sum(spearmans) / len(spearmans) if spearmans else 0.0, 4
                ),
            )
        )

    mean_f1_gain = (
        sum(o - s for _, o, s, _, _ in gap_pairs) / len(gap_pairs) if gap_pairs else 0.0
    )
    return {
        "n_evaluated": len(chunk_items),
        "n_gap_pairs": len(gap_pairs),
        "mean_f1_gain": round(mean_f1_gain, 4),
        "rows": [r.model_dump() for r in rows],
    }
