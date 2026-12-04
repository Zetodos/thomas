# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001, RUF003
"""Cross-attention & monotone-alignment clause-level splicing for Koine Greek pools.

Combines strong clause realizations across diverse candidate generators
(e.g., ``v5`` + ``kNN-MT`` + ``PBSMT``) on multi-clause Coptic chunks detected via
``reconstruct.chunker.chunk_unit``, then rescores spliced hypotheses alongside
originals using frozen ``model-v5`` forward ensemble + 6L ``koine-lm`` +
``KoineAgreementCritic``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel

from zetodos_thomas.experiments.mbr.selector import canonical_generator_family
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    serialize_coptic_morphemes,
)
from zetodos_thomas.reconstruct.chunker import chunk_unit
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

if TYPE_CHECKING:
    from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder

_PUNCT_RE = re.compile(r"[\s·.,;;:!?()\[\]\"'«»—\-]+")

# Koine clause-initial markers (bare lowercase, final sigma -> σ)
CLAUSE_INITIAL_MARKERS_BARE: frozenset[str] = frozenset(
    {
        "και",
        "αλλα",
        "αλλ’",
        "οτι",
        "εαν",
        "καν",
        "οταν",
        "ινα",
        "ει",
        "ουδε",
        "ουτε",
        "μηδε",
        "μητε",
    }
)

# Secondary clause-initial markers (subordinators / correlatives)
_SECONDARY_CLAUSE_MARKERS_BARE: frozenset[str] = frozenset(
    {
        "ωστε",
        "οτε",
        "οπου",
        "επει",
        "επειδη",
        "διοτι",
        "καθως",
        "εως",
        "διο",
        "πλην",
        "μηποτε",
        "μηπως",
        "οπως",
        "τοτε",
    }
)

# Wackernagel 2nd-position postpositive particles: clause starts at index i - 1
POSTPOSITIVE_MARKERS_BARE: frozenset[str] = frozenset({"δε", "δ’", "γαρ", "ουν", "μεν"})

# Words that must NOT end a left clause fragment (dangling determiner/prep/neg)
_DANGLING_LEFT_END_BARE: frozenset[str] = frozenset(
    {
        "ο",
        "η",
        "το",
        "του",
        "της",
        "τω",
        "τη",
        "τον",
        "την",
        "οι",
        "αι",
        "τα",
        "των",
        "τοις",
        "ταις",
        "τους",
        "τας",
        "εν",
        "εις",
        "εκ",
        "εξ",
        "απο",
        "απ’",
        "αφ’",
        "δια",
        "δι’",
        "επι",
        "επ’",
        "εφ’",
        "κατα",
        "κατ’",
        "καθ’",
        "μετα",
        "μετ’",
        "μεθ’",
        "παρα",
        "παρ’",
        "περι",
        "προ",
        "προς",
        "συν",
        "υπερ",
        "υπο",
        "υπ’",
        "υφ’",
        "χωρις",
        "ανευ",
        "ενωπιον",
        "εμπροσθεν",
        "οπισω",
        "ου",
        "ουκ",
        "ουχ",
        "μη",
        "και",
        "αλλα",
        "αλλ’",
        "οτι",
        "εαν",
        "οταν",
        "ινα",
        "ει",
    }
)

# Coptic clause-opener lemma -> expected bare Greek clause markers
_COPTIC_TO_GREEK_CLAUSE_MARKERS: dict[str, frozenset[str]] = {
    "ⲁⲩⲱ": frozenset({"και"}),
    "ⲇⲉ": frozenset({"δε", "δ’"}),
    "ⲁⲗⲗⲁ": frozenset({"αλλα", "αλλ’"}),
    "ϫⲉ": frozenset({"οτι"}),
    "ⲉϣⲱⲡⲉ": frozenset({"εαν", "ει", "καν"}),
    "ⲉϣϫⲉ": frozenset({"ει", "εαν"}),
    "ϩⲟⲧⲁⲛ": frozenset({"οταν", "οτε"}),
    "ϩⲓⲛⲁ": frozenset({"ινα", "οπως"}),
    "ϫⲉⲕⲁⲥ": frozenset({"ινα", "οπως"}),
    "ⲅⲁⲣ": frozenset({"γαρ"}),
    "ⲟⲩⲛ": frozenset({"ουν"}),
    "ϭⲉ": frozenset({"ουν", "δε"}),
    "ⲟⲩⲇⲉ": frozenset({"ουδε", "μηδε"}),
    "ⲟⲩⲧⲉ": frozenset({"ουτε", "μητε"}),
    "ⲙⲏⲡⲱⲥ": frozenset({"μηπως", "μηποτε"}),
    "ⲉⲡⲉⲓ": frozenset({"επει", "επειδη"}),
    "ⲧⲟⲧⲉ": frozenset({"τοτε"}),
}


def _strip_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return _PUNCT_RE.sub("", stripped).lower().replace("ς", "σ")


def _strip_bare_keep_final_sigma(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return _PUNCT_RE.sub("", stripped).lower()


@dataclass(frozen=True, slots=True)
class CopticClauseSpan:
    """One non-empty Coptic clause inside a chunk with original ``m.seq`` IDs."""

    clause_idx: int
    orig_seqs: tuple[int, ...]
    non_punct_count: int
    leading_coptic_marker: str | None
    expected_greek_markers: frozenset[str]


@dataclass(frozen=True, slots=True)
class GreekClauseBoundary:
    """Candidate split position ``split_idx`` inside a tokenized Greek sentence."""

    split_idx: int
    marker_bare: str
    is_postpositive: bool
    is_primary: bool


@dataclass(frozen=True, slots=True)
class SplicedCandidateMeta:
    """Provenance metadata describing how a spliced Greek hypothesis was formed."""

    text: str
    parent_a_text: str
    parent_a_gen: str
    parent_b_text: str
    parent_b_gen: str
    splice_kind: str  # "binary" | "middle_clause"
    clause_boundary_idx: int
    left_segment: str
    right_segment: str
    middle_segment: str = ""
    boundary_marker: str = ""
    alignment_score: float = 0.0
    cross_generator: bool = False


class ClauseSpliceConfig(BaseModel):
    """Hyperparameters governing clause-level splicing generation & capping."""

    max_parents_per_gen: int = 4
    max_total_parents: int = 12
    min_clause_words: int = 2
    max_splices_per_chunk: int = 20
    allow_middle_clause_splice: bool = True
    prefer_cross_generator: bool = True
    min_alignment_score: float = 0.35
    domain_tag: str = "<DOM_NT>"


@dataclass
class ClauseSpliceResult:
    """Output of clause splicing & rescoring for one chunk."""

    unit_id: str
    chunk_idx: int
    num_coptic_clauses: int
    spliced_candidates: list[ScoredCandidate] = field(default_factory=list)
    spliced_meta: dict[str, SplicedCandidateMeta] = field(default_factory=dict)


def extract_coptic_clauses(
    morphemes: Sequence[CopticMorpheme],
    *,
    unit_id: str = "chunk",
) -> list[CopticClauseSpan]:
    """Segment chunk morphemes into grammatical Coptic clauses via ``chunk_unit``.

    Safely re-indexes chunk-local ``m.seq`` to ``0..N-1`` before calling
    ``chunk_unit`` (since ``CopticUnit`` validates contiguous 0-based seqs), then
    maps each clause back to the original unit-level ``m.seq`` IDs.
    """
    if not morphemes:
        return []

    orig_to_local = {m.seq: idx for idx, m in enumerate(morphemes)}
    local_ms: list[CopticMorpheme] = []
    for idx, m in enumerate(morphemes):
        mapped_head = orig_to_local.get(m.head_seq) if m.head_seq is not None else None
        local_ms.append(
            m.model_copy(
                update={
                    "id": "",
                    "unit_id": unit_id,
                    "seq": idx,
                    "head_seq": mapped_head,
                }
            )
        )

    sub_unit = CopticUnit(
        unit_id=unit_id,
        source_id="chunk",
        book="chunk",
        chapter=0,
        verse=0,
        original_text=" ".join(m.norm for m in local_ms),
        normalized_text=" ".join(m.norm for m in local_ms),
        morphemes=local_ms,
    )
    raw_clauses = chunk_unit(sub_unit)

    # Merge pure-punctuation clauses into the preceding clause
    merged_groups: list[tuple[list[CopticMorpheme], CopticMorpheme | None]] = []
    for cl in raw_clauses:
        non_punct = [m for m in cl.morphemes if m.pos != "PUNCT"]
        if not non_punct:
            if merged_groups:
                merged_groups[-1][0].extend(cl.morphemes)
            continue
        merged_groups.append((list(cl.morphemes), cl.postpositive))

    out: list[CopticClauseSpan] = []
    for c_idx, (cl_ms, postpos) in enumerate(merged_groups):
        orig_seqs = tuple(morphemes[m.seq].seq for m in cl_ms)
        non_punct_n = sum(1 for m in cl_ms if m.pos != "PUNCT")

        marker: str | None = None
        if postpos is not None:
            p_lem = normalize_coptic(postpos.lemma or postpos.norm).replace(
                "\u2cff", ""
            )
            if p_lem in _COPTIC_TO_GREEK_CLAUSE_MARKERS:
                marker = p_lem
        if marker is None:
            for m in cl_ms[:3]:
                if m.pos == "PUNCT":
                    continue
                m_lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
                if m_lem in _COPTIC_TO_GREEK_CLAUSE_MARKERS:
                    marker = m_lem
                    break

        exp_greek = (
            _COPTIC_TO_GREEK_CLAUSE_MARKERS.get(marker, frozenset())
            if marker is not None
            else frozenset()
        )
        out.append(
            CopticClauseSpan(
                clause_idx=c_idx,
                orig_seqs=orig_seqs,
                non_punct_count=non_punct_n,
                leading_coptic_marker=marker,
                expected_greek_markers=exp_greek,
            )
        )
    return out


def _is_valid_seam_position(
    words: Sequence[str], split_idx: int, min_side: int
) -> bool:
    """Return True if splitting at ``split_idx`` preserves phrase integrity."""
    n = len(words)
    if split_idx < min_side or (n - split_idx) < min_side:
        return False
    left_last = _strip_bare(words[split_idx - 1])
    right_first = _strip_bare(words[split_idx])
    if left_last in _DANGLING_LEFT_END_BARE:
        return False
    if right_first in POSTPOSITIVE_MARKERS_BARE:
        return False
    return True


def find_greek_clause_boundaries(
    words: Sequence[str],
    *,
    min_side_words: int = 2,
) -> list[GreekClauseBoundary]:
    """Identify syntactically valid Koine clause boundaries in ``words``.

    Handles both clause-initial markers (``καί``, ``ἀλλά``, ``ὅτι``, ``ἐάν``,
    ``ὅταν``, ``ἵνα``, ``εἰ``, ``οὐδέ``, ``οὔτε``, etc. -> split at ``i``) and
    Wackernagel 2nd-position postpositives (``δέ``, ``γάρ``, ``οὖν`` -> split at
    ``i - 1`` so the postpositive stays in 2nd position of the right clause).
    """
    n = len(words)
    if n < 2 * min_side_words:
        return []

    by_idx: dict[int, GreekClauseBoundary] = {}
    bare_words = [_strip_bare(w) for w in words]

    for i, bw in enumerate(bare_words):
        if not bw:
            continue
        if bw in POSTPOSITIVE_MARKERS_BARE:
            split_i = i - 1
            if _is_valid_seam_position(words, split_i, min_side_words):
                cand = GreekClauseBoundary(
                    split_idx=split_i,
                    marker_bare=bw,
                    is_postpositive=True,
                    is_primary=True,
                )
                if split_i not in by_idx or not by_idx[split_i].is_primary:
                    by_idx[split_i] = cand
        elif bw in CLAUSE_INITIAL_MARKERS_BARE:
            split_i = i
            if _is_valid_seam_position(words, split_i, min_side_words):
                cand = GreekClauseBoundary(
                    split_idx=split_i,
                    marker_bare=bw,
                    is_postpositive=False,
                    is_primary=True,
                )
                if split_i not in by_idx:
                    by_idx[split_i] = cand
        elif bw in _SECONDARY_CLAUSE_MARKERS_BARE:
            split_i = i
            if _is_valid_seam_position(words, split_i, min_side_words):
                cand = GreekClauseBoundary(
                    split_idx=split_i,
                    marker_bare=bw,
                    is_postpositive=False,
                    is_primary=False,
                )
                if split_i not in by_idx:
                    by_idx[split_i] = cand

    return [by_idx[k] for k in sorted(by_idx)]


def _word_clause_distributions_from_attn(
    *,
    attn: Sequence[Sequence[float]],
    word_groups: Sequence[tuple[str, list[int]]],
    tok_to_seq: Sequence[int | None],
    seq_to_clause: dict[int, int],
    num_clauses: int,
    clause_rel_centers: Sequence[float],
) -> list[list[float]]:
    """Aggregate BPE cross-attention into per-word distributions over Coptic clauses."""
    n_words = max(len(word_groups), 1)
    n_rows = len(attn)
    n_cols = len(attn[0]) if attn else 0
    col_mean = [0.0] * n_cols
    if n_rows > 0 and n_cols > 0:
        for row in attn:
            for c_i, val in enumerate(row):
                col_mean[c_i] += float(val)
        inv_r = 1.0 / n_rows
        col_mean = [v * inv_r for v in col_mean]

    word_dists: list[list[float]] = []
    for w_idx, (_w_raw, piece_positions) in enumerate(word_groups):
        w_frac = (w_idx + 0.5) / n_words
        mass = [0.0] * num_clauses
        for t_pos in piece_positions:
            row_idx = t_pos - 1
            if 0 <= row_idx < n_rows:
                row = attn[row_idx]
                for s_pos, weight in enumerate(row):
                    if s_pos < len(tok_to_seq):
                        c_sq = tok_to_seq[s_pos]
                        if c_sq is not None and c_sq in seq_to_clause:
                            cl_i = seq_to_clause[c_sq]
                            excess = max(0.0, float(weight) - 0.75 * col_mean[s_pos])
                            if excess <= 0.0:
                                continue
                            c_frac = clause_rel_centers[cl_i]
                            mono_w = math.exp(-0.5 * ((c_frac - w_frac) / 0.35) ** 2)
                            mass[cl_i] += excess * mono_w
        tot = sum(mass)
        if tot > 0.0:
            word_dists.append([v / tot for v in mass])
        else:
            # Smooth monotone fallback when attention mass on content seqs is sparse
            fallback = [
                math.exp(-0.5 * ((c_frac - w_frac) / 0.25) ** 2)
                for c_frac in clause_rel_centers
            ]
            f_sum = sum(fallback) or 1.0
            word_dists.append([v / f_sum for v in fallback])
    return word_dists


def _align_boundary_index(
    words: Sequence[str],
    boundaries: Sequence[GreekClauseBoundary],
    *,
    boundary_k: int,
    coptic_rel_pos: float,
    expected_markers: frozenset[str],
    word_clause_dists: Sequence[Sequence[float]] | None,
    min_side_words: int,
) -> tuple[int, float, str] | None:
    """Find best Greek word split matching Coptic clause boundary ``boundary_k``."""
    n = len(words)
    if n < 2 * min_side_words:
        return None

    b_by_idx = {b.split_idx: b for b in boundaries}
    best_idx = -1
    best_score = -1e9
    best_marker = ""

    if word_clause_dists is not None and len(word_clause_dists) == n:
        # Prefix/suffix monotone cross-attention mass for every candidate split
        left_p = [sum(d[:boundary_k]) for d in word_clause_dists]
        right_p = [sum(d[boundary_k:]) for d in word_clause_dists]
        pref_left = [0.0] * (n + 1)
        for i in range(n):
            pref_left[i + 1] = pref_left[i] + left_p[i]
        tot_right = sum(right_p)
        pref_right = [0.0] * (n + 1)
        for i in range(n):
            pref_right[i + 1] = pref_right[i] + right_p[i]

        for j in range(min_side_words, n - min_side_words + 1):
            if not _is_valid_seam_position(words, j, min_side_words):
                continue
            attn_align = (pref_left[j] + (tot_right - pref_right[j])) / n
            gb = b_by_idx.get(j)
            m_bonus = 0.0
            m_label = "cross_attn"
            if gb is not None:
                m_label = gb.marker_bare
                if gb.marker_bare in expected_markers:
                    m_bonus = 0.35
                elif gb.is_primary:
                    m_bonus = 0.22
                else:
                    m_bonus = 0.14
            # Mild positional regularization toward expected Coptic relative position
            pos_pen = 0.15 * abs((j / n) - coptic_rel_pos)
            sc = attn_align + m_bonus - pos_pen
            if sc > best_score:
                best_score = sc
                best_idx = j
                best_marker = m_label
    else:
        # Pure Koine marker-guided alignment (used offline or in lightweight tests)
        for gb in boundaries:
            j = gb.split_idx
            rel_dist = abs((j / n) - coptic_rel_pos)
            base = (
                0.95
                if gb.marker_bare in expected_markers
                else (0.75 if gb.is_primary else 0.62)
            )
            sc = base - 0.65 * rel_dist
            if sc > best_score:
                best_score = sc
                best_idx = j
                best_marker = gb.marker_bare

    if best_idx < 0:
        return None
    return best_idx, best_score, best_marker


def _has_seam_artifact(left: Sequence[str], right: Sequence[str]) -> bool:
    """Reject obvious boundary glitches (duplicate seam tokens, repeated bigrams)."""
    if not left or not right:
        return True
    l_last = _strip_bare(left[-1])
    r_first = _strip_bare(right[0])
    if not l_last or not r_first:
        return True
    if l_last == r_first:
        return True
    if l_last in _DANGLING_LEFT_END_BARE:
        return True
    if r_first in POSTPOSITIVE_MARKERS_BARE:
        return True
    # Reject identical 2-gram immediately straddling the seam
    if len(left) >= 2 and len(right) >= 2:
        l_bg = (_strip_bare(left[-2]), l_last)
        r_bg = (r_first, _strip_bare(right[1]))
        if l_bg == r_bg:
            return True
    return False


def _content_word_diff(seg_a: Sequence[str], seg_b: Sequence[str]) -> int:
    """Count bare-word symmetric difference length>=3 to skip trivial splices."""
    sa = {b for w in seg_a if len(b := _strip_bare(w)) >= 3}
    sb = {b for w in seg_b if len(b := _strip_bare(w)) >= 3}
    return len(sa ^ sb)


def _select_diverse_parents(
    candidates: Sequence[ScoredCandidate],
    config: ClauseSpliceConfig,
) -> list[tuple[ScoredCandidate, str, list[str]]]:
    """Select top deduplicated candidates per generator for splicing."""
    by_gen: dict[str, list[ScoredCandidate]] = {}
    for c in candidates:
        norm = normalize_greek_target(c.text)
        if not norm:
            continue
        gen = canonical_generator_family(c.source_generator)
        if gen == "spliced":
            continue
        by_gen.setdefault(gen, []).append(c)

    def _sort_key(c: ScoredCandidate) -> float:
        if c.total_score is not None:
            return float(c.total_score)
        if "fwd_n" in c.features:
            return float(c.features["fwd_n"])
        if "pbsmt_norm" in c.features:
            return float(c.features["pbsmt_norm"])
        return -10.0

    selected: list[tuple[ScoredCandidate, str, list[str]]] = []
    seen_norm: set[str] = set()
    # Deterministic generator ordering so v5, knn_mt, pbsmt each get balanced slots
    gen_order = sorted(
        by_gen.keys(),
        key=lambda g: (
            0 if g == "v5" else 1 if g == "knn_mt" else 2 if g == "pbsmt" else 3,
            g,
        ),
    )
    for gen in gen_order:
        ranked = sorted(by_gen[gen], key=_sort_key, reverse=True)
        taken = 0
        for c in ranked:
            norm = normalize_greek_target(c.text)
            if norm in seen_norm:
                continue
            words = norm.split()
            if len(words) < 2 * config.min_clause_words:
                continue
            seen_norm.add(norm)
            selected.append((c, gen, words))
            taken += 1
            if taken >= config.max_parents_per_gen:
                break
            if len(selected) >= config.max_total_parents:
                return selected
    return selected


def generate_clause_splices(
    morphemes: Sequence[CopticMorpheme],
    candidates: Sequence[ScoredCandidate],
    *,
    decoder: NeuralKoineDecoder | None = None,
    config: ClauseSpliceConfig | None = None,
    unit_id: str = "chunk",
) -> tuple[int, list[SplicedCandidateMeta]]:
    """Generate boundary-coherent clause-spliced candidates without rescoring.

    Returns ``(num_coptic_clauses, spliced_metas)``.
    """
    cfg = config or ClauseSpliceConfig()
    coptic_clauses = extract_coptic_clauses(morphemes, unit_id=unit_id)
    n_clauses = len(coptic_clauses)
    if n_clauses < 2 or not candidates:
        return n_clauses, []

    parents = _select_diverse_parents(candidates, cfg)
    if len(parents) < 2:
        return n_clauses, []

    existing_norms = {
        normalize_greek_target(c.text)
        for c in candidates
        if normalize_greek_target(c.text)
    }

    # Precompute Coptic clause relative boundaries & centers
    total_non_punct = sum(max(cl.non_punct_count, 1) for cl in coptic_clauses)
    cum = 0
    clause_rel_centers: list[float] = []
    boundary_rel_positions: list[float] = []
    seq_to_clause: dict[int, int] = {}
    for cl in coptic_clauses:
        sz = max(cl.non_punct_count, 1)
        clause_rel_centers.append((cum + 0.5 * sz) / max(total_non_punct, 1))
        cum += sz
        if cl.clause_idx < n_clauses - 1:
            boundary_rel_positions.append(cum / max(total_non_punct, 1))
        for sq in cl.orig_seqs:
            seq_to_clause[sq] = cl.clause_idx

    # Optional cross-attention alignment for all selected parents in one batched pass
    parent_word_dists: list[list[list[float]] | None] = [None] * len(parents)
    if decoder is not None:
        src_text, char_spans = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=decoder.ccl_lexicon,
            domain_tag=cfg.domain_tag,
            v1_draft=None,
            greekify=decoder._greekify,
            unaccented_hints=decoder._unaccented,
            native_gloss_hints=decoder.native_gloss_hints,
            target_tag=decoder._tgt_grc_tag,
            canonicalize_preps=decoder._canonicalize_preps,
            explicit_morph_cues=decoder._explicit_morph_cues,
            decompose_compounds=decoder._decompose_compounds,
            known_coptic_lemmas=decoder._known_coptic_lemmas or None,
            legacy_engine=decoder._inference_generation != "v5",
        )
        src_ids, tok_to_seq = decoder.tokenizer.encode_with_coptic_seq_map(
            src_text, char_spans
        )
        tgt_seqs: list[list[int]] = []
        for cand, _gen, words in parents:
            norm_s = " ".join(words)
            if cand.token_ids is not None and len(cand.token_ids) >= 2:
                # Re-encode if decoded words differ in count from token_ids word groups
                wgs = decoder.tokenizer.piece_word_groups(cand.token_ids)
                if len(wgs) == len(words):
                    tgt_seqs.append(list(cand.token_ids))
                    continue
            tgt_seqs.append(decoder.tokenizer.encode(decoder._norm_model_greek(norm_s)))

        attns = decoder._extract_cross_attention_batch(src_ids, tgt_seqs)
        for p_idx, ((_cand, _gen, words), seq, attn) in enumerate(
            zip(parents, tgt_seqs, attns, strict=True)
        ):
            wgs = decoder.tokenizer.piece_word_groups(seq)
            if attn and len(wgs) == len(words):
                parent_word_dists[p_idx] = _word_clause_distributions_from_attn(
                    attn=attn,
                    word_groups=wgs,
                    tok_to_seq=tok_to_seq,
                    seq_to_clause=seq_to_clause,
                    num_clauses=n_clauses,
                    clause_rel_centers=clause_rel_centers,
                )

    parent_boundaries = [
        find_greek_clause_boundaries(words, min_side_words=cfg.min_clause_words)
        for _c, _g, words in parents
    ]

    # Align every parent to every Coptic clause boundary b_k (k = 1..n_clauses-1)
    # aligned[b_idx][p_idx] = (split_idx, score, marker) | None
    aligned: list[list[tuple[int, float, str] | None]] = []
    for k in range(1, n_clauses):
        rel_pos = boundary_rel_positions[k - 1]
        exp_markers = coptic_clauses[k].expected_greek_markers
        row: list[tuple[int, float, str] | None] = []
        for p_idx, (_cand, _gen, words) in enumerate(parents):
            res = _align_boundary_index(
                words,
                parent_boundaries[p_idx],
                boundary_k=k,
                coptic_rel_pos=rel_pos,
                expected_markers=exp_markers,
                word_clause_dists=parent_word_dists[p_idx],
                min_side_words=cfg.min_clause_words,
            )
            if res is not None and res[1] >= cfg.min_alignment_score:
                row.append(res)
            else:
                row.append(None)
        aligned.append(row)

    proposed: dict[str, tuple[float, SplicedCandidateMeta]] = {}

    def _register_splice(priority: float, meta: SplicedCandidateMeta) -> None:
        norm = normalize_greek_target(meta.text)
        if not norm or norm in existing_norms:
            return
        prev = proposed.get(norm)
        if prev is None or priority > prev[0]:
            proposed[norm] = (priority, meta)

    # 1. Binary splices at each Coptic clause boundary k
    for b_offset, row in enumerate(aligned):
        clause_b = b_offset + 1
        for i in range(len(parents)):
            ai = row[i]
            if ai is None:
                continue
            cand_a, gen_a, words_a = parents[i]
            split_a, sc_a, mark_a = ai
            left_a = words_a[:split_a]

            for j in range(len(parents)):
                if i == j:
                    continue
                aj = row[j]
                if aj is None:
                    continue
                cand_b, gen_b, words_b = parents[j]
                split_b, sc_b, mark_b = aj
                right_b = words_b[split_b:]

                if _has_seam_artifact(left_a, right_b):
                    continue
                # Skip if right_b is identical to A's right or left_a == B's left
                if right_b == words_a[split_a:] or left_a == words_b[:split_b]:
                    continue
                # Require genuine content difference so splice adds diversity
                if (
                    _content_word_diff(right_b, words_a[split_a:]) == 0
                    and _content_word_diff(left_a, words_b[:split_b]) == 0
                ):
                    continue

                spliced_words = [*left_a, *right_b]
                min_len = max(3, int(0.70 * min(len(words_a), len(words_b))))
                max_len = int(1.30 * max(len(words_a), len(words_b))) + 2
                if not (min_len <= len(spliced_words) <= max_len):
                    continue

                spliced_txt = normalize_greek_target(" ".join(spliced_words))
                is_cross = gen_a != gen_b
                marker_match = (
                    0.20 if (mark_a == mark_b and mark_a != "cross_attn") else 0.0
                )
                cross_bonus = 0.25 if (cfg.prefer_cross_generator and is_cross) else 0.0
                # Prefer top-ranked parents (smaller i, j)
                rank_bonus = 0.10 / (1.0 + 0.35 * (i + j))
                avg_align = 0.5 * (sc_a + sc_b)
                priority = avg_align + marker_match + cross_bonus + rank_bonus

                _register_splice(
                    priority,
                    SplicedCandidateMeta(
                        text=spliced_txt,
                        parent_a_text=normalize_greek_target(cand_a.text),
                        parent_a_gen=gen_a,
                        parent_b_text=normalize_greek_target(cand_b.text),
                        parent_b_gen=gen_b,
                        splice_kind="binary",
                        clause_boundary_idx=clause_b,
                        left_segment=" ".join(left_a),
                        right_segment=" ".join(right_b),
                        boundary_marker=mark_b or mark_a,
                        alignment_score=round(avg_align, 4),
                        cross_generator=is_cross,
                    ),
                )

    # 2. 3-way middle-clause splices when chunk has >= 3 Coptic clauses
    if cfg.allow_middle_clause_splice and n_clauses >= 3:
        for b1 in range(len(aligned) - 1):
            b2 = b1 + 1
            row1 = aligned[b1]
            row2 = aligned[b2]
            for i in range(min(len(parents), 4)):
                a1 = row1[i]
                a2 = row2[i]
                if a1 is None or a2 is None or a2[0] - a1[0] < cfg.min_clause_words:
                    continue
                cand_a, gen_a, words_a = parents[i]
                left_a = words_a[: a1[0]]
                right_a = words_a[a2[0] :]

                for j in range(len(parents)):
                    if i == j:
                        continue
                    b1_j = row1[j]
                    b2_j = row2[j]
                    if (
                        b1_j is None
                        or b2_j is None
                        or b2_j[0] - b1_j[0] < cfg.min_clause_words
                    ):
                        continue
                    cand_b, gen_b, words_b = parents[j]
                    mid_b = words_b[b1_j[0] : b2_j[0]]
                    mid_a = words_a[a1[0] : a2[0]]
                    if mid_b == mid_a or _content_word_diff(mid_b, mid_a) == 0:
                        continue
                    if _has_seam_artifact(left_a, mid_b) or _has_seam_artifact(
                        mid_b, right_a
                    ):
                        continue
                    spliced_words = [*left_a, *mid_b, *right_a]
                    min_len = max(4, int(0.70 * min(len(words_a), len(words_b))))
                    max_len = int(1.30 * max(len(words_a), len(words_b))) + 2
                    if not (min_len <= len(spliced_words) <= max_len):
                        continue

                    spliced_txt = normalize_greek_target(" ".join(spliced_words))
                    is_cross = gen_a != gen_b
                    avg_align = 0.25 * (a1[1] + a2[1] + b1_j[1] + b2_j[1])
                    cross_bonus = (
                        0.25 if (cfg.prefer_cross_generator and is_cross) else 0.0
                    )
                    priority = avg_align + cross_bonus + 0.05

                    _register_splice(
                        priority,
                        SplicedCandidateMeta(
                            text=spliced_txt,
                            parent_a_text=normalize_greek_target(cand_a.text),
                            parent_a_gen=gen_a,
                            parent_b_text=normalize_greek_target(cand_b.text),
                            parent_b_gen=gen_b,
                            splice_kind="middle_clause",
                            clause_boundary_idx=b1 + 1,
                            left_segment=" ".join(left_a),
                            right_segment=" ".join(right_a),
                            middle_segment=" ".join(mid_b),
                            boundary_marker=b1_j[2] or a1[2],
                            alignment_score=round(avg_align, 4),
                            cross_generator=is_cross,
                        ),
                    )

    ranked_metas = [
        meta
        for _prio, meta in sorted(
            proposed.values(), key=lambda kv: (kv[0], kv[1].text), reverse=True
        )
    ]
    return n_clauses, ranked_metas[: cfg.max_splices_per_chunk]


def rescore_candidates_with_v5(
    decoder: NeuralKoineDecoder,
    morphemes: Sequence[CopticMorpheme],
    texts: Sequence[str],
    *,
    source_generator: str = "spliced",
    stage_name: str = "clause_splice",
    domain_tag: str = "<DOM_NT>",
) -> list[ScoredCandidate]:
    """Score arbitrary Greek candidate strings with frozen ``model-v5`` full reranker.

    Computes apples-to-apples 5-seed forward ensemble (``fwd_n``), 6L ``koine-lm``
    (``lm_n``), reverse noisy-channel (``rev_n``), ``KoineAgreementCritic``
    (``agree_pen``), bipartite lexicon coverage (``bip_bonus``), loanword coverage
    (``loan_bonus``), and all structural penalties identical to ``model-v5``.
    """
    if not texts or not morphemes:
        return []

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
    src_text, char_spans = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=decoder.ccl_lexicon,
        domain_tag=domain_tag,
        v1_draft=None,
        greekify=decoder._greekify,
        unaccented_hints=decoder._unaccented,
        native_gloss_hints=decoder.native_gloss_hints,
        target_tag=decoder._tgt_grc_tag,
        canonicalize_preps=decoder._canonicalize_preps,
        explicit_morph_cues=decoder._explicit_morph_cues,
        decompose_compounds=decoder._decompose_compounds,
        known_coptic_lemmas=decoder._known_coptic_lemmas or None,
        legacy_engine=decoder._inference_generation != "v5",
    )
    src_ids, tok_to_seq = decoder.tokenizer.encode_with_coptic_seq_map(
        src_text, char_spans
    )

    beam_hyps: list[tuple[list[int], float]] = []
    for txt in texts:
        norm_g = decoder._norm_model_greek(txt)
        if not norm_g:
            continue
        seq = decoder.tokenizer.encode(norm_g)
        beam_hyps.append((seq, 0.0))

    if not beam_hyps:
        return []

    records: list[ScoredCandidate] = []
    decoder._rerank_candidates(
        src_ids=src_ids,
        coptic_only_text=coptic_only_text,
        morphemes=morphemes,
        beam_hyps=beam_hyps,
        v1_candidate_text=None,
        tok_to_seq=tok_to_seq,
        stage_records=records,
        stage_name=stage_name,
        source_generator=source_generator,
    )
    records.sort(
        key=lambda r: float(r.total_score) if r.total_score is not None else -1e9,
        reverse=True,
    )
    return records


def splice_and_rescore_chunk(
    *,
    unit_id: str,
    chunk_idx: int,
    morphemes: Sequence[CopticMorpheme],
    candidates: Sequence[ScoredCandidate],
    decoder: NeuralKoineDecoder | None = None,
    config: ClauseSpliceConfig | None = None,
) -> ClauseSpliceResult:
    """Run clause-level splicing on one chunk and rescore with frozen ``model-v5``."""
    cfg = config or ClauseSpliceConfig()
    n_clauses, metas = generate_clause_splices(
        morphemes,
        candidates,
        decoder=decoder,
        config=cfg,
        unit_id=unit_id,
    )
    if not metas:
        return ClauseSpliceResult(
            unit_id=unit_id,
            chunk_idx=chunk_idx,
            num_coptic_clauses=n_clauses,
        )

    meta_by_norm = {normalize_greek_target(m.text): m for m in metas}
    if decoder is not None:
        rescored = rescore_candidates_with_v5(
            decoder,
            morphemes,
            [m.text for m in metas],
            source_generator="spliced",
            stage_name="clause_splice",
            domain_tag=cfg.domain_tag,
        )
        # Attach splice provenance diagnostics onto features
        enriched: list[ScoredCandidate] = []
        for rec in rescored:
            norm_r = normalize_greek_target(rec.text)
            m = meta_by_norm.get(norm_r)
            feats = dict(rec.features)
            if m is not None:
                feats["splice_align_score"] = m.alignment_score
                feats["splice_cross_gen"] = 1.0 if m.cross_generator else 0.0
                feats["splice_boundary_idx"] = float(m.clause_boundary_idx)
            enriched.append(rec.model_copy(update={"features": feats}))
        return ClauseSpliceResult(
            unit_id=unit_id,
            chunk_idx=chunk_idx,
            num_coptic_clauses=n_clauses,
            spliced_candidates=enriched,
            spliced_meta=meta_by_norm,
        )

    # Offline/no-decoder fallback (for unit tests)
    offline_cands = [
        ScoredCandidate(
            text=m.text,
            source_generator="spliced",
            stage="clause_splice",
            features={
                "splice_align_score": m.alignment_score,
                "splice_cross_gen": 1.0 if m.cross_generator else 0.0,
                "splice_boundary_idx": float(m.clause_boundary_idx),
            },
            total_score=m.alignment_score,
        )
        for m in metas
    ]
    return ClauseSpliceResult(
        unit_id=unit_id,
        chunk_idx=chunk_idx,
        num_coptic_clauses=n_clauses,
        spliced_candidates=offline_cands,
        spliced_meta=meta_by_norm,
    )
