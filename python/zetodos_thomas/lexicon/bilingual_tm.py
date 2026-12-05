# SPDX-License-Identifier: Apache-2.0
"""Sealed runtime multi-granularity bilingual retrieval TM & contextual sense scorer.

Strictly zero-leakage and sealed from eval, fragments, and experiments:
loads prebuilt zero-leakage NT-train + OT-train retrieval tables (optionally
sharded under <max_bytes .json.gz files) and computes:
  - tm_phrase_hit_rate
  - tm_dep_hit_rate
  - ctx_sense_log_odds
  - ctx_sense_clash_pen
  - tm_morph_hit_rate (when morph pattern shards are present)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from zetodos_thomas.align.lemma_aligner import coarse_coptic_pos, coarse_greek_pos
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.ud_parser import CopticDependencyParser
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.corpus import _ASCII_OCR_RE, normalize_greek_target
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    GreekMorphFeatures,
    GreekUnit,
)

_PUNCT_STRIP_RE = re.compile(r"[()\[\]<>·.,;;:!?\"'«»—–-]+")

# Coptic POS tags whose grammatical identity is preserved in retrieval keys & skeletons
_CUE_POS: frozenset[str] = frozenset(
    {
        "APST",
        "FUT",
        "CPRET",
        "AAOR",
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "CREL",
        "CCIRC",
        "CFOC",
        "ACAUS",
        "ACOND",
        "ACOND_PPERS",
        "ACONJ",
        "ACONJ_PPERS",
        "AOPT",
        "AOPT_PPERS",
        "AJUS",
        "ALIM",
        "APREC",
        "AFUTCONJ",
        "VSTAT",
        "VIMP",
        "V",
        "ART",
        "PPOS",
        "PDEM",
        "PPERS",
        "PPERO",
        "PPERI",
        "PINT",
        "PREP",
        "CONJ",
        "PTC",
        "EXIST",
        "COP",
        "NUM",
    }
)

# Content Coptic POS eligible for word-sense modeling and clause context
COPTIC_CONTENT_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VIMP", "VBD", "ADV", "IMOD"}
)

# Meaningful Coptic POS for phrase extraction filtering (content + polarity + exist)
_PHRASE_ANCHOR_POS: frozenset[str] = COPTIC_CONTENT_POS | frozenset(
    {"NEG", "ANEGPST", "ANEGAOR", "ANEGJUS", "ANEGOPT", "EXIST", "NUM"}
)

# Greek content POS for sense modeling, UD triples, and co-occurrence
GREEK_CONTENT_POS: frozenset[str] = frozenset({"N-", "NPROP", "V-", "A-", "D-"})

# Structural Greek bare lemmas preserved in morph templates & phrase key matching
_GREEK_NEG_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "ουκ",
        "ουχ",
        "ουχι",
        "μη",
        "ουδεις",
        "μηδεις",
        "ουδε",
        "μηδε",
        "ουτε",
        "μητε",
        "ουκετι",
        "μηκετι",
        "ουπω",
        "ουδεποτε",
    }
)
_GREEK_STRUCT_BARE: frozenset[str] = _GREEK_NEG_BARE | frozenset(
    {
        "εαν",
        "ει",
        "ινα",
        "οτι",
        "οταν",
        "ως",
        "ωσπερ",
        "καθως",
        "εως",
        "αλλα",
        "γαρ",
        "ουν",
        "ειμι",
        "ο",
    }
)
_GREEK_STOP_SENSE_BARE: frozenset[str] = frozenset(
    {
        "ο",
        "και",
        "δε",
        "αυτος",
        "ουτος",
        "εγω",
        "συ",
        "τις",
        "ος",
        "τε",
        "μεν",
        "γαρ",
        "ουν",
        "εν",
        "εις",
        "εκ",
        "επι",
        "προς",
        "απο",
        "δια",
        "μετα",
        "κατα",
        "περι",
        "υπο",
        "παρα",
    }
)

# Core Koine prepositions tracked as verb-frame co-occurrences (`prep:<bare>`)
TRACKED_GREEK_PREPS: frozenset[str] = frozenset(
    {
        "εις",
        "εν",
        "εκ",
        "απο",
        "επι",
        "προς",
        "περι",
        "μετα",
        "δια",
        "κατα",
        "υπο",
        "παρα",
        "υπερ",
        "προ",
        "συν",
        "εως",
    }
)

# Clause-splitting punctuation / strong conjunctions for Coptic local clause window
_COPTIC_CLAUSE_BREAK_POS: frozenset[str] = frozenset({"PUNCT"})


def norm_greek_lemma(lemma: str) -> str:
    """Canonical diacritic-stripped lowercase Greek lemma with final sigma."""
    if not lemma:
        return ""
    cleaned = _PUNCT_STRIP_RE.sub("", unicodedata.normalize("NFC", lemma)).strip()
    if not cleaned:
        return ""
    bare = strip_greek_to_bare(cleaned)
    if " " in bare:
        bare = bare.split()[0]
    return bare


def hash_unit_ids(unit_ids: Iterable[str]) -> str:
    """Deterministic SHA-256 digest matching ``holdouts._hash_unit_ids``."""
    payload = "\n".join(sorted(set(unit_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def coptic_retrieval_cpos(pos: str) -> str:
    """Return canonical Coptic POS tag for retrieval keys and morph skeletons."""
    if pos in {"N", "NPROP"}:
        return "N"
    if pos == "VBD":
        return "V"
    if pos in {"ADV", "IMOD"}:
        return "ADV"
    if pos in _CUE_POS:
        return pos
    return coarse_coptic_pos(pos)


@dataclass(frozen=True)
class CopticRetrievalToken:
    """One non-punctuation Coptic morpheme prepared for multi-granularity retrieval."""

    orig_idx: int
    seq: int
    norm: str
    lemma: str
    pos: str
    cpos: str
    key: str  # lemma|cpos
    lang: str | None = None


@dataclass(frozen=True)
class GreekRetrievalToken:
    """One normalized Greek token with bare/canonical lemma and morph features."""

    surface: str
    lemma_canon: str
    lemma_bare: str
    pos: str
    morph: GreekMorphFeatures
    align_key: str  # lemma_bare|gpos


@dataclass(frozen=True)
class CopticUdArc:
    """One Coptic UD arc with optional case-marker preposition collapse."""

    head_idx: int  # index in original morpheme sequence
    child_idx: int  # index in original morpheme sequence
    dep_rel: str  # raw UD relation (e.g. 'obl', 'obj', 'nmod')
    rel_with_case: str  # case-collapsed relation (e.g. 'obl:ⲉ', 'obj:ⲛ')


@dataclass(frozen=True)
class PhraseTarget:
    """One attested Greek construction for a Coptic 2--6-morpheme phrase."""

    greek_lemmas: tuple[str, ...]  # bare Greek lemmas of target span
    key_lemmas: tuple[str, ...]  # content/negation bare lemmas for matching
    best_surface: str  # most frequent polytonic Greek surface
    nt_clean: float
    nt_syn: float
    ot: float

    def weighted_count(
        self, *, nt_weight: float = 3.0, exclude_synoptic: bool = False
    ) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt_weight * nt + self.ot

    def raw_count(self, *, exclude_synoptic: bool = False) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt + self.ot


@dataclass(frozen=True)
class MorphPatternTarget:
    """One attested Greek morphosyntactic template for a Coptic POS skeleton."""

    greek_template: str
    nt_clean: float
    nt_syn: float
    ot: float

    def weighted_count(
        self, *, nt_weight: float = 3.0, exclude_synoptic: bool = False
    ) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt_weight * nt + self.ot

    def raw_count(self, *, exclude_synoptic: bool = False) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt + self.ot


@dataclass(frozen=True)
class DepTripleTarget:
    """One attested Greek lemma pair aligned to a lexicalized Coptic UD triple."""

    head_greek_bare: str
    child_greek_bare: str
    head_greek_canon: str
    child_greek_canon: str
    nt_clean: float
    nt_syn: float
    ot: float

    def weighted_count(
        self, *, nt_weight: float = 3.0, exclude_synoptic: bool = False
    ) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt_weight * nt + self.ot

    def raw_count(self, *, exclude_synoptic: bool = False) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt + self.ot


@dataclass(frozen=True)
class DepPosTarget:
    """One attested Greek head sense for a Coptic UD valency pattern."""

    head_greek_bare: str
    head_greek_canon: str
    head_greek_pos: str
    nt_clean: float
    nt_syn: float
    ot: float

    def weighted_count(
        self, *, nt_weight: float = 3.0, exclude_synoptic: bool = False
    ) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt_weight * nt + self.ot


@dataclass(frozen=True)
class SenseEntry:
    """One competing Greek target sense of a Coptic lemma with provenance counts."""

    greek_bare: str
    greek_canon: str
    greek_pos: str
    nt_clean: float
    nt_syn: float
    ot: float
    lexicon_prior: float = 0.0  # >0 when attested in CCL loanwords or CCLxStrong's

    def weighted_count(
        self, *, nt_weight: float = 3.0, exclude_synoptic: bool = False
    ) -> float:
        nt = self.nt_clean if exclude_synoptic else (self.nt_clean + self.nt_syn)
        return nt_weight * nt + self.ot + self.lexicon_prior


@dataclass(frozen=True)
class RetrievalIndexMetadata:
    """Provenance, zero-leakage verification, and size statistics for the index."""

    schema_version: str = "1"
    nt_unit_count: int = 0
    nt_clean_unit_count: int = 0
    nt_synoptic_unit_count: int = 0
    ot_unit_count: int = 0
    patristic_greek_sentences: int = 0
    greek_cooc_total_sents_clean: int = 0
    greek_cooc_total_sents_syn: int = 0
    exclude_synoptic_at_build: bool = False
    nt_weight: float = 3.0
    nt_train_unit_ids_sha256: str = ""
    ot_train_unit_ids_sha256: str = ""
    v5_nt_provenance_match: bool = False
    v5_ot_provenance_match: bool = False
    blind_excluded_count: int = 0
    verified_zero_overlap_blind: bool = False
    phrase_source_count: int = 0
    phrase_pair_count: int = 0
    morph_pattern_source_count: int = 0
    morph_pattern_pair_count: int = 0
    dep_triple_source_count: int = 0
    dep_triple_pair_count: int = 0
    dep_pos_source_count: int = 0
    dep_pos_pair_count: int = 0
    polysemous_lemma_count: int = 0
    total_sense_entries: int = 0
    coptic_ctx_feature_count: int = 0
    greek_cooc_lemma_count: int = 0
    greek_cooc_pair_count: int = 0
    build_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "nt_unit_count": self.nt_unit_count,
            "nt_clean_unit_count": self.nt_clean_unit_count,
            "nt_synoptic_unit_count": self.nt_synoptic_unit_count,
            "ot_unit_count": self.ot_unit_count,
            "patristic_greek_sentences": self.patristic_greek_sentences,
            "greek_cooc_total_sents_clean": self.greek_cooc_total_sents_clean,
            "greek_cooc_total_sents_syn": self.greek_cooc_total_sents_syn,
            "exclude_synoptic_at_build": self.exclude_synoptic_at_build,
            "nt_weight": self.nt_weight,
            "nt_train_unit_ids_sha256": self.nt_train_unit_ids_sha256,
            "ot_train_unit_ids_sha256": self.ot_train_unit_ids_sha256,
            "v5_nt_provenance_match": self.v5_nt_provenance_match,
            "v5_ot_provenance_match": self.v5_ot_provenance_match,
            "blind_excluded_count": self.blind_excluded_count,
            "verified_zero_overlap_blind": self.verified_zero_overlap_blind,
            "phrase_source_count": self.phrase_source_count,
            "phrase_pair_count": self.phrase_pair_count,
            "morph_pattern_source_count": self.morph_pattern_source_count,
            "morph_pattern_pair_count": self.morph_pattern_pair_count,
            "dep_triple_source_count": self.dep_triple_source_count,
            "dep_triple_pair_count": self.dep_triple_pair_count,
            "dep_pos_source_count": self.dep_pos_source_count,
            "dep_pos_pair_count": self.dep_pos_pair_count,
            "polysemous_lemma_count": self.polysemous_lemma_count,
            "total_sense_entries": self.total_sense_entries,
            "coptic_ctx_feature_count": self.coptic_ctx_feature_count,
            "greek_cooc_lemma_count": self.greek_cooc_lemma_count,
            "greek_cooc_pair_count": self.greek_cooc_pair_count,
            "build_seconds": self.build_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetrievalIndexMetadata:
        return cls(
            schema_version=str(data.get("schema_version", "1")),
            nt_unit_count=int(data.get("nt_unit_count", 0)),
            nt_clean_unit_count=int(data.get("nt_clean_unit_count", 0)),
            nt_synoptic_unit_count=int(data.get("nt_synoptic_unit_count", 0)),
            ot_unit_count=int(data.get("ot_unit_count", 0)),
            patristic_greek_sentences=int(data.get("patristic_greek_sentences", 0)),
            greek_cooc_total_sents_clean=int(
                data.get("greek_cooc_total_sents_clean", 0)
            ),
            greek_cooc_total_sents_syn=int(data.get("greek_cooc_total_sents_syn", 0)),
            exclude_synoptic_at_build=bool(
                data.get("exclude_synoptic_at_build", False)
            ),
            nt_weight=float(data.get("nt_weight", 3.0)),
            nt_train_unit_ids_sha256=str(data.get("nt_train_unit_ids_sha256", "")),
            ot_train_unit_ids_sha256=str(data.get("ot_train_unit_ids_sha256", "")),
            v5_nt_provenance_match=bool(data.get("v5_nt_provenance_match", False)),
            v5_ot_provenance_match=bool(data.get("v5_ot_provenance_match", False)),
            blind_excluded_count=int(data.get("blind_excluded_count", 0)),
            verified_zero_overlap_blind=bool(
                data.get("verified_zero_overlap_blind", False)
            ),
            phrase_source_count=int(data.get("phrase_source_count", 0)),
            phrase_pair_count=int(data.get("phrase_pair_count", 0)),
            morph_pattern_source_count=int(data.get("morph_pattern_source_count", 0)),
            morph_pattern_pair_count=int(data.get("morph_pattern_pair_count", 0)),
            dep_triple_source_count=int(data.get("dep_triple_source_count", 0)),
            dep_triple_pair_count=int(data.get("dep_triple_pair_count", 0)),
            dep_pos_source_count=int(data.get("dep_pos_source_count", 0)),
            dep_pos_pair_count=int(data.get("dep_pos_pair_count", 0)),
            polysemous_lemma_count=int(data.get("polysemous_lemma_count", 0)),
            total_sense_entries=int(data.get("total_sense_entries", 0)),
            coptic_ctx_feature_count=int(data.get("coptic_ctx_feature_count", 0)),
            greek_cooc_lemma_count=int(data.get("greek_cooc_lemma_count", 0)),
            greek_cooc_pair_count=int(data.get("greek_cooc_pair_count", 0)),
            build_seconds=float(data.get("build_seconds", 0.0)),
        )


def coptic_retrieval_tokens(
    morphemes: Sequence[CopticMorpheme],
) -> list[CopticRetrievalToken]:
    """Convert Coptic morphemes to clean non-punctuation retrieval tokens."""
    out: list[CopticRetrievalToken] = []
    for idx, m in enumerate(morphemes):
        if m.pos == "PUNCT":
            continue
        norm = normalize_coptic(m.norm).replace("\u2cff", "")
        lem = normalize_coptic(m.lemma).replace("\u2cff", "") or norm
        if not lem:
            continue
        cpos = coptic_retrieval_cpos(m.pos)
        seq_val = m.seq if m.seq >= 0 else idx
        out.append(
            CopticRetrievalToken(
                orig_idx=idx,
                seq=seq_val,
                norm=norm,
                lemma=lem,
                pos=m.pos,
                cpos=cpos,
                key=f"{lem}|{cpos}",
                lang=m.lang,
            )
        )
    return out


def _resolve_head_indices(morphemes: Sequence[CopticMorpheme]) -> list[int | None]:
    """Resolve ``m.head_seq`` robustly to 0-based indices into ``morphemes``.

    Handles both full units (where ``head_seq`` is a 0-based morpheme index)
    and chunk slices (where ``m.seq`` preserves original unit offsets).
    """
    n = len(morphemes)
    if n == 0:
        return []
    seqs = [m.seq for m in morphemes]
    has_unique_seqs = len(set(seqs)) == n and all(s >= 0 for s in seqs)
    seq_to_idx = {s: i for i, s in enumerate(seqs)} if has_unique_seqs else {}
    min_seq = min(seqs) if has_unique_seqs else 0

    resolved: list[int | None] = []
    for i, m in enumerate(morphemes):
        h = m.head_seq
        if h is None:
            resolved.append(None)
            continue
        if has_unique_seqs and (min_seq > 0 or h in seq_to_idx):
            hi = seq_to_idx.get(h)
            resolved.append(hi if hi is not None and hi != i else None)
        elif 0 <= h < n and h != i:
            resolved.append(h)
        else:
            resolved.append(None)
    return resolved


def extract_coptic_ud_arcs(morphemes: Sequence[CopticMorpheme]) -> list[CopticUdArc]:
    """Extract UD dependency arcs with standard ``rel:case`` preposition collapse."""
    n = len(morphemes)
    if n == 0:
        return []
    heads = _resolve_head_indices(morphemes)

    # First locate case-marking prepositions attached to each nominal/pronominal head
    case_prep_by_node: dict[int, str] = {}
    for i, h in enumerate(heads):
        if h is None:
            continue
        m = morphemes[i]
        if m.pos == "PREP" and (m.dep_rel in {"case", "mark"} or not m.dep_rel):
            p_lem = normalize_coptic(m.lemma).replace("\u2cff", "") or normalize_coptic(
                m.norm
            ).replace("\u2cff", "")
            if p_lem and h not in case_prep_by_node:
                case_prep_by_node[h] = p_lem

    arcs: list[CopticUdArc] = []
    for i, h in enumerate(heads):
        if h is None:
            continue
        m_c = morphemes[i]
        m_h = morphemes[h]
        if m_c.pos == "PUNCT" or m_h.pos == "PUNCT":
            continue
        rel = (m_c.dep_rel or "dep").strip()
        p_lem = case_prep_by_node.get(i)
        rel_case = f"{rel}:{p_lem}" if p_lem and rel in {"obl", "obj", "nmod"} else rel
        arcs.append(
            CopticUdArc(
                head_idx=h,
                child_idx=i,
                dep_rel=rel,
                rel_with_case=rel_case,
            )
        )
    return arcs


def extract_coptic_context_features(
    morphemes: Sequence[CopticMorpheme],
    target_idx: int,
    *,
    arcs: Sequence[CopticUdArc] | None = None,
) -> dict[str, list[str]]:
    """Extract 4-channel Coptic context features for ``morphemes[target_idx]``.

    Channels:
      - ``pos``: target morpheme fine POS (e.g. ``pos:N``, ``pos:V``, ``pos:VIMP``).
      - ``loc``: immediate left/right POS & lemma + next content lemma within +4.
      - ``ud``: own UD relation, UD head lemma, and child ``rel:case|cpos`` + lemma.
      - ``bow``: same-clause (or ±10 non-punct window) content Coptic lemmas.
    """
    n = len(morphemes)
    if not (0 <= target_idx < n):
        return {"pos": [], "loc": [], "ud": [], "bow": []}

    m = morphemes[target_idx]
    pos_feats = [f"pos:{m.pos}"]

    # Build non-punctuation sequence and map original idx -> dense position
    dense: list[tuple[int, str, str, str]] = []
    orig_to_dense: dict[int, int] = {}
    for idx, tok in enumerate(morphemes):
        if tok.pos == "PUNCT":
            continue
        lem = normalize_coptic(tok.lemma).replace("\u2cff", "") or normalize_coptic(
            tok.norm
        ).replace("\u2cff", "")
        if not lem:
            continue
        orig_to_dense[idx] = len(dense)
        dense.append((idx, lem, tok.pos, coptic_retrieval_cpos(tok.pos)))

    d_pos = orig_to_dense.get(target_idx)
    loc_feats: list[str] = []
    bow_feats: list[str] = []

    if d_pos is not None:
        if d_pos > 0:
            _, l1_lem, l1_pos, _ = dense[d_pos - 1]
            loc_feats.append(f"l1p:{l1_pos}")
            loc_feats.append(f"l1l:{l1_lem}")
        else:
            loc_feats.append("l1p:BOS")

        if d_pos + 1 < len(dense):
            _, r1_lem, r1_pos, _ = dense[d_pos + 1]
            loc_feats.append(f"r1p:{r1_pos}")
            loc_feats.append(f"r1l:{r1_lem}")
        else:
            loc_feats.append("r1p:EOS")

        # Next content lemma within +1..+4 non-punct morphemes (skips PREP/ART/PPOS)
        for step in range(1, 5):
            if d_pos + step >= len(dense):
                break
            _, n_lem, n_pos, _ = dense[d_pos + step]
            if n_pos in COPTIC_CONTENT_POS:
                loc_feats.append(f"rc:{n_lem}")
                break

        # Bag of content lemmas within ±10 non-punct morphemes
        seen_bow: set[str] = set()
        lo = max(0, d_pos - 10)
        hi = min(len(dense), d_pos + 11)
        for j in range(lo, hi):
            if j == d_pos:
                continue
            _, o_lem, o_pos, _ = dense[j]
            if o_pos in COPTIC_CONTENT_POS and o_lem not in seen_bow:
                seen_bow.add(o_lem)
                bow_feats.append(f"w:{o_lem}")

    # UD channel features
    ud_feats: list[str] = []
    arc_list = list(arcs) if arcs is not None else extract_coptic_ud_arcs(morphemes)
    seen_ud: set[str] = set()
    for arc in arc_list:
        if arc.child_idx == target_idx:
            for f in (f"rel:{arc.rel_with_case}", f"rel:{arc.dep_rel}"):
                if f not in seen_ud:
                    seen_ud.add(f)
                    ud_feats.append(f)
            hm = morphemes[arc.head_idx]
            if hm.pos in COPTIC_CONTENT_POS:
                h_lem = normalize_coptic(hm.lemma).replace("\u2cff", "")
                if h_lem:
                    f = f"hd:{h_lem}"
                    if f not in seen_ud:
                        seen_ud.add(f)
                        ud_feats.append(f)
        elif arc.head_idx == target_idx:
            cm = morphemes[arc.child_idx]
            c_cpos = coptic_retrieval_cpos(cm.pos)
            c_lem = normalize_coptic(cm.lemma).replace("\u2cff", "")
            for r_tag in (arc.rel_with_case, arc.dep_rel):
                f_cr = f"cr:{r_tag}|{c_cpos}"
                if f_cr not in seen_ud:
                    seen_ud.add(f_cr)
                    ud_feats.append(f_cr)
                if c_lem and cm.pos in (
                    COPTIC_CONTENT_POS | {"PREP", "COP", "NEG", "FUT", "APST"}
                ):
                    f_cl = f"cl:{r_tag}|{c_lem}"
                    if f_cl not in seen_ud:
                        seen_ud.add(f_cl)
                        ud_feats.append(f_cl)

    return {
        "pos": pos_feats,
        "loc": loc_feats,
        "ud": ud_feats,
        "bow": bow_feats,
    }


def greek_morph_template_token(tok: GreekRetrievalToken) -> str:
    """Compact Greek morphosyntactic token for Layer 2 construction templates."""
    if tok.lemma_bare in _GREEK_STRUCT_BARE:
        return tok.lemma_bare
    pos = tok.pos
    if pos == "V-":
        mood = tok.morph.mood or "I"
        if mood == "I" and tok.morph.tense in {"F", "A", "P", "I", "X"}:
            return f"V:{mood}:{tok.morph.tense}"
        return f"V:{mood}"
    if pos in {"N-", "NPROP"}:
        return "N"
    if pos == "A-":
        return "A"
    if pos == "D-":
        return "D"
    if pos == "P-":
        return "P"
    if pos in {"RP", "RD", "RI", "RR"}:
        return "PRO"
    if pos == "RA":
        return "ο"
    if pos == "C-":
        return "C"
    return pos


def prepare_greek_retrieval_tokens(
    unit: GreekUnit,
    *,
    morph_tagger: KoineMorphTagger | None = None,
    analyzer_inflector: GreekInflector | None = None,
) -> list[GreekRetrievalToken]:
    """Prepare normalized Greek tokens with lemmas & morph via tagger/inflector."""
    # Check if MorphGNT-style gold annotations are already populated
    has_gold = any(t.morph.pos != "UNK" and bool(t.lemma) for t in unit.tokens)
    surfaces: list[str] = []
    raw_toks: list[Any] = []
    for tok in unit.tokens:
        raw_surf = tok.normalized or tok.surface
        surf = normalize_greek_target(raw_surf)
        if not surf or _ASCII_OCR_RE.search(surf):
            continue
        if len(surf) >= 3 and surf.isupper():
            surf = surf.lower()
        parts = surf.split()
        if parts:
            surf = parts[0]
        if not surf:
            continue
        surfaces.append(surf)
        raw_toks.append(tok)

    if not surfaces:
        return []

    tagged: list[tuple[str, GreekMorphFeatures]] | None = None
    if not has_gold and morph_tagger is not None:
        tagged = morph_tagger.tag_sentence(surfaces)

    out: list[GreekRetrievalToken] = []
    for i, (surf, tok) in enumerate(zip(surfaces, raw_toks, strict=True)):
        lemma_canon = unicodedata.normalize("NFC", tok.lemma) if tok.lemma else ""
        mf = tok.morph
        if tagged is not None and i < len(tagged):
            t_lem, t_mf = tagged[i]
            if t_lem and t_mf.pos != "UNK":
                lemma_canon = unicodedata.normalize("NFC", t_lem)
                mf = t_mf
        elif (mf.pos == "UNK" or not lemma_canon) and analyzer_inflector is not None:
            parses = analyzer_inflector.analyze_surface(surf)
            if parses and parses[0][1].pos != "UNK":
                lemma_canon = unicodedata.normalize("NFC", parses[0][0])
                mf = parses[0][1]
        if not lemma_canon:
            lemma_canon = surf.lower()
        bare = norm_greek_lemma(lemma_canon) or norm_greek_lemma(surf)
        if not bare:
            continue
        gpos = coarse_greek_pos(mf.pos)
        out.append(
            GreekRetrievalToken(
                surface=surf,
                lemma_canon=lemma_canon,
                lemma_bare=bare,
                pos=mf.pos,
                morph=mf,
                align_key=f"{bare}|{gpos}",
            )
        )
    return out


def tag_greek_text_tokens(
    greek_text: str,
    *,
    morph_tagger: KoineMorphTagger | None = None,
    analyzer_inflector: GreekInflector | None = None,
) -> list[GreekRetrievalToken]:
    """Analyze a raw Greek sentence string into ``GreekRetrievalToken`` list."""
    cleaned = normalize_greek_target(greek_text)
    if not cleaned:
        return []
    words = [w for w in cleaned.split() if w and not _ASCII_OCR_RE.search(w)]
    if not words:
        return []
    words = [w.lower() if len(w) >= 3 and w.isupper() else w for w in words]

    if morph_tagger is not None:
        tagged = morph_tagger.tag_sentence(words)
        out: list[GreekRetrievalToken] = []
        for w, (lem, mf) in zip(words, tagged, strict=True):
            canon = unicodedata.normalize("NFC", lem) if lem else w.lower()
            bare = norm_greek_lemma(canon) or norm_greek_lemma(w)
            if not bare:
                continue
            out.append(
                GreekRetrievalToken(
                    surface=w,
                    lemma_canon=canon,
                    lemma_bare=bare,
                    pos=mf.pos,
                    morph=mf,
                    align_key=f"{bare}|{coarse_greek_pos(mf.pos)}",
                )
            )
        return out

    out = []
    for w in words:
        canon = w.lower()
        mf = GreekMorphFeatures(pos="UNK")
        if analyzer_inflector is not None:
            parses = analyzer_inflector.analyze_surface(w)
            if parses and parses[0][1].pos != "UNK":
                canon = unicodedata.normalize("NFC", parses[0][0])
                mf = parses[0][1]
        bare = norm_greek_lemma(canon) or norm_greek_lemma(w)
        if not bare:
            continue
        out.append(
            GreekRetrievalToken(
                surface=w,
                lemma_canon=canon,
                lemma_bare=bare,
                pos=mf.pos,
                morph=mf,
                align_key=f"{bare}|{coarse_greek_pos(mf.pos)}",
            )
        )
    return out


def _key_greek_lemmas(tokens: Sequence[GreekRetrievalToken]) -> tuple[str, ...]:
    """Return non-article meaningful bare lemmas for phrase hit verification."""
    keys: list[str] = []
    for t in tokens:
        if t.pos in GREEK_CONTENT_POS or t.lemma_bare in _GREEK_NEG_BARE:
            keys.append(t.lemma_bare)
        elif t.pos in {"P-", "C-", "RP", "RD", "RI", "RR"} and t.lemma_bare not in {
            "και",
            "δε",
            "ο",
        }:
            keys.append(t.lemma_bare)
    return tuple(keys)


def _add_counts(
    bucket: list[float], *, domain: str, is_synoptic: bool, w: float = 1.0
) -> None:
    if domain == "N":
        if is_synoptic:
            bucket[1] += w
        else:
            bucket[0] += w
    else:
        bucket[2] += w


class BilingualRetrievalIndex:
    """Offline 4-layer bilingual retrieval TM & contextual word-sense index.

    Every layer preserves separate ``(nt_clean, nt_syn, ot)`` counts so
    ``exclude_synoptic_thomas=True`` strictly removes all Synoptic-Thomas
    parallel contributions at O(1) lookup cost.
    """

    def __init__(
        self,
        *,
        phrases: dict[str, list[PhraseTarget]],
        phrase_src_totals: dict[str, tuple[float, float, float]],
        morph_patterns: dict[str, list[MorphPatternTarget]],
        morph_src_totals: dict[str, tuple[float, float, float]],
        dep_triples: dict[str, list[DepTripleTarget]],
        dep_triple_totals: dict[str, tuple[float, float, float]],
        dep_pos_triples: dict[str, list[DepPosTarget]],
        dep_pos_totals: dict[str, tuple[float, float, float]],
        unigram_lex: dict[str, list[SenseEntry]],
        polysemous_senses: dict[str, list[SenseEntry]],
        sense_ctx_counts: dict[str, dict[str, dict[str, tuple[float, float, float]]]],
        greek_lemma_df: dict[str, tuple[int, int]],
        greek_cooc: dict[str, dict[str, tuple[int, int]]],
        metadata: RetrievalIndexMetadata,
    ) -> None:
        self.phrases = phrases
        self.phrase_src_totals = phrase_src_totals
        self.morph_patterns = morph_patterns
        self.morph_src_totals = morph_src_totals
        self.dep_triples = dep_triples
        self.dep_triple_totals = dep_triple_totals
        self.dep_pos_triples = dep_pos_triples
        self.dep_pos_totals = dep_pos_totals
        self.unigram_lex = unigram_lex
        self.polysemous_senses = polysemous_senses
        self.sense_ctx_counts = sense_ctx_counts
        self.greek_lemma_df = greek_lemma_df
        self.greek_cooc = greek_cooc
        self.metadata = metadata

    @property
    def nt_weight(self) -> float:
        return self.metadata.nt_weight

    # ------------------------------------------------------------------
    # Query helpers honoring ``exclude_synoptic_thomas`` across all 4 layers
    # ------------------------------------------------------------------

    def lookup_phrases(
        self,
        src_key: str,
        *,
        exclude_synoptic_thomas: bool = False,
        min_raw_count: float = 2.0,
        min_prob: float = 0.20,
    ) -> list[tuple[PhraseTarget, float, float]]:
        """Return ``[(target, prob, raw_count), ...]`` filtered by confidence."""
        cands = self.phrases.get(src_key)
        if not cands:
            return []
        tot_t = self.phrase_src_totals.get(src_key)
        if tot_t is None:
            return []
        nt_w = self.nt_weight
        denom = (
            nt_w * (tot_t[0] if exclude_synoptic_thomas else (tot_t[0] + tot_t[1]))
            + tot_t[2]
        )
        if denom <= 0.0:
            return []
        out: list[tuple[PhraseTarget, float, float]] = []
        for entry in cands:
            rc = entry.raw_count(exclude_synoptic=exclude_synoptic_thomas)
            if rc < min_raw_count:
                continue
            wc = entry.weighted_count(
                nt_weight=nt_w, exclude_synoptic=exclude_synoptic_thomas
            )
            prob = wc / denom
            if prob >= min_prob:
                out.append((entry, prob, rc))
        out.sort(key=lambda r: (-r[1], -r[2], r[0].best_surface))
        return out

    def lookup_morph_patterns(
        self,
        skeleton: str,
        *,
        exclude_synoptic_thomas: bool = False,
        min_raw_count: float = 3.0,
        min_prob: float = 0.12,
    ) -> list[tuple[MorphPatternTarget, float, float]]:
        """Return attested Greek morph templates for a Coptic POS skeleton."""
        cands = self.morph_patterns.get(skeleton)
        if not cands:
            return []
        tot_t = self.morph_src_totals.get(skeleton)
        if tot_t is None:
            return []
        nt_w = self.nt_weight
        denom = (
            nt_w * (tot_t[0] if exclude_synoptic_thomas else (tot_t[0] + tot_t[1]))
            + tot_t[2]
        )
        if denom <= 0.0:
            return []
        out: list[tuple[MorphPatternTarget, float, float]] = []
        for entry in cands:
            rc = entry.raw_count(exclude_synoptic=exclude_synoptic_thomas)
            if rc < min_raw_count:
                continue
            wc = entry.weighted_count(
                nt_weight=nt_w, exclude_synoptic=exclude_synoptic_thomas
            )
            prob = wc / denom
            if prob >= min_prob:
                out.append((entry, prob, rc))
        out.sort(key=lambda r: (-r[1], -r[2], r[0].greek_template))
        return out

    def lookup_dep_triples(
        self,
        triple_key: str,
        *,
        exclude_synoptic_thomas: bool = False,
        min_raw_count: float = 2.0,
        min_prob: float = 0.15,
    ) -> list[tuple[DepTripleTarget, float, float]]:
        """Return attested Greek `(head, child)` pairs for a Coptic UD triple."""
        cands = self.dep_triples.get(triple_key)
        if not cands:
            return []
        tot_t = self.dep_triple_totals.get(triple_key)
        if tot_t is None:
            return []
        nt_w = self.nt_weight
        denom = (
            nt_w * (tot_t[0] if exclude_synoptic_thomas else (tot_t[0] + tot_t[1]))
            + tot_t[2]
        )
        if denom <= 0.0:
            return []
        out: list[tuple[DepTripleTarget, float, float]] = []
        for entry in cands:
            rc = entry.raw_count(exclude_synoptic=exclude_synoptic_thomas)
            if rc < min_raw_count:
                continue
            wc = entry.weighted_count(
                nt_weight=nt_w, exclude_synoptic=exclude_synoptic_thomas
            )
            prob = wc / denom
            if prob >= min_prob:
                out.append((entry, prob, rc))
        out.sort(key=lambda r: (-r[1], -r[2], r[0].head_greek_bare))
        return out

    def lookup_dep_pos_valency(
        self,
        valency_key: str,
        *,
        exclude_synoptic_thomas: bool = False,
    ) -> dict[str, float]:
        """Return ``{head_greek_bare: prob}`` for a Coptic UD valency pattern."""
        cands = self.dep_pos_triples.get(valency_key)
        tot_t = self.dep_pos_totals.get(valency_key)
        if not cands or tot_t is None:
            return {}
        nt_w = self.nt_weight
        denom = (
            nt_w * (tot_t[0] if exclude_synoptic_thomas else (tot_t[0] + tot_t[1]))
            + tot_t[2]
        )
        if denom <= 0.0:
            return {}
        out: dict[str, float] = {}
        for entry in cands:
            wc = entry.weighted_count(
                nt_weight=nt_w, exclude_synoptic=exclude_synoptic_thomas
            )
            if wc > 0.0:
                out[entry.head_greek_bare] = wc / denom
        return out

    def lookup_unigram_projection(
        self,
        coptic_lemma: str,
        coptic_cpos: str,
        *,
        exclude_synoptic_thomas: bool = False,
    ) -> list[tuple[SenseEntry, float]]:
        """Return top attested Greek lemmas for a Coptic ``lemma|cpos``."""
        cands = self.unigram_lex.get(f"{coptic_lemma}|{coptic_cpos}")
        if not cands:
            cands = self.unigram_lex.get(coptic_lemma)
        if not cands:
            return []
        nt_w = self.nt_weight
        scored = [
            (
                e,
                e.weighted_count(
                    nt_weight=nt_w, exclude_synoptic=exclude_synoptic_thomas
                ),
            )
            for e in cands
        ]
        tot = sum(w for _, w in scored)
        if tot <= 0.0:
            return []
        ranked = [(e, w / tot) for e, w in scored if w > 0.0]
        ranked.sort(key=lambda r: (-r[1], r[0].greek_bare))
        return ranked

    def greek_pmi(
        self,
        sense_bare: str,
        ctx_key: str,
        *,
        exclude_synoptic_thomas: bool = False,
        kappa: float = 0.75,
    ) -> float:
        """Gamma-Poisson Empirical-Bayes shrunk PMI ``log((c + k)/(E + k))``."""
        if sense_bare == ctx_key:
            return 0.0
        df_s_t = self.greek_lemma_df.get(sense_bare)
        df_c_t = self.greek_lemma_df.get(ctx_key)
        if df_s_t is None or df_c_t is None:
            return 0.0
        n_sents = self.metadata.greek_cooc_total_sents_clean + (
            0 if exclude_synoptic_thomas else self.metadata.greek_cooc_total_sents_syn
        )
        if n_sents <= 0:
            return 0.0
        df_s = df_s_t[0] + (0 if exclude_synoptic_thomas else df_s_t[1])
        df_c = df_c_t[0] + (0 if exclude_synoptic_thomas else df_c_t[1])
        if df_s <= 0 or df_c <= 0:
            return 0.0
        cooc_row = self.greek_cooc.get(sense_bare)
        c_t = cooc_row.get(ctx_key) if cooc_row is not None else None
        c = 0 if c_t is None else (c_t[0] + (0 if exclude_synoptic_thomas else c_t[1]))
        expected = (df_s * df_c) / float(n_sents)
        return math.log((c + kappa) / (expected + kappa))

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Compact JSON / gzip serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "phrases": {
                k: [
                    [
                        list(e.greek_lemmas),
                        list(e.key_lemmas),
                        e.best_surface,
                        e.nt_clean,
                        e.nt_syn,
                        e.ot,
                    ]
                    for e in rows
                ]
                for k, rows in sorted(self.phrases.items())
            },
            "phrase_src_totals": {
                k: [v[0], v[1], v[2]] for k, v in sorted(self.phrase_src_totals.items())
            },
            "morph_patterns": {
                k: [[e.greek_template, e.nt_clean, e.nt_syn, e.ot] for e in rows]
                for k, rows in sorted(self.morph_patterns.items())
            },
            "morph_src_totals": {
                k: [v[0], v[1], v[2]] for k, v in sorted(self.morph_src_totals.items())
            },
            "dep_triples": {
                k: [
                    [
                        e.head_greek_bare,
                        e.child_greek_bare,
                        e.head_greek_canon,
                        e.child_greek_canon,
                        e.nt_clean,
                        e.nt_syn,
                        e.ot,
                    ]
                    for e in rows
                ]
                for k, rows in sorted(self.dep_triples.items())
            },
            "dep_triple_totals": {
                k: [v[0], v[1], v[2]] for k, v in sorted(self.dep_triple_totals.items())
            },
            "dep_pos_triples": {
                k: [
                    [
                        e.head_greek_bare,
                        e.head_greek_canon,
                        e.head_greek_pos,
                        e.nt_clean,
                        e.nt_syn,
                        e.ot,
                    ]
                    for e in rows
                ]
                for k, rows in sorted(self.dep_pos_triples.items())
            },
            "dep_pos_totals": {
                k: [v[0], v[1], v[2]] for k, v in sorted(self.dep_pos_totals.items())
            },
            "unigram_lex": {
                k: [
                    [
                        e.greek_bare,
                        e.greek_canon,
                        e.greek_pos,
                        e.nt_clean,
                        e.nt_syn,
                        e.ot,
                        e.lexicon_prior,
                    ]
                    for e in rows
                ]
                for k, rows in sorted(self.unigram_lex.items())
            },
            "polysemous_senses": {
                k: [
                    [
                        e.greek_bare,
                        e.greek_canon,
                        e.greek_pos,
                        e.nt_clean,
                        e.nt_syn,
                        e.ot,
                        e.lexicon_prior,
                    ]
                    for e in rows
                ]
                for k, rows in sorted(self.polysemous_senses.items())
            },
            "sense_ctx_counts": {
                c_lem: {
                    g_b: {f: [c[0], c[1], c[2]] for f, c in sorted(fmap.items())}
                    for g_b, fmap in sorted(gmap.items())
                }
                for c_lem, gmap in sorted(self.sense_ctx_counts.items())
            },
            "greek_lemma_df": {
                k: [v[0], v[1]] for k, v in sorted(self.greek_lemma_df.items())
            },
            "greek_cooc": {
                s_lem: {k: [v[0], v[1]] for k, v in sorted(cmap.items())}
                for s_lem, cmap in sorted(self.greek_cooc.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BilingualRetrievalIndex:
        meta = RetrievalIndexMetadata.from_dict(data.get("metadata", {}))
        phrases: dict[str, list[PhraseTarget]] = {
            str(k): [
                PhraseTarget(
                    greek_lemmas=tuple(str(x) for x in r[0]),
                    key_lemmas=tuple(str(x) for x in r[1]),
                    best_surface=str(r[2]),
                    nt_clean=float(r[3]),
                    nt_syn=float(r[4]),
                    ot=float(r[5]),
                )
                for r in rows
            ]
            for k, rows in data.get("phrases", {}).items()
        }
        phrase_src_totals: dict[str, tuple[float, float, float]] = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in data.get("phrase_src_totals", {}).items()
        }
        morph_patterns: dict[str, list[MorphPatternTarget]] = {
            str(k): [
                MorphPatternTarget(
                    greek_template=str(r[0]),
                    nt_clean=float(r[1]),
                    nt_syn=float(r[2]),
                    ot=float(r[3]),
                )
                for r in rows
            ]
            for k, rows in data.get("morph_patterns", {}).items()
        }
        morph_src_totals: dict[str, tuple[float, float, float]] = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in data.get("morph_src_totals", {}).items()
        }
        dep_triples: dict[str, list[DepTripleTarget]] = {
            str(k): [
                DepTripleTarget(
                    head_greek_bare=str(r[0]),
                    child_greek_bare=str(r[1]),
                    head_greek_canon=str(r[2]),
                    child_greek_canon=str(r[3]),
                    nt_clean=float(r[4]),
                    nt_syn=float(r[5]),
                    ot=float(r[6]),
                )
                for r in rows
            ]
            for k, rows in data.get("dep_triples", {}).items()
        }
        dep_triple_totals: dict[str, tuple[float, float, float]] = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in data.get("dep_triple_totals", {}).items()
        }
        dep_pos_triples: dict[str, list[DepPosTarget]] = {
            str(k): [
                DepPosTarget(
                    head_greek_bare=str(r[0]),
                    head_greek_canon=str(r[1]),
                    head_greek_pos=str(r[2]),
                    nt_clean=float(r[3]),
                    nt_syn=float(r[4]),
                    ot=float(r[5]),
                )
                for r in rows
            ]
            for k, rows in data.get("dep_pos_triples", {}).items()
        }
        dep_pos_totals: dict[str, tuple[float, float, float]] = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in data.get("dep_pos_totals", {}).items()
        }

        def _parse_senses(raw: Mapping[str, Any]) -> dict[str, list[SenseEntry]]:
            return {
                str(k): [
                    SenseEntry(
                        greek_bare=str(r[0]),
                        greek_canon=str(r[1]),
                        greek_pos=str(r[2]),
                        nt_clean=float(r[3]),
                        nt_syn=float(r[4]),
                        ot=float(r[5]),
                        lexicon_prior=float(r[6]) if len(r) > 6 else 0.0,
                    )
                    for r in rows
                ]
                for k, rows in raw.items()
            }

        unigram_lex = _parse_senses(data.get("unigram_lex", {}))
        polysemous_senses = _parse_senses(data.get("polysemous_senses", {}))
        sense_ctx_counts: dict[
            str, dict[str, dict[str, tuple[float, float, float]]]
        ] = {
            str(c_lem): {
                str(g_b): {
                    str(f): (float(c[0]), float(c[1]), float(c[2]))
                    for f, c in fmap.items()
                }
                for g_b, fmap in gmap.items()
            }
            for c_lem, gmap in data.get("sense_ctx_counts", {}).items()
        }
        greek_lemma_df: dict[str, tuple[int, int]] = {
            str(k): (int(v[0]), int(v[1]))
            for k, v in data.get("greek_lemma_df", {}).items()
        }
        greek_cooc: dict[str, dict[str, tuple[int, int]]] = {
            str(s_lem): {str(k): (int(v[0]), int(v[1])) for k, v in cmap.items()}
            for s_lem, cmap in data.get("greek_cooc", {}).items()
        }
        return cls(
            phrases=phrases,
            phrase_src_totals=phrase_src_totals,
            morph_patterns=morph_patterns,
            morph_src_totals=morph_src_totals,
            dep_triples=dep_triples,
            dep_triple_totals=dep_triple_totals,
            dep_pos_triples=dep_pos_triples,
            dep_pos_totals=dep_pos_totals,
            unigram_lex=unigram_lex,
            polysemous_senses=polysemous_senses,
            sense_ctx_counts=sense_ctx_counts,
            greek_lemma_df=greek_lemma_df,
            greek_cooc=greek_cooc,
            metadata=meta,
        )

    def save(self, path: Path) -> Path:
        """Persist index compactly as ``.json`` or ``.json.gz``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if path.suffix == ".gz":
            with gzip.open(path, "wb", compresslevel=6) as fh:
                fh.write(payload)
        else:
            path.write_bytes(payload)
        return path

    @classmethod
    def load(cls, path: Path) -> BilingualRetrievalIndex:
        """Load index from ``.json`` or ``.json.gz``."""
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                data = json.loads(fh.read().decode("utf-8"))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @staticmethod
    def _write_dict_shards(
        data_map: Mapping[str, Any],
        out_dir: Path,
        *,
        stem: str,
        max_bytes: int,
    ) -> list[Path]:
        """Deterministically split a sorted mapping into <max_bytes .json.gz shards."""
        if not data_map:
            return []
        items = sorted(data_map.items())
        full_gz = gzip.compress(
            json.dumps(dict(items), ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            ),
            compresslevel=6,
            mtime=0,
        )
        if len(full_gz) <= max_bytes:
            p = out_dir / f"{stem}-0.json.gz"
            p.write_bytes(full_gz)
            return [p]
        n_total = len(items)
        n_shards = max(2, (len(full_gz) // max(max_bytes - 45_000, 100_000)) + 1)
        while True:
            chunk_sz = (n_total + n_shards - 1) // n_shards
            blobs: list[bytes] = []
            oversized = False
            for idx in range(n_shards):
                part = dict(items[idx * chunk_sz : (idx + 1) * chunk_sz])
                if not part:
                    continue
                gz_b = gzip.compress(
                    json.dumps(part, ensure_ascii=False, separators=(",", ":")).encode(
                        "utf-8"
                    ),
                    compresslevel=6,
                    mtime=0,
                )
                if len(gz_b) > max_bytes:
                    oversized = True
                    break
                blobs.append(gz_b)
            if not oversized or n_shards >= n_total:
                out_paths: list[Path] = []
                for idx, gz_b in enumerate(blobs):
                    p = out_dir / f"{stem}-{idx}.json.gz"
                    p.write_bytes(gz_b)
                    out_paths.append(p)
                return out_paths
            n_shards += 1

    def save_shards(
        self,
        out_dir: Path,
        *,
        prefix: str = "retrieval-tm",
        max_bytes: int = 600_000,
        compact_for_runtime: bool = True,
    ) -> list[Path]:
        """Persist index losslessly across <max_bytes gzipped JSON shards.

        When compact_for_runtime=True, omits auxiliary layers unused by the
        promoted S4 selector (morph_patterns, dep_pos_triples, and
        non-scoring phrase surface strings) while keeping every S4 feature
        (tm_phrase_hit_rate, tm_dep_hit_rate, ctx_sense_log_odds,
        ctx_sense_clash_pen) and propose_sense_candidates 100% lossless.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob(f"{prefix}-*.json.gz"):
            old.unlink()

        data_files: list[Path] = []
        raw = self.to_dict()

        # Phrases + totals bundled per key for fast streaming & compact encoding
        phrase_map: dict[str, Any] = {}
        for k, rows in raw["phrases"].items():
            tot = raw["phrase_src_totals"].get(k, [0.0, 0.0, 0.0])
            if compact_for_runtime:
                c_rows = [[r[1], r[3], r[4], r[5]] for r in rows]
                phrase_map[k] = [tot, c_rows]
            else:
                phrase_map[k] = [tot, rows]
        data_files.extend(
            self._write_dict_shards(
                phrase_map, out_dir, stem=f"{prefix}-phrases", max_bytes=max_bytes
            )
        )

        # UD dependency triples + totals
        dep_map: dict[str, Any] = {
            k: [raw["dep_triple_totals"].get(k, [0.0, 0.0, 0.0]), rows]
            for k, rows in raw["dep_triples"].items()
        }
        data_files.extend(
            self._write_dict_shards(
                dep_map, out_dir, stem=f"{prefix}-deps", max_bytes=max_bytes
            )
        )

        # Unigram lexical projection (for Coptic-only sense proposals)
        data_files.extend(
            self._write_dict_shards(
                raw["unigram_lex"],
                out_dir,
                stem=f"{prefix}-unigram",
                max_bytes=max_bytes,
            )
        )

        # Sense context counts (100% lossless)
        data_files.extend(
            self._write_dict_shards(
                raw["sense_ctx_counts"],
                out_dir,
                stem=f"{prefix}-ctx",
                max_bytes=max_bytes,
            )
        )

        # Greek co-occurrence table (100% lossless)
        data_files.extend(
            self._write_dict_shards(
                raw["greek_cooc"],
                out_dir,
                stem=f"{prefix}-cooc",
                max_bytes=max_bytes,
            )
        )

        if not compact_for_runtime:
            morph_map: dict[str, Any] = {
                k: [raw["morph_src_totals"].get(k, [0.0, 0.0, 0.0]), rows]
                for k, rows in raw["morph_patterns"].items()
            }
            data_files.extend(
                self._write_dict_shards(
                    morph_map, out_dir, stem=f"{prefix}-morph", max_bytes=max_bytes
                )
            )
            dep_pos_map: dict[str, Any] = {
                k: [raw["dep_pos_totals"].get(k, [0.0, 0.0, 0.0]), rows]
                for k, rows in raw["dep_pos_triples"].items()
            }
            data_files.extend(
                self._write_dict_shards(
                    dep_pos_map, out_dir, stem=f"{prefix}-deppos", max_bytes=max_bytes
                )
            )

        shard_manifest = [
            {
                "filename": p.name,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "size_bytes": p.stat().st_size,
            }
            for p in data_files
        ]
        meta_payload: dict[str, Any] = {
            "schema_version": "1",
            "compact_for_runtime": compact_for_runtime,
            "metadata": raw["metadata"],
            "shard_files": shard_manifest,
            "polysemous_senses": raw["polysemous_senses"],
            "greek_lemma_df": raw["greek_lemma_df"],
        }
        meta_path = out_dir / f"{prefix}-meta.json.gz"
        meta_path.write_bytes(
            gzip.compress(
                json.dumps(
                    meta_payload, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8"),
                compresslevel=6,
                mtime=0,
            )
        )
        return [meta_path, *data_files]

    @classmethod
    def load_shards(
        cls,
        model_dir: Path,
        *,
        prefix: str = "retrieval-tm",
        expected_shards: Mapping[str, str] | None = None,
        verify_hashes: bool = True,
    ) -> BilingualRetrievalIndex:
        """Load a sharded BilingualRetrievalIndex with completeness & hash checks."""
        meta_path = model_dir / f"{prefix}-meta.json.gz"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing retrieval TM metadata shard: {meta_path}")
        meta_bytes = meta_path.read_bytes()
        if (
            verify_hashes
            and expected_shards is not None
            and meta_path.name in expected_shards
        ):
            got = hashlib.sha256(meta_bytes).hexdigest()
            exp = expected_shards[meta_path.name]
            if got != exp:
                raise ValueError(
                    f"SHA-256 mismatch for {meta_path}: expected {exp}, got {got}"
                )
        meta_raw = json.loads(gzip.decompress(meta_bytes).decode("utf-8"))
        compact = bool(meta_raw.get("compact_for_runtime", False))

        # Resolve complete required shard map per layer
        manifest_map: dict[str, str | None] | None = None
        if expected_shards is not None:
            manifest_map = {
                fname: exp_sha
                for fname, exp_sha in sorted(expected_shards.items())
                if fname != meta_path.name and fname.startswith(f"{prefix}-")
            }
            if not manifest_map:
                raise ValueError(f"expected_shards for {prefix} lists no data shards")
        elif isinstance(meta_raw.get("shard_files"), list) and meta_raw["shard_files"]:
            manifest_map = {
                str(entry["filename"]): (str(entry.get("sha256", "")) or None)
                for entry in meta_raw["shard_files"]
            }

        def _layer_paths(layer: str) -> list[tuple[Path, str | None]]:
            tag = f"{prefix}-{layer}-"
            if manifest_map is not None:
                return [
                    (model_dir / fn, sha)
                    for fn, sha in sorted(manifest_map.items())
                    if fn.startswith(tag)
                ]
            return [(p, None) for p in sorted(model_dir.glob(f"{tag}*.json.gz"))]

        def _read_verified(p: Path, exp_sha: str | None) -> dict[str, Any]:
            if not p.is_file():
                raise FileNotFoundError(f"Missing retrieval TM shard: {p}")
            raw_b = p.read_bytes()
            if verify_hashes and exp_sha is not None:
                got = hashlib.sha256(raw_b).hexdigest()
                if got != exp_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {p}: expected {exp_sha}, got {got}"
                    )
            return json.loads(gzip.decompress(raw_b).decode("utf-8"))

        if manifest_map is None:
            for req_layer in ("phrases", "deps", "unigram", "ctx", "cooc"):
                if not _layer_paths(req_layer):
                    raise FileNotFoundError(
                        f"No retrieval TM shards matching "
                        f"{prefix}-{req_layer}-*.json.gz in {model_dir}"
                    )

        phrases: dict[str, Any] = {}
        phrase_src_totals: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("phrases"):
            chunk = _read_verified(p, exp_sha)
            for k, pair in chunk.items():
                phrase_src_totals[k] = pair[0]
                if compact:
                    phrases[k] = [[r[0], r[0], "", r[1], r[2], r[3]] for r in pair[1]]
                else:
                    phrases[k] = pair[1]

        dep_triples: dict[str, Any] = {}
        dep_triple_totals: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("deps"):
            chunk = _read_verified(p, exp_sha)
            for k, pair in chunk.items():
                dep_triple_totals[k] = pair[0]
                dep_triples[k] = pair[1]

        unigram_lex: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("unigram"):
            unigram_lex.update(_read_verified(p, exp_sha))

        sense_ctx_counts: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("ctx"):
            sense_ctx_counts.update(_read_verified(p, exp_sha))

        greek_cooc: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("cooc"):
            greek_cooc.update(_read_verified(p, exp_sha))

        morph_patterns: dict[str, Any] = {}
        morph_src_totals: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("morph"):
            chunk = _read_verified(p, exp_sha)
            for k, pair in chunk.items():
                morph_src_totals[k] = pair[0]
                morph_patterns[k] = pair[1]

        dep_pos_triples: dict[str, Any] = {}
        dep_pos_totals: dict[str, Any] = {}
        for p, exp_sha in _layer_paths("deppos"):
            chunk = _read_verified(p, exp_sha)
            for k, pair in chunk.items():
                dep_pos_totals[k] = pair[0]
                dep_pos_triples[k] = pair[1]

        merged = {
            "metadata": meta_raw.get("metadata", {}),
            "phrases": phrases,
            "phrase_src_totals": phrase_src_totals,
            "morph_patterns": morph_patterns,
            "morph_src_totals": morph_src_totals,
            "dep_triples": dep_triples,
            "dep_triple_totals": dep_triple_totals,
            "dep_pos_triples": dep_pos_triples,
            "dep_pos_totals": dep_pos_totals,
            "unigram_lex": unigram_lex,
            "polysemous_senses": meta_raw.get("polysemous_senses", {}),
            "sense_ctx_counts": sense_ctx_counts,
            "greek_lemma_df": meta_raw.get("greek_lemma_df", {}),
            "greek_cooc": greek_cooc,
        }
        return cls.from_dict(merged)


# High-value Coptic grammatical POS cues for Layer 2 morph-pattern diagnostics
_MORPH_CUE_POS: frozenset[str] = frozenset(
    {
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "ACOND",
        "ACOND_PPERS",
        "CREL",
        "CCIRC",
        "EXIST",
        "VIMP",
        "FUT",
        "APST",
        "COP",
    }
)

# Balanced channel weights for Coptic-side Gamma-Poisson Naive Bayes LLRs
_CHANNEL_WEIGHTS: Mapping[str, float] = {
    "pos": 1.80,
    "ud": 1.15,
    "loc": 1.00,
    "bow": 1.05,
}
_CHANNEL_KAPPA: Mapping[str, float] = {
    "pos": 1.00,
    "ud": 1.25,
    "loc": 1.25,
    "bow": 1.50,
}
_STRUCT_FEAT_PREFIXES: tuple[str, ...] = ("pos:", "l1p:", "r1p:", "r1l:", "cr:")

# Combination weights for contextual sense scoring
_W_PRIOR = 0.70
_W_COP = 1.00
_W_GRC = 1.00


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _pos_compatible(coptic_pos: str, greek_pos: str) -> bool:
    if coptic_pos in {"V", "VSTAT", "VIMP", "VBD"}:
        return greek_pos in {"V-", "A-"}
    if coptic_pos in {"N", "NPROP"}:
        return greek_pos in {"N-", "A-", "NPROP"}
    if coptic_pos in {"ADV", "IMOD"}:
        return greek_pos in {"D-", "A-", "C-"}
    return True


def _ordered_window_match(
    pattern: Sequence[str],
    sequence: Sequence[str],
    *,
    max_gap: int = 4,
) -> bool:
    """Return True if all tokens of ``pattern`` appear in ``sequence`` in order."""
    m = len(pattern)
    if m == 0:
        return False
    if m == 1:
        return pattern[0] in sequence
    n = len(sequence)
    if n < m:
        return False
    first = pattern[0]
    for start in range(n - m + 1):
        if sequence[start] != first:
            continue
        cur = start
        ok = True
        for p_tok in pattern[1:]:
            lim = min(n, cur + max_gap + 2)
            found = -1
            for j in range(cur + 1, lim):
                if sequence[j] == p_tok:
                    found = j
                    break
            if found < 0:
                ok = False
                break
            cur = found
        if ok:
            return True
    return False


@dataclass(frozen=True)
class RankedSense:
    """One contextually scored Greek sense candidate for a Coptic morpheme."""

    greek_bare: str
    greek_canon: str
    greek_pos: str
    total_score: float
    posterior: float
    prior_score: float
    cop_score: float
    grc_score: float


@dataclass(frozen=True)
class PolysemySenseProposal:
    """Top-k contextually proposed Greek senses for one polysemous Coptic morpheme."""

    morpheme_idx: int
    coptic_seq: int
    coptic_lemma: str
    coptic_pos: str
    candidates: tuple[RankedSense, ...]


@dataclass(frozen=True)
class SenseDiagnostic:
    """Detailed per-morpheme sense evaluation record for analysis and debugging."""

    morpheme_idx: int
    coptic_lemma: str
    coptic_pos: str
    used_sense: str | None
    best_sense: str
    log_odds: float
    clash_pen: float
    used_posterior: float
    best_posterior: float
    margin_total: float
    margin_cop: float
    margin_grc: float


@dataclass(frozen=True)
class RetrievalSenseScore:
    """Bounded, length-normalized retrieval TM & contextual sense features."""

    tm_phrase_hit_rate: float
    tm_dep_hit_rate: float
    ctx_sense_log_odds: float
    ctx_sense_clash_pen: float
    tm_morph_hit_rate: float = 0.0
    phrases_retrieved: int = 0
    phrases_matched: int = 0
    deps_retrieved: int = 0
    deps_matched: int = 0
    polysemous_evaluated: int = 0
    sense_diagnostics: tuple[SenseDiagnostic, ...] = field(default_factory=tuple)

    def to_feature_dict(self) -> dict[str, float]:
        """Return compact numeric feature mapping for S4 reranking & export."""
        return {
            "tm_phrase_hit_rate": round(self.tm_phrase_hit_rate, 4),
            "tm_dep_hit_rate": round(self.tm_dep_hit_rate, 4),
            "ctx_sense_log_odds": round(self.ctx_sense_log_odds, 4),
            "ctx_sense_clash_pen": round(self.ctx_sense_clash_pen, 4),
            "tm_morph_hit_rate": round(self.tm_morph_hit_rate, 4),
        }


class RetrievalSenseScorer:
    """Fast offline scorer combining 4-layer retrieval TM and contextual sense model."""

    def __init__(
        self,
        index: BilingualRetrievalIndex,
        *,
        morph_tagger: KoineMorphTagger | None = None,
        analyzer_inflector: GreekInflector | None = None,
        ud_parser: CopticDependencyParser | None = None,
        max_tag_cache: int = 25_000,
    ) -> None:
        self.index = index
        self.morph_tagger = morph_tagger
        self.analyzer_inflector = analyzer_inflector
        self.ud_parser = ud_parser
        self._max_tag_cache = max_tag_cache
        self._tag_cache: dict[str, tuple[GreekRetrievalToken, ...]] = {}
        self._small_corpus = (
            index.metadata.nt_unit_count + index.metadata.ot_unit_count
        ) < 50

    def _prepare_morphemes(
        self, morphemes: Sequence[CopticMorpheme]
    ) -> tuple[list[CopticMorpheme], list[CopticUdArc]]:
        """Ensure UD ``head_seq``/``dep_rel`` are populated without mutating input."""
        ms = list(morphemes)
        has_ud = any(m.dep_rel for m in ms if m.pos != "PUNCT")
        if not has_ud and self.ud_parser is not None and ms:
            cloned = [m.model_copy() for m in ms]
            self.ud_parser.annotate_in_place(cloned)
            ms = cloned
        arcs = extract_coptic_ud_arcs(ms)
        return ms, arcs

    def _tag_greek(self, greek_candidate: str) -> tuple[GreekRetrievalToken, ...]:
        cached = self._tag_cache.get(greek_candidate)
        if cached is not None:
            return cached
        toks = tuple(
            tag_greek_text_tokens(
                greek_candidate,
                morph_tagger=self.morph_tagger,
                analyzer_inflector=self.analyzer_inflector,
            )
        )
        if len(self._tag_cache) >= self._max_tag_cache:
            self._tag_cache.clear()
        self._tag_cache[greek_candidate] = toks
        return toks

    # ------------------------------------------------------------------
    # Layer 1: Exact / lemmatized phrase hit rate
    # ------------------------------------------------------------------

    def _score_phrases(
        self,
        morphemes: Sequence[CopticMorpheme],
        cand_bares: Sequence[str],
        *,
        exclude_synoptic_thomas: bool,
    ) -> tuple[float, int, int]:
        c_toks = coptic_retrieval_tokens(morphemes)
        n = len(c_toks)
        if n < 2:
            return (0.0, 0, 0)

        min_raw = 0.5 if self._small_corpus else 2.0
        min_top_prob = 0.20 if self._small_corpus else 0.25

        # Retrieve high-confidence 2..6-gram spans, preferring maximal coverage
        retrieved: list[
            tuple[int, int, float, list[tuple[tuple[str, ...], float]]]
        ] = []
        for length in range(min(6, n), 1, -1):
            for start in range(n - length + 1):
                span_toks = c_toks[start : start + length]
                if not any(t.pos in _PHRASE_ANCHOR_POS for t in span_toks):
                    continue
                src_key = " ".join(t.key for t in span_toks)
                hits = self.index.lookup_phrases(
                    src_key,
                    exclude_synoptic_thomas=exclude_synoptic_thomas,
                    min_raw_count=min_raw,
                    min_prob=0.18,
                )
                if not hits:
                    continue
                top_entry, top_prob, top_rc = hits[0]
                if top_prob < min_top_prob or not top_entry.key_lemmas:
                    continue
                span_w = (
                    top_prob
                    * math.log1p(min(top_rc, 50.0))
                    * (1.0 + 0.25 * (length - 2))
                )
                valid_targets = [
                    (e.key_lemmas, p / top_prob)
                    for e, p, _rc in hits
                    if e.key_lemmas and p >= 0.35 * top_prob
                ]
                if valid_targets:
                    retrieved.append((start, start + length, span_w, valid_targets))

        if not retrieved:
            return (0.0, 0, 0)

        # Avoid heavily over-counting strictly redundant sub-spans of matched long spans
        total_w = 0.0
        matched_w = 0.0
        n_ret = 0
        n_hit = 0
        cand_set = set(cand_bares)
        for _s, _e, span_w, targets in retrieved:
            total_w += span_w
            n_ret += 1
            best_credit = 0.0
            for key_lems, rel_p in targets:
                if len(key_lems) == 1:
                    hit = key_lems[0] in cand_set
                else:
                    hit = _ordered_window_match(key_lems, cand_bares, max_gap=4)
                if hit and rel_p > best_credit:
                    best_credit = rel_p
            if best_credit > 0.0:
                matched_w += span_w * best_credit
                n_hit += 1

        rate = _clamp(matched_w / max(total_w, 1e-9), 0.0, 1.0)
        return (rate, n_ret, n_hit)

    # ------------------------------------------------------------------
    # Layer 2: Morphological construction pattern hit rate (auxiliary)
    # ------------------------------------------------------------------

    def _score_morph_patterns(
        self,
        morphemes: Sequence[CopticMorpheme],
        cand_tokens: Sequence[GreekRetrievalToken],
        *,
        exclude_synoptic_thomas: bool,
    ) -> float:
        c_toks = coptic_retrieval_tokens(morphemes)
        n = len(c_toks)
        if n < 2 or not cand_tokens:
            return 0.0

        min_raw = 0.5 if self._small_corpus else 5.0
        cand_tmpl = [greek_morph_template_token(t) for t in cand_tokens]

        total_w = 0.0
        matched_w = 0.0
        seen_skels: set[str] = set()
        for length in range(min(5, n), 1, -1):
            for start in range(n - length + 1):
                span_toks = c_toks[start : start + length]
                if not any(t.cpos in _MORPH_CUE_POS for t in span_toks):
                    continue
                skel = "+".join(t.cpos for t in span_toks)
                if skel in seen_skels:
                    continue
                seen_skels.add(skel)
                hits = self.index.lookup_morph_patterns(
                    skel,
                    exclude_synoptic_thomas=exclude_synoptic_thomas,
                    min_raw_count=min_raw,
                    min_prob=0.18,
                )
                if not hits:
                    continue
                top_prob = hits[0][1]
                if top_prob < 0.25:
                    continue
                w = top_prob * (1.0 + 0.15 * (length - 2))
                total_w += w
                best_credit = 0.0
                for entry, p, _rc in hits:
                    if p < 0.35 * top_prob:
                        continue
                    pat = entry.greek_template.split("+")
                    if _ordered_window_match(pat, cand_tmpl, max_gap=3):
                        best_credit = max(best_credit, p / top_prob)
                matched_w += w * best_credit

        return (
            _clamp(matched_w / max(total_w, 1e-9), 0.0, 1.0) if total_w > 0.0 else 0.0
        )

    # ------------------------------------------------------------------
    # Layer 3: UD Dependency-triple hit rate
    # ------------------------------------------------------------------

    def _score_dep_triples(
        self,
        morphemes: Sequence[CopticMorpheme],
        arcs: Sequence[CopticUdArc],
        cand_bares: Sequence[str],
        *,
        exclude_synoptic_thomas: bool,
    ) -> tuple[float, int, int]:
        if not arcs:
            return (0.0, 0, 0)
        c_toks = coptic_retrieval_tokens(morphemes)
        by_orig = {t.orig_idx: t for t in c_toks}

        min_raw = 0.5 if self._small_corpus else 2.0
        min_top_prob = 0.15 if self._small_corpus else 0.20

        # Map each Greek bare lemma to its positions in candidate for window check
        pos_by_lem: dict[str, list[int]] = {}
        for idx, b in enumerate(cand_bares):
            pos_by_lem.setdefault(b, []).append(idx)

        total_w = 0.0
        matched_w = 0.0
        n_ret = 0
        n_hit = 0
        for arc in arcs:
            ht = by_orig.get(arc.head_idx)
            ct = by_orig.get(arc.child_idx)
            if ht is None or ct is None:
                continue
            if ht.pos not in _PHRASE_ANCHOR_POS or ct.pos not in _PHRASE_ANCHOR_POS:
                continue
            hits = self.index.lookup_dep_triples(
                f"{ht.key}|{arc.rel_with_case}|{ct.key}",
                exclude_synoptic_thomas=exclude_synoptic_thomas,
                min_raw_count=min_raw,
                min_prob=0.14,
            )
            if not hits and arc.rel_with_case != arc.dep_rel:
                hits = self.index.lookup_dep_triples(
                    f"{ht.key}|{arc.dep_rel}|{ct.key}",
                    exclude_synoptic_thomas=exclude_synoptic_thomas,
                    min_raw_count=min_raw,
                    min_prob=0.14,
                )
            if not hits:
                continue
            top_prob = hits[0][1]
            top_rc = hits[0][2]
            if top_prob < min_top_prob:
                continue
            w = top_prob * math.log1p(min(top_rc, 50.0))
            total_w += w
            n_ret += 1
            best_credit = 0.0
            for entry, p, _rc in hits:
                if p < 0.30 * top_prob:
                    continue
                h_ps = pos_by_lem.get(entry.head_greek_bare)
                c_ps = pos_by_lem.get(entry.child_greek_bare)
                if not h_ps or not c_ps:
                    continue
                close = any(abs(hp - cp) <= 10 for hp in h_ps for cp in c_ps)
                if close:
                    best_credit = max(best_credit, p / top_prob)
            if best_credit > 0.0:
                matched_w += w * best_credit
                n_hit += 1

        rate = (
            _clamp(matched_w / max(total_w, 1e-9), 0.0, 1.0) if total_w > 0.0 else 0.0
        )
        return (rate, n_ret, n_hit)

    # ------------------------------------------------------------------
    # Layer 4: Contextual word-sense scoring (Coptic NB + Greek PMI)
    # ------------------------------------------------------------------

    def _score_senses_for_morpheme(
        self,
        morphemes: Sequence[CopticMorpheme],
        arcs: Sequence[CopticUdArc],
        target_idx: int,
        c_lem: str,
        greek_ctx_weights: Mapping[str, float],
        *,
        exclude_synoptic_thomas: bool,
    ) -> list[RankedSense]:
        """Rank all competing senses of polysemous ``c_lem`` at ``target_idx``."""
        raw_senses = self.index.polysemous_senses.get(c_lem)
        if not raw_senses or len(raw_senses) < 2:
            return []

        nt_w = self.index.nt_weight
        active: list[tuple[SenseEntry, float, float]] = []
        for se in raw_senses:
            corp_w = (
                nt_w
                * (
                    se.nt_clean
                    if exclude_synoptic_thomas
                    else (se.nt_clean + se.nt_syn)
                )
                + se.ot
            )
            tot_w = corp_w + se.lexicon_prior
            if tot_w > 0.0:
                active.append((se, corp_w, tot_w))
        if len(active) < 2:
            return []

        m_pos = morphemes[target_idx].pos
        feats_by_ch = extract_coptic_context_features(morphemes, target_idx, arcs=arcs)
        ctx_table = self.index.sense_ctx_counts.get(c_lem, {})

        # Precompute total corpus weights across active senses for Dirichlet shrinkage
        k_cnt = len(active)
        sum_tot_w = sum(tw for _, _, tw in active)
        sum_corp_w = sum(cw for _, cw, _ in active)

        # Precompute marginal count for each observed Coptic feature across senses
        feat_marginals: dict[str, float] = {}
        feat_sense_w: dict[tuple[str, str], float] = {}
        for ch_feats in feats_by_ch.values():
            for f in ch_feats:
                if f in feat_marginals:
                    continue
                ftot = 0.0
                for se, _, _ in active:
                    c_t = ctx_table.get(se.greek_bare, {}).get(f)
                    if c_t is not None:
                        fw = (
                            nt_w
                            * (c_t[0] if exclude_synoptic_thomas else (c_t[0] + c_t[1]))
                            + c_t[2]
                        )
                        if fw > 0.0:
                            feat_sense_w[(se.greek_bare, f)] = fw
                            ftot += fw
                feat_marginals[f] = ftot

        n_grc_sents = self.index.metadata.greek_cooc_total_sents_clean + (
            0
            if exclude_synoptic_thomas
            else self.index.metadata.greek_cooc_total_sents_syn
        )

        # Score each sense cleanly across Prior + Coptic NB + Greek PMI
        raw_rows: list[tuple[SenseEntry, float, float, float, float]] = []
        alpha0 = 0.5
        for se, corp_w, tot_w in active:
            g_b = se.greek_bare
            prior_p = (tot_w + alpha0) / (sum_tot_w + alpha0 * k_cnt)
            prior_sc = math.log(max(prior_p, 1e-6))

            # Coptic-side 4-channel Gamma-Poisson Empirical-Bayes LLR
            # Keep POS channel separately bounded so POS disambiguation never
            # saturates the ceiling and clips lexical/UD disambiguation cues.
            pos_sc = 0.0
            ctx_sc = 0.0
            if sum_corp_w > 0.0:
                for ch_name, ch_feats in feats_by_ch.items():
                    if not ch_feats:
                        continue
                    ch_w = _CHANNEL_WEIGHTS[ch_name]
                    kappa_c = _CHANNEL_KAPPA[ch_name]
                    ch_llrs: list[float] = []
                    for f in ch_feats:
                        ftot = feat_marginals.get(f, 0.0)
                        if ftot <= 0.0:
                            continue
                        exp_f = corp_w * (ftot / max(sum_corp_w, 1e-9))
                        fw = feat_sense_w.get((g_b, f), 0.0)
                        raw_llr = math.log((fw + kappa_c) / (exp_f + kappa_c))
                        if f.startswith(_STRUCT_FEAT_PREFIXES):
                            llr = _clamp(raw_llr, -2.5, 2.5)
                        else:
                            # Open-vocab lexical cues: positive-focused to avoid
                            # penalizing high-frequency senses on rare/pruned words
                            llr = _clamp(raw_llr, -0.20, 2.5)
                        if abs(llr) > 1e-6:
                            ch_llrs.append(llr)
                    if ch_llrs:
                        if ch_name == "pos":
                            pos_sc = _clamp(ch_w * sum(ch_llrs), -3.0, 2.0)
                        else:
                            damp = 1.0 / math.sqrt(len(ch_llrs))
                            ctx_sc += ch_w * sum(ch_llrs) * damp

            # Universal coarse POS compatibility check (handles lexicon-only senses)
            if not _pos_compatible(m_pos, se.greek_pos):
                pos_sc -= 1.25
            elif corp_w < 2.0 and se.lexicon_prior > 0.0:
                pos_sc += 0.20

            cop_sc = _clamp(pos_sc + _clamp(ctx_sc, -3.5, 3.5), -5.0, 5.0)

            # Greek-side Empirical-Bayes Shrunk PPMI (content) + signed prep PMI
            grc_sc = 0.0
            if greek_ctx_weights and n_grc_sents > 0:
                pmi_terms: list[float] = []
                for ctx_k, cw in greek_ctx_weights.items():
                    if ctx_k == g_b or cw <= 0.0:
                        continue
                    pmi = self.index.greek_pmi(
                        g_b,
                        ctx_k,
                        exclude_synoptic_thomas=exclude_synoptic_thomas,
                        kappa=0.75,
                    )
                    if ctx_k.startswith("prep:"):
                        # Prepositions are unpruned and ±4-calibrated: keep signed PMI
                        term = cw * 0.90 * _clamp(pmi, -1.0, 1.5)
                        if abs(term) > 1e-6:
                            pmi_terms.append(term)
                    else:
                        # Content lemmas use positive shrunk PMI (zero phantom penalty
                        # from pruned/unrelated sentence words)
                        if pmi <= 0.0:
                            continue
                        df_t = self.index.greek_lemma_df.get(ctx_k)
                        df_c = (
                            0
                            if df_t is None
                            else (df_t[0] + (0 if exclude_synoptic_thomas else df_t[1]))
                        )
                        if df_c <= 0:
                            continue
                        idf_w = min(
                            1.0,
                            math.log(max(n_grc_sents / float(df_c), 1.0)) / 3.0,
                        )
                        term = cw * idf_w * min(pmi, 2.5)
                        if term > 1e-6:
                            pmi_terms.append(term)
                if pmi_terms:
                    grc_sc = _clamp(
                        sum(pmi_terms) / math.sqrt(len(pmi_terms)),
                        -3.5,
                        3.5,
                    )

            total_sc = _W_PRIOR * prior_sc + _W_COP * cop_sc + _W_GRC * grc_sc
            raw_rows.append((se, total_sc, prior_sc, cop_sc, grc_sc))

        # Numerically stable softmax posteriors
        max_tot = max(r[1] for r in raw_rows)
        exps = [math.exp(r[1] - max_tot) for r in raw_rows]
        z = sum(exps) or 1.0
        ranked = [
            RankedSense(
                greek_bare=se.greek_bare,
                greek_canon=se.greek_canon,
                greek_pos=se.greek_pos,
                total_score=round(tot_sc, 4),
                posterior=round(ex / z, 4),
                prior_score=round(pri_sc, 4),
                cop_score=round(cop_sc, 4),
                grc_score=round(grc_sc, 4),
            )
            for (se, tot_sc, pri_sc, cop_sc, grc_sc), ex in zip(
                raw_rows, exps, strict=True
            )
        ]
        ranked.sort(key=lambda r: (-r.total_score, r.greek_bare))
        return ranked

    def _project_greek_context_from_coptic(
        self,
        morphemes: Sequence[CopticMorpheme],
        target_idx: int,
        *,
        exclude_synoptic_thomas: bool,
    ) -> dict[str, float]:
        """Project surrounding Coptic clause lemmas to expected Greek context keys."""
        c_toks = coptic_retrieval_tokens(morphemes)
        d_target = -1
        for di, ct in enumerate(c_toks):
            if ct.orig_idx == target_idx:
                d_target = di
                break
        if d_target < 0:
            return {}

        ctx_w: dict[str, float] = {}
        lo = max(0, d_target - 14)
        hi = min(len(c_toks), d_target + 15)
        for j in range(lo, hi):
            if j == d_target:
                continue
            ct = c_toks[j]
            if ct.pos in COPTIC_CONTENT_POS:
                proj = self.index.lookup_unigram_projection(
                    ct.lemma,
                    ct.cpos,
                    exclude_synoptic_thomas=exclude_synoptic_thomas,
                )
                if proj:
                    top_e, top_p = proj[0]
                    if (
                        top_p >= 0.30
                        and top_e.greek_bare not in _GREEK_STOP_SENSE_BARE
                        and top_e.greek_pos in GREEK_CONTENT_POS
                    ):
                        ctx_w[top_e.greek_bare] = max(
                            ctx_w.get(top_e.greek_bare, 0.0), top_p
                        )
            elif ct.pos == "PREP" and 1 <= (j - d_target) <= 3:
                proj = self.index.lookup_unigram_projection(
                    ct.lemma,
                    ct.cpos,
                    exclude_synoptic_thomas=exclude_synoptic_thomas,
                )
                if proj:
                    top_e, top_p = proj[0]
                    if top_p >= 0.25 and top_e.greek_bare in TRACKED_GREEK_PREPS:
                        pk = f"prep:{top_e.greek_bare}"
                        ctx_w[pk] = max(ctx_w.get(pk, 0.0), top_p)
        return ctx_w

    def propose_sense_candidates(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        top_k: int = 2,
        exclude_synoptic_thomas: bool = False,
    ) -> list[PolysemySenseProposal]:
        """Return top-k contextually ranked Greek senses for polysemous morphemes.

        Uses Coptic-side Naive Bayes + projected Greek co-occurrence PMI purely
        from the Coptic input (ready for counterfactual ``<GLOSS>`` branching).
        """
        ms, arcs = self._prepare_morphemes(morphemes)
        c_toks = coptic_retrieval_tokens(ms)
        proposals: list[PolysemySenseProposal] = []
        for ct in c_toks:
            if ct.pos not in COPTIC_CONTENT_POS:
                continue
            if ct.lemma not in self.index.polysemous_senses:
                continue
            proj_ctx = self._project_greek_context_from_coptic(
                ms,
                ct.orig_idx,
                exclude_synoptic_thomas=exclude_synoptic_thomas,
            )
            ranked = self._score_senses_for_morpheme(
                ms,
                arcs,
                ct.orig_idx,
                ct.lemma,
                proj_ctx,
                exclude_synoptic_thomas=exclude_synoptic_thomas,
            )
            if ranked:
                proposals.append(
                    PolysemySenseProposal(
                        morpheme_idx=ct.orig_idx,
                        coptic_seq=ct.seq,
                        coptic_lemma=ct.lemma,
                        coptic_pos=ct.pos,
                        candidates=tuple(ranked[: max(1, top_k)]),
                    )
                )
        return proposals

    # ------------------------------------------------------------------
    # Full candidate scoring entrypoint
    # ------------------------------------------------------------------

    def score_candidate(
        self,
        morphemes: Sequence[CopticMorpheme],
        greek_candidate: str,
        *,
        exclude_synoptic_thomas: bool = False,
    ) -> RetrievalSenseScore:
        """Compute bounded retrieval TM & sense features for one candidate."""
        ms, arcs = self._prepare_morphemes(morphemes)
        cand_tokens = self._tag_greek(greek_candidate)
        cand_bares = [t.lemma_bare for t in cand_tokens]

        phr_rate, phr_ret, phr_hit = self._score_phrases(
            ms, cand_bares, exclude_synoptic_thomas=exclude_synoptic_thomas
        )
        morph_rate = self._score_morph_patterns(
            ms, cand_tokens, exclude_synoptic_thomas=exclude_synoptic_thomas
        )
        dep_rate, dep_ret, dep_hit = self._score_dep_triples(
            ms, arcs, cand_bares, exclude_synoptic_thomas=exclude_synoptic_thomas
        )

        # Layer 4: Contextual word-sense scoring across polysemous Coptic lemmas
        c_toks = coptic_retrieval_tokens(ms)
        claimed_g_idxs: set[int] = set()
        log_odds_vals: list[float] = []
        clash_vals: list[float] = []
        diags: list[SenseDiagnostic] = []

        # Precompute content lemmas and preposition positions in Greek candidate
        cand_prep_pos: list[tuple[int, str]] = [
            (gi, gt.lemma_bare)
            for gi, gt in enumerate(cand_tokens)
            if gt.pos == "P-" and gt.lemma_bare in TRACKED_GREEK_PREPS
        ]

        for ct in c_toks:
            if ct.pos not in COPTIC_CONTENT_POS:
                continue
            senses = self.index.polysemous_senses.get(ct.lemma)
            if not senses or len(senses) < 2:
                continue

            sense_bares = {se.greek_bare for se in senses}

            # Locate candidate Greek token(s) realizing one of ct's competing senses
            matched_g_idxs: list[int] = [
                gi
                for gi, gt in enumerate(cand_tokens)
                if gi not in claimed_g_idxs and gt.lemma_bare in sense_bares
            ]

            # Build shared Greek context excluding the target sense token(s)
            # so all competing senses in S(c) are compared on identical context!
            excl_idxs = set(matched_g_idxs)
            grc_ctx: dict[str, float] = {}
            for gi, gt in enumerate(cand_tokens):
                if gi in excl_idxs:
                    continue
                if (
                    gt.pos in GREEK_CONTENT_POS
                    and gt.lemma_bare not in _GREEK_STOP_SENSE_BARE
                    and gt.lemma_bare not in sense_bares
                ):
                    grc_ctx[gt.lemma_bare] = 1.0

            # Include prepositions near the realized token (or clause prepositions)
            if matched_g_idxs:
                for pi, p_bare in cand_prep_pos:
                    if any(abs(pi - mi) <= 4 for mi in matched_g_idxs):
                        grc_ctx[f"prep:{p_bare}"] = 1.0
            else:
                for _pi, p_bare in cand_prep_pos:
                    grc_ctx[f"prep:{p_bare}"] = 0.7

            ranked = self._score_senses_for_morpheme(
                ms,
                arcs,
                ct.orig_idx,
                ct.lemma,
                grc_ctx,
                exclude_synoptic_thomas=exclude_synoptic_thomas,
            )
            if len(ranked) < 2:
                continue

            ranked_by_bare = {r.greek_bare: r for r in ranked}
            best = ranked[0]
            k_eff = min(len(ranked), 6)
            p_unif = 1.0 / float(k_eff)

            used_idx: int | None = None
            used_rank: RankedSense | None = None
            if matched_g_idxs:
                # Pick matching Greek token (preferring POS-compatible & highest score)
                best_choice: tuple[int, float, int, RankedSense] | None = None
                for gi in matched_g_idxs:
                    gt = cand_tokens[gi]
                    rk = ranked_by_bare.get(gt.lemma_bare)
                    if rk is None:
                        continue
                    pos_ok = 1 if _pos_compatible(ct.pos, gt.pos) else 0
                    cand_key = (pos_ok, rk.total_score, -gi)
                    if best_choice is None or cand_key > (
                        best_choice[0],
                        best_choice[1],
                        -best_choice[2],
                    ):
                        best_choice = (pos_ok, rk.total_score, gi, rk)
                if best_choice is not None:
                    used_idx = best_choice[2]
                    used_rank = best_choice[3]
                    claimed_g_idxs.add(used_idx)

            if used_rank is not None:
                lo_val = _clamp(
                    math.log(max(used_rank.posterior, 1e-6) / p_unif),
                    -4.0,
                    4.0,
                )
                # Explicit extra penalty if the realized Greek surface POS itself
                # disagrees with Coptic POS (e.g. verb surface for noun ⲙⲟⲩ)
                m_tot = best.total_score - used_rank.total_score
                m_cop = best.cop_score - used_rank.cop_score
                m_grc = best.grc_score - used_rank.grc_score
                if used_idx is not None and not _pos_compatible(
                    ct.pos, cand_tokens[used_idx].pos
                ):
                    lo_val = _clamp(lo_val - 1.0, -4.0, 4.0)
                    m_tot += 1.0
                    m_cop += 1.0

                clash = 0.0
                if m_cop > 0.20 and m_grc > 0.20 and m_tot > 0.65:
                    # Dual-side clash: BOTH Coptic & Greek context reject this sense
                    clash = min(4.0, 0.85 * (m_tot - 0.30))
                elif m_tot > 1.25 and (m_cop > 1.00 or m_grc > 0.80):
                    # Severe single-side clash (POS mismatch or strong lexical clash)
                    clash = min(4.0, 0.60 * (m_tot - 0.75))

                log_odds_vals.append(lo_val)
                clash_vals.append(clash)
                diags.append(
                    SenseDiagnostic(
                        morpheme_idx=ct.orig_idx,
                        coptic_lemma=ct.lemma,
                        coptic_pos=ct.pos,
                        used_sense=used_rank.greek_bare,
                        best_sense=best.greek_bare,
                        log_odds=round(lo_val, 4),
                        clash_pen=round(clash, 4),
                        used_posterior=used_rank.posterior,
                        best_posterior=best.posterior,
                        margin_total=round(m_tot, 4),
                        margin_cop=round(m_cop, 4),
                        margin_grc=round(m_grc, 4),
                    )
                )
            elif best.posterior >= 0.55:
                # High-confidence polysemous lemma completely omitted / unattested word
                log_odds_vals.append(-0.15)
                clash_vals.append(0.0)
                diags.append(
                    SenseDiagnostic(
                        morpheme_idx=ct.orig_idx,
                        coptic_lemma=ct.lemma,
                        coptic_pos=ct.pos,
                        used_sense=None,
                        best_sense=best.greek_bare,
                        log_odds=-0.15,
                        clash_pen=0.0,
                        used_posterior=0.0,
                        best_posterior=best.posterior,
                        margin_total=0.0,
                        margin_cop=0.0,
                        margin_grc=0.0,
                    )
                )

        mean_lo = (
            _clamp(sum(log_odds_vals) / len(log_odds_vals), -4.0, 4.0)
            if log_odds_vals
            else 0.0
        )
        mean_clash = (
            _clamp(sum(clash_vals) / len(clash_vals), 0.0, 4.0) if clash_vals else 0.0
        )

        return RetrievalSenseScore(
            tm_phrase_hit_rate=phr_rate,
            tm_dep_hit_rate=dep_rate,
            ctx_sense_log_odds=mean_lo,
            ctx_sense_clash_pen=mean_clash,
            tm_morph_hit_rate=morph_rate,
            phrases_retrieved=phr_ret,
            phrases_matched=phr_hit,
            deps_retrieved=dep_ret,
            deps_matched=dep_hit,
            polysemous_evaluated=len(log_odds_vals),
            sense_diagnostics=tuple(diags),
        )
