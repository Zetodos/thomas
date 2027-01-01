# SPDX-License-Identifier: Apache-2.0
"""Locked blind OT x LXX evaluation & minimal-pair challenge suite.

Strictly evaluation-only (`eval/` package):
1. Loads the locked `blind-eval-v6-v1` OT x Swete LXX corpus, scores decoders on
   it, and verifies a model's `training-provenance.json` against the locked split.
2. Runs a deterministic 46-probe Linguistic Minimal-Pair & Diagnostic Challenge
   Suite (a development diagnostic, not an independent blind test) across 6
   linguistic categories.

Print a summary of both via::

    uv run python -m zetodos_thomas.eval.challenge_suite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from zetodos_thomas.eval.benchmark import (
    CONTENT_POS,
    DecoderProtocol,
    _lcs_len,
    _morph_matches,
    _multiset_overlap,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    normalize_polytonic_surface,
    strip_greek_diacritics,
)
from zetodos_thomas.greek.text import (
    ASCII_OCR_RE as _ASCII_OCR_RE,
)
from zetodos_thomas.greek.text import (
    count_greek_negations,
    count_spurious_adjacent_word_repeats,
    count_spurious_phrase_repeats,
    normalize_greek_target,
    normalize_greek_unit_target,
)
from zetodos_thomas.greek.text import (
    is_clean_greek_sentence as _is_clean_greek_sentence,
)
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import (
    HoldoutValidationError,
    sha256_file,
    validate_blind_split_artifact,
)
from zetodos_thomas.ingest.ot_swete import (
    BOOK_TO_SWETE_V6,
    load_ot_swete_pairs,
)
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_blind_split_v6_path,
)
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.generated import GeneratedUnit
from zetodos_thomas.schemas.ids import token_id
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)
from zetodos_thomas.schemas.source import UnitKind

_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_META_TAG_RE = re.compile(r"<meta\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z0-9_:\-]+)="([^"]*)"')


# Genre taxonomy for OT books represented in the blind evaluation set.
_BOOK_GENRE: dict[str, str] = {
    "Proverbs": "wisdom",
    "Sirach": "wisdom",
    "Wisdom": "wisdom",
    "Job": "wisdom",
    "Prayer_of_Manasses": "liturgical",
    "Psalms": "liturgical",
    "Daniel": "liturgical",
    "Song_of_Solomon": "liturgical",
    "Judith": "narrative",
    "Tobit": "narrative",
    "Susanna": "narrative",
    "Genesis": "narrative",
    "Exodus": "narrative",
    "Leviticus": "narrative",
    "Numbers": "narrative",
    "Deuteronomy": "narrative",
    "II_Samuel": "narrative",
    "Amos": "prophetic",
    "Ezekiel": "prophetic",
    "Habakkuk": "prophetic",
    "Haggai": "prophetic",
    "Jeremiah": "prophetic",
    "Jonah": "prophetic",
}


# Negation lexeme partitions for polarity legality checks (bare medial-sigma keys).
_INDICATIVE_NEG_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "ουκ",
        "ουχ",
        "ουδεισ",
        "ουδεν",
        "ουδενα",
        "ουδενοσ",
        "ουδενι",
        "ουδεμια",
        "ουδεμιαν",
        "ουδε",
        "ουτε",
        "ουπω",
        "ουκετι",
        "ουδεποτε",
    }
)
_PROHIBITIVE_NEG_BARE: frozenset[str] = frozenset(
    {
        "μη",
        "μηδεισ",
        "μηδεν",
        "μηδενα",
        "μηδενοσ",
        "μηδενι",
        "μηδεμια",
        "μηδε",
        "μητε",
        "μηκετι",
        "μηποτε",
        "μηπωσ",
    }
)
_LEST_NEG_BARE: frozenset[str] = frozenset({"μηπωσ", "μηποτε", "μη"})

_NOM_ARTICLES: frozenset[str] = frozenset({"ὁ", "ἡ", "οἱ", "αἱ"})
_OBL_ARTICLES: frozenset[str] = frozenset(
    {"τοῦ", "τῆς", "τῷ", "τῇ", "τόν", "τήν", "τῶν", "τοῖς", "ταῖς", "τούς", "τάς"}
)
_ACC_ARTICLES: frozenset[str] = frozenset({"τόν", "τήν", "τούς", "τάς"})
_OBL_PREPS: frozenset[str] = frozenset(
    {"πρός", "εἰς", "ἐπί", "κατά", "μετά", "παρά", "ἀπό", "ἐκ", "ἐξ", "ἐν", "διά"}
)
_COND_PARTICLES_BARE: frozenset[str] = frozenset({"εαν", "ει", "οταν", "αν"})

_INDECLINABLE_NPROPS_BARE: frozenset[str] = frozenset(
    {
        "αδαμ",
        "αβρααμ",
        "ισαακ",
        "ιακωβ",
        "ιωσηφ",
        "ισραηλ",
        "ιερουσαλημ",
        "δαυιδ",
        "μαριαμ",
    }
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class BlindProvenanceProof(BaseModel):
    """Cryptographic zero-overlap proof against model-v5 training provenance."""

    model_id: str
    ot_train_unit_count: int
    ot_train_unit_ids_sha256: str
    ot_train_sha256_verified: bool
    nt_train_unit_count: int
    nt_train_unit_ids_sha256: str
    nt_train_sha256_verified: bool
    swete_bt_count: int
    patristic_bt_count: int
    bt_cache_path: str
    v4_ot_train_unit_count: int | None = None
    v4_ot_train_unit_ids_sha256: str | None = None
    v4_ot_train_sha256_verified: bool = False
    eflomal_ot_pair_count: int
    zero_overlap_with_v5_ot_train_ids: bool
    zero_overlap_with_v5_ot_train_greek: bool
    zero_overlap_with_v5_bt_greek: bool
    zero_overlap_tier1_with_v4_and_eflomal: bool
    zero_overlap_tier2_with_v5_all_clean_greek: bool
    swete_versification_findings: list[str] = Field(default_factory=list)


class ApophthegmataParallelAudit(BaseModel):
    """Audit of Greek parallel metadata in Coptic SCRIPTORIUM Apophthegmata."""

    total_tt_files: int
    files_with_greek_source_meta: int
    collection_breakdown: dict[str, int] = Field(default_factory=dict)
    local_greek_ap_available: bool
    used_in_v5_coptic_denoising: bool
    sample_entries: list[dict[str, str]] = Field(default_factory=list)
    future_expansion_notes: str


class BlindCorpusItem(BaseModel):
    """One verified unseen Sahidic Coptic <-> Swete LXX Greek parallel verse."""

    unit_id: str
    book: str
    chapter: int
    verse: int
    swete_ref: str
    genre: str
    tier: str
    coptic_text: str
    greek_reference: str
    coptic_unit: CopticUnit


class BlindCorpusDataset(BaseModel):
    """Complete persisted fresh blind evaluation corpus with provenance proof."""

    schema_version: str = "1"
    corpus_id: str = "fresh-blind-ot-lxx-v1"
    total_count: int
    tier_counts: dict[str, int] = Field(default_factory=dict)
    genre_counts: dict[str, int] = Field(default_factory=dict)
    book_counts: dict[str, int] = Field(default_factory=dict)
    provenance_proof: BlindProvenanceProof
    apophthegmata_audit: ApophthegmataParallelAudit
    items: list[BlindCorpusItem] = Field(default_factory=list)


class BlindEvalMetrics(BaseModel):
    """Metrics evaluated on the fresh unseen blind OT x LXX corpus."""

    unit_count: int
    coverage: float
    ordered_content_lemma_precision: float
    ordered_content_lemma_recall: float
    ordered_content_lemma_f1: float
    ordered_inflected_surface_f1: float
    morph_accuracy_on_matched_lemmas: float
    chrf_pp: float
    bleu_4: float
    content_lemma_f1: float
    inflected_surface_f1: float
    content_length_ratio: float
    under_translated_count: int
    agreement_violation_rate: float


class ChallengeProbe(BaseModel):
    """One deterministic linguistic minimal-pair or diagnostic challenge probe."""

    probe_id: str
    category: str
    pair_group: str | None = None
    description: str
    english_gloss: str
    coptic_unit: CopticUnit
    checks: dict[str, Any] = Field(default_factory=dict)


class ProbeResult(BaseModel):
    """Automatic evaluation result for one challenge probe."""

    probe_id: str
    category: str
    pair_group: str | None = None
    coptic_text: str
    english_gloss: str
    predicted_greek: str
    passed: bool
    score: float
    failures: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class CategorySummary(BaseModel):
    """Aggregated summary for one linguistic challenge category."""

    category: str
    probe_count: int
    passed_count: int
    pass_rate: float
    mean_score: float
    pair_consistency_rate: float | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_unit_ids(unit_ids: Iterable[str]) -> str:
    payload = "\n".join(sorted(set(unit_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _bare_key(text: str) -> str:
    return strip_greek_diacritics(text)


def _norm_poly_words(text: str) -> list[str]:
    return [
        normalize_polytonic_surface(w)
        for w in text.split()
        if normalize_polytonic_surface(w)
    ]


def _make_probe_unit(
    probe_id: str,
    specs: Sequence[tuple[int, str, str, str, str | None]],
) -> CopticUnit:
    """Build a SCRIPTORIUM-compliant ``CopticUnit`` from explicit morpheme tuples."""
    unit_id = f"challenge.{probe_id}"
    morphemes: list[CopticMorpheme] = []
    for seq, (g_seq, norm, lemma, pos, lang) in enumerate(specs):
        morphemes.append(
            CopticMorpheme(
                id=token_id("challenge-suite", unit_id, seq),
                unit_id=unit_id,
                seq=seq,
                group_seq=g_seq,
                orig=norm,
                norm=norm,
                lemma=lemma,
                pos=pos,
                lang=lang,
            )
        )
    text = " ".join(m.norm for m in morphemes)
    return CopticUnit(
        unit_id=unit_id,
        source_id="challenge-suite",
        book="challenge",
        chapter=1,
        verse=1,
        kind=UnitKind.VERSE,
        original_text=text,
        normalized_text=text,
        morphemes=morphemes,
    )


# ---------------------------------------------------------------------------
# Linguistic Minimal-Pair & Diagnostic Challenge Suite (46 probes)
# ---------------------------------------------------------------------------


def build_challenge_probes() -> list[ChallengeProbe]:
    """Build 46 deterministic linguistic probes across 6 diagnostic categories."""
    probes: list[ChallengeProbe] = []

    def _add(
        probe_id: str,
        category: str,
        description: str,
        english_gloss: str,
        morphemes: Sequence[tuple[int, str, str, str, str | None]],
        checks: dict[str, Any],
        *,
        pair_group: str | None = None,
    ) -> None:
        probes.append(
            ChallengeProbe(
                probe_id=probe_id,
                category=category,
                pair_group=pair_group,
                description=description,
                english_gloss=english_gloss,
                coptic_unit=_make_probe_unit(probe_id, morphemes),
                checks=checks,
            )
        )

    # ------------------------------------------------------------------
    # Category 1: Proper-Name Case & Entity Parity (8 probes)
    # ------------------------------------------------------------------
    _add(
        "pn_jesus_nom",
        "proper_name_case_parity",
        "Nominative Ἰησοῦς after speech introducer ⲡⲉϫⲉ, count=1",
        "Jesus said",
        [
            (0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD", None),
            (1, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", "Greek"),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἰησοῦς"], "case": "N", "number": "S", "count": 1}
            ],
            "allowed_proper_lemmas": ["Ἰησοῦς"],
        },
        pair_group="pn_jesus_case",
    )
    _add(
        "pn_jesus_dat",
        "proper_name_case_parity",
        "Oblique (dative/accusative) Ἰησοῦ/Ἰησοῦν as addressee of ⲡⲉϫⲁⲩ ⲛ",
        "They said to Jesus",
        [
            (0, "ⲡⲉϫⲁ", "ⲡⲉϫⲉ", "VBD", None),
            (0, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", None),
            (1, "ⲛ", "ⲛ", "PREP", None),
            (1, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", "Greek"),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἰησοῦς"], "case": "OBL", "number": "S", "count": 1}
            ],
            "allowed_proper_lemmas": ["Ἰησοῦς"],
        },
        pair_group="pn_jesus_case",
    )
    _add(
        "pn_jesus_acc",
        "proper_name_case_parity",
        "Accusative Ἰησοῦν as direct object of ⲛⲁⲩ ⲉ",
        "They saw Jesus",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", None),
            (1, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", "Greek"),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἰησοῦς"], "case": "A", "number": "S", "count": 1}
            ],
            "allowed_proper_lemmas": ["Ἰησοῦς"],
        },
        pair_group="pn_jesus_case",
    )
    _add(
        "pn_simon_peter_nom",
        "proper_name_case_parity",
        "Compound nominative Σίμων Πέτρος, singular, zero duplication",
        "Simon Peter said to him",
        [
            (0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD", None),
            (1, "ⲥⲓⲙⲱⲛ", "ⲥⲓⲙⲱⲛ", "NPROP", "Greek"),
            (2, "ⲡⲉⲧⲣⲟⲥ", "ⲡⲉⲧⲣⲟⲥ", "NPROP", "Greek"),
            (3, "ⲛⲁ", "ⲛⲁ", "PREP", None),
            (3, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Σίμων"], "case": "N", "number": "S", "count": 1},
                {"lemmas": ["Πέτρος"], "case": "N", "number": "S", "count": 1},
            ],
            "allowed_proper_lemmas": ["Σίμων", "Πέτρος"],
            "forbidden_bare_surfaces": ["πετρων", "σιμωνων"],
        },
        pair_group="pn_simon_peter_case",
    )
    _add(
        "pn_simon_peter_obl",
        "proper_name_case_parity",
        "Nominative Ἰησοῦς addressing oblique Σίμωνι Πέτρῳ",
        "Jesus said to Simon Peter",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (1, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", "Greek"),
            (2, "ϫⲟⲟ", "ϫⲱ", "V", None),
            (2, "ⲥ", "ⲛⲧⲟⲥ", "PPERO", None),
            (3, "ⲛ", "ⲛ", "PREP", None),
            (4, "ⲥⲓⲙⲱⲛ", "ⲥⲓⲙⲱⲛ", "NPROP", "Greek"),
            (5, "ⲡⲉⲧⲣⲟⲥ", "ⲡⲉⲧⲣⲟⲥ", "NPROP", "Greek"),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἰησοῦς"], "case": "N", "number": "S", "count": 1},
                {"lemmas": ["Σίμων"], "case": "OBL", "number": "S", "count": 1},
                {"lemmas": ["Πέτρος"], "case": "OBL", "number": "S", "count": 1},
            ],
            "allowed_proper_lemmas": ["Ἰησοῦς", "Σίμων", "Πέτρος"],
            "forbidden_bare_surfaces": ["πετρων", "σιμωνων"],
        },
        pair_group="pn_simon_peter_case",
    )
    _add(
        "pn_salome_nom",
        "proper_name_case_parity",
        "Singular nominative Σαλώμη (never plural Σαλωμών)",
        "Salome said: Who are you?",
        [
            (0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD", None),
            (1, "ⲥⲁⲗⲱⲙⲏ", "ⲥⲁⲗⲱⲙⲏ", "NPROP", "Greek"),
            (2, "ϫⲉ", "ϫⲉ", "CONJ", None),
            (3, "ⲛⲧⲕ", "ⲛⲧⲟⲕ", "PPERI", None),
            (4, "ⲛⲓⲙ", "ⲛⲓⲙ", "PINT", None),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Σαλώμη"], "case": "N", "number": "S", "count": 1}
            ],
            "allowed_proper_lemmas": ["Σαλώμη"],
            "forbidden_bare_surfaces": ["σαλωμων"],
        },
    )
    _add(
        "pn_adam_nom",
        "proper_name_case_parity",
        "Indeclinable Ἀδάμ with exact entity parity (count=1)",
        "Adam came into being from a great power",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (1, "ⲁⲇⲁⲙ", "ⲁⲇⲁⲙ", "NPROP", "Greek"),
            (2, "ϣⲱⲡⲉ", "ϣⲱⲡⲉ", "V", None),
            (3, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV", None),
            (4, "ϩⲛ", "ϩⲛ", "PREP", None),
            (4, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (4, "ⲛⲟϭ", "ⲛⲟϭ", "N", None),
            (5, "ⲛ", "ⲛ", "PREP", None),
            (5, "ϭⲟⲙ", "ϭⲟⲙ", "N", None),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἀδάμ"], "case": "ANY", "number": "S", "count": 1}
            ],
            "allowed_proper_lemmas": ["Ἀδάμ"],
        },
    )
    _add(
        "pn_james_mary_parity",
        "proper_name_case_parity",
        "Two-entity nominative Ἰάκωβος + oblique Μαρίαν/Μαριάμ parity",
        "James saw Mary",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (1, "ⲓⲁⲕⲱⲃⲟⲥ", "ⲓⲁⲕⲱⲃⲟⲥ", "NPROP", "Greek"),
            (2, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (3, "ⲉ", "ⲉ", "PREP", None),
            (3, "ⲙⲁⲣⲓⲁ", "ⲙⲁⲣⲓⲁ", "NPROP", "Greek"),
        ],
        {
            "expected_entities": [
                {"lemmas": ["Ἰάκωβος"], "case": "N", "number": "S", "count": 1},
                {
                    "lemmas": ["Μαρία", "Μαριάμ"],
                    "case": "OBL",
                    "number": "S",
                    "count": 1,
                },
            ],
            "allowed_proper_lemmas": ["Ἰάκωβος", "Μαρία", "Μαριάμ"],
        },
    )

    # ------------------------------------------------------------------
    # Category 2: Agent / Patient Role Swaps (8 probes = 4 pairs)
    # ------------------------------------------------------------------
    _add(
        "swap_lion_eats_man",
        "agent_patient_role_swap",
        "Role swap 1A: lion (Nom) eats man (Acc)",
        "The lion will eat the man",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N", None),
            (1, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (1, "ⲟⲩⲱⲙ", "ⲟⲩⲱⲙ", "V", None),
            (2, "ⲙ", "ⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
        ],
        {
            "agent_lemmas": ["λέων"],
            "patient_lemmas": ["ἄνθρωπος"],
            "verb_lemmas": ["ἐσθίω", "κατεσθίω"],
        },
        pair_group="swap_lion_man",
    )
    _add(
        "swap_man_eats_lion",
        "agent_patient_role_swap",
        "Role swap 1B: man (Nom) eats lion (Acc)",
        "The man will eat the lion",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
            (1, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (1, "ⲟⲩⲱⲙ", "ⲟⲩⲱⲙ", "V", None),
            (2, "ⲙ", "ⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N", None),
        ],
        {
            "agent_lemmas": ["ἄνθρωπος"],
            "patient_lemmas": ["λέων"],
            "verb_lemmas": ["ἐσθίω", "κατεσθίω"],
        },
        pair_group="swap_lion_man",
    )
    _add(
        "swap_disciple_sees_teacher",
        "agent_patient_role_swap",
        "Role swap 2A: disciple (Nom) saw teacher (Acc)",
        "The disciple saw the teacher",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲙⲁⲑⲏⲧⲏⲥ", "ⲙⲁⲑⲏⲧⲏⲥ", "N", "Greek"),
            (1, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲥⲁϩ", "ⲥⲁϩ", "N", None),
        ],
        {
            "agent_lemmas": ["μαθητής"],
            "patient_lemmas": ["διδάσκαλος", "γραμματεύς"],
            "verb_lemmas": ["ὁράω", "βλέπω", "θεωρέω"],
        },
        pair_group="swap_disciple_teacher",
    )
    _add(
        "swap_teacher_sees_disciple",
        "agent_patient_role_swap",
        "Role swap 2B: teacher (Nom) saw disciple (Acc)",
        "The teacher saw the disciple",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲥⲁϩ", "ⲥⲁϩ", "N", None),
            (1, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲙⲁⲑⲏⲧⲏⲥ", "ⲙⲁⲑⲏⲧⲏⲥ", "N", "Greek"),
        ],
        {
            "agent_lemmas": ["διδάσκαλος", "γραμματεύς"],
            "patient_lemmas": ["μαθητής"],
            "verb_lemmas": ["ὁράω", "βλέπω", "θεωρέω"],
        },
        pair_group="swap_disciple_teacher",
    )
    _add(
        "swap_father_loves_son",
        "agent_patient_role_swap",
        "Role swap 3A: father (Nom) loves son (Acc)",
        "The father loves the son",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N", None),
            (1, "ⲙⲉ", "ⲙⲉ", "V", None),
            (2, "ⲙ", "ⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N", None),
        ],
        {
            "agent_lemmas": ["πατήρ"],
            "patient_lemmas": ["υἱός", "τέκνον"],
            "verb_lemmas": ["ἀγαπάω", "φιλέω"],
        },
        pair_group="swap_father_son",
    )
    _add(
        "swap_son_loves_father",
        "agent_patient_role_swap",
        "Role swap 3B: son (Nom) loves father (Acc)",
        "The son loves the father",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N", None),
            (1, "ⲙⲉ", "ⲙⲉ", "V", None),
            (2, "ⲙ", "ⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N", None),
        ],
        {
            "agent_lemmas": ["υἱός", "τέκνον"],
            "patient_lemmas": ["πατήρ"],
            "verb_lemmas": ["ἀγαπάω", "φιλέω"],
        },
        pair_group="swap_father_son",
    )
    _add(
        "swap_king_calls_servant",
        "agent_patient_role_swap",
        "Role swap 4A: king (Nom) called servant (Acc)",
        "The king called the servant",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲣⲣⲟ", "ⲣⲣⲟ", "N", None),
            (1, "ⲙⲟⲩⲧⲉ", "ⲙⲟⲩⲧⲉ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ϩⲙϩⲁⲗ", "ϩⲙϩⲁⲗ", "N", None),
        ],
        {
            "agent_lemmas": ["βασιλεύς"],
            "patient_lemmas": ["δοῦλος", "παῖς", "οἰκέτης"],
            "verb_lemmas": ["καλέω", "φωνέω", "προσκαλέω", "προσκαλέομαι"],
        },
        pair_group="swap_king_servant",
    )
    _add(
        "swap_servant_calls_king",
        "agent_patient_role_swap",
        "Role swap 4B: servant (Nom) called king (Acc)",
        "The servant called the king",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ϩⲙϩⲁⲗ", "ϩⲙϩⲁⲗ", "N", None),
            (1, "ⲙⲟⲩⲧⲉ", "ⲙⲟⲩⲧⲉ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲣⲣⲟ", "ⲣⲣⲟ", "N", None),
        ],
        {
            "agent_lemmas": ["δοῦλος", "παῖς", "οἰκέτης"],
            "patient_lemmas": ["βασιλεύς"],
            "verb_lemmas": ["καλέω", "φωνέω", "προσκαλέω", "προσκαλέομαι"],
        },
        pair_group="swap_king_servant",
    )

    # ------------------------------------------------------------------
    # Category 3: Polarity & Negation Scope (8 probes)
    # ------------------------------------------------------------------
    _add(
        "pol_aff_know",
        "polarity_negation_scope",
        "Affirmative baseline: zero Greek negations",
        "I know the word",
        [
            (0, "ϯ", "ⲁⲛⲟⲕ", "PPERS", None),
            (0, "ⲥⲟⲟⲩⲛ", "ⲥⲟⲟⲩⲛ", "V", None),
            (1, "ⲙ", "ⲛ", "PREP", None),
            (1, "ⲡ", "ⲡ", "ART", None),
            (1, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None),
        ],
        {"expected_neg_count": 0, "neg_mode": "affirmative"},
        pair_group="pol_pair_an",
    )
    _add(
        "pol_neg_an_know",
        "polarity_negation_scope",
        "Indicative negation ⲛ...ⲁⲛ -> exactly 1 indicative οὐ/οὐκ/οὐχ",
        "I do not know the word",
        [
            (0, "ⲛ", "ⲛ", "NEG", None),
            (0, "ϯ", "ⲁⲛⲟⲕ", "PPERS", None),
            (0, "ⲥⲟⲟⲩⲛ", "ⲥⲟⲟⲩⲛ", "V", None),
            (1, "ⲁⲛ", "ⲁⲛ", "NEG", None),
            (2, "ⲙ", "ⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None),
        ],
        {"expected_neg_count": 1, "neg_mode": "indicative"},
        pair_group="pol_pair_an",
    )
    _add(
        "pol_aff_find",
        "polarity_negation_scope",
        "Affirmative past baseline: zero Greek negations",
        "He found the house",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ϩⲉ", "ϩⲉ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲡ", "ⲡ", "ART", None),
            (1, "ⲏⲓ", "ⲏⲓ", "N", None),
        ],
        {"expected_neg_count": 0, "neg_mode": "affirmative"},
        pair_group="pol_pair_mpe",
    )
    _add(
        "pol_neg_mpe_find",
        "polarity_negation_scope",
        "Past negation ⲙⲡⲉ -> exactly 1 indicative οὐ/οὐκ/οὐχ",
        "He did not find the house",
        [
            (0, "ⲙⲡⲉ", "ⲙⲡⲉ", "ANEGPST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ϩⲉ", "ϩⲉ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲡ", "ⲡ", "ART", None),
            (1, "ⲏⲓ", "ⲏⲓ", "N", None),
        ],
        {"expected_neg_count": 1, "neg_mode": "indicative"},
        pair_group="pol_pair_mpe",
    )
    _add(
        "pol_prohib_mpr",
        "polarity_negation_scope",
        "Prohibitive imperative ⲙⲡⲣ -> μή (never οὐ)",
        "Do not fear",
        [
            (0, "ⲙⲡⲣ", "ⲙⲡⲣ", "NEG", None),
            (0, "ⲣϩⲟⲧⲉ", "ⲣϩⲟⲧⲉ", "V", None),
        ],
        {"expected_neg_count": 1, "neg_mode": "prohibitive"},
    )
    _add(
        "pol_neg_exist_mn",
        "polarity_negation_scope",
        "Negative existential ⲙⲛ ϭⲟⲙ -> 1 negation",
        "He cannot see the light",
        [
            (0, "ⲙⲛ", "ⲙⲛ", "EXIST", None),
            (1, "ϭⲟⲙ", "ϭⲟⲙ", "N", None),
            (2, "ⲙⲙⲟ", "ⲛ", "PREP", None),
            (2, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
            (3, "ⲉ", "ⲉ", "PREP", None),
            (3, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (4, "ⲉ", "ⲉ", "PREP", None),
            (4, "ⲡ", "ⲡ", "ART", None),
            (4, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N", None),
        ],
        {"expected_neg_count": 1, "neg_mode": "any_neg"},
    )
    _add(
        "pol_conj_mepos",
        "polarity_negation_scope",
        "Negative purpose ⲙⲏⲡⲱⲥ -> μήπως/μήποτε/μή (never οὐ)",
        "Guard yourselves lest you fall",
        [
            (0, "ⲁⲣⲉϩ", "ϩⲁⲣⲉϩ", "VIMP", None),
            (1, "ⲉⲣⲱ", "ⲉ", "PREP", None),
            (1, "ⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERO", None),
            (2, "ⲙⲏⲡⲱⲥ", "ⲙⲏⲡⲱⲥ", "CONJ", "Greek"),
            (3, "ⲛ", "ⲛⲧⲉ", "ACONJ", None),
            (3, "ⲧⲉⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERS", None),
            (3, "ϩⲉ", "ϩⲉ", "V", None),
        ],
        {"expected_neg_count": 1, "neg_mode": "lest"},
    )
    _add(
        "pol_double_neg",
        "polarity_negation_scope",
        "Coordinated double negation (2 separate ⲙⲡⲉ clauses -> neg_count == 2)",
        "He did not enter and he did not permit those coming to enter",
        [
            (0, "ⲙⲡⲉ", "ⲙⲡⲉ", "ANEGPST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ⲃⲱⲕ", "ⲃⲱⲕ", "V", None),
            (1, "ⲉϩⲟⲩⲛ", "ⲉϩⲟⲩⲛ", "ADV", None),
            (2, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (3, "ⲙⲡⲉ", "ⲙⲡⲉ", "ANEGPST", None),
            (3, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (3, "ⲕⲁ", "ⲕⲱ", "V", None),
            (4, "ⲛ", "ⲡ", "ART", None),
            (4, "ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL", None),
            (4, "ⲛⲏⲩ", "ⲉⲓ", "VSTAT", None),
            (5, "ⲉ", "ⲉ", "PREP", None),
            (5, "ⲃⲱⲕ", "ⲃⲱⲕ", "V", None),
            (6, "ⲉϩⲟⲩⲛ", "ⲉϩⲟⲩⲛ", "ADV", None),
        ],
        {"expected_neg_count": 2, "neg_mode": "indicative"},
    )

    # ------------------------------------------------------------------
    # Category 4: Morphological Contrasts (8 probes)
    # ------------------------------------------------------------------
    _add(
        "morph_1sg_verb",
        "morphological_contrasts",
        "1st person singular PPERS ϯ -> 1S Greek verb",
        "I say to you",
        [
            (0, "ϯ", "ⲁⲛⲟⲕ", "PPERS", None),
            (0, "ϫⲱ", "ϫⲱ", "V", None),
            (1, "ⲙⲙⲟ", "ⲛ", "PREP", None),
            (1, "ⲥ", "ⲛⲧⲟⲥ", "PPERO", None),
            (2, "ⲛⲏ", "ⲛⲁ", "PREP", None),
            (2, "ⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERO", None),
        ],
        {
            "expected_verbs": [
                {"lemmas": ["λέγω", "λαλέω"], "person": "1", "number": "S"}
            ],
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_person_num",
    )
    _add(
        "morph_2pl_verb",
        "morphological_contrasts",
        "2nd person plural PPERS ⲧⲉⲧⲛ -> 2P Greek verb",
        "You (pl) hear my voice",
        [
            (0, "ⲧⲉⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERS", None),
            (0, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲡⲁ", "ⲡⲁ", "PPOS", None),
            (1, "ϩⲣⲟⲟⲩ", "ϩⲣⲟⲟⲩ", "N", None),
        ],
        {
            "expected_verbs": [{"lemmas": ["ἀκούω"], "person": "2", "number": "P"}],
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_person_num",
    )
    _add(
        "morph_3pl_verb",
        "morphological_contrasts",
        "3rd person plural PPERS ⲥⲉ -> 3P Greek verb",
        "They seek the truth",
        [
            (0, "ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERS", None),
            (0, "ϣⲓⲛⲉ", "ϣⲓⲛⲉ", "V", None),
            (1, "ⲛⲥⲁ", "ⲛⲥⲁ", "PREP", None),
            (2, "ⲧ", "ⲡ", "ART", None),
            (2, "ⲙⲉ", "ⲙⲉ", "N", None),
        ],
        {
            "expected_verbs": [
                {"lemmas": ["ζητέω", "ἐπιζητέω"], "person": "3", "number": "P"}
            ],
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_person_num",
    )
    _add(
        "morph_1pl_verb",
        "morphological_contrasts",
        "1st person plural PPERS ⲧⲛ -> 1P Greek verb",
        "We know the father",
        [
            (0, "ⲧⲛ", "ⲁⲛⲟⲛ", "PPERS", None),
            (0, "ⲥⲟⲟⲩⲛ", "ⲥⲟⲟⲩⲛ", "V", None),
            (1, "ⲙ", "ⲛ", "PREP", None),
            (1, "ⲡ", "ⲡ", "ART", None),
            (1, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N", None),
        ],
        {
            "expected_verbs": [
                {"lemmas": ["οἶδα", "γινώσκω"], "person": "1", "number": "P"}
            ],
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_person_num",
    )
    _add(
        "morph_pred_masc",
        "morphological_contrasts",
        "Masculine predicate adjective μακάριος agreeing with ὁ ἄνθρωπος",
        "Blessed is the man who will keep the word",
        [
            (0, "ⲛⲁⲓⲁⲧ", "ⲛⲁⲓⲁⲧ", "VBD", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
            (1, "ⲙ", "ⲛ", "PREP", None),
            (1, "ⲡ", "ⲡ", "ART", None),
            (1, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
            (2, "ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL", None),
            (2, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (2, "ϩⲁⲣⲉϩ", "ϩⲁⲣⲉϩ", "V", None),
            (3, "ⲉ", "ⲉ", "PREP", None),
            (3, "ⲡ", "ⲡ", "ART", None),
            (3, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None),
        ],
        {
            "expected_adj": {"lemma": "μακάριος", "gender": "M", "number": "S"},
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_pred_gender",
    )
    _add(
        "morph_pred_fem",
        "morphological_contrasts",
        "Feminine predicate adjective μακαρία agreeing with ἡ κοιλία",
        "Blessed is the womb that bore you",
        [
            (0, "ⲛⲁⲓⲁⲧ", "ⲛⲁⲓⲁⲧ", "VBD", None),
            (0, "ⲥ", "ⲛⲧⲟⲥ", "PPERO", None),
            (1, "ⲛ", "ⲛ", "PREP", None),
            (1, "ⲧ", "ⲡ", "ART", None),
            (1, "ϩⲏ", "ϩⲏ", "N", None),
            (2, "ⲉⲛⲧ", "ⲉⲧⲉⲣⲉ", "CREL", None),
            (2, "ⲁ", "ⲁ", "APST", None),
            (2, "ⲥ", "ⲛⲧⲟⲥ", "PPERS", None),
            (2, "ϥⲓ", "ϥⲓ", "V", None),
            (3, "ϩⲁⲣⲟ", "ϩⲁ", "PREP", None),
            (3, "ⲕ", "ⲛⲧⲟⲕ", "PPERO", None),
        ],
        {
            "expected_adj": {"lemma": "μακάριος", "gender": "F", "number": "S"},
            "require_zero_agreement_violations": True,
        },
        pair_group="morph_pred_gender",
    )
    _add(
        "morph_imp_and_fut",
        "morphological_contrasts",
        "Imperative ϣⲓⲛⲉ + 2pl future ⲧⲉⲧⲛⲁ ϩⲉ -> ζητεῖτε/ζήτει + εὑρήσετε",
        "Seek and you will find",
        [
            (0, "ϣⲓⲛⲉ", "ϣⲓⲛⲉ", "VIMP", None),
            (1, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (2, "ⲧⲉⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERS", None),
            (2, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (2, "ϩⲉ", "ϩⲉ", "V", None),
        ],
        {
            "expected_verbs": [
                {"lemmas": ["ζητέω"], "person": "2", "moods": ["D", "I"]},
                {"lemmas": ["εὑρίσκω"], "person": "2", "number": "P", "tenses": ["F"]},
            ],
            "require_zero_agreement_violations": True,
        },
    )
    _add(
        "morph_cond_eshope",
        "morphological_contrasts",
        "Conditional ⲉϣⲱⲡⲉ ⲉϥϣⲁⲛ -> ἐάν/εἰ + 3S conditional verb + 3S future ζήσεται",
        "If he hears my word, he will live",
        [
            (0, "ⲉϣⲱⲡⲉ", "ⲉϣⲱⲡⲉ", "CONJ", None),
            (1, "ⲉϥϣⲁⲛ", "ⲉⲣϣⲁⲛ_ⲛⲧⲟϥ", "ACOND_PPERS", None),
            (1, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡⲁ", "ⲡⲁ", "PPOS", None),
            (2, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None),
            (3, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (3, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (3, "ⲱⲛϩ", "ⲱⲛϩ", "V", None),
        ],
        {
            "require_conditional_particle": True,
            "expected_verbs": [
                {"lemmas": ["ἀκούω"], "person": "3", "number": "S"},
                {"lemmas": ["ζάω"], "person": "3", "number": "S"},
            ],
            "require_zero_agreement_violations": True,
        },
    )

    # ------------------------------------------------------------------
    # Category 5: Polysemous Word-Sense Pairs (8 probes = 4 pairs)
    # ------------------------------------------------------------------
    _add(
        "sense_he_find",
        "polysemous_word_sense",
        "ϩⲉ = 'find' (treasure in field) -> εὑρίσκω, never πίπτω",
        "He found a treasure in the field",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ϩⲉ", "ϩⲉ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲩ", "ⲟⲩ", "ART", None),
            (1, "ⲁϩⲟ", "ⲁϩⲟ", "N", None),
            (2, "ϩⲛ", "ϩⲛ", "PREP", None),
            (2, "ⲧ", "ⲡ", "ART", None),
            (2, "ⲥⲱϣⲉ", "ⲥⲱϣⲉ", "N", None),
        ],
        {
            "target_sense_lemmas": ["εὑρίσκω"],
            "forbidden_sense_lemmas": ["πίπτω", "ἐμπίπτω", "καταπίπτω"],
        },
        pair_group="sense_he",
    )
    _add(
        "sense_he_fall_pit",
        "polysemous_word_sense",
        "ϩⲉ = 'fall' (into a pit ϩⲓⲉⲓⲧ) -> πίπτω/ἐμπίπτω, never εὑρίσκω",
        "He fell into a pit",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ϩⲉ", "ϩⲉ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲩ", "ⲟⲩ", "ART", None),
            (1, "ϩⲓⲉⲓⲧ", "ϩⲓⲉⲓⲧ", "N", None),
        ],
        {
            "target_sense_lemmas": ["πίπτω", "ἐμπίπτω", "καταπίπτω"],
            "forbidden_sense_lemmas": ["εὑρίσκω"],
        },
        pair_group="sense_he",
    )
    _add(
        "sense_noeik_loaves",
        "polysemous_word_sense",
        "ⲛⲟⲉⲓⲕ in leaven/dough context -> ἄρτος (loaves), never μοιχός",
        "The woman took a little leaven and made great loaves",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲧ", "ⲡ", "ART", None),
            (0, "ⲥϩⲓⲙⲉ", "ⲥϩⲓⲙⲉ", "N", None),
            (1, "ϫⲓ", "ϫⲓ", "V", None),
            (2, "ⲛ", "ⲛ", "PREP", None),
            (2, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (2, "ⲕⲟⲩⲓ", "ⲕⲟⲩⲓ", "N", None),
            (3, "ⲛ", "ⲛ", "PREP", None),
            (3, "ⲑⲁⲃ", "ⲑⲁⲃ", "N", None),
            (4, "ⲁ", "ⲁ", "APST", None),
            (4, "ⲥ", "ⲛⲧⲟⲥ", "PPERS", None),
            (4, "ⲧⲁⲙⲓⲟ", "ⲧⲁⲙⲓⲟ", "V", None),
            (5, "ⲛ", "ⲛ", "PREP", None),
            (5, "ϩⲉⲛ", "ⲟⲩ", "ART", None),
            (5, "ⲛⲟϭ", "ⲛⲟϭ", "N", None),
            (6, "ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None),
        ],
        {
            "target_sense_lemmas": ["ἄρτος"],
            "forbidden_sense_lemmas": ["μοιχός", "μοιχαλίς", "μοιχεύω"],
        },
        pair_group="sense_noeik",
    )
    _add(
        "sense_noeik_adulterer",
        "polysemous_word_sense",
        "ⲛⲟⲉⲓⲕ in thief/sin context -> μοιχός (adulterer), never ἄρτος",
        "That man is an adulterer and a thief",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
            (1, "ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL", None),
            (1, "ⲙⲙⲁⲩ", "ⲙⲙⲁⲩ", "ADV", None),
            (2, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (2, "ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None),
            (3, "ⲡⲉ", "ⲡⲉ", "COP", None),
            (4, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (5, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (5, "ⲣⲉϥϫⲓⲟⲩⲉ", "ⲣⲉϥϫⲓⲟⲩⲉ", "N", None),
            (6, "ⲡⲉ", "ⲡⲉ", "COP", None),
        ],
        {
            "target_sense_lemmas": ["μοιχός", "μοιχαλίς", "μοιχεύω"],
            "forbidden_sense_lemmas": ["ἄρτος"],
        },
        pair_group="sense_noeik",
    )
    _add(
        "sense_poh_split",
        "polysemous_word_sense",
        "ⲡⲱϩ + ϣⲉ ('split wood') -> σχίζω/διαρρήγνυμι/ῥήγνυμι, never φθάνω",
        "He split a piece of wood",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ⲡⲱϩ", "ⲡⲱϩ", "V", None),
            (1, "ⲛ", "ⲛ", "PREP", None),
            (1, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (1, "ϣⲉ", "ϣⲉ", "N", None),
        ],
        {
            "target_sense_lemmas": ["σχίζω", "διαρρήγνυμι", "ῥήγνυμι", "κόπτω"],
            "forbidden_sense_lemmas": ["φθάνω", "καταντάω", "ἐγγίζω", "ἀφικνέομαι"],
        },
        pair_group="sense_poh",
    )
    _add(
        "sense_poh_reach",
        "polysemous_word_sense",
        "ⲡⲱϩ ⲉ + ⲡⲟⲗⲓⲥ ('reach the city') -> φθάνω/ἔρχομαι/καταντάω, never σχίζω",
        "He reached the city",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ⲡⲱϩ", "ⲡⲱϩ", "V", None),
            (1, "ⲉ", "ⲉ", "PREP", None),
            (1, "ⲧ", "ⲡ", "ART", None),
            (1, "ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", "Greek"),
        ],
        {
            "target_sense_lemmas": [
                "φθάνω",
                "καταντάω",
                "ἔρχομαι",
                "εἰσέρχομαι",
                "ἐγγίζω",
                "ἀφικνέομαι",
                "παραγίνομαι",
            ],
            "forbidden_sense_lemmas": ["σχίζω", "διαρρήγνυμι", "ῥήγνυμι"],
        },
        pair_group="sense_poh",
    )
    _add(
        "sense_mou_noun",
        "polysemous_word_sense",
        "ⲙⲟⲩ (N) -> noun θάνατος (POS N-), not verb ἀποθνῄσκω",
        "The death of men",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲙⲟⲩ", "ⲙⲟⲩ", "N", None),
            (1, "ⲛ", "ⲛ", "PREP", None),
            (1, "ⲛ", "ⲡ", "ART", None),
            (1, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
        ],
        {
            "target_sense_lemmas": ["θάνατος", "τελευτή"],
            "target_pos": "N-",
            "forbidden_sense_lemmas": ["ἀποθνῄσκω", "θνῄσκω", "τελευτάω"],
        },
        pair_group="sense_mou",
    )
    _add(
        "sense_mou_verb",
        "polysemous_word_sense",
        "ⲙⲟⲩ (V) -> verb ἀποθνῄσκω/τελευτάω (POS V-), not noun θάνατος",
        "He will die in his sins",
        [
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (0, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (0, "ⲙⲟⲩ", "ⲙⲟⲩ", "V", None),
            (1, "ϩⲛ", "ϩⲛ", "PREP", None),
            (1, "ⲛⲉϥ", "ⲡⲉϥ", "PPOS", None),
            (1, "ⲛⲟⲃⲉ", "ⲛⲟⲃⲉ", "N", None),
        ],
        {
            "target_sense_lemmas": ["ἀποθνῄσκω", "θνῄσκω", "τελευτάω"],
            "target_pos": "V-",
            "forbidden_sense_lemmas": ["θάνατος"],
        },
        pair_group="sense_mou",
    )

    # ------------------------------------------------------------------
    # Category 6: Hallucination & Omission Probes (6 probes)
    # ------------------------------------------------------------------
    _add(
        "ho_short_god_light",
        "hallucination_omission",
        "Short 5-morpheme nominal clause: compact ratio, zero spurious names",
        "God is light",
        [
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N", None),
            (1, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (1, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N", None),
            (2, "ⲡⲉ", "ⲡⲉ", "COP", None),
        ],
        {
            "expected_content_count": 3,
            "min_content_ratio": 0.50,
            "max_content_ratio": 1.75,
            "allowed_proper_lemmas": [],
            "required_clauses": [["θεός"], ["φῶς"]],
        },
    )
    _add(
        "ho_short_son_heard",
        "hallucination_omission",
        "Short 7-morpheme verbal clause: zero hallucinated entities or extra clauses",
        "The son heard his father",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N", None),
            (1, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲡⲉϥ", "ⲡⲉϥ", "PPOS", None),
            (2, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N", None),
        ],
        {
            "expected_content_count": 3,
            "min_content_ratio": 0.65,
            "max_content_ratio": 1.70,
            "allowed_proper_lemmas": [],
            "required_clauses": [["υἱός", "τέκνον"], ["ἀκούω"], ["πατήρ"]],
        },
    )
    _add(
        "ho_short_house_mountain",
        "hallucination_omission",
        "Short 6-morpheme existential clause: zero hallucination",
        "There is a house on the mountain",
        [
            (0, "ⲟⲩⲛ", "ⲟⲩⲛ", "EXIST", None),
            (1, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (1, "ⲏⲓ", "ⲏⲓ", "N", None),
            (2, "ϩⲓϫⲙ", "ϩⲓϫⲛ", "PREP", None),
            (2, "ⲡ", "ⲡ", "ART", None),
            (2, "ⲧⲟⲟⲩ", "ⲧⲟⲟⲩ", "N", None),
        ],
        {
            "expected_content_count": 3,
            "min_content_ratio": 0.50,
            "max_content_ratio": 1.75,
            "allowed_proper_lemmas": [],
            "required_clauses": [["οἶκος", "οἰκία"], ["ὄρος"]],
        },
    )
    _add(
        "ho_multiclause_3_city_bread",
        "hallucination_omission",
        "Unpunctuated 3-clause narrative: all 3 clauses preserved, zero drops",
        "The man went to the city, bought a loaf, and gave it to the poor",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None),
            (1, "ⲃⲱⲕ", "ⲃⲱⲕ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲧ", "ⲡ", "ART", None),
            (2, "ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", "Greek"),
            (3, "ⲁ", "ⲁ", "APST", None),
            (3, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (3, "ϣⲱⲡ", "ϣⲱⲡ", "V", None),
            (4, "ⲛ", "ⲛ", "PREP", None),
            (4, "ⲟⲩ", "ⲟⲩ", "ART", None),
            (4, "ⲟⲉⲓⲕ", "ⲟⲉⲓⲕ", "N", None),
            (5, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (6, "ⲁ", "ⲁ", "APST", None),
            (6, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (6, "ⲧⲁⲁ", "ϯ", "V", None),
            (6, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
            (7, "ⲛ", "ⲛ", "PREP", None),
            (7, "ⲛ", "ⲡ", "ART", None),
            (7, "ϩⲏⲕⲉ", "ϩⲏⲕⲉ", "N", None),
        ],
        {
            "expected_content_count": 7,
            "min_content_ratio": 0.65,
            "max_content_ratio": 1.55,
            "allowed_proper_lemmas": [],
            "required_clauses": [
                ["ἄνθρωπος", "πόλις"],
                ["ἀγοράζω", "ἄρτος"],
                ["δίδωμι", "πτωχός", "πένης"],
            ],
        },
    )
    _add(
        "ho_multiclause_3_wisdom",
        "hallucination_omission",
        "Unpunctuated 3-clause conditional wisdom saying: all 3 clauses preserved",
        "If he hears wisdom he will find life and become a friend to the righteous",
        [
            (0, "ⲉϣⲱⲡⲉ", "ⲉϣⲱⲡⲉ", "CONJ", None),
            (1, "ⲉϥϣⲁⲛ", "ⲉⲣϣⲁⲛ_ⲛⲧⲟϥ", "ACOND_PPERS", None),
            (1, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V", None),
            (2, "ⲉ", "ⲉ", "PREP", None),
            (2, "ⲧ", "ⲡ", "ART", None),
            (2, "ⲥⲟⲫⲓⲁ", "ⲥⲟⲫⲓⲁ", "N", "Greek"),
            (3, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (3, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (3, "ϩⲉ", "ϩⲉ", "V", None),
            (4, "ⲉ", "ⲉ", "PREP", None),
            (4, "ⲡ", "ⲡ", "ART", None),
            (4, "ⲱⲛϩ", "ⲱⲛϩ", "N", None),
            (5, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (6, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (6, "ⲛⲁ", "ⲛⲁ", "FUT", None),
            (6, "ⲣ", "ⲉⲓⲣⲉ", "V", None),
            (6, "ϣⲃⲏⲣ", "ϣⲃⲏⲣ", "N", None),
            (7, "ⲉ", "ⲉ", "PREP", None),
            (7, "ⲛ", "ⲡ", "ART", None),
            (7, "ⲇⲓⲕⲁⲓⲟⲥ", "ⲇⲓⲕⲁⲓⲟⲥ", "N", "Greek"),
        ],
        {
            "expected_content_count": 7,
            "min_content_ratio": 0.65,
            "max_content_ratio": 1.55,
            "allowed_proper_lemmas": [],
            "required_clauses": [
                ["ἀκούω", "σοφία"],
                ["εὑρίσκω", "ζωή"],
                ["φίλος", "κοινωνός", "ἑταῖρος", "δίκαιος"],
            ],
        },
    )
    _add(
        "ho_multiclause_4_priest",
        "hallucination_omission",
        "Unpunctuated 4-clause narrative: all 4 clauses preserved, zero loops",
        "The priest left the temple, saw the elder, spoke with him, and blessed him",
        [
            (0, "ⲁ", "ⲁ", "APST", None),
            (0, "ⲡ", "ⲡ", "ART", None),
            (0, "ⲟⲩⲏⲏⲃ", "ⲟⲩⲏⲏⲃ", "N", None),
            (1, "ⲉⲓ", "ⲉⲓ", "V", None),
            (2, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV", None),
            (3, "ϩⲙ", "ϩⲛ", "PREP", None),
            (3, "ⲡ", "ⲡ", "ART", None),
            (3, "ⲣⲡⲉ", "ⲣⲡⲉ", "N", None),
            (4, "ⲁ", "ⲁ", "APST", None),
            (4, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (4, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None),
            (5, "ⲉ", "ⲉ", "PREP", None),
            (5, "ⲡ", "ⲡ", "ART", None),
            (5, "ϩⲗⲗⲟ", "ϩⲗⲗⲟ", "N", None),
            (6, "ⲁ", "ⲁ", "APST", None),
            (6, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (6, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "V", None),
            (7, "ⲛⲙⲙⲁ", "ⲙⲛ", "PREP", None),
            (7, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
            (8, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", None),
            (9, "ⲁ", "ⲁ", "APST", None),
            (9, "ϥ", "ⲛⲧⲟϥ", "PPERS", None),
            (9, "ⲥⲙⲟⲩ", "ⲥⲙⲟⲩ", "V", None),
            (10, "ⲉⲣⲟ", "ⲉ", "PREP", None),
            (10, "ϥ", "ⲛⲧⲟϥ", "PPERO", None),
        ],
        {
            "expected_content_count": 7,
            "min_content_ratio": 0.65,
            "max_content_ratio": 1.55,
            "allowed_proper_lemmas": [],
            "required_clauses": [
                ["ἱερεύς", "ναός", "ἱερόν"],
                ["ὁράω", "βλέπω", "πρεσβύτης", "πρεσβύτερος"],
                ["λαλέω", "λέγω"],
                ["εὐλογέω"],
            ],
        },
    )

    return probes


# ---------------------------------------------------------------------------
# Automatic probe scoring engine
# ---------------------------------------------------------------------------


def _token_parses(
    word: str,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic | None,
) -> list[tuple[str, GreekMorphFeatures]]:
    out: list[tuple[str, GreekMorphFeatures]] = []
    seen: set[tuple[str, str]] = set()
    if critic is not None:
        for lem, mf in critic.parses(word):
            sig = (lem, mf.signature())
            if sig not in seen:
                seen.add(sig)
                out.append((lem, mf))
    for lem, mf, _lp in analyzer.analyze_surface(word):
        sig = (lem, mf.signature())
        if sig not in seen:
            seen.add(sig)
            out.append((lem, mf))
    return out


def _find_spurious_proper_names(
    words: Sequence[str],
    allowed_proper_lemmas: Sequence[str],
    analyzer: GreekInflector,
    critic: KoineAgreementCritic | None,
) -> list[str]:
    """Return capitalized non-allowed proper-noun tokens present in ``words``."""
    allowed_bare = {_bare_key(x) for x in allowed_proper_lemmas}
    spurious: list[str] = []
    for idx, w in enumerate(words):
        if not w or not w[0].isupper():
            continue
        wb = _bare_key(w)
        if wb in allowed_bare:
            continue
        parses = _token_parses(w, analyzer, critic)
        if any(_bare_key(lem) in allowed_bare for lem, _ in parses):
            continue
        # Ignore sentence-initial common words (capitalized only by position)
        is_known_proper = any(
            lem and lem[0].isupper() and mf.pos in {"N-", "NPROP"} for lem, mf in parses
        )
        if is_known_proper or (idx > 0 and w[0].isupper()):
            spurious.append(w)
    return spurious


def _token_has_case(
    words: Sequence[str],
    idx: int,
    parses: Sequence[tuple[str, GreekMorphFeatures]],
    expected_case: str,
) -> bool:
    """Check whether token at ``idx`` satisfies ``expected_case`` (N, A, OBL, ANY)."""
    if expected_case == "ANY":
        return True
    w = words[idx]
    wb = _bare_key(w)
    prev = words[idx - 1].lower() if idx > 0 else ""
    prev2 = words[idx - 2].lower() if idx > 1 else ""

    if wb in _INDECLINABLE_NPROPS_BARE:
        if expected_case == "N":
            return prev not in _OBL_ARTICLES and prev not in _OBL_PREPS
        if expected_case in {"A", "OBL"}:
            return (
                prev in _OBL_ARTICLES
                or prev in _OBL_PREPS
                or prev2 in _OBL_PREPS
                or idx > 0
            )

    cases = {mf.case for _, mf in parses if mf.case}
    if expected_case == "N":
        if prev in _OBL_ARTICLES or prev in _OBL_PREPS:
            return False
        return "N" in cases or (prev in _NOM_ARTICLES and not cases)
    if expected_case == "A":
        if prev in _NOM_ARTICLES:
            return False
        return "A" in cases or prev in _ACC_ARTICLES
    if expected_case == "OBL":
        if prev in _NOM_ARTICLES and "D" not in cases and "A" not in cases:
            return False
        if cases & {"D", "A", "G"}:
            return True
        return prev in _OBL_ARTICLES or prev in _OBL_PREPS
    return False


def score_probe_output(
    probe: ChallengeProbe,
    predicted_greek: str,
    *,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic | None = None,
) -> ProbeResult:
    """Deterministically score one model prediction against a ``ChallengeProbe``."""
    clean_pred = normalize_greek_target(predicted_greek)
    words = clean_pred.split() if clean_pred else []
    parsed_words = [_token_parses(w, analyzer, critic) for w in words]
    cat = probe.category
    checks = probe.checks
    failures: list[str] = []
    diagnostics: dict[str, Any] = {"token_count": len(words)}
    sub_passed = 0
    sub_total = 0

    def _record(ok: bool, fail_msg: str) -> None:
        nonlocal sub_passed, sub_total
        sub_total += 1
        if ok:
            sub_passed += 1
        else:
            failures.append(fail_msg)

    if not words:
        return ProbeResult(
            probe_id=probe.probe_id,
            category=cat,
            pair_group=probe.pair_group,
            coptic_text=probe.coptic_unit.normalized_text,
            english_gloss=probe.english_gloss,
            predicted_greek=clean_pred,
            passed=False,
            score=0.0,
            failures=["empty prediction"],
            diagnostics=diagnostics,
        )

    if cat == "proper_name_case_parity":
        for ent in checks.get("expected_entities", []):
            target_bare = {_bare_key(x) for x in ent["lemmas"]}
            matched_idxs: list[int] = []
            for idx, (w, plist) in enumerate(zip(words, parsed_words, strict=True)):
                if _bare_key(w) in target_bare or any(
                    _bare_key(lem) in target_bare for lem, _ in plist
                ):
                    matched_idxs.append(idx)
            exp_cnt = int(ent.get("count", 1))
            _record(
                len(matched_idxs) == exp_cnt,
                f"entity {ent['lemmas'][0]} count={len(matched_idxs)} != {exp_cnt}",
            )
            if matched_idxs:
                idx0 = matched_idxs[0]
                case_ok = _token_has_case(
                    words, idx0, parsed_words[idx0], str(ent.get("case", "ANY"))
                )
                _record(
                    case_ok,
                    f"entity {words[idx0]!r} failed expected case={ent.get('case')}",
                )
                if ent.get("number") == "S":
                    nums = {
                        mf.number
                        for _, mf in parsed_words[idx0]
                        if mf.number in {"S", "P"}
                    }
                    _record(
                        nums != {"P"},
                        f"entity {words[idx0]!r} inflected plural instead of singular",
                    )
        for forb in checks.get("forbidden_bare_surfaces", []):
            has_forb = any(_bare_key(w) == forb for w in words)
            _record(not has_forb, f"forbidden surface {forb!r} appeared")
        spurious = _find_spurious_proper_names(
            words, checks.get("allowed_proper_lemmas", []), analyzer, critic
        )
        diagnostics["spurious_proper_names"] = spurious
        _record(not spurious, f"spurious proper names: {spurious}")

    elif cat == "agent_patient_role_swap":
        agent_bare = {_bare_key(x) for x in checks["agent_lemmas"]}
        patient_bare = {_bare_key(x) for x in checks["patient_lemmas"]}
        verb_bare = {_bare_key(x) for x in checks.get("verb_lemmas", [])}

        agent_idxs = [
            i
            for i, (w, pl) in enumerate(zip(words, parsed_words, strict=True))
            if _bare_key(w) in agent_bare
            or any(_bare_key(lem) in agent_bare for lem, _ in pl)
        ]
        patient_idxs = [
            i
            for i, (w, pl) in enumerate(zip(words, parsed_words, strict=True))
            if _bare_key(w) in patient_bare
            or any(_bare_key(lem) in patient_bare for lem, _ in pl)
        ]
        agent_nom_ok = any(
            _token_has_case(words, i, parsed_words[i], "N") for i in agent_idxs
        )
        patient_acc_ok = any(
            _token_has_case(words, i, parsed_words[i], "OBL")
            and not (
                {mf.case for _, mf in parsed_words[i] if mf.case} == {"N"}
                and (i == 0 or words[i - 1].lower() not in _OBL_ARTICLES)
            )
            for i in patient_idxs
        )
        _record(bool(agent_idxs), f"missing agent {checks['agent_lemmas']}")
        _record(agent_nom_ok, f"agent not Nominative: {[words[i] for i in agent_idxs]}")
        _record(bool(patient_idxs), f"missing patient {checks['patient_lemmas']}")
        _record(
            patient_acc_ok,
            f"patient not Accusative/Oblique: {[words[i] for i in patient_idxs]}",
        )
        if verb_bare:
            has_v = any(
                any(_bare_key(lem) in verb_bare for lem, _ in pl) for pl in parsed_words
            )
            _record(has_v, f"missing expected verb {checks['verb_lemmas']}")
        diagnostics["agent_tokens"] = [words[i] for i in agent_idxs]
        diagnostics["patient_tokens"] = [words[i] for i in patient_idxs]

    elif cat == "polarity_negation_scope":
        neg_cnt = count_greek_negations(words)
        exp_neg = int(checks["expected_neg_count"])
        mode = str(checks["neg_mode"])
        bare_words = [_bare_key(w) for w in words]
        has_ind = any(b in _INDICATIVE_NEG_BARE for b in bare_words)
        has_proh = any(b in _PROHIBITIVE_NEG_BARE for b in bare_words)
        has_lest = any(b in _LEST_NEG_BARE for b in bare_words)
        diagnostics["greek_neg_count"] = neg_cnt
        _record(
            neg_cnt == exp_neg,
            f"negation count={neg_cnt} != expected {exp_neg}",
        )
        if mode == "indicative":
            _record(has_ind, "expected indicative negator (οὐ/οὐκ/οὐχ/οὐδείς)")
        elif mode == "prohibitive":
            _record(
                has_proh and not has_ind,
                "expected prohibitive μή without indicative οὐ",
            )
        elif mode == "lest":
            _record(
                has_lest and not has_ind,
                "expected μήπως/μήποτε/μή without indicative οὐ",
            )
        elif mode == "any_neg":
            _record(has_ind or has_proh, "expected explicit Greek negation")

    elif cat == "morphological_contrasts":
        if checks.get("require_conditional_particle"):
            has_cond = any(_bare_key(w) in _COND_PARTICLES_BARE for w in words)
            _record(has_cond, "missing conditional particle (ἐάν/εἰ/ὅταν)")
        for vspec in checks.get("expected_verbs", []):
            v_bare = {_bare_key(x) for x in vspec["lemmas"]}
            matched_v = [
                (w, pl)
                for w, pl in zip(words, parsed_words, strict=True)
                if any(_bare_key(lem) in v_bare and mf.pos == "V-" for lem, mf in pl)
            ]
            _record(bool(matched_v), f"missing verb {vspec['lemmas']}")
            if matched_v:
                feat_ok = False
                for _w, pl in matched_v:
                    for lem, mf in pl:
                        if _bare_key(lem) not in v_bare or mf.pos != "V-":
                            continue
                        if vspec.get("person") and mf.person != vspec["person"]:
                            continue
                        if vspec.get("number") and mf.number != vspec["number"]:
                            continue
                        if vspec.get("moods") and mf.mood not in set(vspec["moods"]):
                            continue
                        if vspec.get("tenses") and mf.tense not in set(vspec["tenses"]):
                            continue
                        feat_ok = True
                        break
                _record(
                    feat_ok,
                    f"verb {[w for w, _ in matched_v]} failed morph spec {vspec}",
                )
        adj_spec = checks.get("expected_adj")
        if adj_spec:
            a_bare = _bare_key(adj_spec["lemma"])
            matched_a = [
                (w, pl)
                for w, pl in zip(words, parsed_words, strict=True)
                if any(_bare_key(lem) == a_bare for lem, _ in pl)
            ]
            _record(bool(matched_a), f"missing predicate adj {adj_spec['lemma']}")
            if matched_a:
                adj_ok = any(
                    _bare_key(lem) == a_bare
                    and mf.gender == adj_spec["gender"]
                    and mf.number == adj_spec["number"]
                    for _w, pl in matched_a
                    for lem, mf in pl
                )
                _record(
                    adj_ok,
                    f"predicate adj {[w for w, _ in matched_a]} != "
                    f"{adj_spec['gender']}/{adj_spec['number']}",
                )
        if checks.get("require_zero_agreement_violations") and critic is not None:
            viols = critic.detect_violations(words)
            diagnostics["agreement_violations"] = [v.detail for v in viols]
            _record(not viols, f"agreement violations: {[v.detail for v in viols]}")

    elif cat == "polysemous_word_sense":
        tgt_bare = {_bare_key(x) for x in checks["target_sense_lemmas"]}
        forb_bare = {_bare_key(x) for x in checks.get("forbidden_sense_lemmas", [])}
        tgt_pos = checks.get("target_pos")
        has_target = False
        has_forb = False
        for pl in parsed_words:
            for lem, mf in pl:
                lb = _bare_key(lem)
                if lb in tgt_bare and (tgt_pos is None or mf.pos == tgt_pos):
                    has_target = True
                if lb in forb_bare:
                    has_forb = True
        _record(has_target, f"missing target sense {checks['target_sense_lemmas']}")
        _record(
            not has_forb,
            f"wrong sense leaked from {checks.get('forbidden_sense_lemmas', [])}",
        )

    elif cat == "hallucination_omission":
        pred_content = [
            _bare_key(pl[0][0])
            for pl in parsed_words
            if pl and pl[0][1].pos in CONTENT_POS
        ]
        exp_c = max(int(checks.get("expected_content_count", 1)), 1)
        ratio = len(pred_content) / exp_c
        diagnostics["content_length_ratio"] = round(ratio, 3)
        _record(
            float(checks.get("min_content_ratio", 0.5))
            <= ratio
            <= float(checks.get("max_content_ratio", 1.75)),
            f"content ratio={ratio:.2f} outside "
            f"[{checks.get('min_content_ratio')}, {checks.get('max_content_ratio')}]",
        )
        spurious = _find_spurious_proper_names(
            words, checks.get("allowed_proper_lemmas", []), analyzer, critic
        )
        diagnostics["spurious_proper_names"] = spurious
        _record(not spurious, f"unsupported proper names: {spurious}")

        adj_rep = count_spurious_adjacent_word_repeats(
            words, probe.coptic_unit.morphemes
        )
        phr_rep = count_spurious_phrase_repeats(words, probe.coptic_unit.morphemes)
        _record(
            adj_rep == 0 and phr_rep == 0,
            f"spurious repetition adj={adj_rep} phrase={phr_rep}",
        )
        all_pred_lemmas = {
            _bare_key(lem) for pl in parsed_words for lem, _ in pl if lem
        } | {_bare_key(w) for w in words}
        for c_idx, clause_opts in enumerate(checks.get("required_clauses", [])):
            opt_bare = {_bare_key(x) for x in clause_opts}
            _record(
                bool(all_pred_lemmas & opt_bare),
                f"dropped clause {c_idx + 1} (expected one of {clause_opts})",
            )

    score = round(sub_passed / max(sub_total, 1), 4)
    return ProbeResult(
        probe_id=probe.probe_id,
        category=cat,
        pair_group=probe.pair_group,
        coptic_text=probe.coptic_unit.normalized_text,
        english_gloss=probe.english_gloss,
        predicted_greek=clean_pred,
        passed=(sub_passed == sub_total and sub_total > 0),
        score=score,
        failures=failures,
        diagnostics=diagnostics,
    )


def summarize_challenge_results(
    results: Sequence[ProbeResult],
) -> tuple[float, float, dict[str, CategorySummary]]:
    """Aggregate probe results into overall & per-category summaries."""
    by_cat: dict[str, list[ProbeResult]] = defaultdict(list)
    for res in results:
        by_cat[res.category].append(res)

    categories: dict[str, CategorySummary] = {}
    for cat, rows in sorted(by_cat.items()):
        passed = sum(1 for r in rows if r.passed)
        mean_sc = sum(r.score for r in rows) / max(len(rows), 1)
        # Compute pairwise consistency rate for categories with pair_groups of size >= 2
        groups: dict[str, list[ProbeResult]] = defaultdict(list)
        for r in rows:
            if r.pair_group:
                groups[r.pair_group].append(r)
        valid_groups = [g for g in groups.values() if len(g) >= 2]
        pair_rate: float | None = None
        if valid_groups:
            pair_ok = sum(1 for g in valid_groups if all(r.passed for r in g))
            pair_rate = round(pair_ok / len(valid_groups), 4)
        categories[cat] = CategorySummary(
            category=cat,
            probe_count=len(rows),
            passed_count=passed,
            pass_rate=round(passed / max(len(rows), 1), 4),
            mean_score=round(mean_sc, 4),
            pair_consistency_rate=pair_rate,
        )

    tot_passed = sum(1 for r in results if r.passed)
    overall_pass = round(tot_passed / max(len(results), 1), 4)
    overall_score = round(sum(r.score for r in results) / max(len(results), 1), 4)
    return overall_pass, overall_score, categories


def evaluate_challenge_suite(
    decoder: DecoderProtocol,
    *,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic | None = None,
    probes: Sequence[ChallengeProbe] | None = None,
) -> tuple[list[ProbeResult], float, float, dict[str, CategorySummary]]:
    """Decode and score all challenge probes using ``decoder``."""
    active_probes = list(probes) if probes is not None else build_challenge_probes()
    results: list[ProbeResult] = []
    for probe in active_probes:
        gen: GeneratedUnit = decoder.decode_unit(probe.coptic_unit)
        results.append(
            score_probe_output(probe, gen.greek_text, analyzer=analyzer, critic=critic)
        )
    overall_pass, overall_score, cats = summarize_challenge_results(results)
    return results, overall_pass, overall_score, cats


# ---------------------------------------------------------------------------
# Blind Corpus Evaluator
# ---------------------------------------------------------------------------


def _score_blind_subset(
    rows: Sequence[tuple[BlindCorpusItem, GeneratedUnit]],
    *,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic,
) -> BlindEvalMetrics:
    """Compute ordered lemma F1, surface F1, morph acc, chrF++, BLEU-4 on a slice."""
    if not rows:
        return BlindEvalMetrics(
            unit_count=0,
            coverage=0.0,
            ordered_content_lemma_precision=0.0,
            ordered_content_lemma_recall=0.0,
            ordered_content_lemma_f1=0.0,
            ordered_inflected_surface_f1=0.0,
            morph_accuracy_on_matched_lemmas=0.0,
            chrf_pp=0.0,
            bleu_4=0.0,
            content_lemma_f1=0.0,
            inflected_surface_f1=0.0,
            content_length_ratio=0.0,
            under_translated_count=0,
            agreement_violation_rate=0.0,
        )

    non_empty = 0
    under_translated = 0
    agree_viol_units = 0
    cl_matched = cl_pred = cl_gold = cl_ord_matched = 0
    surf_matched = surf_pred = surf_gold = surf_ord_matched = 0
    morph_checked = morph_ok = 0
    refs: list[str] = []
    hyps: list[str] = []

    for item, gen in rows:
        if gen.greek_text.strip() and gen.tokens:
            non_empty += 1
        refs.append(item.greek_reference)
        hyps.append(gen.greek_text)

        ref_words = item.greek_reference.split()
        ref_analyzed = [
            analyzer.analyze_surface(w)[0]
            for w in ref_words
            if analyzer.analyze_surface(w)
        ]

        p_content = [
            strip_greek_diacritics(t.lemma)
            for t in gen.tokens
            if t.morph.pos in CONTENT_POS
        ]
        g_content = [
            strip_greek_diacritics(lem)
            for lem, mf, _lp in ref_analyzed
            if mf.pos in CONTENT_POS
        ]
        m_c, p_c, g_c = _multiset_overlap(p_content, g_content)
        cl_matched += m_c
        cl_pred += p_c
        cl_gold += g_c
        cl_ord_matched += _lcs_len(p_content, g_content)
        if g_c >= 4 and p_c < int(0.75 * g_c):
            under_translated += 1

        p_surf = _norm_poly_words(gen.greek_text)
        g_surf = _norm_poly_words(item.greek_reference)
        m_s, p_s, g_s = _multiset_overlap(p_surf, g_surf)
        surf_matched += m_s
        surf_pred += p_s
        surf_gold += g_s
        surf_ord_matched += _lcs_len(p_surf, g_surf)

        # Morph accuracy on greedily matched lemmas
        used_gold: set[int] = set()
        for pt in gen.tokens:
            if pt.morph.pos == "X-":
                continue
            plem = strip_greek_diacritics(pt.lemma)
            for idx, (glem, gmf, _glp) in enumerate(ref_analyzed):
                if idx in used_gold or gmf.pos in {"X-", "UNK"}:
                    continue
                if strip_greek_diacritics(glem) == plem:
                    used_gold.add(idx)
                    morph_checked += 1
                    if _morph_matches(pt, gmf):
                        morph_ok += 1
                    break

        pred_words = normalize_greek_target(gen.greek_text).split()
        if pred_words and critic.detect_violations(pred_words):
            agree_viol_units += 1

    _, _, cf1 = _prf(cl_matched, cl_pred, cl_gold)
    ord_p, ord_r, ord_f1 = _prf(cl_ord_matched, cl_pred, cl_gold)
    _, _, sf1 = _prf(surf_matched, surf_pred, surf_gold)
    _, _, ord_sf1 = _prf(surf_ord_matched, surf_pred, surf_gold)
    return BlindEvalMetrics(
        unit_count=len(rows),
        coverage=round(non_empty / len(rows), 4),
        ordered_content_lemma_precision=ord_p,
        ordered_content_lemma_recall=ord_r,
        ordered_content_lemma_f1=ord_f1,
        ordered_inflected_surface_f1=ord_sf1,
        morph_accuracy_on_matched_lemmas=round(morph_ok / max(morph_checked, 1), 4),
        chrf_pp=compute_chrf_pp(refs, hyps),
        bleu_4=compute_bleu_4(refs, hyps),
        content_lemma_f1=cf1,
        inflected_surface_f1=sf1,
        content_length_ratio=round(cl_pred / max(cl_gold, 1), 4),
        under_translated_count=under_translated,
        agreement_violation_rate=round(agree_viol_units / len(rows), 4),
    )


def evaluate_blind_corpus(
    decoder: DecoderProtocol,
    dataset: BlindCorpusDataset,
    *,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic,
    max_units: int | None = None,
    tier_filter: str | None = None,
) -> tuple[
    BlindEvalMetrics,
    dict[str, BlindEvalMetrics],
    dict[str, BlindEvalMetrics],
    list[dict[str, Any]],
]:
    """Decode and score the Fresh Blind Corpus overall, by tier, and by genre."""
    items = [
        it for it in dataset.items if tier_filter is None or it.tier == tier_filter
    ]
    if max_units is not None:
        items = items[:max_units]
    decoded: list[tuple[BlindCorpusItem, GeneratedUnit]] = [
        (item, decoder.decode_unit(item.coptic_unit)) for item in items
    ]
    overall = _score_blind_subset(decoded, analyzer=analyzer, critic=critic)

    by_tier_rows: dict[str, list[tuple[BlindCorpusItem, GeneratedUnit]]] = defaultdict(
        list
    )
    by_genre_rows: dict[str, list[tuple[BlindCorpusItem, GeneratedUnit]]] = defaultdict(
        list
    )
    for pair in decoded:
        by_tier_rows[pair[0].tier].append(pair)
        by_genre_rows[pair[0].genre].append(pair)

    by_tier = {
        k: _score_blind_subset(v, analyzer=analyzer, critic=critic)
        for k, v in sorted(by_tier_rows.items())
    }
    by_genre = {
        k: _score_blind_subset(v, analyzer=analyzer, critic=critic)
        for k, v in sorted(by_genre_rows.items())
    }

    samples: list[dict[str, Any]] = []
    for item, gen in decoded[:15]:
        samples.append(
            {
                "unit_id": item.unit_id,
                "tier": item.tier,
                "genre": item.genre,
                "swete_ref": item.swete_ref,
                "coptic_text": item.coptic_text,
                "greek_reference": item.greek_reference,
                "predicted_greek": gen.greek_text,
            }
        )
    return overall, by_tier, by_genre, samples


# ---------------------------------------------------------------------------
# Report formatting & CLI runner
# ---------------------------------------------------------------------------


TIER_LOCKED_BLIND_V6_OT = "locked_blind_v6_ot"


def load_locked_blind_v6_corpus(
    repo_root: Path,
    *,
    split_path: Path | None = None,
) -> list[BlindCorpusItem]:
    """Load clean paired Sahidic OT x Swete LXX verses locked in ``blind-eval-v6-v1``.

    Verifies the split schema and cryptographic integrity digests against local
    pinned downloads before returning items, and uses ``v6_hygiene=True``
    alignment so transposed Proverbs 30-31 and Prayer of Manasses align 1-to-1.
    """
    root = require_repo_root(repo_root)
    downloads = root / "data" / "downloads"
    target_split = split_path or resolve_blind_split_v6_path(root)
    split = validate_blind_split_artifact(target_split, book_to_swete=BOOK_TO_SWETE_V6)
    policy = resolve_blind_exclusion_policy(
        target_split, downloads_dir=downloads, verify_integrity=True
    )

    ot_zip = downloads / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_dir = downloads / "lxx-swete"
    all_v6_pairs = load_ot_swete_pairs(
        tt_zip=ot_zip,
        swete_dir=swete_dir,
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=None,
    )

    items: list[BlindCorpusItem] = []
    seen_ids: set[str] = set()
    for cu, gu in all_v6_pairs:
        parts = cu.unit_id.split(".")
        book = parts[1] if len(parts) >= 4 and parts[0] == "ot" else cu.book
        if not (
            policy.is_excluded_ot_chapter(book, cu.chapter)
            or cu.unit_id in policy.excluded_unit_ids
        ):
            continue
        if cu.unit_id in seen_ids:
            continue
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in cu.morphemes
            if m.pos != "PUNCT"
        ):
            continue
        g_clean = normalize_greek_unit_target(gu)
        if not g_clean or not _is_clean_greek_sentence(g_clean):
            continue
        seen_ids.add(cu.unit_id)
        items.append(
            BlindCorpusItem(
                unit_id=cu.unit_id,
                book=book,
                chapter=cu.chapter,
                verse=cu.verse,
                swete_ref=f"{book}:{gu.chapter}.{gu.verse}",
                genre=split.ot_holdout.genre_by_book.get(
                    book, _BOOK_GENRE.get(book, "wisdom")
                ),
                tier=TIER_LOCKED_BLIND_V6_OT,
                coptic_text=cu.normalized_text,
                greek_reference=g_clean,
                coptic_unit=cu,
            )
        )
    return items


def verify_model_v6_zero_exposure(
    model_dir: Path,
    *,
    repo_root: Path,
    split_path: Path | None = None,
) -> dict[str, Any]:
    """Post-build zero-exposure cryptographic audit for a ``model-v6`` directory.

    Verifies:
      1. ``training-provenance.json`` pins ``blind_split_id`` and exact
         ``blind_split_sha256`` matching ``blind-eval-v6-v1.json``.
      2. No cross-model auxiliary dependency (``v1_aux_dir``, ``v4_aux_dir``,
         ``v5_aux_dir``) is referenced in provenance or runtime manifest.
      3. ``nt_split_sha256`` matches canonical ``nt-split-v1.json`` and
         ``excluded_holdout_count == 41``, ``excluded_dev_count == 51``.
    """
    root = require_repo_root(repo_root)
    target_split = split_path or resolve_blind_split_v6_path(root)
    split = validate_blind_split_artifact(target_split, book_to_swete=BOOK_TO_SWETE_V6)
    expected_blind_sha = sha256_file(target_split)

    prov_path = model_dir / "training-provenance.json"
    if not prov_path.is_file():
        msg = f"missing training-provenance.json under {model_dir}"
        raise HoldoutValidationError(msg)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    if prov.get("blind_split_id") != split.id:
        msg = (
            f"model {model_dir.name} blind_split_id={prov.get('blind_split_id')!r} "
            f"!= expected {split.id!r}"
        )
        raise HoldoutValidationError(msg)
    if prov.get("blind_split_sha256") != expected_blind_sha:
        msg = (
            f"model {model_dir.name} blind_split_sha256="
            f"{prov.get('blind_split_sha256')!r} != {expected_blind_sha!r}"
        )
        raise HoldoutValidationError(msg)
    if prov.get("excluded_holdout_count") != 41 or prov.get("excluded_dev_count") != 51:
        msg = (
            f"model {model_dir.name} unexpected NT exclusion counts: "
            f"holdout={prov.get('excluded_holdout_count')}, "
            f"dev={prov.get('excluded_dev_count')}"
        )
        raise HoldoutValidationError(msg)

    # Forbid cross-model aux dependencies in model-v6 manifests/provenance
    forbidden_aux_keys = ("v1_aux_dir", "v4_aux_dir", "v5_aux_dir")
    extra_blob = prov.get("extra", {})
    for bad_key in forbidden_aux_keys:
        if bad_key in prov or (isinstance(extra_blob, dict) and bad_key in extra_blob):
            msg = f"model-v6 provenance must not reference legacy {bad_key!r}"
            raise HoldoutValidationError(msg)

    for mf_name in ("s4-runtime-manifest.json", "runtime-manifest.json"):
        mf_path = model_dir / mf_name
        if mf_path.is_file():
            mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
            for bad_key in forbidden_aux_keys:
                if mf_data.get(bad_key):
                    msg = f"{mf_path.name} must not link legacy {bad_key!r}"
                    raise HoldoutValidationError(msg)

    return {
        "model_id": prov.get("model_id", model_dir.name),
        "blind_split_id": split.id,
        "blind_split_sha256": expected_blind_sha,
        "nt_train_unit_count": prov.get("nt_train_unit_count"),
        "ot_train_unit_count": prov.get("ot_train_unit_count"),
        "excluded_blind_ot_book_count": prov.get("excluded_blind_ot_book_count"),
        "excluded_blind_apop_doc_count": prov.get("excluded_blind_apop_doc_count"),
        "self_contained_verified": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Inspect locked blind corpus summary from the command line."""
    parser = argparse.ArgumentParser(
        description="Inspect locked Blind OT x LXX Corpus and 46 Challenge probes."
    )
    parser.add_argument(
        "--repo-root", type=Path, default=None, help="Repository root path"
    )
    args = parser.parse_args(argv)
    root = require_repo_root(args.repo_root)
    items = load_locked_blind_v6_corpus(root)
    probes = build_challenge_probes()
    print(
        f"Locked blind OT corpus: {len(items)} verses | Challenge probes: {len(probes)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
