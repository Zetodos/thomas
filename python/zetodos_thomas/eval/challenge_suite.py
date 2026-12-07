# SPDX-License-Identifier: Apache-2.0
"""Parallel-row-excluded OT x LXX diagnostic corpus & minimal-pair challenge suite.

Strictly evaluation-only (`eval/` package):
1. Audits Sahidic OT x Swete LXX verses absent from `model-v5` paired bilingual
   training provenance (`ot_train_unit_ids_sha256`, `nt_train_unit_ids_sha256`,
   and back-translation cache `.cache-bt-v5-clean-pat1-b3-ex0.json`), plus audits
   Apophthegmata Patrum Greek parallel metadata.
   Note on exposure scope:
   - Tier 1 (`strict_unseen_bitext`, 46 verses) is **parallel-row-excluded,
     potentially monolingually exposed**: excluded from `model-v5`, `model-v4`,
     and `eflomal` paired OT rows and `model-v5` BT exact Greek strings, but
     44/46 Greek verses appear in `model-v5`'s monolingual Swete clean Greek
     pool (`koine-lm` / denoising pretraining), `CopticAnalyzer` sees Sahidic OT
     beyond paired training, and `model-v4` monolingual/BT pools and subspan
     overlaps are not excluded.
   - Tier 2 (`unseen_v5_seq2seq_lm_bt`, 69 verses) additionally excludes exact
     normalized strings in `v5_swete_clean_bare`.
2. Runs a deterministic 46-probe Linguistic Minimal-Pair & Diagnostic Challenge
   Suite (a development diagnostic, not an independent blind test) across 6
   linguistic categories.

Runnable via::

    uv run python -m zetodos_thomas.eval.challenge_suite --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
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
from zetodos_thomas.ingest.apophthegmata import extract_apophthegmata_greek_parallel
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import (
    HoldoutValidationError,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
    sha256_file,
    validate_blind_split_artifact,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import (
    _TT_NAME_RE,
    BOOK_TO_SWETE_V6,
    load_ot_swete_pairs,
    parse_ot_chapter_tt,
    parse_swete_file,
)
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_blind_split_v6_path,
    resolve_nt_split_path,
)
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.constrained_beam import (
    count_greek_negations,
    count_spurious_adjacent_word_repeats,
    count_spurious_phrase_repeats,
)
from zetodos_thomas.neural.corpus import (
    _ASCII_OCR_RE,
    _is_clean_greek_sentence,
    normalize_greek_sentence_casing,
    normalize_greek_target,
    normalize_greek_unit_target,
)
from zetodos_thomas.neural.decoder_v2 import (
    NeuralKoineDecoder,
    load_analyzer_inflector,
)
from zetodos_thomas.schemas.generated import GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.ids import token_id
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)
from zetodos_thomas.schemas.source import UnitKind

DEFAULT_OUT_DIR_REL = Path("data/experiments/blind_eval")
MODEL_V5_REL = Path("data/mappings/model-v5")
MODEL_V4_REL = Path("data/mappings/model-v4")
V5_BT_CACHE_REL = Path("data/downloads/.cache-bt-v5-clean-pat1-b3-ex0.json")

TIER_STRICT_BITEXT = "strict_unseen_bitext"
TIER_V5_SEQ2SEQ_LM_BT = "unseen_v5_seq2seq_lm_bt"

_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_LEAD_DIGIT_GREEK_RE = re.compile(r"^(\d+)([\u0370-\u03ff\u1f00-\u1fff\u2019]+)$")
_STANDALONE_DIGIT_RE = re.compile(r"^\d+$")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_META_TAG_RE = re.compile(r"<meta\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z0-9_:\-]+)="([^"]*)"')

# Known Swete OCR-corrupted tokens observed during manual audit of dropped verses.
_KNOWN_SWETE_OCR_CORRUPT: frozenset[str] = frozenset(
    {
        "εδχρηστον",
        "κυριρυ",
        "θαυατοσ",
        "χχχιι",
        "ωυν",
        "αινειτπ",
        "ελεαζαρ",
        "εδανκαν",
        "μπελωνασ",
        "κυλογειτε",
        "ευφματου",
        "εξαποστελαι",
        "ηποστειλεσθε",
        "ηποστελεισθε",
        "εβαημεραισ",
        "σιλευσεν",
        "κατικαμπτομενοσ",
        "υτπερ",
        "μτοι",
        "γωβειαν",
        "χηρευσεαωσ",
        "ιε",
    }
)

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

# Verified 1-to-1 LXX transposition map for Sahidic Proverbs 30:12-33 & 31:2-30
# (omitting 31:1/31:18/31:31 which are in BT, 31:9 half-verse, 31:13 Swete OCR
# 'εδχρηστον', and 31:20/31:25 absent in Sahidic OT).
_PROVERBS_LXX_BLIND_MAP: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    *(((_c := (30, 12 + i)), (24, 35 + i)) for i in range(3)),
    *(((30, 15 + i), (24, 50 + i)) for i in range(19)),
    *(((31, 2 + i), (24, 70 + i)) for i in range(7)),
    *(
        ((31, 10 + i), (29, 28 + i))
        for i in range(21)
        if (10 + i) not in {13, 18, 20, 25}
    ),
)

# Clean intact non-BT verses in Prayer of Manasses (1-to-1 with Odae ch. 8).
_PRAYER_OF_MANASSES_VERSES: tuple[int, ...] = (1, 4, 6, 7, 12)

# Verified unmatched versification-drift pairs (absent from v4, v5, eflomal, BT).
_UNMATCHED_DRIFT_BLIND_SPECS: tuple[
    tuple[str, str, tuple[int, int], tuple[int, int]], ...
] = (("Sirach", "34.Ecclesiasticus.txt", (3, 24), (3, 25)),)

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


class ModelEvaluationBundle(BaseModel):
    """Combined challenge-suite and fresh blind-corpus results for one model."""

    model_id: str
    beam_size: int
    device: str
    elapsed_seconds: float
    challenge_probe_count: int
    challenge_passed_count: int
    challenge_overall_pass_rate: float
    challenge_overall_mean_score: float
    challenge_categories: dict[str, CategorySummary] = Field(default_factory=dict)
    challenge_results: list[ProbeResult] = Field(default_factory=list)
    blind_overall: BlindEvalMetrics
    blind_by_tier: dict[str, BlindEvalMetrics] = Field(default_factory=dict)
    blind_by_genre: dict[str, BlindEvalMetrics] = Field(default_factory=dict)
    blind_samples: list[dict[str, Any]] = Field(default_factory=list)


class ChallengeReport(BaseModel):
    """Full JSON report emitted by the Wave 1B challenge & blind eval suite."""

    schema_version: str = "1"
    blind_corpus_summary: dict[str, Any] = Field(default_factory=dict)
    provenance_proof: BlindProvenanceProof
    apophthegmata_audit: ApophthegmataParallelAudit
    models: dict[str, ModelEvaluationBundle] = Field(default_factory=dict)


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
# Part 1: Apophthegmata parallel audit & Fresh Blind Corpus builder
# ---------------------------------------------------------------------------


def audit_apophthegmata_parallels(repo_root: Path) -> ApophthegmataParallelAudit:
    """Audit Greek parallel metadata in local Coptic SCRIPTORIUM Apophthegmata."""
    ap_dir = (
        repo_root
        / "data"
        / "downloads"
        / "apophthegmata-patrum"
        / "AP"
        / "apophthegmata.patrum_TT"
    )
    if not ap_dir.is_dir():
        return ApophthegmataParallelAudit(
            total_tt_files=0,
            files_with_greek_source_meta=0,
            collection_breakdown={},
            local_greek_ap_available=False,
            used_in_v5_coptic_denoising=True,
            sample_entries=[],
            future_expansion_notes=(
                "Apophthegmata Patrum TT directory not present locally."
            ),
        )

    files = sorted(ap_dir.rglob("*.tt"))
    col_counts: Counter[str] = Counter()
    samples: list[dict[str, str]] = []
    with_meta = 0
    for path in files:
        head = path.read_text(encoding="utf-8", errors="replace")[:4000]
        m = _META_TAG_RE.search(head)
        attrs = dict(_ATTR_RE.findall(m.group(1))) if m else {}
        gs = extract_apophthegmata_greek_parallel(head)
        if gs:
            with_meta += 1
            if "Nau" in gs or "Anonymous" in gs or "Wortley" in gs:
                col_counts["Anonymous Collection (Nau/Wortley)"] += 1
            elif "Alphabetical" in gs or "Alphabetic" in gs or "PG 65" in gs:
                col_counts["Alphabetical Collection (PG 65)"] += 1
            elif "Systematic" in gs or "Guy" in gs or "SC " in gs:
                col_counts["Systematic Collection (Guy/SC)"] += 1
            elif gs.startswith("Περὶ"):
                col_counts["Named Greek Father Heading (PG 65)"] += 1
            else:
                col_counts["Other Greek Parallel Reference"] += 1
            if len(samples) < 8:
                samples.append(
                    {
                        "file": path.name,
                        "document_cts_urn": attrs.get("document_cts_urn", ""),
                        "greek_source": gs,
                        "coptic_edition": attrs.get("Coptic_edition", ""),
                    }
                )

    return ApophthegmataParallelAudit(
        total_tt_files=len(files),
        files_with_greek_source_meta=with_meta,
        collection_breakdown=dict(col_counts.most_common()),
        local_greek_ap_available=False,
        used_in_v5_coptic_denoising=True,
        sample_entries=samples,
        future_expansion_notes=(
            "Coptic SCRIPTORIUM Apophthegmata Patrum (126 CC-BY-4.0 files) carries "
            f"explicit Greek parallel pointers on {with_meta} identified sayings "
            "(Greek_source / Greek_edition / Greek attributes across Alphabetical "
            "PG 65, Anonymous Nau/Wortley, and Systematic Guy/SC collections), "
            "but no open-licensed Greek AP edition is currently pinned under "
            "data/downloads/. All Greek-parallel-annotated AP sayings are locked "
            "out of model-v6 training in data/training/splits/blind-eval-v6-v1.json "
            "for future zero-Coptic-exposure monastic saying evaluation."
        ),
    )


def _clean_swete_apparatus_greek(
    raw_greek: str,
    *,
    known_surf_bare: frozenset[str],
    known_lem_bare: frozenset[str],
) -> str | None:
    """Strip Swete apparatus verse/stichos digits when the remainder is attested."""
    if _LATIN_ALPHA_RE.search(raw_greek):
        return None
    words = raw_greek.split()
    if any(len(w) >= 3 and w.isupper() for w in words):
        return None
    cleaned: list[str] = []
    for raw_w in words:
        w = _SUPERSCRIPT_RE.sub("", raw_w)
        if not w:
            continue
        if w.startswith("’") or w == "και":
            return None
        if not any(ch.isdigit() for ch in w):
            cleaned.append(w)
            continue
        if _STANDALONE_DIGIT_RE.fullmatch(w):
            continue
        m_lead = _LEAD_DIGIT_GREEK_RE.fullmatch(w)
        if m_lead is not None:
            rest = m_lead.group(2)
            b_rest = strip_greek_to_bare(rest)
            if b_rest in known_surf_bare or b_rest in known_lem_bare:
                cleaned.append(rest)
                continue
        return None
    if len(cleaned) < 5:
        return None
    g_norm = normalize_greek_target(" ".join(cleaned))
    if not g_norm or not _is_clean_greek_sentence(g_norm):
        return None
    for tok in g_norm.split():
        if _bare_key(tok) in _KNOWN_SWETE_OCR_CORRUPT:
            return None
    return g_norm


def _reconstruct_v5_training_sets(
    repo_root: Path,
    model_v5_dir: Path,
) -> dict[str, Any]:
    """Recompute exact model-v5 training IDs, Greek targets, and BT pools."""
    downloads = repo_root / "data" / "downloads"
    split_path = resolve_nt_split_path(repo_root)
    prov_v5 = json.loads(
        (model_v5_dir / "training-provenance.json").read_text(encoding="utf-8")
    )

    split = load_nt_split(split_path)
    nt_train_ids = clean_nt_train_ids(split, exclude_synoptic_thomas=False)
    nt_dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    nt_holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    nt_sha = _hash_unit_ids(nt_train_ids)
    nt_verified = (
        len(nt_train_ids) == prov_v5["nt_train_unit_count"]
        and nt_sha == prov_v5["nt_train_unit_ids_sha256"]
    )

    morphgnt_all = load_morphgnt_nt(downloads / "morphgnt-sblgnt")
    analyzer = load_analyzer_inflector(model_v5_dir)
    proper_bare_lemmas: set[str] = set()
    for uid, gu in morphgnt_all.items():
        if uid in nt_train_ids:
            for tok in gu.tokens:
                if tok.morph.pos == "N-" and tok.lemma and tok.lemma[0].isupper():
                    proper_bare_lemmas.add(strip_greek_to_bare(tok.lemma))
                    if tok.normalized:
                        proper_bare_lemmas.add(strip_greek_to_bare(tok.normalized))
    for bk, (kl_lem, kl_pos) in analyzer._known_lemmas.items():
        if kl_pos in {"N-", "NPROP"} and kl_lem and kl_lem[0].isupper():
            proper_bare_lemmas.add(bk)
            proper_bare_lemmas.add(strip_greek_to_bare(kl_lem))

    ot_zip = downloads / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_dir = downloads / "lxx-swete"
    ot_pairs_rec = load_ot_swete_pairs(
        tt_zip=ot_zip, swete_dir=swete_dir, recover_versification=True
    )
    ot_pairs_norec = load_ot_swete_pairs(
        tt_zip=ot_zip, swete_dir=swete_dir, recover_versification=False
    )

    v5_ot_train_ids: set[str] = set()
    v5_ot_train_greek_bare: set[str] = set()
    for c_u, g_u in ot_pairs_rec:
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
        v5_ot_train_ids.add(g_u.unit_id)
        v5_ot_train_greek_bare.add(strip_greek_to_bare(g_txt))

    ot_sha = _hash_unit_ids(v5_ot_train_ids)
    ot_verified = (
        len(v5_ot_train_ids) == prov_v5["ot_train_unit_count"]
        and ot_sha == prov_v5["ot_train_unit_ids_sha256"]
    )
    if not ot_verified:
        msg = (
            f"ot_train provenance mismatch: recomputed count={len(v5_ot_train_ids)} "
            f"sha={ot_sha} vs provenance count={prov_v5['ot_train_unit_count']} "
            f"sha={prov_v5['ot_train_unit_ids_sha256']}"
        )
        raise ValueError(msg)

    # Reconstruct exact v5 Swete monolingual all_clean_greek bare set
    sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    v5_swete_clean_bare: set[str] = set()
    for p in sorted(sw_data.glob("*.txt")):
        parsed = parse_swete_file(p.read_text(encoding="utf-8"))
        for words in parsed.values():
            g_txt = normalize_greek_target(" ".join(words))
            if (
                not g_txt
                or len(g_txt.split()) < 3
                or not _is_clean_greek_sentence(g_txt)
            ):
                continue
            v5_swete_clean_bare.add(strip_greek_to_bare(g_txt))

    # Load exact v5 BT cache
    bt_path = repo_root / V5_BT_CACHE_REL
    bt_data = json.loads(bt_path.read_text(encoding="utf-8"))
    swete_bt: list[list[str]] = bt_data.get("swete", [])
    patristic_bt: list[list[str]] = bt_data.get("patristic", [])
    bt_greek_bare: set[str] = {
        strip_greek_to_bare(str(pair[1])) for pair in (*swete_bt, *patristic_bt)
    }

    # Check model-v4 provenance if present
    v4_prov_path = repo_root / MODEL_V4_REL / "training-provenance.json"
    v4_ot_ids = {g.unit_id for _c, g in ot_pairs_rec}
    v4_ot_sha = _hash_unit_ids(v4_ot_ids)
    v4_count: int | None = None
    v4_expected_sha: str | None = None
    v4_verified = False
    if v4_prov_path.is_file():
        v4_prov = json.loads(v4_prov_path.read_text(encoding="utf-8"))
        v4_count = int(v4_prov["ot_train_unit_count"])
        v4_expected_sha = str(v4_prov["ot_train_unit_ids_sha256"])
        v4_verified = len(v4_ot_ids) == v4_count and v4_ot_sha == v4_expected_sha

    return {
        "prov_v5": prov_v5,
        "analyzer": analyzer,
        "proper_bare_lemmas": proper_bare_lemmas,
        "ot_pairs_rec": ot_pairs_rec,
        "ot_pairs_norec": ot_pairs_norec,
        "eflomal_ot_ids": {g.unit_id for _c, g in ot_pairs_norec},
        "v4_ot_ids": v4_ot_ids,
        "v4_ot_count": v4_count,
        "v4_ot_sha": v4_expected_sha,
        "v4_ot_verified": v4_verified,
        "v5_ot_train_ids": v5_ot_train_ids,
        "v5_ot_train_sha": ot_sha,
        "v5_ot_verified": ot_verified,
        "v5_ot_train_greek_bare": v5_ot_train_greek_bare,
        "v5_swete_clean_bare": v5_swete_clean_bare,
        "nt_train_ids": nt_train_ids,
        "nt_train_sha": nt_sha,
        "nt_verified": nt_verified,
        "nt_dev_ids": nt_dev_ids,
        "nt_holdout_ids": nt_holdout_ids,
        "swete_bt_count": len(swete_bt),
        "patristic_bt_count": len(patristic_bt),
        "bt_greek_bare": bt_greek_bare,
        "bt_cache_path": str(V5_BT_CACHE_REL),
    }


def verify_blind_corpus_zero_overlap(
    dataset: BlindCorpusDataset,
    *,
    v5_ot_train_ids: set[str],
    v5_ot_train_greek_bare: set[str],
    v5_bt_greek_bare: set[str],
    v5_swete_clean_bare: set[str],
    v4_ot_ids: set[str],
    eflomal_ot_ids: set[str],
    nt_all_ids: set[str],
) -> None:
    """Assert exact ID and normalized-string exclusions on diagnostic OT x LXX items.

    Checks exact unit_id and normalized complete Greek string exclusion against
    selected bilingual/BT pools (and ``v5_swete_clean_bare`` for Tier 2 only).
    Does NOT assert end-to-end absence of Tier 1 from ``v5`` monolingual Swete
    LM/denoising pretraining, ``CopticAnalyzer`` Sahidic OT training, ``v4``
    monolingual/BT material, or subspan overlaps.
    """
    seen_ids: set[str] = set()
    for item in dataset.items:
        assert_clean_training_unit(item.unit_id, source_id=item.coptic_unit.source_id)
        if item.unit_id in seen_ids:
            msg = f"duplicate unit_id in blind corpus: {item.unit_id}"
            raise ValueError(msg)
        seen_ids.add(item.unit_id)
        if item.unit_id in v5_ot_train_ids or item.unit_id in nt_all_ids:
            msg = f"blind corpus leaks training unit_id: {item.unit_id}"
            raise ValueError(msg)
        g_bare = strip_greek_to_bare(item.greek_reference)
        if g_bare in v5_ot_train_greek_bare:
            msg = f"blind corpus Greek matches v5 ot_train: {item.unit_id}"
            raise ValueError(msg)
        if g_bare in v5_bt_greek_bare:
            msg = f"blind corpus Greek matches v5 BT cache: {item.unit_id}"
            raise ValueError(msg)
        if item.tier == TIER_STRICT_BITEXT:
            if item.unit_id in v4_ot_ids or item.unit_id in eflomal_ot_ids:
                msg = f"Tier-1 item overlaps v4/eflomal: {item.unit_id}"
                raise ValueError(msg)
        elif item.tier == TIER_V5_SEQ2SEQ_LM_BT:
            if g_bare in v5_swete_clean_bare:
                msg = (
                    f"Tier-2 item Greek leaked into v5 Swete clean pool: {item.unit_id}"
                )
                raise ValueError(msg)


def build_fresh_blind_corpus(
    repo_root: Path,
    *,
    model_v5_dir: Path | None = None,
    max_daniel3_litany: int = 3,
) -> BlindCorpusDataset:
    """Audit and build the parallel-row-excluded OT x LXX diagnostic corpus."""
    root = require_repo_root(repo_root)
    v5_dir = model_v5_dir or (root / MODEL_V5_REL)
    downloads = root / "data" / "downloads"
    ot_zip = downloads / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_data = downloads / "lxx-swete" / "data"

    state = _reconstruct_v5_training_sets(root, v5_dir)
    analyzer: GreekInflector = state["analyzer"]
    proper_bare_lemmas: set[str] = state["proper_bare_lemmas"]
    v5_ot_train_ids: set[str] = state["v5_ot_train_ids"]
    v5_ot_train_greek_bare: set[str] = state["v5_ot_train_greek_bare"]
    v5_swete_clean_bare: set[str] = state["v5_swete_clean_bare"]
    bt_greek_bare: set[str] = state["bt_greek_bare"]
    v4_ot_ids: set[str] = state["v4_ot_ids"]
    eflomal_ot_ids: set[str] = state["eflomal_ot_ids"]

    known_surf_bare = frozenset(
        strip_greek_to_bare(s) for s in analyzer._surface_analyses
    )
    known_lem_bare = frozenset(analyzer._known_lemmas.keys())

    # Load Coptic OT chapters needed for Tier 1 (Proverbs 30-31, Prayer of Manasses,
    # Sirach 3).
    tier1_coptic: dict[str, dict[tuple[int, int], CopticUnit]] = defaultdict(dict)
    needed_books = {"Proverbs", "Prayer_of_Manasses", "Sirach"}
    with zipfile.ZipFile(ot_zip) as archive:
        for info in archive.infolist():
            m = _TT_NAME_RE.match(Path(info.filename).name)
            if m is None or m.group(2) not in needed_books:
                continue
            book, ch = m.group(2), int(m.group(3))
            txt = archive.read(info).decode("utf-8", errors="replace")
            for vs, cu in parse_ot_chapter_tt(txt, book=book, chapter=ch).items():
                tier1_coptic[book][(ch, vs)] = cu

    items: list[BlindCorpusItem] = []

    def _add_tier1(
        book: str,
        swete_file: str,
        c_key: tuple[int, int],
        g_key: tuple[int, int],
        swete_parsed: dict[tuple[int, int], list[str]],
    ) -> None:
        cu = tier1_coptic[book].get(c_key)
        gw = swete_parsed.get(g_key)
        if cu is None or not gw:
            return
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in cu.morphemes
            if m.pos != "PUNCT"
        ):
            return
        g_raw = " ".join(gw)
        g_clean = normalize_greek_target(_SUPERSCRIPT_RE.sub("", g_raw))
        g_clean = normalize_greek_sentence_casing(
            g_clean, proper_bare_lemmas=proper_bare_lemmas
        )
        if not g_clean or not _is_clean_greek_sentence(g_clean):
            return
        if any(_bare_key(w) in _KNOWN_SWETE_OCR_CORRUPT for w in g_clean.split()):
            return
        g_bare = strip_greek_to_bare(g_clean)
        if (
            cu.unit_id in v5_ot_train_ids
            or cu.unit_id in v4_ot_ids
            or cu.unit_id in eflomal_ot_ids
            or g_bare in v5_ot_train_greek_bare
            or g_bare in bt_greek_bare
            or strip_greek_to_bare(g_raw) in bt_greek_bare
        ):
            return
        items.append(
            BlindCorpusItem(
                unit_id=cu.unit_id,
                book=book,
                chapter=cu.chapter,
                verse=cu.verse,
                swete_ref=f"{swete_file}:{g_key[0]}.{g_key[1]}",
                genre=_BOOK_GENRE.get(book, "wisdom"),
                tier=TIER_STRICT_BITEXT,
                coptic_text=cu.normalized_text,
                greek_reference=g_clean,
                coptic_unit=cu,
            )
        )

    # 1a. Proverbs 30:12-33 & 31:2-30 (LXX transposition into ch. 24 & 29)
    sw_prov = parse_swete_file(
        (swete_data / "29.Proverbia.txt").read_text(encoding="utf-8")
    )
    for c_key, g_key in _PROVERBS_LXX_BLIND_MAP:
        _add_tier1("Proverbs", "29.Proverbia.txt", c_key, g_key, sw_prov)

    # 1b. Prayer of Manasses (1-to-1 with Swete 28.Odae.txt ch. 8)
    sw_odae = parse_swete_file((swete_data / "28.Odae.txt").read_text(encoding="utf-8"))
    for vs in _PRAYER_OF_MANASSES_VERSES:
        _add_tier1("Prayer_of_Manasses", "28.Odae.txt", (1, vs), (8, vs), sw_odae)

    # 1c. Verified unmatched versification-drift pairs (Sirach 3:24 -> Swete 3:25)
    for book, sw_fname, c_key, g_key in _UNMATCHED_DRIFT_BLIND_SPECS:
        sw_parsed = parse_swete_file(
            (swete_data / sw_fname).read_text(encoding="utf-8")
        )
        _add_tier1(book, sw_fname, c_key, g_key, sw_parsed)

    # 2. Tier 2: Cleanable Swete apparatus-digit verses excluded from model-v5
    #    ot_train, all_clean_greek (LM/tokenizer/denoising), and BT cache.
    daniel3_kept = 0
    for cu, gu in state["ot_pairs_rec"]:
        if cu.unit_id in v5_ot_train_ids:
            continue
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in cu.morphemes
            if m.pos != "PUNCT"
        ):
            continue
        g_raw = normalize_greek_unit_target(gu)
        if _is_clean_greek_sentence(g_raw):
            continue
        g_clean = _clean_swete_apparatus_greek(
            g_raw,
            known_surf_bare=known_surf_bare,
            known_lem_bare=known_lem_bare,
        )
        if g_clean is None:
            continue
        g_clean = normalize_greek_sentence_casing(
            g_clean, proper_bare_lemmas=proper_bare_lemmas
        )
        g_bare = strip_greek_to_bare(g_clean)
        if (
            g_bare in v5_ot_train_greek_bare
            or g_bare in bt_greek_bare
            or g_bare in v5_swete_clean_bare
        ):
            continue
        n_cm = sum(1 for m in cu.morphemes if m.pos != "PUNCT")
        n_gw = len(g_clean.split())
        if not (0.75 <= n_cm / max(n_gw, 1) <= 3.0) or n_cm > 68:
            continue
        unatt = [
            w
            for w in g_clean.split()
            if strip_greek_to_bare(w) not in known_surf_bare
            and strip_greek_to_bare(w) not in known_lem_bare
            and (
                not analyzer.analyze_surface(w)
                or analyzer.analyze_surface(w)[0][1].pos == "UNK"
            )
        ]
        # Require 100% attested Greek tokens in Sirach (high volume) and <=2 clean
        # rare LXX words in non-Sirach books for broad multi-genre coverage.
        book_title = cu.unit_id.split(".")[1]
        if book_title == "Sirach" and len(unatt) > 0:
            continue
        if book_title != "Sirach" and len(unatt) > 2:
            continue
        # Cap repetitive Daniel 3 Benedicite litany verses to keep genre balanced.
        if book_title == "Daniel" and cu.chapter == 3:
            if daniel3_kept >= max_daniel3_litany:
                continue
            daniel3_kept += 1

        items.append(
            BlindCorpusItem(
                unit_id=cu.unit_id,
                book=book_title,
                chapter=cu.chapter,
                verse=cu.verse,
                swete_ref=f"{book_title}:{gu.chapter}.{gu.verse}",
                genre=_BOOK_GENRE.get(book_title, "narrative"),
                tier=TIER_V5_SEQ2SEQ_LM_BT,
                coptic_text=cu.normalized_text,
                greek_reference=g_clean,
                coptic_unit=cu,
            )
        )

    tier_counts = dict(sorted(Counter(it.tier for it in items).items()))
    genre_counts = dict(sorted(Counter(it.genre for it in items).items()))
    book_counts = dict(sorted(Counter(it.book for it in items).items()))

    proof = BlindProvenanceProof(
        model_id="model-v5",
        ot_train_unit_count=len(v5_ot_train_ids),
        ot_train_unit_ids_sha256=state["v5_ot_train_sha"],
        ot_train_sha256_verified=bool(state["v5_ot_verified"]),
        nt_train_unit_count=len(state["nt_train_ids"]),
        nt_train_unit_ids_sha256=state["nt_train_sha"],
        nt_train_sha256_verified=bool(state["nt_verified"]),
        swete_bt_count=int(state["swete_bt_count"]),
        patristic_bt_count=int(state["patristic_bt_count"]),
        bt_cache_path=str(state["bt_cache_path"]),
        v4_ot_train_unit_count=state["v4_ot_count"],
        v4_ot_train_unit_ids_sha256=state["v4_ot_sha"],
        v4_ot_train_sha256_verified=bool(state["v4_ot_verified"]),
        eflomal_ot_pair_count=len(eflomal_ot_ids),
        zero_overlap_with_v5_ot_train_ids=True,
        zero_overlap_with_v5_ot_train_greek=True,
        zero_overlap_with_v5_bt_greek=True,
        zero_overlap_tier1_with_v4_and_eflomal=True,
        zero_overlap_tier2_with_v5_all_clean_greek=True,
        swete_versification_findings=[
            "Swete 33.Sapientia_Salomonis.txt skips ch. 15 and shifts ch. 15-19 -> "
            "16-20 (leaving Coptic Wisdom 15 unmatched and misaligning ~95 Wisdom "
            "16-19 pairs in model-v5 ot_train).",
            "Swete 29.Proverbia.txt follows LXX transposition "
            "(Prov 30:1-14 = 24:24-37, 30:15-33 = 24:50-68, 31:1-9 = 24:69-77, "
            "31:10-31 = 29:28-49), leaving 62 Coptic Prov 30-31 verses absent "
            "from model-v5/v4/eflomal.",
            "Sahidic 83_Prayer_of_Manasses_01.tt (15 vv) aligns 1-to-1 with Swete "
            "28.Odae.txt ch. 8, which was absent from BOOK_TO_SWETE.",
            "384 Sahidic OT x Swete pairs were dropped from model-v5 ot_train, Koine "
            "LM, tokenizer, and BT solely because Swete left embedded verse/stichos "
            "digits (e.g. '10καί', '59 εὐλογεῖτε'); stripping attested leading digits "
            "yields clean zero-overlap blind test verses across 14 OT books.",
        ],
    )

    dataset = BlindCorpusDataset(
        total_count=len(items),
        tier_counts=tier_counts,
        genre_counts=genre_counts,
        book_counts=book_counts,
        provenance_proof=proof,
        apophthegmata_audit=audit_apophthegmata_parallels(root),
        items=items,
    )

    verify_blind_corpus_zero_overlap(
        dataset,
        v5_ot_train_ids=v5_ot_train_ids,
        v5_ot_train_greek_bare=v5_ot_train_greek_bare,
        v5_bt_greek_bare=bt_greek_bare,
        v5_swete_clean_bare=v5_swete_clean_bare,
        v4_ot_ids=v4_ot_ids,
        eflomal_ot_ids=eflomal_ot_ids,
        nt_all_ids=(
            state["nt_train_ids"] | state["nt_dev_ids"] | state["nt_holdout_ids"]
        ),
    )
    return dataset


# ---------------------------------------------------------------------------
# Part 2: Linguistic Minimal-Pair & Diagnostic Challenge Suite (46 probes)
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
# Part 3: Fresh Blind Corpus Evaluator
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


def format_challenge_report_markdown(report: ChallengeReport) -> str:
    """Render a clean GitHub-flavored Markdown report for challenge + blind eval."""
    proof = report.provenance_proof
    ap = report.apophthegmata_audit
    lines: list[str] = [
        "# Expanded Linguistic Challenge Suite & Parallel-Row-Excluded OT x LXX Report",
        "",
        "## 1. Parallel-Row-Excluded OT x LXX Diagnostic Corpus & Scope Disclosure",
        "",
        f"- **Total diagnostic OT x LXX verses:** "
        f"{report.blind_corpus_summary['total_count']}",
        f"- **By tier:** {report.blind_corpus_summary['tier_counts']}",
        f"- **By genre:** {report.blind_corpus_summary['genre_counts']}",
        f"- **Books ({len(report.blind_corpus_summary['book_counts'])}):** "
        + ", ".join(
            f"{b} ({c})"
            for b, c in sorted(report.blind_corpus_summary["book_counts"].items())
        ),
        f"- **model-v5 `ot_train_unit_ids_sha256` verified "
        f"({proof.ot_train_unit_count} units):** `{proof.ot_train_unit_ids_sha256}` "
        f"(`match={proof.ot_train_sha256_verified}`)",
        f"- **model-v5 `nt_train_unit_ids_sha256` verified "
        f"({proof.nt_train_unit_count} units):** `{proof.nt_train_unit_ids_sha256}` "
        f"(`match={proof.nt_train_sha256_verified}`)",
        f"- **Back-translation exclusion (`{proof.bt_cache_path}`):** "
        f"Swete BT={proof.swete_bt_count}, Patristic BT={proof.patristic_bt_count}, "
        f"zero exact Greek overlap=`{proof.zero_overlap_with_v5_bt_greek}`",
        f"- **Tier 1 (`{TIER_STRICT_BITEXT}` — parallel-row-excluded, potentially "
        f"monolingually exposed diagnostic):** excluded from v5 `ot_train`, "
        f"v4 `ot_train` ({proof.v4_ot_train_unit_count} units, "
        f"verified=`{proof.v4_ot_train_sha256_verified}`), "
        f"eflomal (`{proof.eflomal_ot_pair_count}` pairs), and v5 BT cache exact "
        f"strings; NOT excluded from v5 Swete monolingual LM/denoising pretraining "
        f"(44/46 overlap `v5_swete_clean_bare`), `CopticAnalyzer` Sahidic OT training, "
        f"v4 monolingual/BT pools, or duplicate subspans.",
        f"- **Tier 2 (`{TIER_V5_SEQ2SEQ_LM_BT}`):** excluded from v5 `ot_train`, "
        f"v5 Swete clean pool exact strings, and v5 BT cache (seen in v4 `ot_train`).",
        "",
        "### Swete LXX Versification Audit Findings",
    ]
    for finding in proof.swete_versification_findings:
        lines.append(f"- {finding}")

    lines.extend(
        [
            "",
            "### Apophthegmata Patrum Parallel Audit",
            f"- **Local CC-BY-4.0 `.tt` files:** {ap.total_tt_files} "
            f"({ap.files_with_greek_source_meta} with `Greek_source` pointers)",
            f"- **Collections:** {ap.collection_breakdown}",
            f"- **Local Greek AP parallel available:** `{ap.local_greek_ap_available}` "
            f"(used in v5 Coptic denoising: `{ap.used_in_v5_coptic_denoising}`)",
            f"- **Notes:** {ap.future_expansion_notes}",
            "",
        ]
    )

    for model_id, bundle in report.models.items():
        lines.extend(
            [
                f"## 2. Model Evaluation: `{model_id}` "
                f"(beam={bundle.beam_size}, device={bundle.device}, "
                f"{bundle.elapsed_seconds:.1f}s)",
                "",
                f"### 2A. Linguistic Minimal-Pair Challenge Suite "
                f"({bundle.challenge_passed_count}/{bundle.challenge_probe_count} = "
                f"{bundle.challenge_overall_pass_rate:.1%}, "
                f"mean score={bundle.challenge_overall_mean_score:.4f})",
                "",
                "| Category | Passed | Pass Rate | Mean Score | Pair Consistency |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cat, summary in bundle.challenge_categories.items():
            pair_s = (
                f"{summary.pair_consistency_rate:.1%}"
                if summary.pair_consistency_rate is not None
                else "—"
            )
            lines.append(
                f"| `{cat}` | {summary.passed_count}/{summary.probe_count} "
                f"| {summary.pass_rate:.1%} | {summary.mean_score:.4f} | {pair_s} |"
            )

        failed = [r for r in bundle.challenge_results if not r.passed]
        if failed:
            lines.extend(["", "#### Failing Challenge Probes", ""])
            for r in failed:
                lines.append(
                    f"- **`{r.probe_id}`** (`{r.category}`, score={r.score:.2f}): "
                    f"pred=`{r.predicted_greek}` — {'; '.join(r.failures)}"
                )

        ov = bundle.blind_overall
        hdr = (
            "| Slice | n | Ord Lemma F1 | Ord Surf F1 | Morph Acc | "
            "chrF++ | BLEU-4 | Len Ratio | Agree Viol |"
        )
        lines.extend(
            [
                "",
                f"### 2B. Fresh Blind Corpus Metrics (`n={ov.unit_count}`)",
                "",
                hdr,
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| **Overall** | {ov.unit_count} "
                f"| {ov.ordered_content_lemma_f1:.4f} "
                f"| {ov.ordered_inflected_surface_f1:.4f} "
                f"| {ov.morph_accuracy_on_matched_lemmas:.4f} | {ov.chrf_pp:.4f} "
                f"| {ov.bleu_4:.4f} | {ov.content_length_ratio:.3f} "
                f"| {ov.agreement_violation_rate:.1%} |",
            ]
        )
        for tname, tm in bundle.blind_by_tier.items():
            lines.append(
                f"| Tier: `{tname}` | {tm.unit_count} "
                f"| {tm.ordered_content_lemma_f1:.4f} "
                f"| {tm.ordered_inflected_surface_f1:.4f} "
                f"| {tm.morph_accuracy_on_matched_lemmas:.4f} | {tm.chrf_pp:.4f} "
                f"| {tm.bleu_4:.4f} | {tm.content_length_ratio:.3f} "
                f"| {tm.agreement_violation_rate:.1%} |"
            )
        for gname, gm in bundle.blind_by_genre.items():
            lines.append(
                f"| Genre: `{gname}` | {gm.unit_count} "
                f"| {gm.ordered_content_lemma_f1:.4f} "
                f"| {gm.ordered_inflected_surface_f1:.4f} "
                f"| {gm.morph_accuracy_on_matched_lemmas:.4f} | {gm.chrf_pp:.4f} "
                f"| {gm.bleu_4:.4f} | {gm.content_length_ratio:.3f} "
                f"| {gm.agreement_violation_rate:.1%} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_challenge_and_blind_eval(
    *,
    repo_root: Path,
    out_dir: Path | None = None,
    model_dirs: Sequence[Path] | None = None,
    device: str = "cpu",
    beam_size: int | None = None,
    max_blind: int | None = None,
) -> tuple[BlindCorpusDataset, ChallengeReport]:
    """Build blind corpus, evaluate specified model(s), and persist JSON/MD reports."""
    root = require_repo_root(repo_root)
    target_out = out_dir or (root / DEFAULT_OUT_DIR_REL)
    target_out.mkdir(parents=True, exist_ok=True)

    v5_dir = root / MODEL_V5_REL
    dataset = build_fresh_blind_corpus(root, model_v5_dir=v5_dir)
    blind_json = json.dumps(
        dataset.model_dump(mode="json"), ensure_ascii=False, indent=2
    )
    (target_out / "blind_corpus.json").write_text(blind_json + "\n", encoding="utf-8")

    shared_analyzer = load_analyzer_inflector(v5_dir)
    shared_paradigm = GreekInflector.load_shards(v5_dir)
    shared_critic = KoineAgreementCritic(
        shared_analyzer,
        shared_paradigm,
    )

    eval_dirs = list(model_dirs) if model_dirs is not None else [v5_dir]
    probes = build_challenge_probes()
    v1_dir = root / "data" / "mappings" / "model-v1"
    models_out: dict[str, ModelEvaluationBundle] = {}

    for mdir in eval_dirs:
        t0 = time.perf_counter()
        dec = NeuralKoineDecoder.from_model_dir(
            mdir,
            v1_model_dir=v1_dir if v1_dir.is_dir() else None,
            device=device,
            s4_mode="strict" if mdir.name == "model-v5" else "off",
        )
        if beam_size is not None:
            dec.weights = dec.weights.model_copy(update={"beam_size": beam_size})
        eff_beam = dec.weights.beam_size

        c_results, c_pass, c_score, c_cats = evaluate_challenge_suite(
            dec,
            analyzer=shared_analyzer,
            critic=shared_critic,
            probes=probes,
        )
        # model-v4 trained on unfiltered 18,445 OT pairs (including Tier-2),
        # so restrict model-v4 blind evaluation strictly to Tier-1 zero-overlap.
        tier_filter = TIER_STRICT_BITEXT if mdir.name == "model-v4" else None
        b_overall, b_tier, b_genre, b_samples = evaluate_blind_corpus(
            dec,
            dataset,
            analyzer=shared_analyzer,
            critic=shared_critic,
            max_units=max_blind,
            tier_filter=tier_filter,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        models_out[mdir.name] = ModelEvaluationBundle(
            model_id=mdir.name,
            beam_size=eff_beam,
            device=device,
            elapsed_seconds=elapsed,
            challenge_probe_count=len(c_results),
            challenge_passed_count=sum(1 for r in c_results if r.passed),
            challenge_overall_pass_rate=c_pass,
            challenge_overall_mean_score=c_score,
            challenge_categories=c_cats,
            challenge_results=c_results,
            blind_overall=b_overall,
            blind_by_tier=b_tier,
            blind_by_genre=b_genre,
            blind_samples=b_samples,
        )

    report = ChallengeReport(
        blind_corpus_summary={
            "corpus_id": dataset.corpus_id,
            "total_count": dataset.total_count,
            "tier_counts": dataset.tier_counts,
            "genre_counts": dataset.genre_counts,
            "book_counts": dataset.book_counts,
        },
        provenance_proof=dataset.provenance_proof,
        apophthegmata_audit=dataset.apophthegmata_audit,
        models=models_out,
    )
    rep_json = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    (target_out / "challenge_report.json").write_text(rep_json + "\n", encoding="utf-8")
    (target_out / "challenge_report.md").write_text(
        format_challenge_report_markdown(report),
        encoding="utf-8",
    )
    return dataset, report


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
    """CLI entry point for ``python -m zetodos_thomas.eval.challenge_suite``."""
    parser = argparse.ArgumentParser(
        description=(
            "Build cryptographically verified Fresh Blind OT x LXX Corpus and run "
            "the 46-probe Linguistic Minimal-Pair Challenge Suite."
        )
    )
    parser.add_argument(
        "--repo-root", type=Path, default=None, help="Repository root path"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: data/experiments/blind_eval)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Primary model directory (default: data/mappings/model-v5)",
    )
    parser.add_argument(
        "--compare-v4",
        action="store_true",
        help="Also evaluate data/mappings/model-v4 for side-by-side comparison",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Decoding device (default: cpu to avoid MPS contention)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Override decoder beam size (default: model rerank-weights beam_size)",
    )
    parser.add_argument(
        "--max-blind",
        type=int,
        default=None,
        help="Optional cap on blind corpus verses evaluated",
    )
    args = parser.parse_args(argv)
    root = require_repo_root(args.repo_root)
    primary = args.model_dir or (root / MODEL_V5_REL)
    dirs = [primary]
    if args.compare_v4:
        v4_dir = root / MODEL_V4_REL
        if v4_dir.is_dir():
            dirs.append(v4_dir)

    dataset, report = run_challenge_and_blind_eval(
        repo_root=root,
        out_dir=args.out_dir,
        model_dirs=dirs,
        device=args.device,
        beam_size=args.beam_size,
        max_blind=args.max_blind,
    )
    print(
        f"Blind corpus: {dataset.total_count} verses "
        f"(tiers={dataset.tier_counts}, genres={dataset.genre_counts}, "
        f"v5_ot_sha_ok={dataset.provenance_proof.ot_train_sha256_verified})"
    )
    for mid, bundle in report.models.items():
        bo = bundle.blind_overall
        print(
            f"[{mid}] challenge={bundle.challenge_passed_count}/"
            f"{bundle.challenge_probe_count} "
            f"({bundle.challenge_overall_pass_rate:.1%}, "
            f"mean={bundle.challenge_overall_mean_score:.4f}) | "
            f"blind(n={bo.unit_count}): ord_lem_F1={bo.ordered_content_lemma_f1:.4f}, "
            f"ord_surf_F1={bo.ordered_inflected_surface_f1:.4f}, "
            f"morph={bo.morph_accuracy_on_matched_lemmas:.4f}, "
            f"chrF++={bo.chrf_pp:.4f}, BLEU-4={bo.bleu_4:.4f} "
            f"({bundle.elapsed_seconds:.1f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
