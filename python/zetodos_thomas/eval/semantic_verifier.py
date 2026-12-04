# SPDX-License-Identifier: Apache-2.0
"""Evaluation & adversarial minimal-pair benchmark for BidirectionalSemanticVerifier.

Runtime verifier logic lives in zetodos_thomas.morphology.semantic_verifier
(sealed from eval and fragments) and is re-exported here for backwards
compatibility.

Runnable via::

    uv run python -m zetodos_thomas.eval.semantic_verifier
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    FRAGMENT_CLAUSE_MAP_REL,
    _AttestedGreekLemmatiser,
    _prf,
    score_fragment_span_lacuna_aware,
)
from zetodos_thomas.eval.challenge_suite import build_challenge_probes
from zetodos_thomas.eval.oracle import (
    _build_loan_surface_to_meta,
    _deduplicated_stage_candidates,
    _nt_unit_raw_counts,
    _pick_comparable_candidate_record,
    _pick_selected_candidate_record,
    _select_nt_unit_oracle_chunks,
    analyze_greek_text_tokens,
    load_unit_traces_jsonl,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.semantic_verifier import (  # noqa: F401
    DEFAULT_IDIOM_V1_REL,
    DEFAULT_MODEL_V5_REL,
    DEFAULT_OUT_DIR_REL,
    DEFAULT_TAGGER_REL,
    BidirectionalSemanticVerifier,
    SemanticVerificationReport,
    TaggedAgreementViolation,
    _bare_greek,
    _bare_greek_keep_apos,
    _clean_native_gloss_hints,
    _has_circumflex,
    _is_genuine_anegopt,
    _is_horner_split_jesus,
    _itacism_greek,
    _kuhn_position_bipartite,
    _norm_acute,
    _norm_coptic_key,
    _split_coptic_clauses,
    _split_greek_words,
    extract_clean_coptic_negation_events,
)
from zetodos_thomas.neural.constrained_beam import CONTENT_COPTIC_POS
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, UnitTrace
from zetodos_thomas.schemas.evidence import FragmentClauseMap, FragmentClauseSpan
from zetodos_thomas.schemas.fragment import FragmentWord
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit

# ---------------------------------------------------------------------------
# Synthetic Adversarial Minimal-Pair Benchmark (All 7 Axes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdversarialMinimalPair:
    """One faithful vs. corrupted Greek minimal pair for a Coptic source."""

    pair_id: str
    axis: str
    description: str
    morphemes: tuple[CopticMorpheme, ...]
    faithful_greek: str
    corrupted_greek: str
    expected_feature: str
    higher_is_better: bool = True


def _mk_m(
    seq: int,
    group_seq: int,
    norm: str,
    lemma: str,
    pos: str,
    *,
    lang: str | None = None,
    dep_rel: str | None = None,
    head_seq: int | None = None,
) -> CopticMorpheme:
    return CopticMorpheme(
        seq=seq,
        group_seq=group_seq,
        orig=norm,
        norm=norm,
        lemma=lemma,
        pos=pos,
        lang=lang,
        dep_rel=dep_rel,
        head_seq=head_seq,
    )


def build_adversarial_minimal_pairs() -> list[AdversarialMinimalPair]:
    """Construct deterministic synthetic adversarial minimal pairs across 7 axes."""
    pairs: list[AdversarialMinimalPair] = []

    # 1. Axis 1 (Target Precision / Hallucinated Noun)
    m_son_father = (
        _mk_m(0, 0, "ⲁ", "ⲁ", "APST"),
        _mk_m(1, 0, "ⲡ", "ⲡ", "ART"),
        _mk_m(2, 0, "ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N"),
        _mk_m(3, 1, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V"),
        _mk_m(4, 2, "ⲉ", "ⲉ", "PREP"),
        _mk_m(5, 2, "ⲡ", "ⲡ", "ART"),
        _mk_m(6, 2, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax1_hallucinated_noun",
            axis="axis1_lexical_grounding",
            description=(
                "Hallucinated unsupported nouns (`ἵππον`/`θάλασσαν`) "
                "drop tgt_lex_precision"
            ),
            morphemes=m_son_father,
            faithful_greek="ὁ υἱός ἤκουσεν τοῦ πατρός",
            corrupted_greek="ὁ υἱός ἤκουσεν τοῦ πατρός καί τόν ἵππον ἐν τῇ θαλάσσῃ",
            expected_feature="tgt_lex_precision",
            higher_is_better=True,
        )
    )

    # 2. Axis 1 (Whole-Clause Drop in 3-Clause Narrative)
    m_3clause = (
        _mk_m(0, 0, "ⲁ", "ⲁ", "APST"),
        _mk_m(1, 0, "ⲡ", "ⲡ", "ART"),
        _mk_m(2, 0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        _mk_m(3, 1, "ⲃⲱⲕ", "ⲃⲱⲕ", "V"),
        _mk_m(4, 2, "ⲉ", "ⲉ", "PREP"),
        _mk_m(5, 2, "ⲧ", "ⲡ", "ART"),
        _mk_m(6, 2, "ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", lang="Greek"),
        _mk_m(7, 3, "ⲁ", "ⲁ", "APST"),
        _mk_m(8, 3, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _mk_m(9, 3, "ϣⲱⲡ", "ϣⲱⲡ", "V"),
        _mk_m(10, 4, "ⲛ", "ⲛ", "PREP"),
        _mk_m(11, 4, "ⲟⲩ", "ⲟⲩ", "ART"),
        _mk_m(12, 4, "ⲟⲉⲓⲕ", "ⲟⲉⲓⲕ", "N"),
        _mk_m(13, 5, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ"),
        _mk_m(14, 6, "ⲁ", "ⲁ", "APST"),
        _mk_m(15, 6, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _mk_m(16, 6, "ⲧⲁⲁ", "ϯ", "V"),
        _mk_m(17, 6, "ϥ", "ⲛⲧⲟϥ", "PPERO"),
        _mk_m(18, 7, "ⲛ", "ⲛ", "PREP"),
        _mk_m(19, 7, "ⲛ", "ⲡ", "ART"),
        _mk_m(20, 7, "ϩⲏⲕⲉ", "ϩⲏⲕⲉ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax1_dropped_clause",
            axis="axis1_lexical_grounding",
            description=(
                "Dropping middle clause (`bought a loaf`) drops min_clause_recall to 0"
            ),
            morphemes=m_3clause,
            faithful_greek=(
                "ὁ ἄνθρωπος ἐπορεύθη εἰς τήν πόλιν καί ἠγόρασεν ἄρτον "
                "καί ἔδωκεν αὐτόν τοῖς πτωχοῖς"
            ),
            corrupted_greek=(
                "ὁ ἄνθρωπος ἐπορεύθη εἰς τήν πόλιν καί ἔδωκεν αὐτόν τοῖς πτωχοῖς"
            ),
            expected_feature="min_clause_recall",
            higher_is_better=True,
        )
    )

    # 3. Axis 2 (Missing Negation -> Polarity Inversion)
    m_neg_past = (
        _mk_m(0, 0, "ⲙⲡ", "ⲙⲡⲉ", "ANEGPST"),
        _mk_m(1, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _mk_m(2, 0, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
        _mk_m(3, 1, "ⲉ", "ⲉ", "PREP"),
        _mk_m(4, 1, "ⲡ", "ⲡ", "ART"),
        _mk_m(5, 1, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax2_missing_negation",
            axis="axis2_polarity_mood",
            description="Dropping Coptic `ⲙⲡⲉ` negation triggers neg_missing_rate=1.0",
            morphemes=m_neg_past,
            faithful_greek="οὐκ εἶδεν τό φῶς",
            corrupted_greek="εἶδεν τό φῶς",
            expected_feature="neg_error_rate",
            higher_is_better=False,
        )
    )

    # 4. Axis 2 (Horner `ⲛⲛⲉⲣⲱⲙⲉ` Non-Negation Fix)
    m_nnerome = (
        _mk_m(0, 0, "ϯ", "ⲁⲛⲟⲕ", "PPERS"),
        _mk_m(1, 0, "ⲛⲁ", "ⲛⲁ", "FUT"),
        _mk_m(2, 0, "ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "V", lang="Greek"),
        _mk_m(3, 1, "ⲙ", "ⲛ", "PREP"),
        _mk_m(4, 1, "ⲡ", "ⲡ", "ART"),
        _mk_m(5, 1, "ⲙⲧⲟ", "ⲙⲧⲟ", "N"),
        _mk_m(6, 2, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
        _mk_m(7, 3, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _mk_m(8, 3, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax2_horner_nnerome_non_neg",
            axis="axis2_polarity_mood",
            description=(
                "Horner `ⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ` (`ἔμπροσθεν τῶν ἀνθρώπων`) "
                "is NOT a negation"
            ),
            morphemes=m_nnerome,
            faithful_greek="ὁμολογήσω ἔμπροσθεν τῶν ἀνθρώπων",
            corrupted_greek="οὐχ ὁμολογήσω ἔμπροσθεν τῶν ἀνθρώπων",
            expected_feature="neg_error_rate",
            higher_is_better=False,
        )
    )

    # 5. Axis 2 (`οὐ` + Subjunctive Mood Violation)
    m_prohib = (
        _mk_m(0, 0, "ⲙⲡⲣ", "ⲙⲡⲣ", "NEG"),
        _mk_m(1, 0, "ⲉⲓⲣⲉ", "ⲉⲓⲣⲉ", "V"),
        _mk_m(2, 1, "ⲙ", "ⲛ", "PREP"),
        _mk_m(3, 1, "ⲡⲁⲓ", "ⲡⲁⲓ", "PDEM"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax2_ou_subjunctive_illegal",
            axis="axis2_polarity_mood",
            description=(
                "Illegal `οὐ ποιήσῃς` vs legal `μή ποιήσῃς` "
                "triggers neg_mood_error_rate"
            ),
            morphemes=m_prohib,
            faithful_greek="μή ποιήσῃς τοῦτο",
            corrupted_greek="οὐ ποιήσῃς τοῦτο",
            expected_feature="neg_mood_error_rate",
            higher_is_better=False,
        )
    )

    # 6. Axis 2 (`ἐάν` + Indicative Mood Violation)
    m_cond = (
        _mk_m(0, 0, "ⲉϣⲱⲡⲉ", "ⲉϣⲱⲡⲉ", "CONJ"),
        _mk_m(1, 1, "ⲉϥϣⲁⲛ", "ⲉⲣϣⲁⲛ_ⲛⲧⲟϥ", "ACOND_PPERS"),
        _mk_m(2, 1, "ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V"),
        _mk_m(3, 2, "ⲉ", "ⲉ", "PREP"),
        _mk_m(4, 2, "ⲡⲁ", "ⲡⲁ", "PPOS"),
        _mk_m(5, 2, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax2_ean_indicative_illegal",
            axis="axis2_polarity_mood",
            description="Illegal `ἐάν ἀκούει` (Ind) vs legal `ἐάν ἀκούσῃ` (Subj)",
            morphemes=m_cond,
            faithful_greek="ἐάν ἀκούσῃ τόν λόγον μου",
            corrupted_greek="ἐάν ἀκούει τόν λόγον μου",
            expected_feature="neg_mood_error_rate",
            higher_is_better=False,
        )
    )

    # 7. Axis 3 (Wrong Verb Person: 1S vs 3S)
    m_1sg = (
        _mk_m(0, 0, "ⲁⲛⲟⲕ", "ⲁⲛⲟⲕ", "PPERI"),
        _mk_m(1, 1, "ϯ", "ⲁⲛⲟⲕ", "PPERS"),
        _mk_m(2, 1, "ϫⲱ", "ϫⲱ", "V"),
        _mk_m(3, 2, "ⲙ", "ⲛ", "PREP"),
        _mk_m(4, 2, "ⲡ", "ⲡ", "ART"),
        _mk_m(5, 2, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax3_wrong_verb_person",
            axis="axis3_morph_alignment",
            description=(
                "1sg Coptic `ⲁⲛⲟⲕ ϯϫⲱ` vs 3sg Greek `λέγει` "
                "drops morph_person_num_match"
            ),
            morphemes=m_1sg,
            faithful_greek="ἐγώ λέγω τόν λόγον",
            corrupted_greek="αὐτός λέγει τόν λόγον",
            expected_feature="morph_person_num_match",
            higher_is_better=True,
        )
    )

    # 8. Axis 3 (Missing Imperative Mood `VIMP`)
    m_vimp = (
        _mk_m(0, 0, "ⲁⲙⲟⲩ", "ⲉⲓ", "VIMP"),
        _mk_m(1, 1, "ⲛ", "ⲛ", "PREP"),
        _mk_m(2, 1, "ⲅ", "ⲛⲧⲟⲕ", "PPERS"),
        _mk_m(3, 1, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax3_missing_imperative",
            axis="axis3_morph_alignment",
            description=(
                "Coptic `VIMP` `ⲁⲙⲟⲩ` vs indicative `ἦλθεν` drops morph_vimp_match"
            ),
            morphemes=m_vimp,
            faithful_greek="ἔρχου καί ἴδε",
            corrupted_greek="ἦλθεν καί εἶδεν",
            expected_feature="morph_vimp_match",
            higher_is_better=True,
        )
    )

    # 9. Axis 4 (Dropped Quantifier `ⲛⲓⲙ` -> `πᾶς`)
    m_quant = (
        _mk_m(0, 0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        _mk_m(1, 1, "ⲛⲓⲙ", "ⲛⲓⲙ", "PINT"),
        _mk_m(2, 2, "ⲛⲁ", "ⲛⲁ", "FUT"),
        _mk_m(3, 2, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
        _mk_m(4, 3, "ⲉ", "ⲉ", "PREP"),
        _mk_m(5, 3, "ⲡ", "ⲡ", "ART"),
        _mk_m(6, 3, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax4_dropped_quantifier",
            axis="axis4_quantifier_entity",
            description=(
                "Dropping quantifier `πᾶς` for `ⲣⲱⲙⲉ ⲛⲓⲙ` drops quantifier_parity"
            ),
            morphemes=m_quant,
            faithful_greek="πᾶς ἄνθρωπος ὄψεται τό φῶς",
            corrupted_greek="ὁ ἄνθρωπος ὄψεται τό φῶς",
            expected_feature="quantifier_parity",
            higher_is_better=True,
        )
    )

    # 10. Axis 4 (Oblique Proper-Name Subject `ⲡⲉϫⲉ ⲓⲥ` -> `λέγει Ἰησοῦν`)
    m_peje_is = (
        _mk_m(0, 0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD"),
        _mk_m(1, 1, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", dep_rel="nsubj"),
        _mk_m(2, 2, "ⲛⲁ", "ⲛⲁ", "PREP"),
        _mk_m(3, 2, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERO"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax4_nprop_subject_oblique",
            axis="axis4_quantifier_entity",
            description=(
                "`ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ` rendered Accusative `Ἰησοῦν` fails nprop_subject_nom_ok"
            ),
            morphemes=m_peje_is,
            faithful_greek="λέγει Ἰησοῦς αὐτοῖς",
            corrupted_greek="λέγει Ἰησοῦν αὐτοῖς",
            expected_feature="nprop_subject_nom_ok",
            higher_is_better=True,
        )
    )

    # 11. Axis 4 (Hallucinated Proper Name)
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax4_hallucinated_nprop",
            axis="axis4_quantifier_entity",
            description=(
                "Hallucinating `Πέτρος` when Coptic has 0 proper names "
                "raises nprop_count_diff"
            ),
            morphemes=m_son_father,
            faithful_greek="ὁ υἱός ἤκουσεν τοῦ πατρός",
            corrupted_greek="Πέτρος ὁ υἱός ἤκουσεν τοῦ πατρός",
            expected_feature="nprop_count_diff",
            higher_is_better=False,
        )
    )

    # 12. Axis 5 (Agent / Patient Role Swap: Lion eats Man vs Man eats Lion)
    m_lion_eats_man = (
        _mk_m(0, 0, "ⲁ", "ⲁ", "APST"),
        _mk_m(1, 0, "ⲡ", "ⲡ", "ART"),
        _mk_m(2, 0, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N", dep_rel="nsubj", head_seq=3),
        _mk_m(3, 1, "ⲟⲩⲱⲙ", "ⲟⲩⲱⲙ", "V"),
        _mk_m(4, 2, "ⲙ", "ⲛ", "PREP"),
        _mk_m(5, 2, "ⲡ", "ⲡ", "ART"),
        _mk_m(6, 2, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", dep_rel="obj", head_seq=3),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax5_lion_man_role_swap",
            axis="axis5_agent_patient_role",
            description=(
                "Role swap (`ὁ ἄνθρωπος ἔφαγεν τόν λέοντα` for lion eating man) "
                "triggers role_swap_violation"
            ),
            morphemes=m_lion_eats_man,
            faithful_greek="ὁ λέων ἔφαγεν τόν ἄνθρωπον",
            corrupted_greek="ὁ ἄνθρωπος ἔφαγεν τόν λέοντα",
            expected_feature="role_swap_violation",
            higher_is_better=False,
        )
    )

    # 13. Axis 6 (VSO Plural Subject + 3sg Verb Violation)
    m_disciples_said = (
        _mk_m(0, 0, "ⲁ", "ⲁ", "APST"),
        _mk_m(1, 0, "ⲛ", "ⲡ", "ART"),
        _mk_m(2, 0, "ⲙⲁⲑⲏⲧⲏⲥ", "ⲙⲁⲑⲏⲧⲏⲥ", "N", lang="Greek"),
        _mk_m(3, 1, "ϫⲟⲟ", "ϫⲱ", "V"),
        _mk_m(4, 1, "ⲥ", "ⲛⲧⲟⲥ", "PPERO"),
        _mk_m(5, 2, "ⲛⲁ", "ⲛⲁ", "PREP"),
        _mk_m(6, 2, "ϥ", "ⲛⲧⲟϥ", "PPERO"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_vso_plural_subj_3sg_verb",
            axis="axis6_tagged_agreement",
            description="VSO `εἶπεν οἱ μαθηταί` (3sg + M.Pl) vs `εἶπον οἱ μαθηταί`",
            morphemes=m_disciples_said,
            faithful_greek="εἶπον οἱ μαθηταί αὐτῷ",
            corrupted_greek="εἶπεν οἱ μαθηταί αὐτῷ",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 14. Axis 6 (Preposition Case Error: `ἐν` + Accusative)
    m_in_house = (
        _mk_m(0, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _mk_m(1, 1, "ϩⲙ", "ϩⲛ", "PREP"),
        _mk_m(2, 1, "ⲡ", "ⲡ", "ART"),
        _mk_m(3, 1, "ⲏⲓ", "ⲏⲓ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_prep_en_accusative",
            axis="axis6_tagged_agreement",
            description=(
                "`ἐν τόν οἶκον` (Acc) vs `ἐν τῷ οἴκῳ` (Dat) "
                "triggers tagged_agree_error_rate"
            ),
            morphemes=m_in_house,
            faithful_greek="ἐστίν ἐν τῷ οἴκῳ",
            corrupted_greek="ἐστίν ἐν τόν οἶκον",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 15. Axis 6 (Predicate Adjective Gender Clash: `μακαρία ἐστίν ὁ ἄνθρωπος`)
    m_blessed_man = (
        _mk_m(0, 0, "ⲟⲩ", "ⲟⲩ", "ART"),
        _mk_m(1, 0, "ⲙⲁⲕⲁⲣⲓⲟⲥ", "ⲙⲁⲕⲁⲣⲓⲟⲥ", "N", lang="Greek"),
        _mk_m(2, 1, "ⲡⲉ", "ⲡⲉ", "COP"),
        _mk_m(3, 2, "ⲡ", "ⲡ", "ART"),
        _mk_m(4, 2, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_pred_gender_clash",
            axis="axis6_tagged_agreement",
            description=(
                "`μακαρία ἐστίν ὁ ἄνθρωπος` (Fem vs Masc) "
                "triggers tagged_agree_error_rate"
            ),
            morphemes=m_blessed_man,
            faithful_greek="μακάριος ἐστίν ὁ ἄνθρωπος",
            corrupted_greek="μακαρία ἐστίν ὁ ἄνθρωπος",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 16. Axis 6 (Quantifier-Noun Gender Clash: `πᾶς ἡ πόλις`)
    m_all_city = (
        _mk_m(0, 0, "ⲁ", "ⲁ", "APST"),
        _mk_m(1, 0, "ⲧ", "ⲡ", "ART"),
        _mk_m(2, 0, "ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", lang="Greek"),
        _mk_m(3, 1, "ⲧⲏⲣ", "ⲧⲏⲣ", "IMOD"),
        _mk_m(4, 2, "ⲉⲓ", "ⲉⲓ", "V"),
        _mk_m(5, 3, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_quant_noun_gender_clash",
            axis="axis6_tagged_agreement",
            description="`πᾶς ἡ πόλις` (Masc vs Fem) vs `πᾶσα ἡ πόλις`",
            morphemes=m_all_city,
            faithful_greek="πᾶσα ἡ πόλις ἐξῆλθεν",
            corrupted_greek="πᾶς ἡ πόλις ἐξῆλθεν",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 17. Axis 6 (1st-Person Pronoun-Verb Person Mismatch: `ἐγώ λέγει`)
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_pron_verb_mismatch",
            axis="axis6_tagged_agreement",
            description="`ἐγώ λέγει` (1sg pron + 3sg verb) vs `ἐγώ λέγω`",
            morphemes=m_1sg,
            faithful_greek="ἐγώ λέγω τόν λόγον",
            corrupted_greek="ἐγώ λέγει τόν λόγον",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 18. Axis 6 (Verb Object-Case Valency via IdiomAndValencyTable: `δουλεύω` + Dative)
    m_serve_masters = (
        _mk_m(0, 0, "ⲙⲛ", "ⲙⲛ", "EXIST"),
        _mk_m(1, 1, "ϭⲟⲙ", "ϭⲟⲙ", "N"),
        _mk_m(2, 2, "ⲛ", "ⲛ", "PREP"),
        _mk_m(3, 2, "ⲗⲁⲁⲩ", "ⲗⲁⲁⲩ", "N"),
        _mk_m(4, 3, "ⲉ", "ⲉ", "PREP"),
        _mk_m(5, 3, "ⲣϩⲙϩⲁⲗ", "ⲣϩⲙϩⲁⲗ", "V"),
        _mk_m(6, 4, "ⲛ", "ⲛ", "PREP"),
        _mk_m(7, 4, "ϫⲟⲉⲓⲥ", "ϫⲟⲉⲓⲥ", "N"),
        _mk_m(8, 5, "ⲥⲛⲁⲩ", "ⲥⲛⲁⲩ", "NUM"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_verb_valency_dative",
            axis="axis6_tagged_agreement",
            description=(
                "`δουλεύειν δύο κυρίους` (Acc) vs `δουλεύειν δύο κυρίοις` (Dat)"
            ),
            morphemes=m_serve_masters,
            faithful_greek="οὐδείς δύναται δουλεύειν δύο κυρίοις",
            corrupted_greek="οὐδείς δύναται δουλεύειν δύο κυρίους",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 19. Axis 6 (Neuter Plural + 3sg Legal vs M/F Plural + 3sg Illegal)
    m_children_come = (
        _mk_m(0, 0, "ⲛ", "ⲡ", "ART"),
        _mk_m(1, 0, "ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N"),
        _mk_m(2, 1, "ⲛⲏⲩ", "ⲉⲓ", "VSTAT"),
        _mk_m(3, 2, "ϣⲁ", "ϣⲁ", "PREP"),
        _mk_m(4, 2, "ⲡ", "ⲡ", "ART"),
        _mk_m(5, 2, "ⲉⲓⲱⲧ", "ⲉⲓⲱⲧ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_neuter_pl_exempt_vs_masc_pl_err",
            axis="axis6_tagged_agreement",
            description=(
                "Neuter plural `τά τέκνα ἔρχεται` is legal (0 err), "
                "Masc plural `οἱ υἱοί ἔρχεται` is illegal"
            ),
            morphemes=m_children_come,
            faithful_greek="τά τέκνα ἔρχεται πρός τόν πατέρα",
            corrupted_greek="οἱ υἱοί ἔρχεται πρός τόν πατέρα",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 20. Axis 6 (Verbless Beatitude 3-Termination Feminine Gender Clash)
    m_blessed_womb = (
        _mk_m(0, 0, "ⲛⲁⲓⲁⲧ", "ⲛⲁⲓⲁⲧ", "VBD"),
        _mk_m(1, 0, "ⲥ", "ⲛⲧⲟⲥ", "PPERS"),
        _mk_m(2, 1, "ⲛ", "ⲛ", "PREP"),
        _mk_m(3, 1, "ⲑ", "ⲡ", "ART"),
        _mk_m(4, 1, "ⲏ", "ϩⲏ", "N"),
    )
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax6_verbless_beatitude_fem_gender",
            axis="axis6_tagged_agreement",
            description=(
                "`μακάριος ἡ κοιλία` (Masc -ος + Fem `ἡ κοιλία`) vs `μακαρία ἡ κοιλία`"
            ),
            morphemes=m_blessed_womb,
            faithful_greek="μακαρία ἡ κοιλία ἡ βαστάσασα σε",
            corrupted_greek="μακάριος ἡ κοιλία ἡ βαστάσασα σε",
            expected_feature="tagged_agree_error_rate",
            higher_is_better=False,
        )
    )

    # 21. Axis 7 (Spurious Repetition Loop)
    pairs.append(
        AdversarialMinimalPair(
            pair_id="ax7_spurious_repetition",
            axis="axis7_structural_completeness",
            description="Spurious word repetition loop triggers repetition_error_rate",
            morphemes=m_son_father,
            faithful_greek="ὁ υἱός ἤκουσεν τοῦ πατρός",
            corrupted_greek="ὁ υἱός ἤκουσεν τοῦ πατρός πατρός πατρός",
            expected_feature="repetition_error_rate",
            higher_is_better=False,
        )
    )

    return pairs


def evaluate_adversarial_minimal_pairs(
    verifier: BidirectionalSemanticVerifier,
) -> dict[str, Any]:
    """Run all synthetic adversarial minimal pairs and return accuracy report."""
    pairs = build_adversarial_minimal_pairs()
    rows: list[dict[str, Any]] = []
    passed_composite = 0
    passed_target_feat = 0

    for p in pairs:
        rep_good = verifier.verify(p.morphemes, p.faithful_greek)
        rep_bad = verifier.verify(p.morphemes, p.corrupted_greek)
        fg = rep_good.to_features()
        fb = rep_bad.to_features()

        comp_ok = fg["composite_semantic_score"] > fb["composite_semantic_score"]
        g_val = fg[p.expected_feature]
        b_val = fb[p.expected_feature]
        feat_ok = (g_val > b_val) if p.higher_is_better else (g_val < b_val)

        if comp_ok:
            passed_composite += 1
        if feat_ok:
            passed_target_feat += 1
        rows.append(
            {
                "pair_id": p.pair_id,
                "axis": p.axis,
                "description": p.description,
                "expected_feature": p.expected_feature,
                "faithful_feat": g_val,
                "corrupted_feat": b_val,
                "faithful_composite": fg["composite_semantic_score"],
                "corrupted_composite": fb["composite_semantic_score"],
                "target_feature_passed": feat_ok,
                "composite_passed": comp_ok,
            }
        )

    n = len(pairs)
    return {
        "total_pairs": n,
        "composite_passed": passed_composite,
        "composite_accuracy": round(passed_composite / max(n, 1), 4),
        "target_feature_passed": passed_target_feat,
        "target_feature_accuracy": round(passed_target_feat / max(n, 1), 4),
        "pairs": rows,
    }


# ---------------------------------------------------------------------------
# Statistical correlation & (oracle - selected) diagnostic helpers
# ---------------------------------------------------------------------------


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def _ranks(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return _pearson(_ranks(xs), _ranks(ys))


def _load_extra_pool_candidates(
    path: Path, pool_name: str
) -> dict[tuple[str, int], list[tuple[str, str]]]:
    """Load Wave 1D (kNN-MT) or Wave 1E (PBSMT) ChunkTrace JSONL candidates."""
    out: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            ch = ChunkTrace.model_validate_json(s)
            key = (ch.unit_id, ch.chunk_idx)
            seen: set[str] = set()
            for cand in ch.candidates:
                nt = normalize_greek_target(cand.text)
                if nt and nt not in seen:
                    seen.add(nt)
                    out[key].append((nt, cand.source_generator or pool_name))
            sel_nt = normalize_greek_target(ch.selected_text)
            if sel_nt and sel_nt not in seen:
                out[key].append((sel_nt, pool_name))
    return out


def _score_split_pools_and_save(
    *,
    verifier: BidirectionalSemanticVerifier,
    split_name: str,
    traces: Sequence[UnitTrace],
    coptic_units: Mapping[str, CopticUnit],
    knn_path: Path | None,
    pbsmt_path: Path | None,
    out_jsonl_path: Path,
    poxy_unit_ids: set[str] | None = None,
) -> tuple[dict[tuple[str, int, str], dict[str, float]], int, float]:
    """Score EVERY unique candidate across Wave 1A + 1D + 1E and save JSONL."""
    knn_map = _load_extra_pool_candidates(knn_path, "knn_mt") if knn_path else {}
    pbsmt_map = _load_extra_pool_candidates(pbsmt_path, "pbsmt") if pbsmt_path else {}

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    feat_lookup: dict[tuple[str, int, str], dict[str, float]] = {}
    t0 = time.perf_counter()
    n_scored = 0

    with out_jsonl_path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            c_unit = coptic_units.get(tr.unit_id)
            if c_unit is None:
                continue
            seq_to_m = {m.seq: m for m in c_unit.morphemes}
            is_poxy = bool(poxy_unit_ids and tr.unit_id in poxy_unit_ids)

            for ch in tr.chunks:
                ch_ms = [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m]
                if not ch_ms:
                    ch_ms = list(c_unit.morphemes)

                # Merge unique candidate texts across Wave 1A + 1D + 1E
                cand_sources: dict[str, list[str]] = defaultdict(list)
                order: list[str] = []

                def _reg(
                    raw_txt: str,
                    src_tag: str,
                    _cs: dict[str, list[str]] = cand_sources,
                    _ord: list[str] = order,
                ) -> None:
                    nt = normalize_greek_target(raw_txt)
                    if not nt:
                        return
                    if nt not in _cs:
                        _ord.append(nt)
                    if src_tag not in _cs[nt]:
                        _cs[nt].append(src_tag)

                for c in ch.candidates:
                    _reg(c.text, f"oracle:{c.stage}")
                if ch.selected_text:
                    _reg(ch.selected_text, f"oracle:selected:{ch.selected_stage}")
                for w_txt in ch.stage_winners.values():
                    _reg(w_txt, "oracle:stage_winner")
                for txt, gen_tag in knn_map.get((tr.unit_id, ch.chunk_idx), ()):
                    _reg(txt, f"knn_mt:{gen_tag}")
                for txt, gen_tag in pbsmt_map.get((tr.unit_id, ch.chunk_idx), ()):
                    _reg(txt, f"pbsmt:{gen_tag}")

                for cand_txt in order:
                    feats = verifier.score_features(ch_ms, cand_txt)
                    feat_lookup[(tr.unit_id, ch.chunk_idx, cand_txt)] = feats
                    n_scored += 1
                    rec: dict[str, Any] = {
                        "split": split_name,
                        "unit_id": tr.unit_id,
                        "chunk_idx": ch.chunk_idx,
                        "is_poxy_unit": is_poxy,
                        "text": cand_txt,
                        "sources": cand_sources[cand_txt],
                        "features": feats,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - t0
    return feat_lookup, n_scored, elapsed


def _summarize_oracle_vs_selected(
    *,
    split_name: str,
    gap_pairs: Sequence[
        tuple[
            dict[str, float],
            dict[str, float],
            dict[str, float],
            dict[str, float],
            float,
        ]
    ],
    pool_rows: Sequence[tuple[dict[str, float], float]],
    total_evaluated: int,
) -> dict[str, Any]:
    """Summarize (oracle - selected) deltas & full-pool F1 correlations.

    Each element of ``gap_pairs`` is:
    ``(oracle_sem_feats, selected_sem_feats, oracle_legacy, selected_legacy, gain)``.
    Each element of ``pool_rows`` is ``(sem_feats, candidate_f1)``.
    """
    n_pairs = len(gap_pairs)
    sem_keys = sorted(gap_pairs[0][0].keys()) if gap_pairs else []
    legacy_compare_keys = ("agree_pen", "neg_pen", "bip_bonus", "bare_copy_pen")

    # Feature directionality (+1 means higher feature value = BETTER Greek)
    lower_is_better = {
        "dropped_clause_count",
        "dropped_clause_rate",
        "neg_missing_rate",
        "neg_extra_rate",
        "neg_error_rate",
        "neg_mood_error_rate",
        "nprop_count_diff",
        "role_swap_violation",
        "tagged_agree_error_rate",
        "content_len_ratio_err",
        "repetition_error_rate",
        "agree_pen",
        "neg_pen",
        "bare_copy_pen",
    }

    rows: list[dict[str, Any]] = []
    pool_f1s = [f1 for _, f1 in pool_rows]

    for key in sem_keys:
        if n_pairs > 0:
            o_vals = [float(o[key]) for o, _s, _ol, _sl, _g in gap_pairs]
            s_vals = [float(s[key]) for _o, s, _ol, _sl, _g in gap_pairs]
            deltas = [ov - sv for ov, sv in zip(o_vals, s_vals, strict=True)]
            mean_o = sum(o_vals) / n_pairs
            mean_s = sum(s_vals) / n_pairs
            mean_d = sum(deltas) / n_pairs
            if key in lower_is_better:
                n_helped = sum(1 for d in deltas if d < -1e-6)
                n_hurt = sum(1 for d in deltas if d > 1e-6)
                signed_gain = -mean_d
            else:
                n_helped = sum(1 for d in deltas if d > 1e-6)
                n_hurt = sum(1 for d in deltas if d < -1e-6)
                signed_gain = mean_d
        else:
            mean_o = mean_s = mean_d = signed_gain = 0.0
            n_helped = n_hurt = 0

        if pool_rows:
            p_vals = [float(f[key]) for f, _ in pool_rows]
            r_pearson = _pearson(p_vals, pool_f1s)
            r_spearman = _spearman(p_vals, pool_f1s)
        else:
            r_pearson = r_spearman = 0.0

        rows.append(
            {
                "feature": key,
                "family": "semantic_verifier",
                "direction": "lower_better"
                if key in lower_is_better
                else "higher_better",
                "n_gap_pairs": n_pairs,
                "mean_oracle": round(mean_o, 4),
                "mean_selected": round(mean_s, 4),
                "mean_delta_o_minus_s": round(mean_d, 4),
                "signed_oracle_advantage": round(signed_gain, 4),
                "pct_oracle_better": round(100.0 * n_helped / max(n_pairs, 1), 1),
                "pct_oracle_worse": round(100.0 * n_hurt / max(n_pairs, 1), 1),
                "pool_pearson_r": round(r_pearson, 4),
                "pool_spearman_rho": round(r_spearman, 4),
            }
        )

    # Also compute exact apples-to-apples legacy feature rows on the SAME gap pairs
    legacy_rows: list[dict[str, Any]] = []
    for lkey in legacy_compare_keys:
        if n_pairs > 0:
            o_vals = [float(ol.get(lkey, 0.0)) for _o, _s, ol, _sl, _g in gap_pairs]
            s_vals = [float(sl.get(lkey, 0.0)) for _o, _s, _ol, sl, _g in gap_pairs]
            deltas = [ov - sv for ov, sv in zip(o_vals, s_vals, strict=True)]
            mean_o = sum(o_vals) / n_pairs
            mean_s = sum(s_vals) / n_pairs
            mean_d = sum(deltas) / n_pairs
            if lkey in lower_is_better:
                n_helped = sum(1 for d in deltas if d < -1e-6)
                n_hurt = sum(1 for d in deltas if d > 1e-6)
                signed_gain = -mean_d
            else:
                n_helped = sum(1 for d in deltas if d > 1e-6)
                n_hurt = sum(1 for d in deltas if d < -1e-6)
                signed_gain = mean_d
        else:
            mean_o = mean_s = mean_d = signed_gain = 0.0
            n_helped = n_hurt = 0

        legacy_rows.append(
            {
                "feature": f"legacy:{lkey}",
                "family": "legacy_v5",
                "direction": "lower_better"
                if lkey in lower_is_better
                else "higher_better",
                "n_gap_pairs": n_pairs,
                "mean_oracle": round(mean_o, 4),
                "mean_selected": round(mean_s, 4),
                "mean_delta_o_minus_s": round(mean_d, 4),
                "signed_oracle_advantage": round(signed_gain, 4),
                "pct_oracle_better": round(100.0 * n_helped / max(n_pairs, 1), 1),
                "pct_oracle_worse": round(100.0 * n_hurt / max(n_pairs, 1), 1),
                "pool_pearson_r": None,
                "pool_spearman_rho": None,
            }
        )

    rows.sort(
        key=lambda r: (
            -(
                r["pool_spearman_rho"]
                if r["direction"] == "higher_better"
                else -r["pool_spearman_rho"]
            ),
            -r["signed_oracle_advantage"],
        )
    )
    mean_gain = (
        sum(g for _o, _s, _ol, _sl, g in gap_pairs) / n_pairs if n_pairs > 0 else 0.0
    )
    return {
        "split": split_name,
        "total_evaluated": total_evaluated,
        "gap_pair_count": n_pairs,
        "pool_candidate_count": len(pool_rows),
        "mean_f1_gain_on_gap_pairs": round(mean_gain, 4),
        "semantic_features": rows,
        "legacy_comparison": legacy_rows,
    }


def _evaluate_gold_nt_dev_purity(
    verifier: BidirectionalSemanticVerifier,
    dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
) -> dict[str, Any]:
    """Measure verifier precision / false-positive rate on gold MorphGNT NT Dev."""
    agree_err_rates: list[float] = []
    agree_nonzero = 0
    viol_counts: Counter[str] = Counter()
    neg_exact = 0
    mood_nonzero = 0
    role_swaps = 0
    bidir_f1s: list[float] = []
    composites: list[float] = []

    for c_u, g_u in dev_pairs:
        g_txt = g_u.normalized_text or " ".join(t.surface for t in g_u.tokens)
        rep = verifier.verify(c_u.morphemes, g_txt)
        agree_err_rates.append(rep.tagged_agree_error_rate)
        if rep.agree_violations:
            agree_nonzero += 1
            for v in rep.agree_violations:
                viol_counts[v.kind] += 1
        if rep.neg_exact_match == 1.0:
            neg_exact += 1
        if rep.mood_violations:
            mood_nonzero += 1
        if rep.role_swap_violation > 0.0:
            role_swaps += 1
        bidir_f1s.append(rep.bidir_lex_f1)
        composites.append(rep.composite_semantic_score)

    n = max(len(dev_pairs), 1)
    return {
        "unit_count": len(dev_pairs),
        "mean_tagged_agree_error_rate": round(sum(agree_err_rates) / n, 4),
        "units_with_agree_flag": agree_nonzero,
        "agree_flag_rate_pct": round(100.0 * agree_nonzero / n, 1),
        "agree_violations_by_kind": dict(viol_counts.most_common()),
        "neg_exact_match_rate": round(neg_exact / n, 4),
        "units_with_mood_flag": mood_nonzero,
        "units_with_role_swap_flag": role_swaps,
        "mean_bidir_lex_f1": round(sum(bidir_f1s) / n, 4),
        "mean_composite_score": round(sum(composites) / n, 4),
    }


def _evaluate_wave1b_challenge_suite(
    verifier: BidirectionalSemanticVerifier,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate verifier discrimination on Wave 1B challenge suite outputs."""
    chal_path = (
        repo_root / "data" / "experiments" / "blind_eval" / "challenge_report.json"
    )
    if not chal_path.is_file():
        return {"available": False}
    raw = json.loads(chal_path.read_text(encoding="utf-8"))
    probes = {p.probe_id: p for p in build_challenge_probes()}
    models_out: dict[str, Any] = {}
    for mid, bundle in sorted(raw.get("models", {}).items()):
        pass_comp: list[float] = []
        fail_comp: list[float] = []
        pass_bidir: list[float] = []
        fail_bidir: list[float] = []
        fail_details: list[dict[str, Any]] = []
        for row in bundle.get("challenge_results", []):
            pid = str(row["probe_id"])
            probe = probes.get(pid)
            if probe is None:
                continue
            sv = verifier.verify(
                probe.coptic_unit.morphemes, str(row["predicted_greek"])
            )
            if row.get("passed"):
                pass_comp.append(sv.composite_semantic_score)
                pass_bidir.append(sv.bidir_lex_f1)
            else:
                fail_comp.append(sv.composite_semantic_score)
                fail_bidir.append(sv.bidir_lex_f1)
                fail_details.append(
                    {
                        "probe_id": pid,
                        "category": row.get("category"),
                        "composite": round(sv.composite_semantic_score, 4),
                        "bidir_lex_f1": round(sv.bidir_lex_f1, 4),
                        "tagged_agree_error_rate": round(sv.tagged_agree_error_rate, 4),
                        "nprop_subject_nom_ok": round(sv.nprop_subject_nom_ok, 4),
                        "role_match_rate": round(sv.role_match_rate, 4),
                    }
                )
        models_out[mid] = {
            "passed_count": len(pass_comp),
            "failed_count": len(fail_comp),
            "mean_composite_passed": round(sum(pass_comp) / max(len(pass_comp), 1), 4),
            "mean_composite_failed": round(sum(fail_comp) / max(len(fail_comp), 1), 4),
            "mean_bidir_passed": round(sum(pass_bidir) / max(len(pass_bidir), 1), 4),
            "mean_bidir_failed": round(sum(fail_bidir) / max(len(fail_bidir), 1), 4),
            "failed_probes": fail_details,
        }
    return {"available": True, "models": models_out}


def _render_markdown_report(summary: dict[str, Any]) -> str:
    """Render concise, data-rich markdown report for Wave 2C."""
    lat = summary["latency"]
    gold = summary["gold_nt_dev_purity"]
    adv = summary["adversarial_minimal_pairs"]
    lines: list[str] = [
        "# Wave 2C: Bidirectional Semantic & Contextual Morphological Verifier Report",
        "",
        "## 1. Runtime & Coverage Summary",
        "",
        (
            "- **Total unique candidates scored (Wave 1A + 1D + 1E)**: "
            f"`{lat['total_candidates_scored']}`"
        ),
        (
            "- **Mean feature extraction latency**: "
            f"**{lat['ms_per_candidate']:.2f} ms/candidate** "
            f"(`{lat['total_seconds']:.2f} s` total)"
        ),
        (
            "- **Gold MorphGNT NT Dev (51 vv) purity**: "
            f"`mean_tagged_agree_error_rate = "
            f"{gold['mean_tagged_agree_error_rate']:.4f}`, "
            f"`neg_exact_match = {gold['neg_exact_match_rate']:.1%}`, "
            f"`role_swaps = {gold['units_with_role_swap_flag']}/51`, "
            f"`mean_bidir_lex_f1 = {gold['mean_bidir_lex_f1']:.4f}`"
        ),
        "",
        "## 2. Synthetic Adversarial Minimal-Pair Discrimination (All 7 Axes)",
        "",
        (
            "- **Composite score discrimination**: "
            f"**{adv['composite_passed']}/{adv['total_pairs']} "
            f"({adv['composite_accuracy']:.1%})**"
        ),
        (
            "- **Target-axis feature discrimination**: "
            f"**{adv['target_feature_passed']}/{adv['total_pairs']} "
            f"({adv['target_feature_accuracy']:.1%})**"
        ),
        "",
        "| Pair ID | Axis | Feature | Faithful | Corrupted | Comp (F vs C) | Pass |",
        "| --- | --- | --- | ---: | ---: | ---: | :---: |",
    ]
    for p in adv["pairs"]:
        ok = (
            "PASS" if (p["target_feature_passed"] and p["composite_passed"]) else "FAIL"
        )
        fc = f"{p['faithful_composite']:.3f}"
        cc = f"{p['corrupted_composite']:.3f}"
        lines.append(
            f"| `{p['pair_id']}` | `{p['axis']}` | `{p['expected_feature']}` | "
            f"{p['faithful_feat']:.4f} | {p['corrupted_feat']:.4f} | "
            f"{fc} vs {cc} | **{ok}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Direct Bug-Fix Comparison: Legacy vs. Wave 2C on Oracle Gap Pairs",
            "",
        ]
    )
    lines.append(
        "| Split (Gap Pairs) | Legacy `agree_pen` (O vs S, % O hurt) "
        "| New `tagged_agree_error_rate` (O vs S, % O hurt) "
        "| Legacy `neg_pen` (O vs S, % O hurt) "
        "| Fixed `neg_error_rate` (O vs S, % O hurt) |"
    )
    lines.append("| --- | --- | --- | --- | --- |")

    for sp_key in ("nt_dev", "nt_holdout", "poxy_convergent"):
        sp = summary["splits"][sp_key]
        sem_by = {r["feature"]: r for r in sp["semantic_features"]}
        leg_by = {r["feature"]: r for r in sp["legacy_comparison"]}
        la = leg_by["legacy:agree_pen"]
        na = sem_by["tagged_agree_error_rate"]
        ln = leg_by["legacy:neg_pen"]
        nn = sem_by["neg_error_rate"]
        la_s = (
            f"{la['mean_oracle']:.4f} vs {la['mean_selected']:.4f} "
            f"({la['pct_oracle_worse']:.1f}%)"
        )
        na_s = (
            f"**{na['mean_oracle']:.4f} vs {na['mean_selected']:.4f} "
            f"({na['pct_oracle_worse']:.1f}%)**"
        )
        ln_s = (
            f"{ln['mean_oracle']:.4f} vs {ln['mean_selected']:.4f} "
            f"({ln['pct_oracle_worse']:.1f}%)"
        )
        nn_s = (
            f"**{nn['mean_oracle']:.4f} vs {nn['mean_selected']:.4f} "
            f"({nn['pct_oracle_worse']:.1f}%)**"
        )
        lines.append(
            f"| `{sp_key}` ({sp['gap_pair_count']}) | "
            f"{la_s} | {na_s} | {ln_s} | {nn_s} |"
        )

    for sp_key, title in (
        ("nt_dev", "NT Dev (51 verses)"),
        ("nt_holdout", "NT Holdout (41 verses)"),
        ("poxy_convergent", "P.Oxy. Convergent (23 spans)"),
    ):
        sp = summary["splits"][sp_key]
        lines.extend(
            [
                "",
                f"## 4.{sp_key} Feature Diagnostics — {title}",
                (
                    f"- Gap pairs: `{sp['gap_pair_count']}` / "
                    f"`{sp['total_evaluated']}` "
                    f"(mean F1 gain `+{sp['mean_f1_gain_on_gap_pairs']:.4f}`); "
                    f"full pool scored: `{sp['pool_candidate_count']}` candidates."
                ),
                "",
                (
                    "| Feature | Dir | Mean Oracle | Mean Selected | Delta (O−S) "
                    "| % O Better | % O Worse | Pool Spearman ρ | Pool Pearson r |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sp["semantic_features"]:
            rho = (
                f"{r['pool_spearman_rho']:+.4f}"
                if r["pool_spearman_rho"] is not None
                else "—"
            )
            pr = (
                f"{r['pool_pearson_r']:+.4f}"
                if r["pool_pearson_r"] is not None
                else "—"
            )
            lines.append(
                f"| `{r['feature']}` | {r['direction']} | {r['mean_oracle']:.4f} | "
                f"{r['mean_selected']:.4f} | {r['mean_delta_o_minus_s']:+.4f} | "
                f"{r['pct_oracle_better']:.1f}% | {r['pct_oracle_worse']:.1f}% | "
                f"**{rho}** | {pr} |"
            )
        for r in sp["legacy_comparison"]:
            lines.append(
                f"| `{r['feature']}` | {r['direction']} | {r['mean_oracle']:.4f} | "
                f"{r['mean_selected']:.4f} | {r['mean_delta_o_minus_s']:+.4f} | "
                f"{r['pct_oracle_better']:.1f}% | {r['pct_oracle_worse']:.1f}% "
                "| — | — |"
            )

    lines.extend(["", "## 5. Top Recommended Features for Wave 3 Reranker", ""])
    for rec in summary["recommended_wave3_features"]:
        lines.append(f"- **`{rec['feature']}`** — {rec['rationale']}")

    chal = summary.get("wave1b_challenge_validation", {})
    if chal.get("available"):
        lines.extend(["", "## 6. Wave 1B Challenge Suite Validation (46 Probes)", ""])
        lines.append(
            "| Model | Passed (n) Mean Composite | Failed (n) Mean Composite "
            "| Passed Mean Bidir F1 | Failed Mean Bidir F1 |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for mid, mdata in sorted(chal.get("models", {}).items()):
            mp = f"{mdata['mean_composite_passed']:.4f} ({mdata['passed_count']})"
            mf = f"**{mdata['mean_composite_failed']:.4f}** ({mdata['failed_count']})"
            bp = f"{mdata['mean_bidir_passed']:.4f}"
            bf = f"**{mdata['mean_bidir_failed']:.4f}**"
            lines.append(f"| `{mid}` | {mp} | {mf} | {bp} | {bf} |")
    lines.append("")
    return "\n".join(lines)


def run_semantic_verifier_eval(
    *,
    repo_root: Path,
    model_dir: Path | None = None,
    tagger_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Wave 2C feature extraction, minimal-pair, and oracle diagnostics."""
    root = require_repo_root(repo_root)
    m_dir = model_dir or (root / DEFAULT_MODEL_V5_REL)
    t_path = tagger_path or (root / DEFAULT_TAGGER_REL)
    o_dir = out_dir or (root / DEFAULT_OUT_DIR_REL)
    o_dir.mkdir(parents=True, exist_ok=True)

    verifier = BidirectionalSemanticVerifier.from_model_dir(
        m_dir, tagger_path=t_path, repo_root=root
    )

    # 1. Synthetic adversarial minimal pairs
    adv_results = evaluate_adversarial_minimal_pairs(verifier)

    # 2. Load corpora & Wave 1A traces
    split = load_nt_split(resolve_nt_split_path(root))
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }

    raw_nt = pair_horner_morphgnt(
        sword_root=root / "data" / "downloads" / "sword",
        morphgnt_dir=root / "data" / "downloads" / "morphgnt-sblgnt",
    )
    analyzer = CopticAnalyzer.load_shards(m_dir)
    nt_eval_raw = [c for c, g in raw_nt if g.unit_id in (dev_ids | holdout_ids)]
    nt_greek_by_id = {
        g.unit_id: g for _c, g in raw_nt if g.unit_id in (dev_ids | holdout_ids)
    }
    nt_coptic_by_id = {u.unit_id: u for u in analyzer.analyze_units(nt_eval_raw)}

    # Gold NT Dev purity diagnostic (zero holdout tuning!)
    dev_gold_pairs = [
        (nt_coptic_by_id[uid], nt_greek_by_id[uid])
        for uid in sorted(dev_ids)
        if uid in nt_coptic_by_id and uid in nt_greek_by_id
    ]
    gold_dev_purity = _evaluate_gold_nt_dev_purity(verifier, dev_gold_pairs)

    thomas = load_thomas_corpus(resolve_thomas_path(root))
    thomas_by_id = {u.unit_id: u for u in thomas.units}
    frags = load_fragment_corpus(resolve_fragments_corpus_path(root))
    frag_by_id = {t.id: t for t in frags.transcriptions}
    cmap = FragmentClauseMap.model_validate(
        json.loads((root / FRAGMENT_CLAUSE_MAP_REL).read_text(encoding="utf-8"))
    )
    poxy_unit_ids = {sp.unit_id for sp in cmap.spans}

    oracle_dir = root / "data" / "experiments" / "oracle"
    knn_dir = root / "data" / "experiments" / "knn_mt"
    pbsmt_dir = root / "data" / "experiments" / "pbsmt"

    dev_traces = load_unit_traces_jsonl(oracle_dir / "traces_nt_dev.jsonl")
    holdout_traces = load_unit_traces_jsonl(oracle_dir / "traces_nt_holdout.jsonl")
    thomas_traces = load_unit_traces_jsonl(oracle_dir / "traces_thomas.jsonl")
    thomas_trace_by_id = {t.unit_id: t for t in thomas_traces}

    # 3. Score EVERY candidate across Wave 1A + 1D + 1E and save JSONLs
    dev_feats, dev_n, dev_s = _score_split_pools_and_save(
        verifier=verifier,
        split_name="nt_dev",
        traces=dev_traces,
        coptic_units=nt_coptic_by_id,
        knn_path=knn_dir / "candidates_nt_dev.jsonl",
        pbsmt_path=pbsmt_dir / "candidates_nt_dev.jsonl",
        out_jsonl_path=o_dir / "features_nt_dev.jsonl",
    )
    hold_feats, hold_n, hold_s = _score_split_pools_and_save(
        verifier=verifier,
        split_name="nt_holdout",
        traces=holdout_traces,
        coptic_units=nt_coptic_by_id,
        knn_path=knn_dir / "candidates_nt_holdout.jsonl",
        pbsmt_path=pbsmt_dir / "candidates_nt_holdout.jsonl",
        out_jsonl_path=o_dir / "features_nt_holdout.jsonl",
    )
    thom_feats, thom_n, thom_s = _score_split_pools_and_save(
        verifier=verifier,
        split_name="thomas_poxy",
        traces=thomas_traces,
        coptic_units=thomas_by_id,
        knn_path=knn_dir / "candidates_thomas.jsonl",
        pbsmt_path=pbsmt_dir / "candidates_thomas.jsonl",
        out_jsonl_path=o_dir / "features_thomas_poxy.jsonl",
        poxy_unit_ids=poxy_unit_ids,
    )

    total_scored = dev_n + hold_n + thom_n
    total_sec = dev_s + hold_s + thom_s
    ms_per_cand = (1000.0 * total_sec) / max(total_scored, 1)

    # 4. Oracle vs Selected diagnostics (matching Wave 1A exact gap-pair protocol!)
    inflector = load_analyzer_inflector(m_dir)
    paradigm_inf = GreekInflector.load_shards(m_dir)
    ccl = verifier.ccl_lexicon

    def _eval_nt_split_diagnostics(
        split_name: str,
        traces: Sequence[UnitTrace],
        feat_map: Mapping[tuple[str, int, str], dict[str, float]],
    ) -> dict[str, Any]:
        gap_pairs: list[
            tuple[
                dict[str, float],
                dict[str, float],
                dict[str, float],
                dict[str, float],
                float,
            ]
        ] = []
        pool_rows: list[tuple[dict[str, float], float]] = []

        for tr in traces:
            c_u = nt_coptic_by_id[tr.unit_id]
            g_u = nt_greek_by_id[tr.unit_id]
            seq_to_m = {m.seq: m for m in c_u.morphemes}
            lmaps = [
                _build_loan_surface_to_meta(
                    [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m],
                    ccl_lexicon=ccl,
                    paradigm_inflector=paradigm_inf,
                    legacy=False,
                )
                for ch in tr.chunks
            ]

            # Selected F1
            sel_toks = []
            for c_idx, ch in enumerate(tr.chunks):
                sel_toks.extend(
                    analyze_greek_text_tokens(
                        ch.selected_text,
                        inflector,
                        loan_surface_to_meta=lmaps[c_idx],
                        default_coptic_seqs=ch.coptic_seqs or [0],
                    )
                )
            sel_txt_full = " ".join(
                normalize_greek_target(ch.selected_text)
                for ch in tr.chunks
                if ch.selected_text.strip()
            )
            sel_rc = _nt_unit_raw_counts(sel_toks, sel_txt_full, g_u)
            sel_f1 = float(sel_rc["cl_ord_f1"])

            # All-stages oracle chunks
            oracle_texts, _, orc_rc = _select_nt_unit_oracle_chunks(
                tr,
                g_u,
                stage_name="all_stages",
                inflector=inflector,
                chunk_loan_maps=lmaps,
                objective="ordered_lemma",
            )
            f1_gain = float(orc_rc["cl_ord_f1"]) - sel_f1

            # Pool candidate correlation via chunk-level substitution
            for c_idx, ch in enumerate(tr.chunks):
                pool = _deduplicated_stage_candidates(ch, "all_stages")
                base_txts = [
                    normalize_greek_target(c2.selected_text) for c2 in tr.chunks
                ]
                for cand in pool:
                    ct = normalize_greek_target(cand.text)
                    fm = feat_map.get((tr.unit_id, c_idx, ct))
                    if fm is None:
                        continue
                    trial = list(base_txts)
                    trial[c_idx] = ct
                    toks_t = []
                    for ti, tt in enumerate(trial):
                        toks_t.extend(
                            analyze_greek_text_tokens(
                                tt,
                                inflector,
                                loan_surface_to_meta=lmaps[ti],
                                default_coptic_seqs=tr.chunks[ti].coptic_seqs or [0],
                            )
                        )
                    rc_t = _nt_unit_raw_counts(
                        toks_t, " ".join(x for x in trial if x), g_u
                    )
                    pool_rows.append((fm, float(rc_t["cl_ord_f1"])))

            if f1_gain > 0.02:
                for c_idx, ch in enumerate(tr.chunks):
                    o_txt = oracle_texts[c_idx]
                    s_txt = normalize_greek_target(ch.selected_text)
                    if o_txt == s_txt:
                        continue
                    sel_rec = _pick_selected_candidate_record(ch)
                    if sel_rec is None:
                        continue
                    orc_rec = _pick_comparable_candidate_record(
                        ch,
                        o_txt,
                        preferred_stage=sel_rec.stage,
                        preferred_strict_polarity=sel_rec.features.get(
                            "strict_polarity"
                        ),
                    )
                    if orc_rec is None:
                        continue
                    o_sem = feat_map.get((tr.unit_id, c_idx, o_txt))
                    s_sem = feat_map.get((tr.unit_id, c_idx, s_txt))
                    if o_sem is not None and s_sem is not None:
                        gap_pairs.append(
                            (o_sem, s_sem, orc_rec.features, sel_rec.features, f1_gain)
                        )

        return _summarize_oracle_vs_selected(
            split_name=split_name,
            gap_pairs=gap_pairs,
            pool_rows=pool_rows,
            total_evaluated=len(traces),
        )

    dev_diag = _eval_nt_split_diagnostics("nt_dev", dev_traces, dev_feats)
    hold_diag = _eval_nt_split_diagnostics("nt_holdout", holdout_traces, hold_feats)

    # P.Oxy. Convergent (23 spans) oracle vs selected diagnostics
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        root / "data" / "downloads" / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=root / "data" / "downloads" / "lxx-swete",
    )
    poxy_gap_pairs: list[
        tuple[
            dict[str, float],
            dict[str, float],
            dict[str, float],
            dict[str, float],
            float,
        ]
    ] = []
    poxy_pool_rows: list[tuple[dict[str, float], float]] = []
    conv_spans = [
        sp
        for sp in cmap.spans
        if not sp.divergent_witness and sp.unit_id in thomas_trace_by_id
    ]
    for sp in conv_spans:
        tr = thomas_trace_by_id[sp.unit_id]
        c_u = thomas_by_id[sp.unit_id]
        seq_to_m = {m.seq: m for m in c_u.morphemes}
        seq_set = set(range(sp.coptic_start, sp.coptic_end))
        ov_idxs = [
            ci for ci, ch in enumerate(tr.chunks) if set(ch.coptic_seqs) & seq_set
        ]
        if not ov_idxs:
            continue
        tx = frag_by_id[sp.transcription_id]
        c_slice_ms = c_u.morphemes[sp.coptic_start : sp.coptic_end]
        greek_loans = [
            (m.seq, m.lemma or m.norm)
            for m in c_slice_ms
            if m.lang == "Greek" and m.pos in CONTENT_COPTIC_POS
        ]

        lmaps_p = {
            ci: _build_loan_surface_to_meta(
                [seq_to_m[sq] for sq in tr.chunks[ci].coptic_seqs if sq in seq_to_m],
                ccl_lexicon=ccl,
                paradigm_inflector=paradigm_inf,
                legacy=False,
            )
            for ci in ov_idxs
        }

        def _score_span_texts(
            texts: Sequence[str],
            *,
            _ov_idxs: Sequence[int] = ov_idxs,
            _tr: UnitTrace = tr,
            _seq_set: set[int] = seq_set,
            _lmaps_p: Mapping[int, Mapping[str, tuple[str, str]]] = lmaps_p,
            _sp: FragmentClauseSpan = sp,
            _tx_words: list[FragmentWord] = tx.words,
            _g_loans: Sequence[tuple[int, str]] = greek_loans,
        ) -> tuple[float, float]:
            toks = []
            for ci, txt in zip(_ov_idxs, texts, strict=True):
                ch = _tr.chunks[ci]
                c_toks = analyze_greek_text_tokens(
                    txt,
                    inflector,
                    loan_surface_to_meta=_lmaps_p[ci],
                    default_coptic_seqs=ch.coptic_seqs or [0],
                )
                toks.extend(t for t in c_toks if set(t.coptic_seqs) & _seq_set)
            cnts, _ = score_fragment_span_lacuna_aware(
                span=_sp,
                frag_words=_tx_words,
                pred_tokens=toks,
                lemmatiser=lemmatiser,
                greek_loan_morphemes=_g_loans,
            )

            def _ci(k: str) -> int:
                val = cnts[k]
                return int(val) if isinstance(val, (int, float)) else 0

            _, _, so_f1 = _prf(
                _ci("so_ord_matched"),
                _ci("so_pred"),
                _ci("so_gold"),
            )
            _, _, clr_f1 = _prf(_ci("clr_m"), _ci("clr_pa"), _ci("clr_tot"))
            return so_f1, clr_f1

        sel_txts = [
            normalize_greek_target(tr.chunks[ci].selected_text) for ci in ov_idxs
        ]
        sel_f1, _ = _score_span_texts(sel_txts)
        chosen = list(sel_txts)
        for pos_i, ci in enumerate(ov_idxs):
            ch = tr.chunks[ci]
            pool = _deduplicated_stage_candidates(ch, "all_stages")
            best_k: tuple[float, float, float] | None = None
            best_t = chosen[pos_i]
            for cand in pool:
                ct = normalize_greek_target(cand.text)
                trial = list(chosen)
                trial[pos_i] = ct
                so_f1, clr_f1 = _score_span_texts(trial)
                fm = thom_feats.get((sp.unit_id, ci, ct))
                if fm is not None:
                    poxy_pool_rows.append((fm, so_f1))
                k_val = (so_f1, clr_f1, 1.0 if ct == sel_txts[pos_i] else 0.0)
                if best_k is None or k_val > best_k:
                    best_k = k_val
                    best_t = ct
            chosen[pos_i] = best_t

        orc_f1, _ = _score_span_texts(chosen)
        f1_gain = orc_f1 - sel_f1
        if f1_gain > 0.02:
            for pos_i, ci in enumerate(ov_idxs):
                ch = tr.chunks[ci]
                o_txt = chosen[pos_i]
                s_txt = sel_txts[pos_i]
                if o_txt == s_txt:
                    continue
                sel_rec = _pick_selected_candidate_record(ch)
                if sel_rec is None:
                    continue
                orc_rec = _pick_comparable_candidate_record(
                    ch,
                    o_txt,
                    preferred_stage=sel_rec.stage,
                    preferred_strict_polarity=sel_rec.features.get("strict_polarity"),
                )
                if orc_rec is None:
                    continue
                o_sem = thom_feats.get((sp.unit_id, ci, o_txt))
                s_sem = thom_feats.get((sp.unit_id, ci, s_txt))
                if o_sem is not None and s_sem is not None:
                    poxy_gap_pairs.append(
                        (o_sem, s_sem, orc_rec.features, sel_rec.features, f1_gain)
                    )

    poxy_diag = _summarize_oracle_vs_selected(
        split_name="poxy_convergent",
        gap_pairs=poxy_gap_pairs,
        pool_rows=poxy_pool_rows,
        total_evaluated=len(conv_spans),
    )

    # 5. Rank top recommended features for Wave 3 based on NT Dev + Gold purity
    #    (strictly avoiding tuning selection on holdout!)
    dev_by_feat = {r["feature"]: r for r in dev_diag["semantic_features"]}
    dev_bidir_rho = dev_by_feat["bidir_lex_f1"]["pool_spearman_rho"]
    dev_prec_rho = dev_by_feat["tgt_lex_precision"]["pool_spearman_rho"]
    dev_prec_delta = dev_by_feat["tgt_lex_precision"]["mean_delta_o_minus_s"]
    dev_agree_rho = dev_by_feat["tagged_agree_error_rate"]["pool_spearman_rho"]
    dev_pn_rho = dev_by_feat["morph_person_num_match"]["pool_spearman_rho"]
    dev_clause_rho = dev_by_feat["min_clause_recall"]["pool_spearman_rho"]
    recommended: list[dict[str, str]] = [
        {
            "feature": "bidir_lex_f1",
            "rationale": (
                "Joint lexical recall & hallucination-precision F1 "
                f"(NT Dev pool ρ={dev_bidir_rho:+.4f}, "
                f"tgt_lex_precision ρ={dev_prec_rho:+.4f})."
            ),
        },
        {
            "feature": "tgt_lex_precision",
            "rationale": (
                "Directly penalizes unsupported/hallucinated Greek content lemmas "
                f"(NT Dev pool ρ={dev_prec_rho:+.4f}, "
                f"gap Δ={dev_prec_delta:+.4f})."
            ),
        },
        {
            "feature": "tagged_agree_error_rate",
            "rationale": (
                "Length-normalized contextual-tagger agreement rate replacing "
                "brittle legacy agree_pen "
                f"(NT Dev gold flag rate="
                f"{gold_dev_purity['agree_flag_rate_pct']:.1f}%, "
                f"pool ρ={dev_agree_rho:+.4f})."
            ),
        },
        {
            "feature": "neg_error_rate",
            "rationale": (
                "Length-normalized polarity parity with Horner ⲛⲛⲉ+noun "
                "ANEGOPT fix (eliminates Wave 1A's #1 holdout oracle penalty; "
                f"NT Dev gold exact={gold_dev_purity['neg_exact_match_rate']:.1%})."
            ),
        },
        {
            "feature": "neg_mood_error_rate",
            "rationale": (
                "Koine οὐ/μή & ἐάν/ὅταν/ἵνα/οὐ μή subjunctive mood legality "
                "via KoineMorphTagger."
            ),
        },
        {
            "feature": "morph_person_num_match",
            "rationale": (
                "Coptic PPERS/PPERI/VIMP person & number alignment against "
                f"tagged Greek verbs (NT Dev pool ρ={dev_pn_rho:+.4f})."
            ),
        },
        {
            "feature": "min_clause_recall",
            "rationale": (
                "Minimum lexical recall across chunk_unit Coptic clauses; "
                "catches whole-clause omissions "
                f"(NT Dev pool ρ={dev_clause_rho:+.4f})."
            ),
        },
        {
            "feature": "role_match_rate / role_swap_violation",
            "rationale": (
                "Agent/patient grammatical-role alignment via KoineMorphTagger "
                "95.9%-accurate Case tags & IdiomAndValencyTable "
                "(catches subject/object role swaps)."
            ),
        },
        {
            "feature": "quantifier_parity / nprop_count_diff / nprop_subject_nom_ok",
            "rationale": (
                "Quantifier completeness (πᾶς/οὐδείς/πολύς/εἷς) and proper-name "
                "count + Nominative subject integrity."
            ),
        },
    ]

    wave1b_val = _evaluate_wave1b_challenge_suite(verifier, root)

    summary: dict[str, Any] = {
        "schema_version": "1",
        "latency": {
            "total_candidates_scored": total_scored,
            "nt_dev_candidates": dev_n,
            "nt_holdout_candidates": hold_n,
            "thomas_candidates": thom_n,
            "total_seconds": round(total_sec, 3),
            "ms_per_candidate": round(ms_per_cand, 3),
        },
        "gold_nt_dev_purity": gold_dev_purity,
        "adversarial_minimal_pairs": adv_results,
        "wave1b_challenge_validation": wave1b_val,
        "splits": {
            "nt_dev": dev_diag,
            "nt_holdout": hold_diag,
            "poxy_convergent": poxy_diag,
        },
        "recommended_wave3_features": recommended,
    }

    (o_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (o_dir / "report.md").write_text(
        _render_markdown_report(summary),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Wave 2C Bidirectional Semantic Verifier evaluation."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to frozen model-v5 directory.",
    )
    parser.add_argument(
        "--tagger-path",
        type=Path,
        default=None,
        help="Path to trained KoineMorphTagger JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for feature JSONLs and reports.",
    )
    args = parser.parse_args()
    root = require_repo_root(Path.cwd())
    summary = run_semantic_verifier_eval(
        repo_root=root,
        model_dir=args.model_dir,
        tagger_path=args.tagger_path,
        out_dir=args.out_dir,
    )
    adv = summary["adversarial_minimal_pairs"]
    lat = summary["latency"]
    gold = summary["gold_nt_dev_purity"]
    print(
        f"Adversarial minimal pairs: "
        f"composite={adv['composite_passed']}/{adv['total_pairs']} "
        f"({adv['composite_accuracy']:.1%}), "
        f"feature={adv['target_feature_passed']}/{adv['total_pairs']}"
    )
    print(
        f"Latency: {lat['ms_per_candidate']:.2f} ms/candidate "
        f"({lat['total_candidates_scored']} unique candidates in "
        f"{lat['total_seconds']:.2f}s)"
    )
    print(
        f"Gold NT Dev purity: agree_err={gold['mean_tagged_agree_error_rate']:.4f} "
        f"({gold['units_with_agree_flag']}/51), "
        f"neg_exact={gold['neg_exact_match_rate']:.1%}, "
        f"role_swaps={gold['units_with_role_swap_flag']}/51"
    )
    for sp in ("nt_dev", "nt_holdout", "poxy_convergent"):
        d = summary["splits"][sp]
        sem_b = {r["feature"]: r for r in d["semantic_features"]}
        leg_b = {r["feature"]: r for r in d["legacy_comparison"]}
        la_hurt = leg_b["legacy:agree_pen"]["pct_oracle_worse"]
        na_hurt = sem_b["tagged_agree_error_rate"]["pct_oracle_worse"]
        ln_hurt = leg_b["legacy:neg_pen"]["pct_oracle_worse"]
        nn_hurt = sem_b["neg_error_rate"]["pct_oracle_worse"]
        print(
            f"[{sp}] gap={d['gap_pair_count']}: "
            f"agree_pen {la_hurt}% hurt -> tagged_agree {na_hurt}% hurt | "
            f"neg_pen {ln_hurt}% hurt -> neg_err {nn_hurt}% hurt"
        )


if __name__ == "__main__":
    main()
