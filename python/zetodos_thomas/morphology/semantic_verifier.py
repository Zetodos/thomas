# SPDX-License-Identifier: Apache-2.0
"""Sealed runtime bidirectional Coptic<->Greek semantic & morphological verifier.

Built strictly on zero-leakage resources:
- KoineMorphTagger (MorphGNT-train Averaged Structured Perceptron),
- LexicalTranslationModel (clean NT-train + OT alignment),
- CclLexicon (pinned CCL/DDGLC TEI loanword table),
- IdiomAndValencyTable (clean MorphGNT-train valency + bitext idioms),
- chunker.chunk_unit (uniform Coptic clause & phrase chunker).

Computes length-normalized features across 7 orthogonal verification axes
without importing eval or fragments.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from zetodos_thomas.align.lemma_aligner import (
    LexicalTranslationModel,
    _coptic_orth_key,
    extract_coptic_right_context,
)
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.paths import find_repo_root
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.constrained_beam import (
    CONTENT_COPTIC_POS,
    _crel_has_resumptive_obj,
    _is_interjection_ptc,
    _is_sok_het,
    count_spurious_adjacent_word_repeats,
    count_spurious_phrase_repeats,
    is_grammaticalized_prep_noun,
    native_nprop_gloss_kind,
)
from zetodos_thomas.neural.corpus import (
    greekify_coptic,
    normalize_greek_target,
    resolve_morpheme_loan_hint,
)
from zetodos_thomas.reconstruct.chunker import CopticClause, chunk_unit
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)
from zetodos_thomas.schemas.source import UnitKind

# ---------------------------------------------------------------------------
# Normalization & closed-class linguistic constants (Koine & Sahidic grammar)
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR_REL = Path("data/experiments/semantic_verifier")
DEFAULT_TAGGER_REL = Path("data/experiments/greek_tagger/morph_tagger.json")
DEFAULT_MODEL_V5_REL = Path("data/mappings/model-v5")
DEFAULT_IDIOM_V1_REL = Path("data/mappings/model-v1/idiom-valency.json")

_STRIP_PUNCT = ".,;·:!?;()[]«»\"'“”‘’—–-"

# Generic Coptic directional / discourse adverbs often absorbed into Greek verbs
_ABSORBED_COPTIC_ADVS: frozenset[str] = frozenset(
    {"ⲉⲃⲟⲗ", "ⲉϩⲟⲩⲛ", "ⲉϩⲣⲁⲓ", "ⲉⲡⲉⲥⲏⲧ", "ⲟⲛ", "ϭⲉ", "ⲇⲉ", "ⲅⲁⲣ", "ⲟⲩⲛ"}
)

# Closed-class Greek functional / discourse adverbs & copula exempt from target
# hallucination penalty (content tokens are N-, V-, A-, lexical D-).
_FUNCTIONAL_GREEK_ADVS_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "ουκ",
        "ουχ",
        "ουχι",
        "μη",
        "μητι",
        "ουδε",
        "μηδε",
        "ουτε",
        "μητε",
        "ουκετι",
        "μηκετι",
        "ουπω",
        "μηπω",
        "μηποτε",
        "μηπωσ",
        "ουδεποτε",
        "μηδεποτε",
        "ουδαμωσ",
        "μηδαμωσ",
        "γαρ",
        "δε",
        "ουν",
        "μεν",
        "αν",
        "και",
        "αλλα",
        "τοτε",
        "ουτωσ",
        "ουτω",
        "νυν",
        "νυνι",
        "παλιν",
        "εκει",
        "ωδε",
        "αμην",
        "ιδου",
        "ιδε",
        "ωσ",
        "ωσει",
        "καθωσ",
        "πωσ",
        "που",
        "ποτε",
        "οπου",
        "οτε",
        "οθεν",
        "εντευθεν",
        "εκειθεν",
        "ηδη",
        "ετι",
        "μαλλον",
        "μαλιστα",
        "πλην",
        "μονον",
        "ευθυσ",
        "ευθεωσ",
        "αρα",
        "δη",
        "γε",
        "τε",
        "μεντοι",
        "οτι",
        "ινα",
        "εαν",
        "οταν",
        "ει",
    }
)

# Complete Greek negation lemmas (MorphGNT bare keys)
_GREEK_NEG_LEMMAS_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "μη",
        "ουδεισ",
        "μηδεισ",
        "ουδε",
        "μηδε",
        "ουτε",
        "μητε",
        "ουκετι",
        "μηκετι",
        "ουπω",
        "μηπω",
        "μηποτε",
        "μηπωσ",
        "ουδεποτε",
        "μηδεποτε",
        "ουχι",
        "μητι",
        "ουδαμωσ",
        "μηδαμωσ",
        "ουδεπω",
        "μηδεπω",
    }
)

# Complete Greek negation bare surfaces (including all oblique cases of μηδείς/οὐδείς)
_GREEK_NEG_SURFACES_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "ουκ",
        "ουχ",
        "ουχι",
        "μη",
        "μητι",
        "ουδεισ",
        "ουδεμια",
        "ουδεμιασ",
        "ουδεμιαν",
        "ουδεν",
        "ουδενοσ",
        "ουδενι",
        "ουδενα",
        "ουδενεσ",
        "ουδενων",
        "μηδεισ",
        "μηδεμια",
        "μηδεμιασ",
        "μηδεμιαν",
        "μηδεν",
        "μηδενοσ",
        "μηδενι",
        "μηδενα",
        "μηδενεσ",
        "μηδενων",
        "ουδε",
        "ουτε",
        "μηδε",
        "μητε",
        "ουκετι",
        "μηκετι",
        "ουπω",
        "μηπω",
        "μηποτε",
        "μηπωσ",
        "ουδεποτε",
        "μηδεποτε",
        "ουδαμωσ",
        "μηδαμωσ",
        "ουδεπω",
        "μηδεπω",
    }
)

_GREEK_OU_BARE: frozenset[str] = frozenset({"ου", "ουκ", "ουχ", "ουχι"})
_GREEK_ME_BARE: frozenset[str] = frozenset({"μη"})

# Fused negative aorist forms (`ANEGAOR + PPERS`) occasionally mistagged as PPERS
_FUSED_ANEGAOR_PPERS: frozenset[str] = frozenset(
    {"ⲙⲉⲓ", "ⲙⲉⲕ", "ⲙⲉⲣⲉ", "ⲙⲉϥ", "ⲙⲉⲥ", "ⲙⲉⲛ", "ⲙⲉⲧⲉⲧⲛ", "ⲙⲉⲩ"}
)

# Coptic pronoun lemma -> (person, number)
_COPTIC_PRON_PN: dict[str, tuple[str, str]] = {
    "ⲁⲛⲟⲕ": ("1", "S"),
    "ϯ": ("1", "S"),
    "ⲓ": ("1", "S"),
    "ⲛⲧⲟⲕ": ("2", "S"),
    "ⲛⲧⲟ": ("2", "S"),
    "ⲕ": ("2", "S"),
    "ⲅ": ("2", "S"),
    "ⲧⲉ": ("2", "S"),
    "ⲣ": ("2", "S"),
    "ⲛⲧⲟϥ": ("3", "S"),
    "ⲛⲧⲟⲥ": ("3", "S"),
    "ϥ": ("3", "S"),
    "ⲥ": ("3", "S"),
    "ⲁⲛⲟⲛ": ("1", "P"),
    "ⲧⲛ": ("1", "P"),
    "ⲛ": ("1", "P"),
    "ⲛⲧⲱⲧⲛ": ("2", "P"),
    "ⲧⲉⲧⲛ": ("2", "P"),
    "ⲛⲧⲟⲟⲩ": ("3", "P"),
    "ⲥⲉ": ("3", "P"),
    "ⲩ": ("3", "P"),
    "ⲟⲩ": ("3", "P"),
}

# Quantifier families (Sahidic <-> Koine bare lemmas)
_QUANT_FAMILIES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "all": (
        frozenset({"ⲧⲏⲣ", "ⲛⲓⲙ"}),
        frozenset({"πασ", "απασ", "ολοσ", "εκαστοσ"}),
    ),
    "any": (
        frozenset({"ⲗⲁⲁⲩ", "ϩⲟⲓⲛⲉ"}),
        frozenset({"τισ", "ουδεισ", "μηδεισ", "ενιοι"}),
    ),
    "many": (
        frozenset({"ϩⲁϩ", "ⲛⲁϣⲱ"}),
        frozenset({"πολυσ", "πλειων", "πλειστοσ", "πληθοσ", "περισσοσ"}),
    ),
    "one": (
        frozenset({"ⲟⲩⲁ", "ⲟⲩⲉⲓ", "ⲟⲩⲱⲧ"}),
        frozenset({"εισ", "μονοσ", "μονογενησ"}),
    ),
}

# Preposition case legality tables (Koine MorphGNT-invariant)
_STRICT_PREP_CASES: dict[str, frozenset[str]] = {
    "εκ": frozenset({"G"}),
    "εξ": frozenset({"G"}),
    "απο": frozenset({"G"}),
    "απ’": frozenset({"G"}),
    "αφ’": frozenset({"G"}),
    "προ": frozenset({"G"}),
    "αντι": frozenset({"G"}),
    "αντ’": frozenset({"G"}),
    "ανθ’": frozenset({"G"}),
    "χωρισ": frozenset({"G"}),
    "ανευ": frozenset({"G"}),
    "ενωπιον": frozenset({"G"}),
    "εμπροσθεν": frozenset({"G"}),
    "οπισω": frozenset({"G"}),
    "μεχρι": frozenset({"G"}),
    "αχρι": frozenset({"G"}),
    "εωσ": frozenset({"G"}),
    "πλην": frozenset({"G"}),
    "ενεκεν": frozenset({"G"}),
    "ενεκα": frozenset({"G"}),
    "εξω": frozenset({"G"}),
    "εσω": frozenset({"G"}),
    "εγγυσ": frozenset({"G"}),
    "περαν": frozenset({"G"}),
    "μεταξυ": frozenset({"G"}),
    "κατεναντι": frozenset({"G"}),
    "κατενωπιον": frozenset({"G"}),
    "εν": frozenset({"D"}),
    "συν": frozenset({"D"}),
    "εισ": frozenset({"A"}),
    "ανα": frozenset({"A"}),
    # Multi-case prepositions (never Dative for Gen/Acc group, never Nominative!)
    "δια": frozenset({"G", "A"}),
    "δι’": frozenset({"G", "A"}),
    "κατα": frozenset({"G", "A"}),
    "κατ’": frozenset({"G", "A"}),
    "καθ’": frozenset({"G", "A"}),
    "μετα": frozenset({"G", "A"}),
    "μετ’": frozenset({"G", "A"}),
    "μεθ’": frozenset({"G", "A"}),
    "περι": frozenset({"G", "A"}),
    "υπερ": frozenset({"G", "A"}),
    "υπο": frozenset({"G", "A"}),
    "υπ’": frozenset({"G", "A"}),
    "υφ’": frozenset({"G", "A"}),
    "επι": frozenset({"G", "D", "A"}),
    "επ’": frozenset({"G", "D", "A"}),
    "εφ’": frozenset({"G", "D", "A"}),
    "παρα": frozenset({"G", "D", "A"}),
    "παρ’": frozenset({"G", "D", "A"}),
    "προσ": frozenset({"G", "D", "A"}),
}

# Indeclinable Koine biblical proper nouns & numerals (exempt from case checks)
_INDECLINABLE_BARE: frozenset[str] = frozenset(
    {
        "δυο",
        "πεντε",
        "εξ",
        "επτα",
        "οκτω",
        "εννεα",
        "δεκα",
        "δωδεκα",
        "εκατον",
        "τριακοντα",
        "τεσσαρακοντα",
        "πεντηκοντα",
        "εξηκοντα",
        "εβδομηκοντα",
        "ογδοηκοντα",
        "ενενηκοντα",
        "αδαμ",
        "αβρααμ",
        "ισραηλ",
        "ιερουσαλημ",
        "δαυιδ",
        "δαβιδ",
        "μωυσησ",
        "ισαακ",
        "ιακωβ",
        "ιωσηφ",
        "μαριαμ",
        "καπερναουμ",
        "βηθλεεμ",
        "ναζαρεθ",
        "ναζαρετ",
        "ααρων",
        "νωε",
        "λωτ",
        "ιων",
        "σιων",
        "γαβριηλ",
        "μιχαηλ",
        "σαμουηλ",
        "δανιηλ",
        "ιεζεκιηλ",
        "ελισαβετ",
        "συχαρ",
        "σινα",
        "κανα",
        "ραββι",
        "αμην",
        "πασχα",
        "μαννα",
    }
)

# Common-gender (M or F) Koine nouns attested with both masculine & feminine articles
_COMMON_GENDER_BARE: frozenset[str] = frozenset(
    {
        "βουσ",
        "ανθρωποσ",
        "παισ",
        "θεοσ",
        "κυων",
        "λιθοσ",
        "σταμνοσ",
        "ονοσ",
        "λιμοσ",
        "βατοσ",
        "ερημοσ",
        "παρθενοσ",
        "οδοσ",
        "δοκοσ",
        "αμπελοσ",
        "νησοσ",
        "βιβλοσ",
        "ραβδοσ",
    }
)

# Collective singular nouns allowing 3pl verbs in Koine (constructio ad sensum)
_COLLECTIVE_NOUNS_BARE: frozenset[str] = frozenset(
    {
        "οχλοσ",
        "λαοσ",
        "πληθοσ",
        "στρατια",
        "οικοσ",
        "γενεα",
        "πολισ",
        "εκκλησια",
        "εθνοσ",
        "κοσμοσ",
        "συνεδριον",
        "πασ",
        "πολυσ",
        "εκαστοσ",
        "τισ",
    }
)

_COPULA_LEMMAS_BARE: frozenset[str] = frozenset(
    {"ειμι", "γινομαι", "υπαρχω", "φαινομαι", "δοκεω", "καλεω", "λεγω"}
)

_POSTPOSITIVES_BARE: frozenset[str] = frozenset(
    {"δε", "δ’", "γαρ", "ουν", "μεν", "μεντοι", "αρα", "τε", "γε", "αν"}
)

_CLAUSE_BREAKS_BARE: frozenset[str] = frozenset(
    {
        "οτι",
        "ινα",
        "εαν",
        "καν",
        "οταν",
        "ει",
        "αλλα",
        "αλλ’",
        "ωστε",
        "οτε",
        "οπου",
        "επει",
        "επειδη",
        "διοτι",
        "καθωσ",
        "ωσ",
        "μηποτε",
        "μηπωσ",
        "οπωσ",
        "εωσ",
        "ειτε",
        "διο",
        "πλην",
        "οσ",
        "οστισ",
        "οσοσ",
        "και",
        "η",
        "ουδε",
        "μηδε",
        "ουτε",
        "μητε",
    }
)

_SPEECH_INTRO_BARE: frozenset[str] = frozenset(
    {"λεγω", "ειπον", "λαλεω", "αποκρινομαι", "ερωταω", "φημι", "κραζω"}
)

_PRED_ADJ_CHECK_BARE: frozenset[str] = frozenset(
    {
        "μακαριοσ",
        "ταλαιπωροσ",
        "ομοιοσ",
        "φανεροσ",
        "κρυπτοσ",
        "αξιοσ",
        "καλοσ",
        "αγαθοσ",
        "κακοσ",
        "πονηροσ",
        "δικαιοσ",
        "πιστοσ",
        "μεγασ",
        "μικροσ",
        "πληρησ",
        "κενοσ",
        "πτωχοσ",
        "πλουσιοσ",
        "τυφλοσ",
        "νεκροσ",
        "ζων",
        "μεστοσ",
        "ετοιμοσ",
        "καθαροσ",
        "αγιοσ",
        "σοφοσ",
        "μωροσ",
        "δυνατοσ",
        "αδυνατοσ",
        "πρωτοσ",
        "εσχατοσ",
        "μονοσ",
    }
)

_ADVERBIAL_TIME_NOUNS_BARE: frozenset[str] = frozenset(
    {"νυξ", "ημερα", "ωρα", "καιροσ", "χρονοσ", "ετοσ", "μην", "σαββατον", "οδον"}
)

# Polysemous active/middle-alternating or ditransitive verbs whose active voice
# legitimately takes a direct Accusative object even if middle/IO prefers G/D.
_ACTIVE_ACC_ALLOWED_VERBS_BARE: frozenset[str] = frozenset(
    {
        "απεχω",
        "πιστευω",
        "απαγγελλω",
        "υποτασσω",
        "πιμπλημι",
        "εξεστιν",
        "εξεστι",
        "υπαρχω",
    }
)

_FINITE_MOODS: frozenset[str] = frozenset({"I", "S", "D", "O"})

_NOM_ARTICLE_FORMS: frozenset[str] = frozenset({"ὁ", "ἡ", "οἱ", "αἱ"})
_OBL_ARTICLE_FORMS: frozenset[str] = frozenset(
    {"τοῦ", "τῆς", "τῷ", "τῇ", "τόν", "τήν", "τῶν", "τοῖς", "ταῖς", "τούς", "τάς"}
)


def _norm_coptic_key(text: str) -> str:
    return normalize_coptic(text).replace("\u2cff", "")


def _bare_greek(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn" and ch.isalpha())
        .lower()
        .replace("ς", "σ")
    )


def _bare_greek_keep_apos(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(
            ch
            for ch in nfd
            if unicodedata.category(ch) != "Mn" and (ch.isalpha() or ch in {"’", "'"})
        )
        .lower()
        .replace("ς", "σ")
        .replace("'", "’")
    )


def _norm_acute(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word).replace("\u0300", "\u0301")
    return unicodedata.normalize("NFC", nfd)


def _itacism_greek(word: str) -> str:
    b = _bare_greek(word)
    return (
        b.replace("αι", "ε")
        .replace("ει", "ι")
        .replace("οι", "ι")
        .replace("η", "ι")
        .replace("υ", "ι")
        .replace("ω", "ο")
        .replace("φ", "π")
        .replace("θ", "τ")
        .replace("χ", "κ")
    )


def _has_circumflex(word: str) -> bool:
    return "\u0342" in unicodedata.normalize("NFD", word)


def _split_greek_words(text: str) -> list[str]:
    clean = normalize_greek_target(text)
    if not clean:
        return []
    out: list[str] = []
    for raw in clean.split():
        s = raw.strip(_STRIP_PUNCT)
        # Preserve trailing elision apostrophe on Greek particles (δ’, ἀπ’, ἀλλ’)
        if raw.endswith(("’", "'")) and s and not s.endswith("’"):
            s = s + "’"
        if s and any(ch.isalpha() for ch in s):
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Axis 2: Clean Coptic Negation Extractor (Fixing Horner `ⲛⲛⲉ+noun` ANEGOPT)
# ---------------------------------------------------------------------------


def _is_genuine_anegopt(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True iff ``morphemes[idx]`` (``ANEGOPT``) is a genuine negation.

    Fixes the Horner ``PREP ⲛ + ART ⲛⲉ`` / ``PREP ⲛ + PPOS ⲛⲉϥ/ⲛⲉⲩ`` false
    positive (e.g. ``ⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ`` -> ``ἔμπροσθεν τῶν ἀνθρώπων``,
    ``ⲛⲛⲉ ⲩ ⲛⲟⲃⲉ`` -> ``τάς ἁμαρτίας αὐτῶν``) where ``ANEGOPT`` (``ⲛⲛⲉ``)
    appears before a nominal phrase with no verbal predicate or directly
    following a noun/verb/adverb expecting ``PREP ⲛ + ART ⲛⲉ``.
    """
    m = morphemes[idx]
    n = len(morphemes)
    if idx + 1 >= n:
        return False

    m_norm = _norm_coptic_key(m.norm)
    prev = morphemes[idx - 1] if idx > 0 else None
    prev_pos = prev.pos if prev is not None else ""
    prev_lem = _norm_coptic_key(prev.lemma or prev.norm) if prev is not None else ""
    nxt = morphemes[idx + 1]
    nxt_pos = nxt.pos
    nxt_lem = _norm_coptic_key(nxt.lemma or nxt.norm)
    nxt_norm = _norm_coptic_key(nxt.norm)

    # 1. Mis-split `CFOC ⲉ + ⲛⲛ + ⲁ + V` (`ⲉ-ⲛ-ⲛⲁ-V` future) or `N + ⲛⲛ + ...`
    if m_norm == "ⲛⲛ":
        if nxt_norm == "ⲁ" and prev_pos in {"CFOC", "CCIRC", "CREL"}:
            return False
        if prev_pos in {"N", "NPROP", "V"}:
            return False

    # 2. Check whether this ANEGOPT is immediately preceded by a clause introducer
    after_clause_intro = (
        prev is None
        or prev_pos in {"PUNCT", "CONJ", "CREL", "CCIRC"}
        or prev_lem in {"ϫⲉ", "ϫⲉⲕⲁⲥ", "ϫⲉⲕⲁⲁⲥ", "ϩⲓⲛⲁ", "ⲙⲏⲡⲱⲥ", "ⲁⲩⲱ", "ⲁⲗⲗⲁ", "ⲟⲩⲇⲉ"}
    )

    # 3. Direct Horner `PREP ⲛ + ART ⲛⲉ + N/NPROP` with NO intervening PPERS:
    #    e.g., `ⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ`, `ϭⲟⲙ ⲛⲛⲉ ϣⲏⲣⲉ`, `ϩⲁⲣⲟ ⲟⲩ ⲛⲛⲉ ⲧ ⲟⲩⲉⲣⲏⲧⲉ`
    if nxt_pos in {"N", "NPROP", "ART", "PPOS"}:
        # Indefinite quantifier subject `ⲗⲁⲁⲩ`/`ⲟⲩⲁ` after `ϫⲉ`/`ϫⲉⲕⲁⲥ` IS valid
        is_indef_subj = nxt_lem in {"ⲗⲁⲁⲩ", "ⲟⲩⲁ"} and after_clause_intro
        if not is_indef_subj:
            if prev_pos in {"N", "NPROP", "ADV", "V", "PREP", "PPERO"}:
                return False
            # Without a clause introducer, require a verb directly after the NP
            if not after_clause_intro:
                return False

    # 4. Direct Horner `PREP ⲛ + PPOS ⲛⲉϥ/ⲛⲉⲩ/ⲛⲉⲕ/... + N` (mis-split into
    #    `ANEGOPT ⲛⲛⲉ + PPERS ⲩ/ϥ/ⲕ/ⲥ/ⲛ/ⲧⲉⲧⲛ + N`): no following verb in clause
    if nxt_pos == "PPERS" and idx + 2 < n:
        m2 = morphemes[idx + 2]
        if m2.pos in {"N", "NPROP", "ART"} and not after_clause_intro:
            # Check if a verb follows m2 within 2 morphemes (rare object-before-verb)
            has_v_after = any(
                morphemes[k].pos in {"V", "VSTAT", "VIMP", "ACAUS"}
                for k in range(idx + 3, min(n, idx + 5))
            )
            if not has_v_after:
                return False

    # 5. Require a genuine verbal predicate within the clause window!
    #    (Genuine ANEGOPT is ALWAYS a verbal conjugation prefix.)
    win_end = min(n, idx + (10 if after_clause_intro else 6))
    has_verb = False
    for k in range(idx + 1, win_end):
        pk = morphemes[k].pos
        # Handle fused Horner `ⲛϯ` (`PPERS` norm ending in `ϯ` after `ϫⲉⲕⲁⲥ ⲛⲛⲉ`)
        if pk == "PPERS" and after_clause_intro:
            kn = _norm_coptic_key(morphemes[k].norm)
            if len(kn) >= 2 and kn.endswith("ϯ"):
                has_verb = True
                break
        if pk in {"V", "VSTAT", "VIMP", "ACAUS", "EXIST"}:
            has_verb = True
            break
        if pk in {"PUNCT", "CONJ", "COP", "APST", "ANEGPST", "ANEGAOR", "VBD"}:
            break
        if pk == "PPERS" and k > idx + 1:
            break

    if not has_verb:
        return False

    # 6. `N/V/NPROP + ⲛⲛⲉ + PPERS(ⲧⲉⲧⲛ/ϥ/ⲩ/...) + V` where `ⲛⲛⲉ` is actually
    #    `PREP ⲛ + ART ⲛ + CREL ⲉⲧ + PPERS` ("those which you hear") or
    #    `PREP ⲛ + PPOS ⲛⲉϥ + N` (noun mistagged as V): if immediately preceded
    #    by a transitive V/N/NPROP taking an oblique complement and NOT preceded
    #    by a clause introducer/conjunction, check that `nxt` isn't a relative
    #    `ⲧⲉⲧⲛ`/`ϯ`/`ⲛ` following a noun/verb object slot!
    if (
        not after_clause_intro
        and prev_pos in {"N", "NPROP", "V"}
        and nxt_pos == "PPERS"
        and nxt_norm in {"ⲧⲉⲧⲛ", "ϯ", "ⲛ"}
    ):
        return False

    return True


def extract_clean_coptic_negation_events(
    morphemes: Sequence[CopticMorpheme],
) -> list[tuple[int, int, str]]:
    """Return ``(m_idx, m.seq, kind)`` for distinct genuine Coptic negations.

    Improvements over legacy ``extract_coptic_negation_events``:
    - Eliminates Horner ``ANEGOPT`` (``ⲛⲛⲉ``) false positives when ``ⲛⲛⲉ`` is a
      mis-segmented ``PREP ⲛ + ART ⲛⲉ`` or ``PREP ⲛ + PPOS ⲛⲉϥ/ⲛⲉⲩ`` before a
      noun phrase (e.g. ``matthew.10.32/33`` ``ⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ``).
    - Recognizes Sahidic interrogative/prohibitive loan ``ⲙⲏ`` / ``ⲙⲏⲧⲓ`` and
      fused negative aorist ``ANEGAOR+PPERS`` forms (``ⲙⲉⲩ``/``ⲙⲉϥ``/...) when
      mistagged as ``PPERS`` immediately before a verb.
    """
    events: list[tuple[int, int, str]] = []
    last_neg_conj_idx = -100
    last_neg_coord_idx = -100
    last_an_idx = -100
    last_me_idx = -100
    n = len(morphemes)

    for idx, m in enumerate(morphemes):
        if m.pos == "PUNCT":
            last_neg_conj_idx = -100
            last_neg_coord_idx = -100
            last_an_idx = -100
            last_me_idx = -100
            continue

        lem = _norm_coptic_key(m.lemma or m.norm)
        norm = _norm_coptic_key(m.norm)

        if m.pos in {"ANEGAOR", "ANEGPST"}:
            if m.pos == "ANEGPST" and idx - last_an_idx == 1:
                continue
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "indic"))
        elif m.pos == "ANEGOPT":
            if not _is_genuine_anegopt(morphemes, idx):
                continue
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "prohib"))
        elif m.pos == "ANEGJUS":
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "prohib"))
        elif m.pos == "PPERS" and norm in _FUSED_ANEGAOR_PPERS:
            if idx + 1 < n and morphemes[idx + 1].pos in {"V", "VSTAT", "VIMP"}:
                last_neg_conj_idx = idx
                if idx - last_neg_coord_idx <= 2:
                    continue
                events.append((idx, m.seq, "indic"))
        elif (
            m.pos == "EXIST"
            and lem
            in {
                "ⲙⲛ",
                "ⲙⲙⲛ",
                "ⲙⲛⲧⲉ",
                "ⲙⲛⲧⲁ",
                "ⲙⲙⲛⲧⲉ",
                "ⲙⲙⲛⲧⲁ",
            }
        ) or (m.pos == "PTC" and lem in {"ⲙⲙⲛ", "ⲙⲛⲧⲉ", "ⲙⲛⲧⲁ", "ⲙⲙⲛⲧⲉ", "ⲙⲙⲛⲧⲁ"}):
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "indic"))
        elif m.pos == "NEG":
            if lem == "ⲛ":
                continue
            if lem == "ⲁⲛ":
                last_an_idx = idx
                if (
                    idx - last_neg_conj_idx <= 6
                    or idx - last_neg_coord_idx <= 5
                    or idx - last_me_idx <= 6
                ):
                    continue
            kind = "prohib" if lem in {"ⲙⲡⲣ", "ⲧⲙ"} else "indic"
            events.append((idx, m.seq, kind))
        elif m.pos == "CONJ" and lem in {"ⲟⲩⲇⲉ", "ⲟⲩⲧⲉ", "ⲙⲏⲇⲉ", "ⲙⲏⲧⲉ"}:
            kind = "prohib" if lem in {"ⲙⲏⲇⲉ", "ⲙⲏⲧⲉ"} else "indic"
            events.append((idx, m.seq, kind))
            last_neg_coord_idx = idx
        elif m.pos == "CONJ" and lem in {"ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏ"}:
            events.append((idx, m.seq, "prohib"))
            last_neg_conj_idx = idx
        elif lem in {"ⲙⲏⲡⲱⲥ", "ⲙⲏⲡⲟⲧⲉ"}:
            events.append((idx, m.seq, "prohib"))
            last_neg_conj_idx = idx
        elif m.pos in {"CONJ", "PTC"} and lem in {"ⲙⲏ", "ⲙⲏⲧⲓ"}:
            events.append((idx, m.seq, "prohib"))
            last_me_idx = idx
            last_neg_conj_idx = idx

    return events


# ---------------------------------------------------------------------------
# Report & violation dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaggedAgreementViolation:
    """One contextual-tagger-backed Koine morphological agreement violation."""

    kind: str
    index: int
    target_index: int
    detail: str


@dataclass(slots=True)
class SemanticVerificationReport:
    """Full 7-axis verification output for one ``(morphemes, greek_text)`` pair."""

    # Axis 1: Bidirectional Lexical Grounding
    src_lex_recall: float = 1.0
    tgt_lex_precision: float = 1.0
    bidir_lex_f1: float = 1.0
    min_clause_recall: float = 1.0
    dropped_clause_count: int = 0
    dropped_clause_rate: float = 0.0

    # Axis 2: Fixed Polarity & Koine Mood Legality
    neg_missing_rate: float = 0.0
    neg_extra_rate: float = 0.0
    neg_error_rate: float = 0.0
    neg_exact_match: float = 1.0
    neg_mood_error_rate: float = 0.0

    # Axis 3: Morphological Feature Alignment
    morph_person_num_match: float = 1.0
    morph_mood_tense_match: float = 1.0
    morph_vimp_match: float = 1.0

    # Axis 4: Quantifier & Proper-Name Entity Parity
    quantifier_parity: float = 1.0
    nprop_count_diff: float = 0.0
    nprop_subject_nom_ok: float = 1.0

    # Axis 5: Agent / Patient Role Consistency
    role_match_rate: float = 1.0
    role_swap_violation: float = 0.0

    # Axis 6: Contextual-Tagger-Backed Expanded Monolingual Agreement Critic
    tagged_agree_error_rate: float = 0.0

    # Axis 7: Structural Completeness & Anti-Degeneracy
    content_len_ratio_err: float = 0.0
    repetition_error_rate: float = 0.0

    # Unified length-normalized composite semantic faithfulness score
    composite_semantic_score: float = 1.0

    # Diagnostics (non-feature metadata for inspection/testing)
    word_count: int = 0
    coptic_neg_count: int = 0
    greek_neg_count: int = 0
    agree_violations: list[TaggedAgreementViolation] = field(default_factory=list)
    mood_violations: list[str] = field(default_factory=list)
    role_diagnostics: list[str] = field(default_factory=list)
    clause_recalls: list[float] = field(default_factory=list)
    ungrounded_greek_lemmas: list[str] = field(default_factory=list)
    tagged_tokens: list[tuple[str, str, str]] = field(default_factory=list)

    def to_features(self) -> dict[str, float]:
        """Return compact numeric feature dictionary for reranking & analysis."""
        return {
            "src_lex_recall": round(self.src_lex_recall, 4),
            "tgt_lex_precision": round(self.tgt_lex_precision, 4),
            "bidir_lex_f1": round(self.bidir_lex_f1, 4),
            "min_clause_recall": round(self.min_clause_recall, 4),
            "dropped_clause_count": float(self.dropped_clause_count),
            "dropped_clause_rate": round(self.dropped_clause_rate, 4),
            "neg_missing_rate": round(self.neg_missing_rate, 4),
            "neg_extra_rate": round(self.neg_extra_rate, 4),
            "neg_error_rate": round(self.neg_error_rate, 4),
            "neg_exact_match": round(self.neg_exact_match, 4),
            "neg_mood_error_rate": round(self.neg_mood_error_rate, 4),
            "morph_person_num_match": round(self.morph_person_num_match, 4),
            "morph_mood_tense_match": round(self.morph_mood_tense_match, 4),
            "morph_vimp_match": round(self.morph_vimp_match, 4),
            "quantifier_parity": round(self.quantifier_parity, 4),
            "nprop_count_diff": round(self.nprop_count_diff, 4),
            "nprop_subject_nom_ok": round(self.nprop_subject_nom_ok, 4),
            "role_match_rate": round(self.role_match_rate, 4),
            "role_swap_violation": round(self.role_swap_violation, 4),
            "tagged_agree_error_rate": round(self.tagged_agree_error_rate, 4),
            "content_len_ratio_err": round(self.content_len_ratio_err, 4),
            "repetition_error_rate": round(self.repetition_error_rate, 4),
            "composite_semantic_score": round(self.composite_semantic_score, 4),
        }


# ---------------------------------------------------------------------------
# Bidirectional Semantic & Morphological Verifier
# ---------------------------------------------------------------------------


def _clean_native_gloss_hints(
    raw_hints: Mapping[str, str] | None,
) -> dict[str, str]:
    """Filter malformed or noisy keys from ``native-gloss-hints.json``."""
    if not raw_hints:
        return {}
    cleaned: dict[str, str] = {}
    for k, v in raw_hints.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if not ks or not vs or "··" in ks:
            continue
        valid_parts = [
            p.strip() for p in vs.split("||") if len(_bare_greek(p.strip())) >= 2
        ]
        if not valid_parts:
            continue
        cleaned[ks] = "||".join(valid_parts)
    return cleaned


def _split_coptic_clauses(
    morphemes: Sequence[CopticMorpheme],
) -> list[CopticClause]:
    """Split a morpheme stream into clauses via ``chunker.chunk_unit``."""
    if not morphemes:
        return []
    reindexed: list[CopticMorpheme] = []
    for i, m in enumerate(morphemes):
        reindexed.append(
            m.model_copy(
                update={
                    "seq": i,
                    "unit_id": m.unit_id or "verify.0",
                    "orig": m.orig or m.norm,
                }
            )
        )
    txt = " ".join(m.norm for m in reindexed)
    unit = CopticUnit(
        unit_id=reindexed[0].unit_id,
        source_id="semantic-verifier",
        book="verify",
        chapter=1,
        verse=1,
        kind=UnitKind.VERSE,
        original_text=txt,
        normalized_text=txt,
        morphemes=reindexed,
    )
    return chunk_unit(unit)


def _is_horner_split_jesus(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Detect Horner nomen sacrum split into adjacent PPERS+PPERS/PPERO."""
    if idx + 1 >= len(morphemes):
        return False
    m0 = morphemes[idx]
    m1 = morphemes[idx + 1]
    return (
        m0.pos == "PPERS"
        and m1.pos in {"PPERS", "PPERO"}
        and m0.group_seq == m1.group_seq
        and _norm_coptic_key(m0.norm) == "ⲓ"
        and _norm_coptic_key(m1.norm) == "ⲥ"
    )


def _kuhn_position_bipartite(
    n_left: int,
    n_right: int,
    adj: Sequence[Sequence[int]],
) -> tuple[list[int], list[int]]:
    """Position-aware exact maximum bipartite matching (greedy closest + Kuhn)."""
    if n_left == 0 or n_right == 0:
        return [-1] * n_left, [-1] * n_right

    match_left = [-1] * n_left
    match_right = [-1] * n_right

    # Pass 1: closest-position edges first so repeated lemmas align monotonically
    cand_edges: list[tuple[float, int, int]] = []
    for u, nbrs in enumerate(adj):
        u_f = (u + 0.5) / n_left
        for v in nbrs:
            cand_edges.append((abs(u_f - (v + 0.5) / n_right), u, v))
    cand_edges.sort(key=lambda item: item[0])
    for _d, u, v in cand_edges:
        if match_left[u] == -1 and match_right[v] == -1:
            match_left[u] = v
            match_right[v] = u

    # Pass 2: Kuhn augmenting paths for maximum cardinality
    def _dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _dfs(match_right[v], visited):
                match_right[v] = u
                match_left[u] = v
                return True
        return False

    for u in range(n_left):
        if match_left[u] == -1 and adj[u]:
            _dfs(u, [False] * n_right)

    return match_left, match_right


class BidirectionalSemanticVerifier:
    """Zero-leakage bidirectional Coptic<->Greek semantic & grammatical verifier."""

    def __init__(
        self,
        *,
        tagger: KoineMorphTagger,
        lexical_model: LexicalTranslationModel | None = None,
        ccl_lexicon: CclLexicon | None = None,
        idiom_table: IdiomAndValencyTable | None = None,
        native_gloss_hints: Mapping[str, str] | None = None,
        top_k_lex: int = 8,
    ) -> None:
        self.tagger = tagger
        self.lexical_model = lexical_model
        self.ccl_lexicon = ccl_lexicon
        self.idiom_table = idiom_table
        self.native_gloss_hints = _clean_native_gloss_hints(native_gloss_hints)
        self.top_k_lex = top_k_lex

        # Precompute 3-termination adjectives (lemmas with attested distinct -α/-η
        # feminine NSF forms in MorphGNT-train) to catch masculine -ος used with
        # feminine nouns (`μακάριος ἡ κοιλία`, `ἡ βασιλεία ὅμοιος`) while keeping
        # genuine 2-termination adjectives (`ζωή αἰώνιος`) 100% clean.
        fem_distinct: set[str] = set()
        attested_fem_adj_surfs: set[str] = set()
        surf_map = getattr(tagger.inflector, "_surface_analyses", {})
        for surf, entries in surf_map.items():
            s_bare = _bare_greek(surf)
            for lem, sig, _lp in entries:
                if not sig.startswith("A-:"):
                    continue
                slots = sig[3:]
                if len(slots) >= 7 and slots[4] == "N" and slots[5] == "S":
                    if slots[6] == "F":
                        attested_fem_adj_surfs.add(s_bare)
                        if s_bare.endswith(("α", "η")):
                            fem_distinct.add(_bare_greek(lem))
        self._lemmas_with_distinct_fem_adj: frozenset[str] = frozenset(fem_distinct)
        self._attested_fem_adj_surfs: frozenset[str] = frozenset(attested_fem_adj_surfs)

        # Precompute high-confidence oblique-only verb valency table from
        # IdiomAndValencyTable (strictly MorphGNT-train derived).
        self._verb_cases: dict[str, str] = {}
        if idiom_table is not None:
            for v_lem, v_case in idiom_table.verb_cases.items():
                vb = _bare_greek(v_lem)
                if vb and v_case in {"G", "D", "A"}:
                    self._verb_cases[vb] = v_case

        # Optional caches for fast repeated candidate evaluation on the same chunk
        self._tag_cache: dict[
            tuple[str, ...], list[tuple[str, GreekMorphFeatures]]
        ] = {}
        self._coptic_cache: dict[
            tuple[tuple[int, int, str, str, str, str | None, str | None], ...],
            tuple[
                list[CopticClause],
                list[tuple[int, int, str, set[str]]],
                Counter[str],
                set[str],
                dict[int, set[str]],
                list[tuple[int, int, str]],
            ],
        ] = {}

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        tagger_path: Path | None = None,
        idiom_path: Path | None = None,
        repo_root: Path | None = None,
    ) -> BidirectionalSemanticVerifier:
        """Load verifier from frozen zero-leakage model artifacts."""
        root = repo_root if repo_root is not None else find_repo_root(model_dir)
        if tagger_path is not None:
            tagger = (
                KoineMorphTagger.load_shards(tagger_path)
                if tagger_path.is_dir()
                else KoineMorphTagger.load_json(tagger_path)
            )
        elif (model_dir / "morph-tagger-meta.json.gz").is_file():
            tagger = KoineMorphTagger.load_shards(model_dir)
        else:
            tagger = KoineMorphTagger.load_json(root / DEFAULT_TAGGER_REL)

        lex_model: LexicalTranslationModel | None = None
        if any(model_dir.glob("lemma-align-*.json")):
            lex_model = LexicalTranslationModel.load_shards(model_dir)

        ccl_path = model_dir / "ccl-loanwords.json"
        ccl_lexicon = CclLexicon.load_json(ccl_path) if ccl_path.is_file() else None

        resolved_idiom = idiom_path
        if resolved_idiom is None:
            cand_local = model_dir / "idiom-valency.json"
            if cand_local.is_file():
                resolved_idiom = cand_local
            else:
                v1_idiom = root / DEFAULT_IDIOM_V1_REL
                if v1_idiom.is_file():
                    resolved_idiom = v1_idiom
        idiom_table = (
            IdiomAndValencyTable.load_json(resolved_idiom)
            if resolved_idiom is not None and resolved_idiom.is_file()
            else None
        )

        gloss_path = model_dir / "native-gloss-hints.json"
        native_gloss: dict[str, str] | None = None
        if gloss_path.is_file():
            raw_gh = json.loads(gloss_path.read_text(encoding="utf-8"))
            if isinstance(raw_gh, dict):
                native_gloss = {str(k): str(v) for k, v in raw_gh.items()}

        return cls(
            tagger=tagger,
            lexical_model=lex_model,
            ccl_lexicon=ccl_lexicon,
            idiom_table=idiom_table,
            native_gloss_hints=native_gloss,
        )

    def tag_words(self, words: Sequence[str]) -> list[tuple[str, GreekMorphFeatures]]:
        """Tag a sequence of Greek words using ``KoineMorphTagger`` (cached)."""
        if not words:
            return []
        key = tuple(words)
        hit = self._tag_cache.get(key)
        if hit is not None:
            return hit
        res = self.tagger.tag_sentence(words)
        if len(self._tag_cache) > 16384:
            self._tag_cache.clear()
        self._tag_cache[key] = res
        return res

    # -----------------------------------------------------------------------
    # Lexical candidate builder (shared across Axes 1, 4, 5)
    # -----------------------------------------------------------------------

    def _morpheme_greek_candidates(
        self,
        morphemes: Sequence[CopticMorpheme],
        idx: int,
    ) -> set[str]:
        """Build cleaned candidate bare Greek lemmas for ``morphemes[idx]``."""
        m = morphemes[idx]
        norm_s = _norm_coptic_key(m.norm)
        lem_s = _norm_coptic_key(m.lemma)
        key_lem = lem_s or norm_s
        if not key_lem:
            return set()

        cands: set[str] = set()

        # 1. CCL/DDGLC loanword resolution
        if self.ccl_lexicon is not None:
            gh = resolve_morpheme_loan_hint(m, self.ccl_lexicon)
            if gh:
                cands.add(_bare_greek(gh))
            if m.lang == "Greek" or m.pos == "NPROP" or len(key_lem) >= 4:
                for entry in self.ccl_lexicon.resolve(
                    norm=norm_s or key_lem,
                    lemma=key_lem,
                    pos=m.pos,
                    lang=m.lang,
                )[:3]:
                    cands.add(_bare_greek(entry.greek_lemma))

        # 2. LexicalTranslationModel top-K (multi-sense + right context)
        if self.lexical_model is not None:
            r_ctx = extract_coptic_right_context(morphemes, idx)
            hits = self.lexical_model.lookup(
                coptic_lemma=key_lem,
                coptic_pos=m.pos,
                coptic_norm=norm_s,
                lang=m.lang,
                ccl_lexicon=self.ccl_lexicon,
                right_ctx=r_ctx,
            )
            for lc in hits[: self.top_k_lex]:
                if (
                    m.pos != "NPROP"
                    and lc.greek_lemma
                    and (lc.greek_pos == "NPROP" or lc.greek_lemma[0].isupper())
                ):
                    continue
                bg = _bare_greek(lc.greek_lemma)
                if bg:
                    cands.add(bg)
            if norm_s and norm_s != key_lem and not hits:
                for lc in self.lexical_model.lookup(
                    coptic_lemma=norm_s,
                    coptic_pos=m.pos,
                    coptic_norm=norm_s,
                    lang=m.lang,
                )[:4]:
                    if (
                        m.pos != "NPROP"
                        and lc.greek_lemma
                        and (lc.greek_pos == "NPROP" or lc.greek_lemma[0].isupper())
                    ):
                        continue
                    bg = _bare_greek(lc.greek_lemma)
                    if bg:
                        cands.add(bg)

        # 3. Cleaned native_gloss_hints (with POS & NPROP transliteration guard)
        if self.native_gloss_hints:
            c_pos_key = (
                "VS"
                if m.pos == "VSTAT"
                else "N"
                if m.pos == "NPROP"
                else "V"
                if m.pos in {"VBD", "VIMP"}
                else m.pos
            )
            orth = _coptic_orth_key(key_lem)
            try_keys = (
                f"{key_lem}|{m.pos}",
                f"{key_lem}|{c_pos_key}",
                f"~{orth}|{c_pos_key}",
                key_lem,
                norm_s,
            )
            for tk in try_keys:
                gl_raw = self.native_gloss_hints.get(tk)
                if not gl_raw:
                    continue
                for gl in gl_raw.split("||"):
                    gl = gl.strip()
                    if not gl:
                        continue
                    if m.pos != "NPROP" and gl[0].isupper():
                        continue
                    if m.pos == "NPROP" and gl[0].isupper():
                        if native_nprop_gloss_kind(key_lem, gl) != "hard":
                            continue
                    bg = _bare_greek(gl)
                    if bg:
                        cands.add(bg)

        # 4. Transliteration fallback for NPROP / Greek loans (handles OOV names)
        if m.pos == "NPROP" or m.lang == "Greek":
            trans = _bare_greek(greekify_coptic(key_lem))
            if len(trans) >= 3:
                cands.add(trans)

        # 5. Clean known Sahidic homograph leak (ⲉϩⲉ = ox, never ἡμέρα)
        if m.pos == "N" and key_lem == "ⲉϩⲉ":
            cands.discard("ημερα")

        return cands

    def _build_grounding_structures(
        self,
        morphemes: Sequence[CopticMorpheme],
    ) -> tuple[
        list[tuple[int, int, str, set[str]]],
        Counter[str],
        set[str],
    ]:
        """Return content source nodes, function grounding budget, and itacism set.

        Each content source node is ``(m_idx, m.seq, pos, cand_bare_lemmas)``.
        """
        src_nodes: list[tuple[int, int, str, set[str]]] = []
        func_budget: Counter[str] = Counter()
        nprop_itacism: set[str] = set()

        # Check multiword idioms first via IdiomAndValencyTable
        idiom_lemmas_by_idx: dict[int, set[str]] = defaultdict(set)
        if self.idiom_table is not None:
            ms_list = list(morphemes)
            for idx in range(len(ms_list)):
                hit = self.idiom_table.match_at(ms_list, idx)
                if hit is not None:
                    rule, _span = hit
                    bg = _bare_greek(rule.greek_lemma)
                    if bg:
                        idiom_lemmas_by_idx[idx].add(bg)

        skip_idxs: set[int] = set()
        for idx, m in enumerate(morphemes):
            if idx in skip_idxs or m.pos == "PUNCT":
                continue

            # Horner split nomen sacrum `ⲓ` + `ⲥ` -> `Ἰησοῦς`
            if _is_horner_split_jesus(morphemes, idx):
                skip_idxs.add(idx + 1)
                src_nodes.append((idx, m.seq, "NPROP", {"ιησουσ"}))
                nprop_itacism.add(_itacism_greek("ιησουσ"))
                continue

            lem = _norm_coptic_key(m.lemma or m.norm)
            norm = _norm_coptic_key(m.norm)

            # Function-word grounding allowances (preventing false target
            # hallucination flags on copula/possessives/quantifiers/idioms).
            if m.pos in {"COP", "EXIST", "VSTAT"}:
                func_budget["ειμι"] += 1
                func_budget["γινομαι"] += 1
                if lem in {"ⲟⲩⲛⲧⲉ", "ⲟⲩⲛⲧⲁ", "ⲙⲛⲧⲉ", "ⲙⲛⲧⲁ", "ⲟⲩⲛ", "ⲙⲛ"}:
                    func_budget["εχω"] += 1
            elif m.pos == "ART" and lem == "ⲕⲉ":
                func_budget["αλλοσ"] += 1
                func_budget["ετεροσ"] += 1
            elif m.pos == "PINT":
                if lem == "ⲛⲓⲙ":
                    func_budget["πασ"] += 1
                    func_budget["απασ"] += 1
                    func_budget["εκαστοσ"] += 1
                    func_budget["τισ"] += 1
                else:
                    func_budget["τισ"] += 1
            elif m.pos == "PDEM":
                func_budget["ουτοσ"] += 1
                func_budget["εκεινοσ"] += 1
                func_budget["αυτοσ"] += 1
            elif m.pos in {"PPOS", "PPERI"}:
                func_budget["ιδιοσ"] += 1
                func_budget["εμοσ"] += 1
                func_budget["σοσ"] += 1
                func_budget["ημετεροσ"] += 1
                func_budget["υμετεροσ"] += 1
                func_budget["αυτοσ"] += 1
            elif m.pos in {"NEG", "ANEGPST", "ANEGAOR", "ANEGOPT", "ANEGJUS"}:
                func_budget["ουδεισ"] += 1
                func_budget["μηδεισ"] += 1
            elif m.pos == "IMOD" and lem == "ⲧⲏⲣ":
                func_budget["πασ"] += 1
                func_budget["απασ"] += 1
                func_budget["ολοσ"] += 1
            elif m.pos == "ADV" and lem in _ABSORBED_COPTIC_ADVS:
                # Allow directional/discourse adverbs to ground a Greek adverb
                # if present without demanding one in src_lex_recall.
                for g_lem in self._morpheme_greek_candidates(morphemes, idx):
                    func_budget[g_lem] += 1
                continue
            elif m.pos == "N" and lem == "ϭⲟⲙ":
                func_budget["δυναμαι"] += 1
                func_budget["δυναμισ"] += 1
            elif m.pos == "N" and lem == "ⲗⲁⲁⲩ":
                func_budget["τισ"] += 1
                func_budget["ουδεισ"] += 1
                func_budget["μηδεισ"] += 1

            # Also add idiom lemma to function budget if matched on non-content
            for ig in idiom_lemmas_by_idx.get(idx, ()):
                func_budget[ig] += 1

            is_ptc_interj = _is_interjection_ptc(
                morphemes, idx, self.lexical_model, self.ccl_lexicon
            )
            if m.pos not in CONTENT_COPTIC_POS and not is_ptc_interj:
                continue
            if is_grammaticalized_prep_noun(morphemes, idx) or _is_sok_het(
                morphemes, idx
            ):
                continue

            cands = self._morpheme_greek_candidates(morphemes, idx)
            cands |= idiom_lemmas_by_idx.get(idx, set())

            # Speech-verb syncretism (`λέγω` <-> `εἶπον` in MorphGNT)
            if "λεγω" in cands:
                cands.add("ειπον")
            if "ειπον" in cands:
                cands.add("λεγω")
            # `βλέπω` / `ὁράω` / `θεωρέω` visual equivalence if Coptic `ⲛⲁⲩ`
            if lem == "ⲛⲁⲩ" and m.pos == "V":
                cands |= {"οραω", "βλεπω", "ειδον", "θεωρεω"}
            # Quantifier lemma families ground cleanly both ways
            for _fam, (c_lems, g_lems) in _QUANT_FAMILIES.items():
                if lem in c_lems:
                    cands |= g_lems

            if m.pos == "NPROP" or m.lang == "Greek":
                for c_g in cands:
                    if len(c_g) >= 3:
                        nprop_itacism.add(_itacism_greek(c_g))
                trans = _bare_greek(greekify_coptic(lem or norm))
                if len(trans) >= 3:
                    nprop_itacism.add(_itacism_greek(trans))

            if cands:
                src_nodes.append((idx, m.seq, m.pos, cands))

        # Allow copula `εἰμί` in verbless nominal clauses (e.g. `ⲡ ⲛⲟⲩⲧⲉ ⲟⲩ ⲟⲩⲟⲉⲓⲛ`)
        if func_budget["ειμι"] == 0 and any(
            m.pos in {"N", "NPROP", "PPERI", "PDEM"} for m in morphemes
        ):
            has_finite_v = any(m.pos in {"V", "VIMP", "VBD"} for m in morphemes)
            if not has_finite_v:
                func_budget["ειμι"] += 1

        return src_nodes, func_budget, nprop_itacism

    # -----------------------------------------------------------------------
    # Axis 1: Bidirectional Lexical Grounding & Clause Coverage
    # -----------------------------------------------------------------------

    def _compute_lexical_grounding(
        self,
        morphemes: Sequence[CopticMorpheme],
        clauses: Sequence[CopticClause],
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
        src_nodes: Sequence[tuple[int, int, str, set[str]]],
        func_budget: Counter[str],
        nprop_itacism: set[str],
    ) -> tuple[
        float, float, float, float, int, float, list[float], list[str], int, int
    ]:
        """Compute bidirectional recall/precision/F1 and per-clause recall."""
        # Collect target Greek content tokens: N-, V-, A-, lexical D-
        tgt_nodes: list[tuple[int, str, str, bool]] = []
        all_tgt_lemmas: list[tuple[int, str, str, bool]] = []
        for idx, (w, (lem, mf)) in enumerate(zip(words, tagged, strict=True)):
            lb = _bare_greek(lem) or _bare_greek(w)
            if not lb:
                continue
            is_prop = bool(lem and lem[0].isupper()) or (idx > 0 and w[0].isupper())
            all_tgt_lemmas.append((idx, lb, mf.pos, is_prop))
            if mf.pos in {"N-", "NPROP", "V-", "A-"}:
                tgt_nodes.append((idx, lb, mf.pos, is_prop))
            elif mf.pos == "D-" and lb not in _FUNCTIONAL_GREEK_ADVS_BARE:
                tgt_nodes.append((idx, lb, mf.pos, is_prop))
            elif mf.pos == "UNK" and len(lb) >= 3:
                tgt_nodes.append((idx, lb, mf.pos, is_prop))

        n_src = len(src_nodes)
        n_tgt = len(tgt_nodes)

        def _matches_cand(cand_set: set[str], lb: str, is_prop: bool) -> bool:
            if lb in cand_set:
                return True
            if is_prop and len(lb) >= 3:
                it_lb = _itacism_greek(lb)
                for cg in cand_set:
                    if len(cg) >= 3 and _itacism_greek(cg) == it_lb:
                        return True
            return False

        # 1. Source Recall: exact position-aware match against ALL Greek tokens
        #    (so Coptic `ADV`/`NUM`/`N` mapped to a Greek `D-`/`RP`/`RI` is recalled)
        adj_src: list[list[int]] = []
        for _mi, _sq, _pos, cset in src_nodes:
            edges = [
                j
                for j, (_ti, lb, _gpos, is_prop) in enumerate(all_tgt_lemmas)
                if _matches_cand(cset, lb, is_prop)
            ]
            adj_src.append(edges)
        match_left_src, _ = _kuhn_position_bipartite(
            n_src, len(all_tgt_lemmas), adj_src
        )
        src_matched = sum(1 for m in match_left_src if m != -1)
        src_recall = src_matched / n_src if n_src > 0 else 1.0

        # 2. Target Precision (hallucination & repetition detector):
        #    Multiplicity-aware bipartite matching of tgt_nodes against src_nodes,
        #    plus bounded function-word grounding budget (copula, quantifiers, etc.).
        adj_tgt: list[list[int]] = []
        for _mi, _sq, _pos, cset in src_nodes:
            edges = [
                j
                for j, (_ti, lb, _gpos, is_prop) in enumerate(tgt_nodes)
                if _matches_cand(cset, lb, is_prop)
            ]
            adj_tgt.append(edges)
        _, match_right_tgt = _kuhn_position_bipartite(n_src, n_tgt, adj_tgt)

        rem_func = Counter(func_budget)
        # Allow up to 1 extra synonym/compound split for long Coptic compound nouns
        # (e.g., `ⲙⲛⲧ-`/`ⲣⲉϥ-`/`ϣⲏⲣⲉ ϣⲏⲙ`) without allowing ungrounded lemmas.
        src_union_bare: set[str] = set()
        for _mi, _sq, _pos, cset in src_nodes:
            src_union_bare |= cset

        tgt_grounded = 0
        ungrounded: list[str] = []
        for j, (_ti, lb, gpos, is_prop) in enumerate(tgt_nodes):
            if match_right_tgt[j] != -1:
                tgt_grounded += 1
                continue
            if rem_func.get(lb, 0) > 0:
                rem_func[lb] -= 1
                tgt_grounded += 1
                continue
            if (
                is_prop
                and len(lb) >= 3
                and _itacism_greek(lb) in nprop_itacism
                and rem_func.get(f"__prop_{_itacism_greek(lb)}", 0) == 0
            ):
                # Allow transliteration match once if it wasn't consumed in bipartite
                if any(_itacism_greek(c) == _itacism_greek(lb) for c in src_union_bare):
                    rem_func[f"__prop_{_itacism_greek(lb)}"] += 1
                    tgt_grounded += 1
                    continue
            # Light copula `εἰμί` in a Greek sentence that already has a verb
            # (e.g. periphrastic `ἦν διδάσκων`) counts as functional, not hallucinated
            if (
                lb == "ειμι"
                and gpos == "V-"
                and any(mf.pos == "V-" and mf.mood == "P" for _, mf in tagged)
            ):
                tgt_grounded += 1
                continue
            ungrounded.append(lb)

        tgt_precision = (
            tgt_grounded / n_tgt if n_tgt > 0 else (1.0 if n_src == 0 else 0.0)
        )
        bidir_f1 = (
            (2.0 * src_recall * tgt_precision) / (src_recall + tgt_precision)
            if (src_recall + tgt_precision) > 1e-9
            else 0.0
        )

        # 3. Clause-level coverage using global bipartite matching assignments
        matched_seqs: set[int] = {
            src_nodes[u][1] for u in range(n_src) if match_left_src[u] != -1
        }
        src_seq_set: set[int] = {sq for _mi, sq, _p, _cs in src_nodes}
        # Map reindexed clause seqs back to original morpheme seqs
        orig_seq_by_pos = [m.seq for m in morphemes]

        clause_recalls: list[float] = []
        dropped_clauses = 0
        for cl in clauses:
            cl_content_seqs = [
                orig_seq_by_pos[cm.seq]
                for cm in cl.morphemes
                if 0 <= cm.seq < len(orig_seq_by_pos)
                and orig_seq_by_pos[cm.seq] in src_seq_set
            ]
            if not cl_content_seqs:
                continue
            cl_hit = sum(1 for sq in cl_content_seqs if sq in matched_seqs)
            rec = cl_hit / len(cl_content_seqs)
            clause_recalls.append(round(rec, 4))
            if cl_hit == 0:
                dropped_clauses += 1

        min_clause_rec = min(clause_recalls) if clause_recalls else 1.0
        dropped_rate = dropped_clauses / len(clause_recalls) if clause_recalls else 0.0
        return (
            src_recall,
            tgt_precision,
            bidir_f1,
            min_clause_rec,
            dropped_clauses,
            dropped_rate,
            clause_recalls,
            ungrounded,
            n_src,
            n_tgt,
        )

    # -----------------------------------------------------------------------
    # Axis 2: Polarity Count & Koine Mood Legality
    # -----------------------------------------------------------------------

    @staticmethod
    def _count_greek_negations_tagged(
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
    ) -> int:
        """Count distinct Greek negation units (excluding circumflex ``οὗ``)."""
        n = len(words)
        bare_w = [_bare_greek(w) for w in words]
        bare_lem = [_bare_greek(lem) for lem, _ in tagged]
        cnt = 0
        i = 0
        while i < n:
            w = words[i]
            bw = bare_w[i]
            bl = bare_lem[i]
            mf = tagged[i][1]
            # Exclude relative pronoun/adverb `οὗ` (circumflex or tagged RR)
            is_rel_hou = bw == "ου" and (_has_circumflex(w) or mf.pos == "RR")
            is_neg = not is_rel_hou and (
                bw in _GREEK_NEG_SURFACES_BARE or bl in _GREEK_NEG_LEMMAS_BARE
            )
            if is_neg:
                cnt += 1
                # Collapse emphatic `οὐ μή` into 1 negation unit
                if bw in {"ου", "ουκ", "ουχ"} and i + 1 < n and bare_w[i + 1] == "μη":
                    i += 2
                    continue
            i += 1
        return cnt

    @staticmethod
    def _check_koine_mood_legality(
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
    ) -> tuple[float, list[str]]:
        """Check Koine ``οὐ``/``μή`` and ``ἐάν``/``ὅταν``/``ἵνα``/``οὐ μή`` moods."""
        n = len(words)
        if n < 2:
            return 0.0, []
        bare_w = [_bare_greek(w) for w in words]
        bare_l = [_bare_greek(lem) for lem, _ in tagged]
        checks = 0
        violations: list[str] = []

        def _first_finite_verb(start: int, max_dist: int = 7) -> int | None:
            for k in range(start, min(n, start + max_dist)):
                if k > start and bare_l[k] in _CLAUSE_BREAKS_BARE:
                    return None
                mk = tagged[k][1]
                if mk.pos == "V-" and mk.mood in _FINITE_MOODS:
                    return k
            return None

        def _next_non_postpos(start: int) -> int | None:
            k = start
            while k < n and k < start + 3:
                if bare_l[k] in _POSTPOSITIVES_BARE or bare_w[k] in _POSTPOSITIVES_BARE:
                    k += 1
                    continue
                return k
            return None

        i = 0
        while i < n:
            w = words[i]
            bw = bare_w[i]
            bl = bare_l[i]
            mf = tagged[i][1]

            # Skip relative `οὗ`
            if bw == "ου" and (_has_circumflex(w) or mf.pos == "RR"):
                i += 1
                continue

            # 1. Emphatic `οὐ μή` -> requires Subjunctive (`S`) or Future Ind (`I/F`)
            if bw in {"ου", "ουκ", "ουχ"} and i + 1 < n and bare_w[i + 1] == "μη":
                vk = _first_finite_verb(i + 2)
                if vk is not None:
                    checks += 1
                    vm = tagged[vk][1]
                    if not (vm.mood == "S" or (vm.mood == "I" and vm.tense == "F")):
                        violations.append(
                            f"ou_me_mood:{w} {words[i + 1]} .. "
                            f"{words[vk]}({vm.mood}/{vm.tense})"
                        )
                i += 2
                continue

            # 2. Subjunctive conjunction triggers: `ἐάν`/`κἄν`, `ὅταν`, `ἵνα`
            if bl in {"εαν", "καν", "οταν", "ινα"} or bw in {
                "εαν",
                "καν",
                "οταν",
                "ινα",
            }:
                vk = _first_finite_verb(i + 1)
                if vk is not None:
                    checks += 1
                    vm = tagged[vk][1]
                    allow_fut = bl == "ινα" or bw == "ινα"
                    ok = vm.mood == "S" or (
                        allow_fut and vm.mood == "I" and vm.tense == "F"
                    )
                    if not ok:
                        violations.append(
                            f"subj_trigger:{w} .. {words[vk]}({vm.mood}/{vm.tense})"
                        )
                i += 1
                continue

            # 3. Standalone `οὐ`/`οὐκ`/`οὐχ` + verb mood legality
            if bw in _GREEK_OU_BARE:
                nk = _next_non_postpos(i + 1)
                if nk is not None and tagged[nk][1].pos == "V-":
                    vm = tagged[nk][1]
                    if vm.mood in {"S", "D", "N"}:
                        checks += 1
                        violations.append(f"ou_non_indic:{w} {words[nk]}({vm.mood})")
                    elif vm.mood == "P":
                        # Articular participle `ὁ οὐ πιστεύων` MUST use `μή`
                        # (circumstantial `οὐ βλέπων` is attested in Koine NT).
                        prev_is_ra = i > 0 and tagged[i - 1][1].pos == "RA"
                        if prev_is_ra:
                            checks += 1
                            violations.append(f"ou_participle:{w} {words[nk]}(P)")
                    elif vm.mood == "I":
                        checks += 1
                i += 1
                continue

            # 4. Standalone `μή` (not `εἰ μή`, not `ὅτι μή`, not `οὐ μή`) + verb
            if bw in _GREEK_ME_BARE:
                prev_b = bare_w[i - 1] if i > 0 else ""
                if prev_b not in {"ει", "οτι", "ου", "ουκ", "ουχ"}:
                    nk = _next_non_postpos(i + 1)
                    if nk is not None and tagged[nk][1].pos == "V-":
                        vm = tagged[nk][1]
                        checks += 1
                        if vm.mood == "I":
                            # Interrogative `μή δύναται` ("surely not able?") or
                            # clause-initial `μή` with Pres/Fut `εἰμί`/`ἔχω` is legal.
                            is_interrog_me = vm.tense in {"P", "F"} and (
                                bare_l[nk] == "δυναμαι"
                                or (
                                    (i == 0 or prev_b in {"οτι", "δε", "και"})
                                    and bare_l[nk] in {"ειμι", "εχω"}
                                )
                            )
                            if not is_interrog_me:
                                violations.append(
                                    f"me_indic:{w} {words[nk]}({vm.mood}/{vm.tense})"
                                )
                i += 1
                continue

            i += 1

        err_rate = len(violations) / max(checks, 1) if violations else 0.0
        return err_rate, violations

    # -----------------------------------------------------------------------
    # Axis 3: Morphological Feature Alignment (Coptic TAM/PN <-> Greek)
    # -----------------------------------------------------------------------

    @staticmethod
    def _compute_morph_alignment(
        morphemes: Sequence[CopticMorpheme],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
    ) -> tuple[float, float, float]:
        """Compute ``(person_num_match, mood_tense_match, vimp_match)``."""
        # --- 3A. Person & Number cues ---
        cop_pn: list[tuple[str, str]] = []
        skip_idxs: set[int] = set()
        n_m = len(morphemes)
        for idx, m in enumerate(morphemes):
            if idx in skip_idxs or m.pos == "PUNCT":
                continue
            if _is_horner_split_jesus(morphemes, idx):
                skip_idxs.add(idx + 1)
                cop_pn.append(("3", "S"))
                continue

            lem = _norm_coptic_key(m.lemma or m.norm)
            norm = _norm_coptic_key(m.norm)
            if m.pos == "PPERS":
                # Skip PPERS inside a false ANEGOPT (`ⲛⲛⲉ ⲩ ⲛⲟⲃⲉ`)
                if (
                    idx > 0
                    and morphemes[idx - 1].pos == "ANEGOPT"
                    and not _is_genuine_anegopt(morphemes, idx - 1)
                ):
                    continue
                pn = _COPTIC_PRON_PN.get(lem) or _COPTIC_PRON_PN.get(norm)
                if pn is not None:
                    cop_pn.append(pn)
            elif m.pos in {"ACOND_PPERS", "AOPT_PPERS", "ACONJ_PPERS"}:
                parts = lem.split("_")
                if len(parts) >= 2:
                    pn = _COPTIC_PRON_PN.get(parts[-1])
                    if pn is not None:
                        cop_pn.append(pn)
            elif m.pos == "PPERI":
                pn = _COPTIC_PRON_PN.get(lem) or _COPTIC_PRON_PN.get(norm)
                if pn is not None:
                    cop_pn.append(pn)
            elif m.pos == "VIMP":
                # Imperative is always 2nd person; allow either S or P
                cop_pn.append(("2", "*"))
            elif m.pos in {"APST", "ANEGPST", "AAOR", "ANEGAOR", "VBD"}:
                # Nominal subject right after APST / VBD (e.g. `ⲁ ⲡ ⲣⲱⲙⲉ`, `ⲡⲉϫⲉ ⲓⲥ`)
                if idx + 1 < n_m:
                    nxt = morphemes[idx + 1]
                    if nxt.pos == "ART":
                        a_norm = _norm_coptic_key(nxt.norm)
                        a_num = "P" if a_norm in {"ⲛ", "ⲛⲉ", "ⲛⲓ", "ϩⲉⲛ", "ⲙ"} else "S"
                        if idx + 2 < n_m and morphemes[idx + 2].pos in {"N", "NPROP"}:
                            cop_pn.append(("3", a_num))
                    elif nxt.pos == "NPROP":
                        cop_pn.append(("3", "S"))
                    elif nxt.pos == "N":
                        cop_pn.append(("3", "S"))

        grc_pn: list[tuple[str, str]] = []
        grc_ptcp_nums: list[str] = []
        for lem, mf in tagged:
            if mf.pos == "V-":
                if mf.mood in _FINITE_MOODS and mf.person and mf.number:
                    grc_pn.append((mf.person, mf.number))
                elif mf.mood == "P" and mf.case == "N" and mf.number:
                    grc_ptcp_nums.append(mf.number)
            elif mf.pos == "RP" and mf.case == "N" and mf.number:
                lb = _bare_greek(lem)
                if lb == "εγω":
                    grc_pn.append(("1", mf.number))
                elif lb == "συ":
                    grc_pn.append(("2", mf.number))

        if not cop_pn or not (grc_pn or grc_ptcp_nums):
            pn_match = (
                1.0 if (not cop_pn and not grc_pn) else (0.5 if not cop_pn else 0.0)
            )
        else:

            def _pn_compat(c_p: tuple[str, str], g_p: tuple[str, str]) -> bool:
                if c_p[0] != g_p[0]:
                    return False
                return c_p[1] == "*" or c_p[1] == g_p[1]

            # Unique Coptic PN recall + unique Greek PN precision (prevents
            # penalizing Coptic 2-verb parataxis -> Greek participle + 1 verb
            # while harshly penalizing wrong person or wrong number!)
            grc_ext = list(grc_pn) + [("3", num) for num in grc_ptcp_nums]
            c_types = set(cop_pn)
            g_types = set(grc_pn) if grc_pn else set(grc_ext)
            c_hit = sum(
                1 for cp in c_types if any(_pn_compat(cp, gp) for gp in grc_ext)
            )
            g_hit = sum(
                1 for gp in g_types if any(_pn_compat(cp, gp) for cp in c_types)
            )
            c_rec = c_hit / max(len(c_types), 1)
            g_prec = g_hit / max(len(g_types), 1)
            type_f1 = (
                (2.0 * c_rec * g_prec) / (c_rec + g_prec)
                if (c_rec + g_prec) > 1e-9
                else 0.0
            )
            # Also token-level bipartite match for multi-clause parity
            adj_pn = [
                [j for j, gp in enumerate(grc_ext) if _pn_compat(cp, gp)]
                for cp in cop_pn
            ]
            ml, _ = _kuhn_position_bipartite(len(cop_pn), len(grc_ext), adj_pn)
            tok_rec = sum(1 for x in ml if x != -1) / len(cop_pn)
            pn_match = 0.65 * type_f1 + 0.35 * tok_rec

        # --- 3B. Tense & Mood cues ---
        tam_cues: list[str] = []
        vimp_count = 0
        for m in morphemes:
            lem = _norm_coptic_key(m.lemma or m.norm)
            if m.pos in {"APST", "ANEGPST"}:
                tam_cues.append("PAST")
            elif m.pos == "CPRET":
                tam_cues.append("IMPF")
            elif m.pos in {"FUT", "AFUTCONJ", "AOPT_PPERS"}:
                tam_cues.append("FUT")
            elif (
                m.pos == "VIMP"
                or (m.pos == "NEG" and lem == "ⲙⲡⲣ")
                or m.pos == "ANEGJUS"
            ):
                tam_cues.append("IMP")
                vimp_count += 1
            elif m.pos in {"ACOND", "ACOND_PPERS"} or (
                m.pos == "CONJ" and lem in {"ⲉϣⲱⲡⲉ", "ϩⲟⲧⲁⲛ", "ϩⲓⲛⲁ", "ϫⲉⲕⲁⲥ", "ϫⲉⲕⲁⲁⲥ"}
            ):
                tam_cues.append("COND_SUBJ")
            elif m.pos == "VSTAT":
                tam_cues.append("STAT")

        # Greek verb/predicate feature pool for TAM matching
        grc_verbs = [
            (_bare_greek(lem), mf) for lem, mf in tagged if mf.pos in {"V-", "A-"}
        ]
        grc_has_prohib_subj = False
        for i_t, (_lem, mf) in enumerate(tagged):
            if mf.pos == "V-" and mf.mood == "S":
                if any(
                    _bare_greek(tagged[k][0]) in {"μη", "μηδεισ", "μηδε"}
                    for k in range(max(0, i_t - 3), i_t)
                ):
                    grc_has_prohib_subj = True

        def _tam_satisfied(cue: str, lb: str, mf: GreekMorphFeatures) -> bool:
            if cue == "PAST":
                if mf.pos != "V-":
                    return False
                # Historic present `λέγει` is common for Coptic `APST` speech frames
                if lb in {"λεγω", "ειπον"} and mf.tense == "P":
                    return True
                return mf.tense in {"A", "I", "X", "Y"}
            if cue == "IMPF":
                return mf.pos == "V-" and mf.tense in {"I", "A", "Y"}
            if cue == "FUT":
                return mf.pos == "V-" and (
                    mf.tense == "F" or mf.mood == "S" or lb == "μελλω"
                )
            if cue == "IMP":
                return mf.pos == "V-" and (
                    mf.mood == "D"
                    or mf.mood == "S"
                    or (mf.mood == "I" and mf.tense == "F" and mf.person == "2")
                )
            if cue == "COND_SUBJ":
                return mf.pos == "V-" and mf.mood in {"S", "O", "I"}
            if cue == "STAT":
                if mf.pos == "A-":
                    return True
                return mf.pos == "V-" and (
                    mf.voice in {"P", "M"}
                    or mf.tense in {"X", "Y"}
                    or lb
                    in {
                        "ειμι",
                        "γινομαι",
                        "ζαω",
                        "ιστημι",
                        "καθημαι",
                        "μενω",
                        "οιδα",
                        "εχω",
                        "πλουτεω",
                    }
                )
            return False

        if not tam_cues:
            tam_match = 1.0
        elif not grc_verbs:
            tam_match = 0.0
        else:
            adj_tam = [
                [
                    j
                    for j, (lb, mf) in enumerate(grc_verbs)
                    if _tam_satisfied(cue, lb, mf)
                ]
                for cue in tam_cues
            ]
            # For COND_SUBJ strictly prefer Subjunctive (`S`) when checking
            strict_adj_tam: list[list[int]] = []
            for cue, edges in zip(tam_cues, adj_tam, strict=True):
                if cue == "COND_SUBJ":
                    subj_edges = [
                        j for j in edges if grc_verbs[j][1].mood in {"S", "O"}
                    ]
                    strict_adj_tam.append(subj_edges)
                else:
                    strict_adj_tam.append(edges)
            ml_t, _ = _kuhn_position_bipartite(
                len(tam_cues), len(grc_verbs), strict_adj_tam
            )
            tam_match = sum(1 for x in ml_t if x != -1) / len(tam_cues)

        # --- 3C. Dedicated VIMP / Prohibitive Imperative match ---
        if vimp_count == 0:
            vimp_match = 1.0
        else:
            grc_imp_cnt = sum(
                1 for _, mf in tagged if mf.pos == "V-" and mf.mood == "D"
            )
            if grc_has_prohib_subj:
                grc_imp_cnt += sum(
                    1 for _, mf in tagged if mf.pos == "V-" and mf.mood == "S"
                )
            vimp_match = min(grc_imp_cnt, vimp_count) / vimp_count

        return pn_match, tam_match, vimp_match

    # -----------------------------------------------------------------------
    # Axis 4: Quantifier & Proper-Name Entity Parity
    # -----------------------------------------------------------------------

    def _analyze_coptic(
        self,
        morphemes: Sequence[CopticMorpheme],
    ) -> tuple[
        list[CopticClause],
        list[tuple[int, int, str, set[str]]],
        Counter[str],
        set[str],
        dict[int, set[str]],
        list[tuple[int, int, str]],
    ]:
        """Compute and cache Coptic-side clauses, grounding tables, and negations."""
        key = tuple(
            (m.seq, m.group_seq, m.norm, m.lemma, m.pos, m.lang, m.dep_rel)
            for m in morphemes
        )
        hit = self._coptic_cache.get(key)
        if hit is not None:
            return hit
        clauses = _split_coptic_clauses(morphemes)
        src_nodes, func_budget, nprop_itacism = self._build_grounding_structures(
            morphemes
        )
        cands_by_idx: dict[int, set[str]] = {
            mi: cset for mi, _sq, _p, cset in src_nodes
        }
        cop_neg_events = extract_clean_coptic_negation_events(morphemes)
        res = (
            clauses,
            src_nodes,
            func_budget,
            nprop_itacism,
            cands_by_idx,
            cop_neg_events,
        )
        if len(self._coptic_cache) > 2048:
            self._coptic_cache.clear()
        self._coptic_cache[key] = res
        return res

    def _compute_quantifier_and_nprop_parity(
        self,
        morphemes: Sequence[CopticMorpheme],
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
        *,
        cands_by_idx: Mapping[int, set[str]] | None = None,
    ) -> tuple[float, float, float]:
        """Compute ``(quantifier_parity, nprop_count_diff, nprop_subject_nom_ok)``."""
        # --- 4A. Quantifier parity across 4 families ---
        cop_q: Counter[str] = Counter()
        for idx, m in enumerate(morphemes):
            lem = _norm_coptic_key(m.lemma or m.norm)
            if lem == "ⲧⲏⲣ":
                cop_q["all"] += 1
            elif lem == "ⲛⲓⲙ":
                # Only universal quantifier `ⲛⲓⲙ` ("every/all") after a noun/pronoun,
                # NOT interrogative `ⲛⲓⲙ` ("who?") at clause start or before COP.
                prev_pos = morphemes[idx - 1].pos if idx > 0 else ""
                if prev_pos in {"N", "NPROP", "PPERO", "PDEM"}:
                    cop_q["all"] += 1
            elif lem in {"ⲗⲁⲁⲩ", "ϩⲟⲓⲛⲉ"}:
                cop_q["any"] += 1
            elif lem in {"ϩⲁϩ", "ⲛⲁϣⲱ"}:
                cop_q["many"] += 1
            elif lem in {"ⲟⲩⲁ", "ⲟⲩⲉⲓ", "ⲟⲩⲱⲧ"} and m.pos in {"NUM", "N"}:
                cop_q["one"] += 1

        grc_q: Counter[str] = Counter()
        for w, (lem, mf) in zip(words, tagged, strict=True):
            lb = _bare_greek(lem)
            if lb in {"πασ", "απασ", "ολοσ", "εκαστοσ"}:
                grc_q["all"] += 1
            elif lb in {"ουδεισ", "μηδεισ"}:
                # Negative indefinite covers Coptic `NEG + ⲗⲁⲁⲩ` or `NEG + ⲟⲩⲁ`
                if cop_q["one"] > grc_q["one"] and cop_q["any"] == 0:
                    grc_q["one"] += 1
                else:
                    grc_q["any"] += 1
            elif lb == "τισ" and lem != "τίς" and not _norm_acute(w).startswith("τί"):
                grc_q["any"] += 1
            elif lb in {"πολυσ", "πλειων", "πλειστοσ", "πληθοσ", "περισσοσ"}:
                grc_q["many"] += 1
            elif lb in {"εισ", "μονοσ", "μονογενησ"} and mf.pos != "P-":
                grc_q["one"] += 1

        q_matched = sum(min(cop_q[f], grc_q[f]) for f in _QUANT_FAMILIES)
        q_total = sum(max(cop_q[f], grc_q[f]) for f in _QUANT_FAMILIES)
        quantifier_parity = q_matched / q_total if q_total > 0 else 1.0

        # --- 4B. Proper-name entity count parity ---
        cop_nprops: list[tuple[int, set[str], bool]] = []
        skip_idxs: set[int] = set()
        for idx, m in enumerate(morphemes):
            if idx in skip_idxs:
                continue
            if _is_horner_split_jesus(morphemes, idx):
                skip_idxs.add(idx + 1)
                is_subj = self._is_coptic_nprop_subject(morphemes, idx)
                cop_nprops.append((idx, {"ιησουσ"}, is_subj))
                continue
            if m.pos == "NPROP":
                cset = (
                    cands_by_idx[idx]
                    if (cands_by_idx is not None and idx in cands_by_idx)
                    else self._morpheme_greek_candidates(morphemes, idx)
                )
                is_subj = self._is_coptic_nprop_subject(morphemes, idx)
                cop_nprops.append((idx, cset, is_subj))
            elif m.pos == "N":
                # Check if an `N` actually resolves strictly to a proper name (e.g.
                # nomina sacra `ⲓⲏⲥⲟⲩⲥ` / `ⲭⲣⲓⲥⲧⲟⲥ` tagged `N`).
                lem = _norm_coptic_key(m.lemma or m.norm)
                if lem in {"ⲓⲏⲥⲟⲩⲥ", "ⲓⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "ⲭⲥ"}:
                    cset = (
                        cands_by_idx[idx]
                        if (cands_by_idx is not None and idx in cands_by_idx)
                        else self._morpheme_greek_candidates(morphemes, idx)
                    )
                    if not cset:
                        cset = {"ιησουσ"} if lem in {"ⲓⲏⲥⲟⲩⲥ", "ⲓⲥ"} else {"χριστοσ"}
                    is_subj = self._is_coptic_nprop_subject(morphemes, idx)
                    cop_nprops.append((idx, cset, is_subj))

        grc_nprops: list[tuple[int, str, GreekMorphFeatures]] = []
        for idx, (w, (lem, mf)) in enumerate(zip(words, tagged, strict=True)):
            lb = _bare_greek(lem) or _bare_greek(w)
            if not lb:
                continue
            is_known_prop = bool(lem and lem[0].isupper()) and mf.pos in {
                "N-",
                "NPROP",
                "A-",
            }
            is_mid_cap_prop = (
                idx > 0
                and bool(w)
                and w[0].isupper()
                and mf.pos in {"N-", "NPROP", "A-", "UNK"}
            )
            if is_known_prop or is_mid_cap_prop:
                grc_nprops.append((idx, lb, mf))

        n_cop_np = len(cop_nprops)
        n_grc_np = len(grc_nprops)
        if n_cop_np == 0 and n_grc_np == 0:
            nprop_count_diff = 0.0
        else:
            nprop_count_diff = abs(n_cop_np - n_grc_np) / max(n_cop_np, n_grc_np)

        # --- 4C. Subject proper-name Nominative case sanity ---
        subj_nprops = [(idx, cset) for idx, cset, is_s in cop_nprops if is_s]
        if not subj_nprops:
            nprop_subj_nom_ok = 1.0
        else:
            ok_cnt = 0
            for _s_idx, cset in subj_nprops:
                c_it = {_itacism_greek(c) for c in cset if len(c) >= 3}
                # Match corresponding Greek proper noun(s)
                matched_g = [
                    (gi, glb, gmf)
                    for gi, glb, gmf in grc_nprops
                    if glb in cset or (len(glb) >= 3 and _itacism_greek(glb) in c_it)
                ]
                if not matched_g and len(subj_nprops) == 1 and len(grc_nprops) == 1:
                    matched_g = grc_nprops
                if any(
                    self._greek_nprop_is_nominative(words, gi, glb, gmf)
                    for gi, glb, gmf in matched_g
                ):
                    ok_cnt += 1
            nprop_subj_nom_ok = ok_cnt / len(subj_nprops)

        return quantifier_parity, nprop_count_diff, nprop_subj_nom_ok

    @staticmethod
    def _is_coptic_nprop_subject(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
        """Return True if Coptic proper name at ``idx`` is a clause subject."""
        m = morphemes[idx]
        if m.dep_rel in {"nsubj", "dislocated"}:
            return True
        prev = morphemes[idx - 1] if idx > 0 else None
        prev2 = morphemes[idx - 2] if idx > 1 else None
        if prev is not None and prev.pos == "PREP":
            return False
        if (
            prev is not None
            and prev.pos == "ART"
            and prev2 is not None
            and prev2.pos == "PREP"
        ):
            return False
        # `ⲡⲉϫⲉ [ART]? NPROP`
        for back in (1, 2):
            if idx - back >= 0:
                pb = morphemes[idx - back]
                if pb.pos == "VBD" and _norm_coptic_key(pb.lemma or pb.norm) in {
                    "ⲡⲉϫⲉ",
                    "ⲡⲉϫⲁ",
                }:
                    return True
                if pb.pos == "PTC" and _norm_coptic_key(pb.lemma or pb.norm) == "ⲛϭⲓ":
                    return True
                if pb.pos in {"APST", "ANEGPST", "AAOR", "ANEGAOR", "CPRET"}:
                    return True
                if pb.pos not in {"ART", "PTC"}:
                    break
        # Pre-verbal NPROP immediately before FUT/V (bipartite subject)
        step = 2 if _is_horner_split_jesus(morphemes, idx) else 1
        if idx + step < len(morphemes) and morphemes[idx + step].pos in {
            "FUT",
            "V",
            "VSTAT",
        }:
            return True
        return False

    @staticmethod
    def _greek_nprop_is_nominative(
        words: Sequence[str],
        idx: int,
        bare_lem: str,
        mf: GreekMorphFeatures,
    ) -> bool:
        """Check whether tagged Greek proper noun at ``idx`` is Nominative."""
        prev_w = _norm_acute(words[idx - 1]).lower() if idx > 0 else ""
        if prev_w in _OBL_ARTICLE_FORMS:
            return False
        if idx > 0 and _bare_greek_keep_apos(words[idx - 1]) in _STRICT_PREP_CASES:
            return False
        if bare_lem in _INDECLINABLE_BARE:
            return True
        if mf.case == "N":
            return True
        return prev_w in _NOM_ARTICLE_FORMS and mf.case is None

    # -----------------------------------------------------------------------
    # Axis 5: Agent / Patient Role Consistency
    # -----------------------------------------------------------------------

    def _compute_role_consistency(
        self,
        morphemes: Sequence[CopticMorpheme],
        clauses: Sequence[CopticClause],
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
        *,
        cands_by_idx: Mapping[int, set[str]] | None = None,
    ) -> tuple[float, float, list[str]]:
        """Check Coptic Subject(Nom) / Object(Obl) vs. tagged Greek Cases."""
        if not words or not clauses:
            return 1.0, 0.0, []

        orig_by_pos = list(morphemes)
        n_m = len(orig_by_pos)
        n_g = len(words)

        # Precompute Greek clauses / positions and bare lemmas
        g_bare_lems = [
            _bare_greek(lem) or _bare_greek(w)
            for w, (lem, _) in zip(words, tagged, strict=True)
        ]

        roles_checked = 0
        roles_matched = 0
        swap_violations = 0
        diagnostics: list[str] = []

        for cl in clauses:
            cl_orig_idxs = [cm.seq for cm in cl.morphemes if 0 <= cm.seq < n_m]
            if not cl_orig_idxs:
                continue

            # Identify verbal head(s) in this clause (skip pure copular/existential)
            verb_idxs = [
                i for i in cl_orig_idxs if orig_by_pos[i].pos in {"V", "VBD", "VIMP"}
            ]
            if not verb_idxs:
                continue
            first_v = verb_idxs[0]

            # Extract Coptic Subject, Direct Object, and object-resumptive CREL
            subj_idxs: list[int] = []
            obj_idxs: list[int] = []
            crel_obj_idxs: list[int] = []

            for oi in cl_orig_idxs:
                m = orig_by_pos[oi]
                if m.pos == "CREL" and _crel_has_resumptive_obj(orig_by_pos, oi):
                    # Exclude anticipatory dummy `ϫⲟⲟ ⲥ ϫⲉ ...` ("say [it] that ...")
                    is_dummy_say_it = False
                    for vk in range(oi + 1, min(n_m, oi + 9)):
                        if orig_by_pos[vk].pos == "V":
                            v_lem = _norm_coptic_key(
                                orig_by_pos[vk].lemma or orig_by_pos[vk].norm
                            )
                            if (
                                v_lem == "ϫⲱ"
                                and vk + 1 < n_m
                                and orig_by_pos[vk + 1].pos == "PPERO"
                                and _norm_coptic_key(orig_by_pos[vk + 1].norm) == "ⲥ"
                                and any(
                                    orig_by_pos[jk].pos == "CONJ"
                                    and _norm_coptic_key(
                                        orig_by_pos[jk].lemma or orig_by_pos[jk].norm
                                    )
                                    == "ϫⲉ"
                                    for jk in range(vk + 2, min(n_m, vk + 6))
                                )
                            ):
                                is_dummy_say_it = True
                            break
                    if not is_dummy_say_it:
                        crel_obj_idxs.append(oi)
                    continue
                if m.pos not in {"N", "NPROP"}:
                    continue
                if is_grammaticalized_prep_noun(orig_by_pos, oi) or _is_sok_het(
                    orig_by_pos, oi
                ):
                    continue
                prev = orig_by_pos[oi - 1] if oi > 0 else None
                prev2 = orig_by_pos[oi - 2] if oi > 1 else None
                # Determine governing preposition/marker immediately before this NP
                gov_marker: CopticMorpheme | None = None
                gov_idx: int | None = None
                if prev is not None and prev.pos in {"PREP", "PTC"}:
                    gov_marker = prev
                    gov_idx = oi - 1
                elif (
                    prev is not None
                    and prev.pos in {"ART", "PPOS", "PDEM"}
                    and prev2 is not None
                    and prev2.pos in {"PREP", "PTC"}
                ):
                    gov_marker = prev2
                    gov_idx = oi - 2

                gov_lem = (
                    _norm_coptic_key(gov_marker.lemma or gov_marker.norm)
                    if gov_marker is not None
                    else ""
                )

                # Explicit `ⲛϭⲓ` subject marker ALWAYS marks Subject
                if (
                    gov_marker is not None
                    and gov_marker.pos == "PTC"
                    and gov_lem == "ⲛϭⲓ"
                ):
                    subj_idxs.append(oi)
                    continue

                # Explicit UD role when reliable (never classify PREP-governed as nsubj)
                if m.dep_rel in {"nsubj", "dislocated"} and (
                    gov_marker is None or gov_marker.pos != "PREP"
                ):
                    subj_idxs.append(oi)
                    continue
                if m.dep_rel == "obj":
                    obj_idxs.append(oi)
                    continue

                # Linear Sahidic syntax fallback (works cleanly when UD is absent):
                # 1. `ⲡⲉϫⲉ [ART]? N/NPROP` -> Subject
                if (
                    orig_by_pos[first_v].pos == "VBD"
                    and _norm_coptic_key(orig_by_pos[first_v].lemma) in {"ⲡⲉϫⲉ", "ⲡⲉϫⲁ"}
                    and oi > first_v
                    and oi <= first_v + 2
                    and gov_marker is None
                ):
                    subj_idxs.append(oi)
                    continue
                # 2. Pre-verbal NP (before first_v, not governed by PREP) -> Subject
                if oi < first_v and gov_marker is None:
                    # Skip genitive `N1 ⲛ N2` where N2 modifies N1
                    subj_idxs.append(oi)
                    continue
                # 3. Post-verbal direct object: bare construct-state NP right after V,
                #    OR `PREP(ⲛ/ⲙⲙⲟ/ⲉ) + [ART]? + N` right after V (not N-genitive!)
                if oi > first_v:
                    if gov_marker is None and oi <= first_v + 2:
                        obj_idxs.append(oi)
                    elif (
                        gov_marker is not None
                        and gov_marker.pos == "PREP"
                        and gov_lem in {"ⲛ", "ⲙⲙⲟ", "ⲉ"}
                    ):
                        # Ensure the PREP governs the verb object, not a preceding noun
                        before_prep_idx = (gov_idx - 1) if gov_idx is not None else -1
                        if before_prep_idx >= 0 and orig_by_pos[
                            before_prep_idx
                        ].pos in {
                            "V",
                            "VIMP",
                            "PPERO",
                            "ADV",
                        }:
                            obj_idxs.append(oi)

            if not subj_idxs and not obj_idxs and not crel_obj_idxs:
                continue

            # Map clause's relative center in Coptic to search nearest Greek match
            cl_center = (cl_orig_idxs[0] + cl_orig_idxs[-1] + 1) / (2.0 * max(n_m, 1))

            # Check if aligned Greek verb in this window is Passive or Copular
            v_cands: set[str] = set()
            for vi in verb_idxs:
                v_cands |= (
                    cands_by_idx[vi]
                    if (cands_by_idx is not None and vi in cands_by_idx)
                    else self._morpheme_greek_candidates(orig_by_pos, vi)
                )
            matched_g_verbs = [
                (gi, g_bare_lems[gi], tagged[gi][1])
                for gi in range(n_g)
                if tagged[gi][1].pos == "V-" and g_bare_lems[gi] in v_cands
            ]
            # Pick Greek verb closest to clause's relative position
            clause_g_verb: tuple[int, str, GreekMorphFeatures] | None = None
            if matched_g_verbs:
                clause_g_verb = min(
                    matched_g_verbs,
                    key=lambda item: abs((item[0] + 0.5) / n_g - cl_center),
                )
            is_passive_clause = (
                clause_g_verb is not None and clause_g_verb[2].voice == "P"
            )
            is_copular_clause = (
                clause_g_verb is not None and clause_g_verb[1] in _COPULA_LEMMAS_BARE
            )
            if is_copular_clause:
                continue

            # Preferred oblique object case from IdiomAndValencyTable
            valency_case: str | None = None
            if clause_g_verb is not None:
                valency_case = self._verb_cases.get(clause_g_verb[1])

            def _find_greek_token_for_coptic(
                c_idx: int,
                exclude_g: set[int],
                *,
                _verb_anchor: float | None = (
                    (clause_g_verb[0] + 0.5) / n_g
                    if clause_g_verb is not None
                    else None
                ),
            ) -> int | None:
                cset = (
                    cands_by_idx[c_idx]
                    if (cands_by_idx is not None and c_idx in cands_by_idx)
                    else self._morpheme_greek_candidates(orig_by_pos, c_idx)
                )
                if not cset:
                    return None
                c_it = {_itacism_greek(c) for c in cset if len(c) >= 3}
                c_rel = (c_idx + 0.5) / max(n_m, 1)
                cands_g: list[int] = []
                for gi in range(n_g):
                    if gi in exclude_g:
                        continue
                    gmf = tagged[gi][1]
                    if gmf.pos not in {"N-", "NPROP", "A-", "RD", "RI"}:
                        continue
                    glb = g_bare_lems[gi]
                    if glb in cset or (
                        orig_by_pos[c_idx].pos == "NPROP"
                        and len(glb) >= 3
                        and _itacism_greek(glb) in c_it
                    ):
                        cands_g.append(gi)
                if not cands_g:
                    return None
                # Prefer token inside the same clause region around clause_g_verb
                anchor = _verb_anchor if _verb_anchor is not None else c_rel
                return min(
                    cands_g,
                    key=lambda gi: (
                        abs((gi + 0.5) / n_g - anchor)
                        + 0.35 * abs((gi + 0.5) / n_g - c_rel)
                    ),
                )

            used_g: set[int] = set()
            subj_g_hits: list[tuple[int, int]] = []
            obj_g_hits: list[tuple[int, int]] = []

            for si in subj_idxs:
                gi = _find_greek_token_for_coptic(si, used_g)
                if gi is not None:
                    used_g.add(gi)
                    subj_g_hits.append((si, gi))
            for oi in obj_idxs:
                gi = _find_greek_token_for_coptic(oi, used_g)
                if gi is not None:
                    used_g.add(gi)
                    obj_g_hits.append((oi, gi))

            def _is_prep_governed(gi: int) -> bool:
                if gi > 0 and tagged[gi - 1][1].pos == "P-":
                    return True
                if (
                    gi > 1
                    and tagged[gi - 1][1].pos == "RA"
                    and tagged[gi - 2][1].pos == "P-"
                ):
                    return True
                return False

            # Score individual role case alignment
            subj_bad = False
            obj_bad = False
            for si, gi in subj_g_hits:
                gmf = tagged[gi][1]
                glb = g_bare_lems[gi]
                if glb in _INDECLINABLE_BARE and gmf.case is None:
                    continue
                roles_checked += 1
                if is_passive_clause:
                    # Passive clause: Coptic active agent maps to `ὑπό/ἀπό` + Gen
                    ok = gmf.case in {"G", "D"} or gmf.case == "N"
                else:
                    ok = gmf.case == "N" and not _is_prep_governed(gi)
                if ok:
                    roles_matched += 1
                else:
                    subj_bad = True
                    diagnostics.append(
                        f"subj_case:{orig_by_pos[si].norm}->{words[gi]}({gmf.case})"
                    )

            for oi, gi in obj_g_hits:
                gmf = tagged[gi][1]
                glb = g_bare_lems[gi]
                if glb in _INDECLINABLE_BARE and gmf.case is None:
                    continue
                roles_checked += 1
                if is_passive_clause:
                    # Passive clause promotes Coptic object to Greek Nominative
                    ok = gmf.case in {"N", "A", "G", "D"}
                else:
                    if _is_prep_governed(gi):
                        ok = gmf.case in {"A", "G", "D"}
                    elif valency_case in {"G", "D"}:
                        ok = gmf.case in {valency_case, "A"}
                    else:
                        ok = gmf.case in {"A", "G", "D"}
                if ok:
                    roles_matched += 1
                else:
                    obj_bad = True
                    diagnostics.append(
                        f"obj_case:{orig_by_pos[oi].norm}->{words[gi]}({gmf.case})"
                    )

            # Explicit agent<->patient role-swap detector (active clauses):
            # Subject ended up oblique AND Object ended up Nominative!
            crel_role_swap = False
            if crel_obj_idxs and not is_passive_clause:
                used_rr: set[int] = set()
                for ci in crel_obj_idxs:
                    rel_v_idx = next(
                        (
                            vi
                            for vi in cl_orig_idxs
                            if vi > ci and orig_by_pos[vi].pos in {"V", "VBD", "VIMP"}
                        ),
                        None,
                    )
                    rel_g_verb = clause_g_verb
                    if rel_v_idx is not None:
                        rv_cands = (
                            cands_by_idx[rel_v_idx]
                            if (cands_by_idx is not None and rel_v_idx in cands_by_idx)
                            else self._morpheme_greek_candidates(orig_by_pos, rel_v_idx)
                        )
                        rv_hits = [
                            (gi, g_bare_lems[gi], tagged[gi][1])
                            for gi in range(n_g)
                            if tagged[gi][1].pos == "V-" and g_bare_lems[gi] in rv_cands
                        ]
                        if rv_hits:
                            rv_rel = (rel_v_idx + 0.5) / max(n_m, 1)
                            rel_g_verb = min(
                                rv_hits,
                                key=lambda item: abs((item[0] + 0.5) / n_g - rv_rel),
                            )
                    if rel_g_verb is not None and (
                        rel_g_verb[2].voice == "P"
                        or rel_g_verb[1] in _COPULA_LEMMAS_BARE
                    ):
                        continue

                    rr_cands = [
                        gi
                        for gi in range(n_g)
                        if gi not in used_rr and tagged[gi][1].pos == "RR"
                    ]
                    if not rr_cands:
                        continue

                    rr_gi: int | None = None
                    if rel_g_verb is not None:
                        vg_idx = rel_g_verb[0]
                        pre_rr = [gi for gi in rr_cands if vg_idx - 6 <= gi < vg_idx]
                        if pre_rr:
                            rr_gi = max(pre_rr)
                        else:
                            near_rr = [gi for gi in rr_cands if abs(gi - vg_idx) <= 6]
                            if near_rr:
                                rr_gi = min(near_rr, key=lambda gi: abs(gi - vg_idx))
                    else:
                        c_rel = (ci + 0.5) / max(n_m, 1)
                        valid_rr = [
                            gi
                            for gi in rr_cands
                            if any(
                                tagged[k][1].pos == "V-"
                                and tagged[k][1].mood in _FINITE_MOODS
                                and tagged[k][1].voice != "P"
                                and g_bare_lems[k] not in _COPULA_LEMMAS_BARE
                                for k in range(gi + 1, min(n_g, gi + 6))
                            )
                        ]
                        if valid_rr:
                            rr_gi = min(
                                valid_rr,
                                key=lambda gi: abs((gi + 0.5) / n_g - c_rel),
                            )

                    if rr_gi is None:
                        continue
                    # Exempt passive relative clauses (incl. OOV future passive + ὑπό)
                    if any(
                        tagged[k][1].pos == "P-" and g_bare_lems[k] == "υπο"
                        for k in range(rr_gi + 1, min(n_g, rr_gi + 6))
                    ):
                        continue
                    used_rr.add(rr_gi)
                    rr_mf = tagged[rr_gi][1]
                    if rr_mf.case is None:
                        continue
                    roles_checked += 1
                    # Acc/oblique RR (ὅν/ἥν/οὕς/...) or neuter N/A syncretic (ὅ/ἅ)
                    if rr_mf.case in {"A", "G", "D"} or (
                        rr_mf.case == "N" and rr_mf.gender == "N"
                    ):
                        roles_matched += 1
                    else:
                        obj_bad = True
                        crel_role_swap = True
                        diagnostics.append(
                            f"crel_obj_case:{orig_by_pos[ci].norm}->{words[rr_gi]}({rr_mf.case})"
                        )

            if not is_passive_clause and (crel_role_swap or (subj_bad and obj_bad)):
                if crel_role_swap:
                    swap_violations += 1
                    diagnostics.append("role_swap:crel_obj_nom")
                else:
                    # Verify distinct Greek lemmas swapped roles
                    s_oblique = any(
                        tagged[gi][1].case in {"A", "G", "D"} for _, gi in subj_g_hits
                    )
                    o_nom = any(tagged[gi][1].case == "N" for _, gi in obj_g_hits)
                    if s_oblique and o_nom:
                        swap_violations += 1
                        diagnostics.append(
                            f"role_swap:{[words[gi] for _, gi in subj_g_hits]}"
                            f"<->{[words[gi] for _, gi in obj_g_hits]}"
                        )

        role_match_rate = roles_matched / roles_checked if roles_checked > 0 else 1.0
        role_swap_flag = 1.0 if swap_violations > 0 else 0.0
        return role_match_rate, role_swap_flag, diagnostics

    # -----------------------------------------------------------------------
    # Axis 6: Contextual-Tagger-Backed Expanded Monolingual Agreement Critic
    # -----------------------------------------------------------------------

    def _effective_adj_gender(
        self, word: str, lem: str, mf: GreekMorphFeatures
    ) -> str | None:
        """Resolve 3-termination ``-ος`` adj gender vs. Viterbi syncretism."""
        if mf.pos != "A-" or mf.gender != "F":
            return mf.gender
        wb = _bare_greek(word)
        lb = _bare_greek(lem)
        # If Viterbi picked F via 2-termination syncretism on a 3-termination -ος
        # adjective whose -ος surface is NEVER attested as F in MorphGNT-train
        # and whose lemma has a distinct -α/-η feminine form, its true gender is M!
        if (
            wb.endswith("οσ")
            and wb not in self._attested_fem_adj_surfs
            and lb in self._lemmas_with_distinct_fem_adj
        ):
            return "M"
        return mf.gender

    def _cng_compatible(
        self,
        a: GreekMorphFeatures,
        b: GreekMorphFeatures,
        *,
        b_word: str = "",
        b_lem: str = "",
    ) -> bool:
        """Return True if Case, Number, and Gender of ``a`` and ``b`` agree."""
        if a.case and b.case and a.case != b.case:
            # Neuter Nominative and Accusative are morphologically identical across
            # all Koine declensions/demonstratives/articles (`ταῦτα τά σημεῖα`).
            if not (
                a.gender == "N" and b.gender == "N" and {a.case, b.case} == {"N", "A"}
            ):
                return False
        if a.number and b.number and a.number != b.number:
            return False
        b_gen = (
            self._effective_adj_gender(b_word, b_lem, b)
            if b.pos == "A-" and b_word
            else b.gender
        )
        if a.gender and b_gen and a.gender != b_gen:
            # Common-gender Koine nouns allow M/F agreement
            if _bare_greek(b_lem) in _COMMON_GENDER_BARE and {a.gender, b_gen} == {
                "M",
                "F",
            }:
                return True
            return False
        return True

    @staticmethod
    def _split_greek_clauses(
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]],
    ) -> list[tuple[int, int]]:
        """Segment tagged Greek tokens into Wackernagel-aware clause spans."""
        n = len(words)
        if n == 0:
            return []
        starts: set[int] = {0}
        for i in range(1, n):
            pos_i = tagged[i][1].pos
            lb = _bare_greek(tagged[i][0])
            wb = _bare_greek_keep_apos(words[i])
            is_break_tok = pos_i in {"C-", "RR", "D-"} and (
                lb in _CLAUSE_BREAKS_BARE or wb in _CLAUSE_BREAKS_BARE
            )
            if is_break_tok:
                # Don't break inside `NP1 καί NP2` coordination when no finite verb
                # appeared between previous start and `καί`, or right after verb.
                if lb == "και" and i + 1 < n:
                    # Check if a finite verb already occurred in current clause
                    prev_s = max(s for s in starts if s <= i)
                    has_v_before = any(
                        tagged[k][1].pos == "V-" and tagged[k][1].mood in _FINITE_MOODS
                        for k in range(prev_s, i)
                    )
                    has_v_after = any(
                        tagged[k][1].pos == "V-" and tagged[k][1].mood in _FINITE_MOODS
                        for k in range(i + 1, min(n, i + 7))
                    )
                    if not (has_v_before and has_v_after):
                        continue
                starts.add(i)
            elif pos_i == "C-" and wb in {"δε", "δ’", "γαρ", "ουν"} and i >= 2:
                # Wackernagel postpositive: new clause starts at i - 1
                starts.add(i - 1)
        sorted_s = sorted(starts)
        spans: list[tuple[int, int]] = []
        for idx, st in enumerate(sorted_s):
            en = sorted_s[idx + 1] if idx + 1 < len(sorted_s) else n
            if st < en:
                spans.append((st, en))
        return spans

    def detect_tagged_agreement_violations(
        self,
        words: Sequence[str],
        tagged: Sequence[tuple[str, GreekMorphFeatures]] | None = None,
    ) -> list[TaggedAgreementViolation]:
        """Detect high-precision Koine agreement violations using contextual tags."""
        n = len(words)
        if n < 2:
            return []
        tags = list(tagged) if tagged is not None else self.tag_words(words)
        bare_w = [_bare_greek(w) for w in words]
        bare_wa = [_bare_greek_keep_apos(w) for w in words]
        bare_l = [_bare_greek(lem) for lem, _ in tags]
        violations: list[TaggedAgreementViolation] = []

        # --- Check 1: Definite Article + Head (skip sandwiched genitives/postpos) ---
        for i in range(n - 1):
            m0 = tags[i][1]
            if m0.pos != "RA":
                continue
            # Skip postpositives (`δέ`, `γάρ`, `οὖν`, `μέν`) right after article
            j = i + 1
            while j < n and bare_wa[j] in _POSTPOSITIVES_BARE:
                j += 1
            if j >= n:
                continue
            w1 = words[j]
            l1, m1 = tags[j]
            bl1 = bare_l[j]
            if bare_w[j] in _INDECLINABLE_BARE or bl1 in _INDECLINABLE_BARE:
                continue
            # Skip articular infinitive (`τό φαγεῖν`, `ἐν τῷ εἶναι`)
            if m1.pos == "V-" and m1.mood == "N":
                continue
            # Skip articular prep/adv phrases (`ὁ ἐν οὐρανοῖς`, `οἱ τότε`,
            # `ὁ μή πιστεύων`, `οἱ περί αὐτόν`)
            if m1.pos in {"P-", "D-", "C-", "RA"}:
                continue
            # Only check nominal/adjectival/participial heads
            is_head_pos = m1.pos in {"N-", "NPROP", "A-"} or (
                m1.pos == "V-" and m1.mood == "P"
            )
            if not is_head_pos:
                continue

            if not self._cng_compatible(m0, m1, b_word=w1, b_lem=l1):
                # Exempt sandwiched attributive modifier / genitive / object when an
                # agreeing head follows within 3 tokens (e.g. `ὁ φαῦλα πράσσων`,
                # `ὁ τοῦ θεοῦ υἱός`, `ἡ τοῦ κόσμου σοφία`)!
                has_later_head = False
                for k in range(j + 1, min(n, j + 4)):
                    lk, mk = tags[k]
                    if mk.pos in {"C-", "P-"} and bare_wa[k] not in _POSTPOSITIVES_BARE:
                        break
                    if (
                        mk.pos in {"N-", "NPROP", "A-"}
                        or (mk.pos == "V-" and mk.mood == "P")
                    ) and self._cng_compatible(m0, mk, b_word=words[k], b_lem=lk):
                        has_later_head = True
                        break
                if has_later_head:
                    continue
                # Exempt elliptic possessive `RA + Gen` (`τά τοῦ Καίσαρος`, `τῶν Χλόης`,
                # `οἱ τοῦ Χριστοῦ`) when `m1.case == "G"` and `m0.case != "G"`
                if (
                    m1.case == "G"
                    and m0.case in {"N", "A", "D"}
                    and ((l1 and l1[0].isupper()) or m0.gender == "N")
                ):
                    continue
                # Exempt plural article + `G`-case sandwiched proper name
                if m1.case == "G" and w1[0].isupper():
                    continue
                violations.append(
                    TaggedAgreementViolation(
                        kind="art_head",
                        index=i,
                        target_index=j,
                        detail=(
                            f"{words[i]}({m0.case}{m0.number}{m0.gender}) "
                            f"{w1}({m1.case}{m1.number}{m1.gender})"
                        ),
                    )
                )

        # --- Check 2: Strict + Multi-Case Preposition Case Legality ---
        for i in range(n - 1):
            m0 = tags[i][1]
            if m0.pos != "P-":
                continue
            allowed = _STRICT_PREP_CASES.get(bare_wa[i]) or _STRICT_PREP_CASES.get(
                bare_l[i]
            )
            # Every Greek preposition forbids Nominative (`N`)
            allowed_cases = (
                allowed if allowed is not None else frozenset({"G", "D", "A"})
            )
            # Skip postpositives right after preposition (rare)
            j = i + 1
            while j < n and bare_wa[j] in _POSTPOSITIVES_BARE:
                j += 1
            if j >= n:
                continue
            l1, m1 = tags[j]
            if bare_w[j] in _INDECLINABLE_BARE or bare_l[j] in _INDECLINABLE_BARE:
                continue
            # Skip articular infinitive (`εἰς τό φαγεῖν`, `ἐν τῷ εἶναι`, `διά τό ...`)
            if m1.pos == "RA" and any(
                tags[k][1].pos == "V-" and tags[k][1].mood == "N"
                for k in range(j + 1, min(n, j + 4))
            ):
                continue
            # Check case-bearing object (RA, N-, A-, RP, RD, RI, RR, V-P)
            if m1.case is not None and m1.pos in {
                "RA",
                "N-",
                "NPROP",
                "A-",
                "RP",
                "RD",
                "RI",
                "RR",
            }:
                if m1.case not in allowed_cases:
                    # Exempt neuter N/A syncretism when A is allowed
                    if m1.gender == "N" and m1.case == "N" and "A" in allowed_cases:
                        continue
                    # Exempt sandwiched genitive before agreeing object (`ἐν αὐτοῦ τῷ`)
                    if (
                        m1.case == "G"
                        and j + 1 < n
                        and tags[j + 1][1].case in allowed_cases
                    ):
                        continue
                    cases_str = "".join(sorted(allowed_cases))
                    violations.append(
                        TaggedAgreementViolation(
                            kind="prep_case",
                            index=i,
                            target_index=j,
                            detail=f"{words[i]}({cases_str}) {words[j]}({m1.case})",
                        )
                    )

        # --- Check 3: Demonstrative / Quantifier <-> Noun Agreement ---
        _DEM_LEMMAS = frozenset({"ουτοσ", "εκεινοσ"})
        _QUANT_AGREE_LEMMAS = frozenset({"πασ", "απασ", "ολοσ", "εισ"})
        for i in range(n):
            _li, mi = tags[i]
            bli = bare_l[i]
            # Pattern 3a: DEM / QUANT immediately before `RA + N-`
            if (bli in _DEM_LEMMAS or bli in _QUANT_AGREE_LEMMAS) and i + 2 < n:
                _l_ra, m_ra = tags[i + 1]
                l_hd, m_hd = tags[i + 2]
                if m_ra.pos == "RA" and m_hd.pos in {"N-", "NPROP"}:
                    if (
                        bare_w[i + 2] in _INDECLINABLE_BARE
                        or bare_l[i + 2] in _INDECLINABLE_BARE
                    ):
                        continue
                    # Exempt partitive genitive (`εἷς τῶν μαθητῶν`, `πᾶς τῶν...`)
                    if (
                        bli in _QUANT_AGREE_LEMMAS
                        and m_ra.case == "G"
                        and mi.case != "G"
                    ):
                        continue
                    # Exempt substantive neuter `τοῦτο`/`ταῦτα`/`πάντα` as separate
                    # clause argument (e.g. `ταῦτα ὁ Ἰησοῦς εἶπεν`, `πάντα ὁ πατήρ`)
                    if mi.gender == "N" and m_ra.case == "N" and mi.case in {"A", "N"}:
                        if bare_w[i] in {"τουτο", "ταυτα", "παντα", "παν"}:
                            continue
                    # Exempt oblique substantive DEM/QUANT before Nom `RA` (`τούτῳ ὁ`)
                    if mi.case in {"D", "G"} and m_ra.case == "N":
                        continue
                    if not self._cng_compatible(mi, m_ra) or not self._cng_compatible(
                        mi, m_hd, b_word=words[i + 2], b_lem=l_hd
                    ):
                        violations.append(
                            TaggedAgreementViolation(
                                kind="dem_quant_agree",
                                index=i,
                                target_index=i + 2,
                                detail=(
                                    f"{words[i]}({mi.case}{mi.number}{mi.gender}) "
                                    f"{words[i + 1]} {words[i + 2]}"
                                    f"({m_hd.case}{m_hd.number}{m_hd.gender})"
                                ),
                            )
                        )
            # Pattern 3b: `RA + N-` followed by post-nominal DEM (`ὁ ἄνθρωπος οὗτος`)
            if (
                mi.pos == "RA"
                and i + 2 < n
                and tags[i + 1][1].pos in {"N-", "NPROP"}
                and bare_l[i + 2] in _DEM_LEMMAS
            ):
                l_hd, m_hd = tags[i + 1]
                l_dm, m_dm = tags[i + 2]
                if (
                    bare_w[i + 1] in _INDECLINABLE_BARE
                    or bare_l[i + 1] in _INDECLINABLE_BARE
                ):
                    continue
                # Skip if DEM starts a new nominal predicate (`... οὗτος ἐστίν`) or
                # modifies a following noun (`ὁ υἱός τοῦ θεοῦ οὗτος ὁ ...`)
                if i + 3 < n and (
                    bare_l[i + 3] in _COPULA_LEMMAS_BARE
                    or tags[i + 3][1].pos in {"RA", "N-"}
                ):
                    continue
                # Only check when DEM is in same case (not a separate clause argument
                # like `ὁ ἄνθρωπος τοῦτο εἶπεν`!)
                if m_dm.case == m_hd.case and not self._cng_compatible(
                    m_hd, m_dm, b_word=words[i + 2], b_lem=l_dm
                ):
                    violations.append(
                        TaggedAgreementViolation(
                            kind="dem_quant_agree",
                            index=i + 1,
                            target_index=i + 2,
                            detail=(
                                f"{words[i + 1]}"
                                f"({m_hd.case}{m_hd.number}{m_hd.gender}) "
                                f"{words[i + 2]}"
                                f"({m_dm.case}{m_dm.number}{m_dm.gender})"
                            ),
                        )
                    )

        # --- Check 4, 5, 6: Clause-local SV/VS, Pron-Verb, & Predicates ---
        clause_spans = self._split_greek_clauses(words, tags)
        for st, en in clause_spans:
            cl_verbs: list[int] = [
                k
                for k in range(st, en)
                if tags[k][1].pos == "V-" and tags[k][1].mood in _FINITE_MOODS
            ]
            # Detect compound coordinated subjects (`A καί B`) in this clause
            has_coord_subj = False
            for k in range(st + 1, en - 1):
                if bare_l[k] == "και":
                    left_nom = any(
                        tags[p][1].case == "N" for p in range(max(st, k - 2), k)
                    )
                    right_nom = any(
                        tags[p][1].case == "N" for p in range(k + 1, min(en, k + 3))
                    )
                    if left_nom and right_nom:
                        has_coord_subj = True
                        break

            # 4A. 1st/2nd-person Nominative personal pronoun <-> finite verb agreement
            for k in range(st, en):
                lk, mk = tags[k]
                blk = bare_l[k]
                if (
                    mk.pos == "RP"
                    and mk.case == "N"
                    and blk in {"εγω", "συ"}
                    and mk.number
                ):
                    exp_p = "1" if blk == "εγω" else "2"
                    exp_n = mk.number
                    # Skip if coordinated (`ἐγώ καί ὁ πατήρ ἕν ἐσμεν`)
                    if has_coord_subj:
                        continue
                    # Find nearest finite verb in clause (preferring following verb)
                    after_vs = [vk for vk in cl_verbs if vk > k]
                    before_vs = [vk for vk in cl_verbs if vk < k]
                    target_v = (
                        after_vs[0]
                        if after_vs
                        else (before_vs[-1] if before_vs else None)
                    )
                    if target_v is not None:
                        vm = tags[target_v][1]
                        if (
                            vm.person
                            and vm.number
                            and (vm.person != exp_p or vm.number != exp_n)
                        ):
                            # Don't flag across a speech verb (`εἶπεν αὐτῷ σύ ...`)
                            if target_v < k and bare_l[target_v] in _SPEECH_INTRO_BARE:
                                continue
                            violations.append(
                                TaggedAgreementViolation(
                                    kind="pron_verb_agree",
                                    index=k,
                                    target_index=target_v,
                                    detail=(
                                        f"{words[k]}({exp_p}{exp_n}) .. "
                                        f"{words[target_v]}({vm.person}{vm.number})"
                                    ),
                                )
                            )

            # 4B. Pre-verbal SV AND Post-verbal VS 3rd-person Subject-Verb Agreement
            for v_idx in cl_verbs:
                _vl, vm = tags[v_idx]
                if vm.person != "3" or vm.number not in {"S", "P"}:
                    continue
                if bare_l[v_idx] in _COPULA_LEMMAS_BARE:
                    # Copula can have inverted subject/predicate of different numbers
                    # only check when ALL nominatives in clause clash in number
                    pass

                # Pre-verbal SV subject: look back up to 5 tokens in same clause
                pre_subj: int | None = None
                for k in range(v_idx - 1, max(st - 1, v_idx - 6), -1):
                    mk = tags[k][1]
                    if mk.pos == "V-" and mk.mood in _FINITE_MOODS:
                        break
                    if mk.pos in {"N-", "NPROP"} and mk.case == "N" and mk.number:
                        # Skip vocative/address nouns
                        if bare_w[k] in _INDECLINABLE_BARE:
                            break
                        pre_subj = k
                        break

                # Post-verbal VS subject: look forward up to 4 tokens in same clause
                post_subj: int | None = None
                if pre_subj is None and not (
                    bare_l[v_idx] in _SPEECH_INTRO_BARE
                    and v_idx + 1 < en
                    and bare_l[v_idx + 1] == "οτι"
                ):
                    for k in range(v_idx + 1, min(en, v_idx + 5)):
                        mk = tags[k][1]
                        if mk.pos == "V-" and mk.mood in _FINITE_MOODS:
                            break
                        if mk.pos == "P-":
                            # Skip PP right after verb; stop adjacent VS lookup
                            break
                        if mk.pos in {"N-", "NPROP"} and mk.case == "N" and mk.number:
                            if bare_w[k] in _INDECLINABLE_BARE:
                                break
                            # Require definite article `RA(N)` OR unambiguous Nom form
                            # directly after verb (or after 1 postpos/dative pronoun)
                            has_nom_ra = (
                                k > v_idx + 1
                                and tags[k - 1][1].pos == "RA"
                                and tags[k - 1][1].case == "N"
                            )
                            is_adj_v = k <= v_idx + 2
                            if has_nom_ra or is_adj_v:
                                post_subj = k
                            break

                for subj_kind, s_idx in (
                    ("subj_verb_sv", pre_subj),
                    ("subj_verb_vs", post_subj),
                ):
                    if s_idx is None:
                        continue
                    _sl, sm = tags[s_idx]
                    s_bare = bare_l[s_idx]
                    if s_bare in _COLLECTIVE_NOUNS_BARE:
                        continue
                    # Neuter Plural + 3sg verb is 100% grammatical in Koine Greek!
                    if sm.number == "P" and sm.gender == "N" and vm.number == "S":
                        continue
                    # Plural M/F subject + 3sg verb -> VIOLATION!
                    if (
                        sm.number == "P"
                        and sm.gender in {"M", "F"}
                        and vm.number == "S"
                        and not has_coord_subj
                    ):
                        # Make sure no other singular Nom subject exists in the clause
                        other_sg = any(
                            k != s_idx
                            and tags[k][1].pos in {"N-", "NPROP", "RD", "RI", "RR"}
                            and tags[k][1].case == "N"
                            and tags[k][1].number == "S"
                            for k in range(st, en)
                        )
                        if not other_sg:
                            violations.append(
                                TaggedAgreementViolation(
                                    kind=subj_kind,
                                    index=s_idx,
                                    target_index=v_idx,
                                    detail=(
                                        f"{words[s_idx]}(P/{sm.gender}) .. "
                                        f"{words[v_idx]}(3S)"
                                    ),
                                )
                            )
                    # Singular subject + 3pl verb -> VIOLATION (when not coordinated!)
                    elif sm.number == "S" and vm.number == "P" and not has_coord_subj:
                        other_pl = any(
                            k != s_idx
                            and tags[k][1].pos
                            in {"N-", "NPROP", "RD", "RI", "RR", "A-"}
                            and tags[k][1].case == "N"
                            and tags[k][1].number == "P"
                            for k in range(st, en)
                        )
                        if not other_pl:
                            violations.append(
                                TaggedAgreementViolation(
                                    kind=subj_kind,
                                    index=s_idx,
                                    target_index=v_idx,
                                    detail=f"{words[s_idx]}(S) .. {words[v_idx]}(3P)",
                                )
                            )

            # 5. Predicate Adjective / Participle Gender & Number Agreement
            #    Covers: (a) PRED + [COP]? + SUBJ (`μακαρία ἐστίν ὁ ἄνθρωπος`,
            #    `μακάριος ἡ κοιλία`), (b) SUBJ + [COP]? + PRED (`ἡ εἰκών φανερόν`,
            #    `ἡ βασιλεία ὅμοιος ἐστίν`, `ἐγώ εἰμι ἀγαθοί`).
            for k in range(st, en):
                lk, mk = tags[k]
                blk = bare_l[k]
                is_pred_adj = (
                    mk.pos == "A-"
                    and mk.case == "N"
                    and blk in _PRED_ADJ_CHECK_BARE
                    and not (k > st and tags[k - 1][1].pos == "RA")
                )
                is_pred_ptcp = (
                    mk.pos == "V-"
                    and mk.mood == "P"
                    and mk.voice in {"P", "M"}
                    and mk.case == "N"
                    and not (k > st and tags[k - 1][1].pos == "RA")
                )
                if not (is_pred_adj or is_pred_ptcp):
                    continue
                # Must not be governed by a preposition
                if k > st and tags[k - 1][1].pos == "P-":
                    continue
                p_gen = self._effective_adj_gender(words[k], lk, mk)
                p_num = mk.number
                if not p_num:
                    continue

                # Frame 5a: PRED + [COP]? + [RA]? + SUBJ(N) (`μακαρία ἐστίν ὁ ...`)
                has_cop_after = k + 1 < en and bare_l[k + 1] in {"ειμι", "γινομαι"}
                is_beatitude = blk in {"μακαριοσ", "ταλαιπωροσ", "ομοιοσ"}
                if has_cop_after or is_beatitude:
                    search_s = k + 2 if has_cop_after else k + 1
                    subj_k: int | None = None
                    if search_s < en:
                        if (
                            tags[search_s][1].pos == "RA"
                            and tags[search_s][1].case == "N"
                        ):
                            if (
                                search_s + 1 < en
                                and tags[search_s + 1][1].pos in {"N-", "NPROP"}
                                and tags[search_s + 1][1].case == "N"
                            ):
                                subj_k = search_s + 1
                        elif (
                            tags[search_s][1].pos in {"N-", "NPROP"}
                            and tags[search_s][1].case == "N"
                        ):
                            subj_k = search_s
                    if subj_k is not None:
                        _sl, sm = tags[subj_k]
                        if (
                            bare_w[subj_k] not in _INDECLINABLE_BARE
                            and sm.number
                            and sm.gender
                        ):
                            num_clash = p_num != sm.number
                            subj_has_ra = (
                                subj_k > st and tags[subj_k - 1][1].pos == "RA"
                            )
                            gen_clash = (
                                p_gen is not None
                                and p_gen != sm.gender
                                and not (
                                    not subj_has_ra
                                    and bare_l[subj_k] in _COMMON_GENDER_BARE
                                    and {p_gen, sm.gender} == {"M", "F"}
                                )
                            )
                            # Exempt generic neuter singular predicate (`καλόν ἐστίν`)
                            # ONLY when NOT explicit beatitude/parable adj
                            if (num_clash or gen_clash) and not (
                                not is_beatitude and p_gen == "N" and p_num == "S"
                            ):
                                violations.append(
                                    TaggedAgreementViolation(
                                        kind="pred_agree",
                                        index=k,
                                        target_index=subj_k,
                                        detail=(
                                            f"{words[k]}({p_num}/{p_gen}) .. "
                                            f"{words[subj_k]}({sm.number}/{sm.gender})"
                                        ),
                                    )
                                )
                                continue

                # Frame 5b: SUBJ(N) + [COP]? + PRED + [COP]?
                has_cop_nearby = (
                    (k > st and bare_l[k - 1] in {"ειμι", "γινομαι"})
                    or (k + 1 < en and bare_l[k + 1] in {"ειμι", "γινομαι"})
                    or is_beatitude
                )
                if has_cop_nearby:
                    # Find nearest preceding Nominative subject in same clause
                    # without crossing a non-copula finite verb
                    prev_subj: int | None = None
                    for s_i in range(k - 1, max(st - 1, k - 6), -1):
                        ms = tags[s_i][1]
                        if (
                            ms.pos == "V-"
                            and ms.mood in _FINITE_MOODS
                            and bare_l[s_i] not in {"ειμι", "γινομαι"}
                        ):
                            break
                        if (
                            ms.pos in {"N-", "NPROP", "RP"}
                            and ms.case == "N"
                            and ms.number
                        ):
                            if ms.pos == "RP" and bare_l[s_i] not in {"εγω", "συ"}:
                                continue
                            prev_subj = s_i
                            break
                    if prev_subj is not None:
                        _sl, sm = tags[prev_subj]
                        if bare_w[prev_subj] in _INDECLINABLE_BARE:
                            continue
                        if sm.pos == "RP":
                            if sm.number and p_num != sm.number:
                                violations.append(
                                    TaggedAgreementViolation(
                                        kind="pred_agree",
                                        index=prev_subj,
                                        target_index=k,
                                        detail=(
                                            f"{words[prev_subj]}({sm.number}) .. "
                                            f"{words[k]}({p_num}/{p_gen})"
                                        ),
                                    )
                                )
                        elif sm.number and sm.gender:
                            num_clash = p_num != sm.number
                            subj_has_ra = (
                                prev_subj > st and tags[prev_subj - 1][1].pos == "RA"
                            )
                            gen_clash = (
                                p_gen is not None
                                and p_gen != sm.gender
                                and not (
                                    not subj_has_ra
                                    and bare_l[prev_subj] in _COMMON_GENDER_BARE
                                    and {p_gen, sm.gender} == {"M", "F"}
                                )
                            )
                            # Exempt neuter sg substantive predicate (`καλόν ἐστίν`)
                            # unless `φανερόν`/`κρυπτόν`/`ὅμοιος`/`μακάριος`/participle
                            if num_clash or gen_clash:
                                if (
                                    not num_clash
                                    and p_gen == "N"
                                    and p_num == "S"
                                    and blk
                                    in {
                                        "καλοσ",
                                        "αγαθοσ",
                                        "δυνατοσ",
                                        "αδυνατοσ",
                                        "αξιοσ",
                                    }
                                ):
                                    continue
                                violations.append(
                                    TaggedAgreementViolation(
                                        kind="pred_agree",
                                        index=prev_subj,
                                        target_index=k,
                                        detail=(
                                            f"{words[prev_subj]}"
                                            f"({sm.number}/{sm.gender}) .. "
                                            f"{words[k]}({p_num}/{p_gen})"
                                        ),
                                    )
                                )

        # --- Check 7: Conservative Empirical Verb Object-Case Valency ---
        if self._verb_cases:
            for i in range(n - 1):
                _li, mi = tags[i]
                if mi.pos != "V-" or mi.voice == "P":
                    continue
                req_case = self._verb_cases.get(bare_l[i])
                # Only enforce high-precision non-accusative (Dative/Genitive) verb
                # frames (`δουλεύω`+D, `λατρεύω`+D, `βοηθέω`+D, `γέμω`+G, `κυριεύω`+G)
                # to prevent false positives on transitive verbs taking dative IO or
                # partitive genitives!
                if req_case not in {"D", "G"}:
                    continue
                if mi.voice == "A" and bare_l[i] in _ACTIVE_ACC_ALLOWED_VERBS_BARE:
                    continue
                # Look for immediate overt bare noun object (no prep or clause break)
                for k in range(i + 1, min(n, i + 4)):
                    lk, mk = tags[k]
                    if mk.pos in {"P-", "C-", "V-"} or bare_l[k] in _CLAUSE_BREAKS_BARE:
                        break
                    if mk.pos == "N-" and mk.case is not None:
                        if (
                            bare_w[k] in _INDECLINABLE_BARE
                            or bare_l[k] in _ADVERBIAL_TIME_NOUNS_BARE
                        ):
                            break
                        if mk.case == "A":
                            violations.append(
                                TaggedAgreementViolation(
                                    kind="verb_valency",
                                    index=i,
                                    target_index=k,
                                    detail=f"{words[i]}({req_case}) {words[k]}(A)",
                                )
                            )
                        break

        return violations

    # -----------------------------------------------------------------------
    # Main Entry Points
    # -----------------------------------------------------------------------

    def verify(
        self,
        morphemes: Sequence[CopticMorpheme],
        greek_text: str,
    ) -> SemanticVerificationReport:
        """Run all 7 bidirectional semantic & morphological verification axes."""
        words = _split_greek_words(greek_text)
        n_words = len(words)
        tagged = self.tag_words(words) if words else []
        (
            clauses,
            src_nodes,
            func_budget,
            nprop_itacism,
            cands_by_idx,
            cop_neg_events,
        ) = self._analyze_coptic(morphemes)

        # Axis 1: Bidirectional Lexical Grounding + Clause Coverage
        (
            src_rec,
            tgt_prec,
            bidir_f1,
            min_cl_rec,
            dropped_cl_cnt,
            dropped_cl_rate,
            clause_recalls,
            ungrounded_lemmas,
            n_src_content,
            n_tgt_content,
        ) = self._compute_lexical_grounding(
            morphemes, clauses, words, tagged, src_nodes, func_budget, nprop_itacism
        )

        # Axis 2: Fixed Polarity & Koine Mood Legality
        n_cop_neg = len(cop_neg_events)
        n_grc_neg = self._count_greek_negations_tagged(words, tagged)
        neg_denom = max(n_cop_neg, n_grc_neg, 1)
        neg_missing_rate = max(0, n_cop_neg - n_grc_neg) / neg_denom
        neg_extra_rate = max(0, n_grc_neg - n_cop_neg) / neg_denom
        neg_error_rate = abs(n_cop_neg - n_grc_neg) / neg_denom
        neg_exact_match = 1.0 if n_cop_neg == n_grc_neg else 0.0
        neg_mood_err_rate, mood_viols = self._check_koine_mood_legality(words, tagged)

        # Axis 3: Morphological Feature Alignment
        pn_match, tam_match, vimp_match = self._compute_morph_alignment(
            morphemes, tagged
        )

        # Axis 4: Quantifier & Proper-Name Entity Parity
        quant_parity, nprop_diff, nprop_subj_ok = (
            self._compute_quantifier_and_nprop_parity(
                morphemes, words, tagged, cands_by_idx=cands_by_idx
            )
        )

        # Axis 5: Agent / Patient Role Consistency
        role_match, role_swap, role_diags = self._compute_role_consistency(
            morphemes, clauses, words, tagged, cands_by_idx=cands_by_idx
        )

        # Axis 6: Contextual-Tagger-Backed Expanded Monolingual Agreement Critic
        agree_viols = self.detect_tagged_agreement_violations(words, tagged)
        tagged_agree_err_rate = len(agree_viols) / max(n_words, 1)

        # Axis 7: Structural Completeness & Anti-Degeneracy
        if n_src_content == 0:
            len_ratio_err = 0.0 if n_tgt_content == 0 else min(1.0, n_tgt_content / 4.0)
        else:
            ratio = n_tgt_content / n_src_content
            if ratio < 0.65:
                len_ratio_err = min(1.0, (0.65 - ratio) / 0.65)
            elif ratio > 1.50:
                len_ratio_err = min(1.0, (ratio - 1.50) / 1.50)
            else:
                len_ratio_err = 0.0

        adj_rep = count_spurious_adjacent_word_repeats(words, morphemes)
        phr_rep = count_spurious_phrase_repeats(words, morphemes)
        rep_err_rate = min(1.0, (adj_rep + phr_rep) / max(n_words, 1))

        # Principled length-normalized composite semantic score
        # (positive faithfulness signals minus explicit linguistic error penalties)
        composite = (
            0.30 * bidir_f1
            + 0.12 * min_cl_rec
            + 0.14 * pn_match
            + 0.08 * tam_match
            + 0.06 * vimp_match
            + 0.08 * quant_parity
            + 0.10 * nprop_subj_ok
            + 0.12 * role_match
            - 0.35 * neg_error_rate
            - 0.30 * neg_mood_err_rate
            - 0.25 * nprop_diff
            - 0.45 * role_swap
            - 0.60 * tagged_agree_err_rate
            - 0.20 * dropped_cl_rate
            - 0.15 * len_ratio_err
            - 0.25 * rep_err_rate
        )
        if n_words == 0 and n_src_content > 0:
            composite = -1.0

        return SemanticVerificationReport(
            src_lex_recall=src_rec,
            tgt_lex_precision=tgt_prec,
            bidir_lex_f1=bidir_f1,
            min_clause_recall=min_cl_rec,
            dropped_clause_count=dropped_cl_cnt,
            dropped_clause_rate=dropped_cl_rate,
            neg_missing_rate=neg_missing_rate,
            neg_extra_rate=neg_extra_rate,
            neg_error_rate=neg_error_rate,
            neg_exact_match=neg_exact_match,
            neg_mood_error_rate=neg_mood_err_rate,
            morph_person_num_match=pn_match,
            morph_mood_tense_match=tam_match,
            morph_vimp_match=vimp_match,
            quantifier_parity=quant_parity,
            nprop_count_diff=nprop_diff,
            nprop_subject_nom_ok=nprop_subj_ok,
            role_match_rate=role_match,
            role_swap_violation=role_swap,
            tagged_agree_error_rate=tagged_agree_err_rate,
            content_len_ratio_err=len_ratio_err,
            repetition_error_rate=rep_err_rate,
            composite_semantic_score=composite,
            word_count=n_words,
            coptic_neg_count=n_cop_neg,
            greek_neg_count=n_grc_neg,
            agree_violations=agree_viols,
            mood_violations=mood_viols,
            role_diagnostics=role_diags,
            clause_recalls=clause_recalls,
            ungrounded_greek_lemmas=ungrounded_lemmas,
            tagged_tokens=[
                (w, lem, mf.signature())
                for w, (lem, mf) in zip(words, tagged, strict=True)
            ],
        )

    def score_features(
        self,
        morphemes: Sequence[CopticMorpheme],
        greek_text: str,
    ) -> dict[str, float]:
        """Convenience wrapper returning the flat numeric feature dict."""
        return self.verify(morphemes, greek_text).to_features()
