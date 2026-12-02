# SPDX-License-Identifier: Apache-2.0
"""Zero-leakage parallel/monolingual corpus builder & canonical serialization.

Strictly uses NT TRAIN (`nt-split-v1.json`), Sahidic OT x Swete LXX, Swete LXX
monolingual verses, and CCL/DDGLC loanwords. Never touches NT holdout, Dilley
Thomas, or P.Oxy. fragment witnesses during training.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from zetodos_thomas.align.lemma_aligner import (
    LexicalCandidate,
    LexicalTranslationModel,
    _coptic_ao_key,
    _coptic_orth_key,
)
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.download import STRONGS_XML_FILENAME
from zetodos_thomas.ingest.holdouts import (
    assert_clean_training_unit,
    clean_nt_train_ids,
    greek_token_ngrams,
    load_nt_split,
    shares_greek_token_ngram,
)
from zetodos_thomas.ingest.koine_patristics import load_all_patristic_koine_sentences
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs, parse_swete_file
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.gloss_bridge import (
    NativeGlossMatch,
    build_ccl_strongs_bridge,
)
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.reconstruct.chunker import chunk_unit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit
from zetodos_thomas.schemas.source import UnitKind

KNOWN_COPTIC_POS: tuple[str, ...] = (
    "ART",
    "PPERS",
    "PPERO",
    "PPOS",
    "PPERI",
    "PDEM",
    "PINT",
    "N",
    "NPROP",
    "V",
    "VSTAT",
    "VBD",
    "VIMP",
    "PREP",
    "CONJ",
    "PTC",
    "ADV",
    "NEG",
    "EXIST",
    "COP",
    "CREL",
    "CCIRC",
    "CFOC",
    "APST",
    "FUT",
    "CPRET",
    "AAOR",
    "ACONJ",
    "ACONJ_PPERS",
    "ACOND",
    "ACOND_PPERS",
    "AOPT",
    "AOPT_PPERS",
    "ACAUS",
    "AJUS",
    "ALIM",
    "APREC",
    "AFUTCONJ",
    "ANEGPST",
    "ANEGAOR",
    "ANEGJUS",
    "ANEGOPT",
    "ANY",
    "NUM",
    "IMOD",
    "PUNCT",
    "OTHER",
)

_KNOWN_POS_SET = frozenset(KNOWN_COPTIC_POS)
_CONTENT_LEM_POS = frozenset({"N", "NPROP", "V", "VSTAT", "VBD", "VIMP", "ADV", "NUM"})
_EXPLICIT_POS_TAGS = frozenset({"VSTAT", "VIMP", "NPROP"})
_EXPLICIT_POS_TAGS_V5 = frozenset(
    {
        "VSTAT",
        "VIMP",
        "NPROP",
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
_LOAN_HINT_POS = frozenset({"N", "NPROP", "V", "VSTAT", "VIMP", "ADV"})
_ASSIMILATED_PRENOMINAL_PREPS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ⲙ", "ⲛ"),
        ("ⲣ", "ⲛ"),
        ("ⲗ", "ⲛ"),
        ("ϩⲙ", "ϩⲛ"),
        ("ⲉϫⲙ", "ⲉϫⲛ"),
        ("ϩⲓϫⲙ", "ϩⲓϫⲛ"),
        ("ϩⲁⲧⲙ", "ϩⲁⲧⲛ"),
        ("ϩⲓⲣⲙ", "ϩⲓⲣⲛ"),
    }
)
_CLAUSE_SPLIT_NORMS = frozenset({"ⲁⲩⲱ", "ϫⲉ", "ϩⲟⲧⲁⲛ", "ⲉϣⲱⲡⲉ", "ⲁⲗⲗⲁ", "ⲉⲓⲉ", "ⲧⲟⲧⲉ"})
_POSTPOSITIVE_COPTIC_NORMS = frozenset({"ⲇⲉ", "ⲅⲁⲣ", "ϭⲉ", "ⲙⲉⲛ", "ⲟⲩⲛ"})
_NO_SPLIT_AFTER_NORMS = frozenset({"ϩⲓⲛⲁ", "ϫⲉ", "ⲧⲟⲧⲉ"})
_ASCII_OCR_RE = re.compile(r"[A-Za-z0-9]")
_GREEK_STRIP_RE = re.compile(r"[\[\]<>«»\"“”„†‡*]+")
_GREEK_PUNCT_RE = re.compile(r"[.,;;·:!?—\-]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SMOOTH_APOSTROPHE = "\u2019"

SPECIAL_USER_SYMBOLS: tuple[str, ...] = (
    "<DOM_NT>",
    "<DOM_OT>",
    "<DOM_BT>",
    "<DOM_LEX>",
    "<REV_COPTIC>",
    "<V1>",
    "<LEM>",
    "<LOAN>",
    "<PUNCT>",
    "<MASK>",
    *(f"<POS_{p}>" for p in KNOWN_COPTIC_POS),
)

SPECIAL_USER_SYMBOLS_V3: tuple[str, ...] = (
    *SPECIAL_USER_SYMBOLS,
    "<DOM_PAT>",
    "<DOM_APOP>",
    "<TGT_GRC>",
    "<TGT_ENG>",
    "<GLOSS>",
)

# Deterministic Enis & Megalaa script unification: map the 24 Greek-derived Coptic
# letters to lowercase Greek Unicode while keeping the 7 Demotic letters
# (ϣ, ϥ, ϧ, ϩ, ϫ, ϭ, ϯ) intact so subword embeddings share Greek loanword stems.
_COPTIC_TO_GREEK_SCRIPT = str.maketrans(
    {
        "ⲁ": "α",
        "ⲃ": "β",
        "ⲅ": "γ",
        "ⲇ": "δ",
        "ⲉ": "ε",
        "ⲍ": "ζ",
        "ⲏ": "η",
        "ⲑ": "θ",
        "ⲓ": "ι",
        "ⲕ": "κ",
        "ⲗ": "λ",
        "ⲙ": "μ",
        "ⲛ": "ν",
        "ⲝ": "ξ",
        "ⲟ": "ο",
        "ⲡ": "π",
        "ⲣ": "ρ",
        "ⲥ": "σ",
        "ⲧ": "τ",
        "ⲩ": "υ",
        "ⲫ": "φ",
        "ⲭ": "χ",
        "ⲯ": "ψ",
        "ⲱ": "ω",
    }
)


_GREEK_TO_COPTIC_SCRIPT = str.maketrans(
    {
        "α": "ⲁ",
        "β": "ⲃ",
        "γ": "ⲅ",
        "δ": "ⲇ",
        "ε": "ⲉ",
        "ζ": "ⲍ",
        "η": "ⲏ",
        "θ": "ⲑ",
        "ι": "ⲓ",
        "κ": "ⲕ",
        "λ": "ⲗ",
        "μ": "ⲙ",
        "ν": "ⲛ",
        "ξ": "ⲝ",
        "ο": "ⲟ",
        "π": "ⲡ",
        "ρ": "ⲣ",
        "σ": "ⲥ",
        "ς": "ⲥ",
        "τ": "ⲧ",
        "υ": "ⲩ",
        "φ": "ⲫ",
        "χ": "ⲭ",
        "ψ": "ⲯ",
        "ω": "ⲱ",
    }
)


def degreekify_coptic(text: str) -> str:
    """Invert ``greekify_coptic`` to Coptic Unicode (preserving Demotic letters)."""
    return text.translate(_GREEK_TO_COPTIC_SCRIPT)


def _is_clean_greek_sentence(text: str) -> bool:
    """Reject Swete/Patristic OCR lines with ASCII/digits or ALL-CAPS headings."""
    if not text or _ASCII_OCR_RE.search(text):
        return False
    for w in text.split():
        if len(w) >= 3 and w.isupper():
            return False
    return True


def normalize_greek_sentence_casing(
    text: str, *, proper_bare_lemmas: Collection[str] | None = None
) -> str:
    """Lowercase non-proper sentence-initial Greek word to match MorphGNT casing."""
    toks = text.split()
    if not toks:
        return text
    w0 = toks[0]
    if not w0 or not w0[0].isupper():
        return text
    if proper_bare_lemmas is not None:
        b0 = strip_greek_to_bare(w0)
        if b0 in proper_bare_lemmas or b0.replace("ς", "σ") in proper_bare_lemmas:
            return text
    low0 = unicodedata.normalize("NFC", w0[0].lower() + w0[1:])
    return " ".join([low0, *toks[1:]])


def greekify_coptic(text: str) -> str:
    """Map the 24 Greek-derived Coptic letters to bare lowercase Greek (final ς)."""
    translated = text.translate(_COPTIC_TO_GREEK_SCRIPT)
    if " " not in translated:
        if len(translated) > 1 and translated.endswith("σ"):
            return translated[:-1] + "ς"
        return translated
    words: list[str] = []
    for tok in translated.split():
        if len(tok) > 1 and tok.endswith("σ") and not tok.startswith("<"):
            tok = tok[:-1] + "ς"
        words.append(tok)
    return " ".join(words)


def normalize_greek_for_model(text: str, *, unaccented: bool = False) -> str:
    """Normalize Koine Greek target to acute-only NFC or unaccented bare lowercase."""
    norm = normalize_greek_target(text)
    return strip_greek_to_bare(norm) if unaccented else norm


def normalize_greek_target(text: str) -> str:
    """Normalize Koine Greek to acute-only NFC without editorial brackets/movable-nu."""
    cleaned = text.replace("(", "").replace(")", "")
    cleaned = _GREEK_STRIP_RE.sub(" ", cleaned)
    cleaned = (
        cleaned.replace("\u02bc", _SMOOTH_APOSTROPHE)
        .replace("\u02bd", _SMOOTH_APOSTROPHE)
        .replace("'", _SMOOTH_APOSTROPHE)
        .replace("\u1fbf", _SMOOTH_APOSTROPHE)
    )
    cleaned = _GREEK_PUNCT_RE.sub(" ", cleaned)
    # Normalize archaic medial rho breathings (`ἄῤῥην` -> `ἄρρην`) to MorphGNT form
    cleaned = cleaned.replace("ῤῥ", "ρρ").replace("ῤ", "ρ")
    nfd = unicodedata.normalize("NFD", cleaned)
    # Unify grave accents (\u0300) to acute (\u0301) to match MorphGNT normalized
    nfd = nfd.replace("\u0300", "\u0301")
    nfc = unicodedata.normalize("NFC", nfd)
    tokens: list[str] = []
    for raw in _MULTI_SPACE_RE.split(nfc.strip()):
        if not raw:
            continue
        if len(raw) > 1 and raw.endswith("σ"):
            raw = raw[:-1] + "ς"
        tokens.append(raw)
    return " ".join(tokens)


def normalize_greek_unit_target(unit: GreekUnit) -> str:
    """Extract normalized space-separated Koine Greek surface string from unit."""
    words: list[str] = []
    for tok in unit.tokens:
        if tok.morph.pos == "X-":
            continue
        raw = tok.normalized or tok.surface
        if not raw:
            continue
        norm = normalize_greek_target(raw)
        if norm:
            words.append(norm)
    return " ".join(words)


_GREEK_VOWELS_BASE = frozenset({"α", "ε", "η", "ι", "ο", "υ", "ω"})
_ROUGH_BREATHING = "\u0314"
_SMOOTH_BREATHING = "\u0313"


def _initial_vowel_breathing(word: str) -> str | None:
    """Return 'rough', 'smooth', or None if ``word`` does not begin with a vowel.

    Handles polytonic diphthongs (e.g. ``εὑρήσετε``, ``αὐτός``, ``οὗτος``) where
    the breathing mark attaches to the second vowel of the initial cluster.
    """
    nfd = unicodedata.normalize("NFD", word)
    # Inspect up to the first two base characters and their combining marks
    base_chars: list[str] = []
    marks: list[str] = []
    for ch in nfd:
        if unicodedata.combining(ch):
            if base_chars:
                marks.append(ch)
        else:
            if len(base_chars) >= 2:
                break
            base_chars.append(ch.lower())
    if not base_chars or base_chars[0] not in _GREEK_VOWELS_BASE:
        return None
    if _ROUGH_BREATHING in marks:
        return "rough"
    if _SMOOTH_BREATHING in marks:
        return "smooth"
    return "smooth"


def apply_koine_sandhi(text: str) -> str:
    """Apply deterministic Koine euphony (``οὐ``→``οὐκ/οὐχ``, ``ἐκ``→``ἐξ``).

    Strictly a presentation/display formatter over MorphGNT-normalized Greek
    output; never used as a neural training target or benchmark scoring key.
    """
    tokens = text.split()
    if len(tokens) < 2:
        return text
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i + 1 < len(tokens):
            nxt_breath = _initial_vowel_breathing(tokens[i + 1])
            if nxt_breath is not None:
                if tok == "οὐ":
                    out.append("οὐχ" if nxt_breath == "rough" else "οὐκ")
                    continue
                if tok == "Οὐ":
                    out.append("Οὐχ" if nxt_breath == "rough" else "Οὐκ")
                    continue
                if tok == "ἐκ":
                    out.append("ἐξ")
                    continue
                if tok == "Ἐκ":
                    out.append("Ἐξ")
                    continue
        out.append(tok)
    return " ".join(out)


def _pos_tag_token(pos: str) -> str:
    return f"<POS_{pos}>" if pos in _KNOWN_POS_SET else "<POS_OTHER>"


def resolve_morpheme_loan_hint(
    m: CopticMorpheme,
    ccl_lexicon: CclLexicon | None,
    *,
    legacy: bool = False,
) -> str | None:
    """Resolve normalized Greek lemma hint for a Coptic Greek-loanword morpheme."""
    if ccl_lexicon is None or m.pos not in _LOAN_HINT_POS:
        return None
    norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
    lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
    head = norm_s or lem_s
    if not head:
        return None
    if m.lang != "Greek" and len(lem_s or head) < 4:
        return None
    hits = ccl_lexicon.resolve(
        norm=norm_s or head,
        lemma=lem_s or head,
        pos=m.pos,
        lang=m.lang,
    )
    if hits:
        base = lem_s or head
        stripped = (
            base[2:]
            if base.startswith("ⲉⲣ") and len(base) > 5
            else base[1:]
            if base[:1] in {"ⲣ", "ϯ"} and len(base) > 4
            else base
        )
        exact_orth_hit = (
            not legacy
            and stripped != base
            and len(stripped) >= 5
            and stripped in ccl_lexicon._loanwords
        )
        if (
            m.lang == "Greek"
            or hits[0].coptic_lemma in {base, stripped}
            or exact_orth_hit
        ):
            # Prevent native Egyptian words (e.g. verb ⲣϩⲟⲧⲉ "fear" vs ὅτε,
            # or verb ⲧⲁⲙⲓⲟ "create" vs noun ταμεῖον) from colliding with
            # cross-POS Greek loanwords when not explicitly tagged lang="Greek".
            # Legacy tracks keep the pre-v5 guard (no VBD, no noun/verb swap).
            if m.lang != "Greek":
                gp = hits[0].greek_pos
                if legacy:
                    if m.pos in {"N", "NPROP", "V", "VSTAT", "VIMP"} and gp not in {
                        "N-",
                        "A-",
                        "V-",
                        "NPROP",
                        "",
                    }:
                        return None
                else:
                    if m.pos in {
                        "N",
                        "NPROP",
                        "V",
                        "VSTAT",
                        "VIMP",
                        "VBD",
                    } and gp not in {
                        "N-",
                        "A-",
                        "V-",
                        "NPROP",
                        "",
                    }:
                        return None
                    if m.pos in {"V", "VSTAT", "VIMP", "VBD"} and gp in {
                        "N-",
                        "A-",
                        "NPROP",
                    }:
                        return None
                    if m.pos in {"N", "NPROP"} and gp == "V-":
                        return None
            g_hint = normalize_greek_target(hits[0].greek_lemma)
            return g_hint or None
    return None


def _resolve_compound_gloss_hint(
    key_lem: str,
    c_pos_key: str,
    native_gloss_hints: Mapping[str, str],
) -> str | None:
    """Resolve a Sahidic derivational/light-verb compound via its productive root.

    Uses productive Sahidic prefixes (agent, abstract, gentilic, and light-verb
    prefixes) against POS-typed ``native_gloss_hints`` — zero hardcoded lists.
    """
    if len(key_lem) < 5:
        return None
    prefix_rules: tuple[tuple[str, tuple[str, ...]], ...]
    if c_pos_key in {"V", "VS", "VIMP", "VBD"}:
        prefix_rules = (
            ("ⲉⲣ", ("V", "N")),
            ("ϫⲓ", ("V", "N")),
            ("ϭⲛ", ("V",)),
            ("ϭⲙ", ("V",)),
            ("ⲣ", ("V", "N")),
            ("ϯ", ("N", "V")),
        )
    elif c_pos_key == "N":
        prefix_rules = (
            ("ⲣⲉϥ", ("V", "N")),
            ("ⲙⲛⲧ", ("N", "VS", "V")),
            ("ⲣⲙ", ("N",)),
        )
    else:
        return None
    for pref, target_poses in prefix_rules:
        if key_lem.startswith(pref):
            stem = key_lem[len(pref) :]
            if len(stem) < 3:
                continue
            cand_stems = [stem]
            if stem.endswith("ⲉ") and len(stem) >= 4:
                cand_stems.append(stem[:-1])
            for st in cand_stems:
                for tp in target_poses:
                    cand = native_gloss_hints.get(f"{st}|{tp}")
                    if cand and not (cand[0].isupper() and c_pos_key != "N"):
                        return cand
    return None


def serialize_coptic_morphemes(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None = None,
    domain_tag: str = "<DOM_NT>",
    v1_draft: str | None = None,
    loan_drop_p: float = 0.0,
    rng: random.Random | None = None,
    morpheme_drop_p: float = 0.0,
    greekify: bool = False,
    unaccented_hints: bool = False,
    native_gloss_hints: Mapping[str, str] | None = None,
    target_tag: str | None = None,
    canonicalize_preps: bool = False,
    explicit_morph_cues: bool = False,
    decompose_compounds: bool = False,
    known_coptic_lemmas: Collection[str] | None = None,
    legacy_engine: bool = False,
) -> tuple[str, list[tuple[int, int, int]]]:
    """Serialize Coptic morphemes compactly + optional `<V1>` draft + char spans.

    Returns ``(serialized_text, [(m.seq, char_start, char_end), ...])``.
    Char spans cover strictly the Coptic morpheme prefix (excluding `<V1>`).
    """
    parts: list[str] = [domain_tag]
    cursor = len(domain_tag)
    if target_tag:
        parts.append(target_tag)
        cursor += 1 + len(target_tag)
    spans: list[tuple[int, int, int]] = []
    explicit_tags = _EXPLICIT_POS_TAGS_V5 if explicit_morph_cues else _EXPLICIT_POS_TAGS

    for m in morphemes:
        if morpheme_drop_p > 0.0 and rng is not None and rng.random() < morpheme_drop_p:
            continue
        if m.pos == "PUNCT":
            seg = "<PUNCT>"
        else:
            norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
            lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
            head = norm_s or lem_s
            if not head:
                continue
            # Canonicalize consonant-assimilated prenominal prepositions (e.g. ⲣ/ⲙ -> ⲛ)
            if (
                canonicalize_preps
                and m.pos == "PREP"
                and (norm_s, lem_s) in _ASSIMILATED_PRENOMINAL_PREPS
            ):
                head = lem_s
            disp_head = greekify_coptic(head) if greekify else head
            disp_lem = greekify_coptic(lem_s) if (greekify and lem_s) else lem_s
            toks = [disp_head]
            if m.pos in _CONTENT_LEM_POS and disp_lem and disp_lem != disp_head:
                toks.append("<LEM>")
                toks.append(disp_lem)
            if m.pos in explicit_tags:
                toks.append(_pos_tag_token(m.pos))
            loan_added = False
            if loan_drop_p <= 0.0 or rng is None or rng.random() >= loan_drop_p:
                g_hint = resolve_morpheme_loan_hint(
                    m, ccl_lexicon, legacy=legacy_engine
                )
                if g_hint:
                    if unaccented_hints:
                        g_hint = strip_greek_to_bare(g_hint)
                    if g_hint:
                        toks.append("<LOAN>")
                        toks.append(g_hint)
                        loan_added = True
            if (
                not loan_added
                and native_gloss_hints
                and m.pos in _CONTENT_LEM_POS
                and (loan_drop_p <= 0.0 or rng is None or rng.random() >= loan_drop_p)
            ):
                key_lem = lem_s or head
                orth_lem = _coptic_orth_key(key_lem) if len(key_lem) >= 4 else ""
                ao_lem = _coptic_ao_key(key_lem) if len(key_lem) >= 4 else ""
                if legacy_engine:
                    c_pos_key = "VS" if m.pos == "VSTAT" else m.pos
                    typed_hint = native_gloss_hints.get(
                        f"{key_lem}|{c_pos_key}"
                    ) or native_gloss_hints.get(f"{head}|{c_pos_key}")
                    if not typed_hint and c_pos_key == "VS":
                        typed_hint = native_gloss_hints.get(f"{key_lem}|V")
                else:
                    c_pos_key = (
                        "VS"
                        if m.pos == "VSTAT"
                        else "N"
                        if m.pos == "NPROP"
                        else "V"
                        if m.pos in {"VBD", "VIMP"}
                        else m.pos
                    )
                    typed_hint = (
                        native_gloss_hints.get(f"{key_lem}|NPROP")
                        if m.pos == "NPROP"
                        else None
                    ) or native_gloss_hints.get(f"{key_lem}|{c_pos_key}")
                    if not typed_hint and head != key_lem:
                        cand_h = native_gloss_hints.get(f"{head}|{c_pos_key}")
                        if cand_h and not (
                            c_pos_key == "V"
                            and not cand_h.endswith(("ω", "ῶ", "μαι", "μι"))
                        ):
                            typed_hint = cand_h
                    if not typed_hint and c_pos_key == "VS":
                        typed_hint = native_gloss_hints.get(f"{key_lem}|V")
                if not legacy_engine and not typed_hint and c_pos_key == "V":
                    # Sahidic nominalized infinitives (e.g. ⲣⲓⲕⲉ|N -> κλίνω)
                    # may store a Greek verb gloss under |N in eflomal.
                    cand_n = native_gloss_hints.get(f"{key_lem}|N")
                    if cand_n and cand_n.endswith(("ω", "ῶ", "μαι", "μι")):
                        typed_hint = cand_n
                untyped_hint: str | None = None
                if not typed_hint:
                    # Allow untyped `key_lem` or `head` fallback ONLY when it
                    # does not conflict with an opposite-POS typed entry or leak
                    # a noun/adj onto a verb (`ⲕⲟⲧ`->`κόφινος`, `ⲛⲏⲩ`->`οὐράνιος`,
                    # `ⲥⲛⲧⲉ`->`θεμέλιος`, `ⲙⲉⲥⲧⲉ`->`στυγνητός`), while keeping
                    # same-POS hints (`ⲡⲉϫⲁ`->`λέγω`, `ⲧⲱϩⲙ`->`καλέω`, `ϩⲓⲟⲙⲉ`->`γυνή`).
                    for cand_k in (key_lem, head) if head != key_lem else (key_lem,):
                        cand_u = native_gloss_hints.get(cand_k)
                        if not cand_u:
                            continue
                        if cand_u[0].isupper() and m.pos not in {"N", "NPROP"}:
                            continue
                        is_verb_gloss = cand_u.endswith(("ω", "ῶ", "μαι", "μι"))
                        conflict_pos = (
                            (
                                c_pos_key in {"V", "VIMP", "VS"}
                                and f"{cand_k}|N" in native_gloss_hints
                                and not is_verb_gloss
                            )
                            or (
                                c_pos_key == "NUM"
                                and f"{cand_k}|N" in native_gloss_hints
                            )
                            or (
                                c_pos_key == "N"
                                and f"{cand_k}|V" in native_gloss_hints
                                and is_verb_gloss
                            )
                        )
                        if conflict_pos:
                            continue
                        if c_pos_key in {"V", "VIMP"}:
                            if cand_k != key_lem and not is_verb_gloss:
                                continue
                            if cand_u.endswith(
                                ("σις", "μα", "μός", "μος", "της", "ία", "εία")
                            ):
                                continue
                        untyped_hint = cand_u
                        break
                ae_hint: str | None = None
                if (
                    not legacy_engine
                    and not typed_hint
                    and not untyped_hint
                    and len(key_lem) >= 5
                    and known_coptic_lemmas is not None
                    and key_lem not in known_coptic_lemmas
                ):
                    ae_lem = _coptic_orth_key(key_lem).replace("ⲉ", "ⲁ")
                    if len(ae_lem) >= 5 and ae_lem != key_lem:
                        ae_hint = native_gloss_hints.get(
                            f"{ae_lem}|{c_pos_key}"
                        ) or native_gloss_hints.get(f"~{ae_lem}|{c_pos_key}")
                gl_hint = (
                    typed_hint
                    or untyped_hint
                    or (
                        native_gloss_hints.get(f"~{orth_lem}|{c_pos_key}")
                        if orth_lem
                        else None
                    )
                    or (
                        native_gloss_hints.get(f"~a{ao_lem}|{c_pos_key}")
                        if ao_lem
                        else None
                    )
                    or ae_hint
                    or (
                        _resolve_compound_gloss_hint(
                            key_lem, c_pos_key, native_gloss_hints
                        )
                        if decompose_compounds
                        else None
                    )
                )
                if gl_hint and gl_hint[0].isupper() and m.pos not in {"N", "NPROP"}:
                    gl_hint = None
                if gl_hint:
                    if unaccented_hints:
                        gl_hint = strip_greek_to_bare(gl_hint)
                    if gl_hint:
                        toks.append("<GLOSS>")
                        toks.append(gl_hint)
            seg = " ".join(toks)
        # Account for single separating space
        start = cursor + 1
        end = start + len(seg)
        parts.append(seg)
        spans.append((m.seq, start, end))
        cursor = end

    if v1_draft:
        clean_draft = normalize_greek_for_model(v1_draft, unaccented=unaccented_hints)
        if clean_draft:
            parts.append("<V1>")
            parts.append(clean_draft)

    return " ".join(parts), spans


def make_sub_coptic_unit(
    morphemes: Sequence[CopticMorpheme],
    *,
    unit_id: str = "chunk",
    source_id: str = "chunk",
) -> CopticUnit:
    """Build a valid ``CopticUnit`` from a morpheme slice with contiguous ``seq``."""
    old_to_new = {m.seq: idx for idx, m in enumerate(morphemes)}
    reindexed: list[CopticMorpheme] = []
    for idx, m in enumerate(morphemes):
        new_head = (
            old_to_new[m.head_seq]
            if m.head_seq is not None and m.head_seq in old_to_new
            else None
        )
        reindexed.append(m.model_copy(update={"seq": idx, "head_seq": new_head}))
    return CopticUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="chunk",
        chapter=1,
        verse=1,
        kind=UnitKind.VERSE,
        original_text="",
        normalized_text=" ".join(m.norm for m in reindexed if m.norm),
        morphemes=reindexed,
    )


def _is_clean_clause_split_at(ms: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if splitting right before ``ms[idx]`` respects Coptic syntax."""
    if idx <= 0 or idx >= len(ms):
        return False
    norm_i = normalize_coptic(ms[idx].norm).replace("\u2cff", "")
    prev_n = normalize_coptic(ms[idx - 1].norm).replace("\u2cff", "")
    # Never split right before a postpositive particle (`ⲇⲉ`, `ⲅⲁⲣ`, `ϭⲉ`, `ⲙⲉⲛ`, `ⲟⲩⲛ`)
    # or right inside compound conjunctions (`ϩⲓⲛⲁ ϫⲉ`, `ϫⲉ ⲙⲏⲡⲱⲥ`) or after `ⲧⲟⲧⲉ`.
    if ms[idx].pos == "PTC" or norm_i in _POSTPOSITIVE_COPTIC_NORMS:
        return False
    if prev_n in _NO_SPLIT_AFTER_NORMS:
        return False
    return (
        ms[idx].pos == "CONJ"
        or norm_i in _CLAUSE_SPLIT_NORMS
        or ms[idx - 1].pos == "PUNCT"
    )


def _legacy_clause_boundary(ms: Sequence[CopticMorpheme], idx: int) -> bool:
    """Pre-v5 split point: conjunctions, particles, and clause norms."""
    if idx <= 0 or idx >= len(ms):
        return False
    norm_i = normalize_coptic(ms[idx].norm).replace("\u2cff", "")
    return (
        ms[idx].pos in {"CONJ", "PTC"}
        or norm_i in _CLAUSE_SPLIT_NORMS
        or ms[idx - 1].pos == "PUNCT"
    )


def _split_long_clause(
    ms: list[CopticMorpheme],
    max_morphemes: int,
    *,
    legacy_clause_split: bool = False,
) -> list[list[CopticMorpheme]]:
    """Split an over-long unpunctuated Coptic clause near natural conjunctions."""
    out: list[list[CopticMorpheme]] = []
    start = 0
    n = len(ms)
    while start < n:
        if n - start <= max_morphemes:
            out.append(ms[start:])
            break
        lo = start + max(8, max_morphemes // 2)
        hi = min(n - 4, start + max_morphemes)
        split_at = hi
        # Prefer splitting immediately before a clause conjunction near the budget
        for idx in range(hi, lo - 1, -1):
            if legacy_clause_split:
                norm_i = normalize_coptic(ms[idx].norm).replace("\u2cff", "")
                is_boundary = (
                    ms[idx].pos in {"CONJ", "PTC"} or norm_i in _CLAUSE_SPLIT_NORMS
                )
            else:
                is_boundary = _is_clean_clause_split_at(ms, idx)
            if is_boundary:
                split_at = idx
                break
        if split_at <= start:
            split_at = min(n, start + max_morphemes)
        out.append(ms[start:split_at])
        start = split_at
    return out


def split_coptic_unit_for_neural(
    unit: CopticUnit,
    *,
    max_morphemes: int = 36,
    min_tail_morphemes: int = 0,
    legacy_clause_split: bool = False,
) -> list[list[CopticMorpheme]]:
    """Keep verse-length units intact; split long logia to match NT/OT lengths."""
    ms = list(unit.morphemes)
    if len(ms) <= max_morphemes:
        return [ms] if ms else []

    # 1. Split on punctuation first, packing consecutive short sentences up to limit
    clauses = chunk_unit(unit, legacy_clause_split=legacy_clause_split)
    chunks: list[list[CopticMorpheme]] = []
    buf: list[CopticMorpheme] = []
    for cl in clauses:
        cl_ms = list(cl.morphemes)
        if not cl_ms:
            continue
        if buf and len(buf) + len(cl_ms) > max_morphemes:
            chunks.append(buf)
            buf = []
        if len(cl_ms) > max_morphemes:
            chunks.extend(
                _split_long_clause(
                    cl_ms,
                    max_morphemes,
                    legacy_clause_split=legacy_clause_split,
                )
            )
        else:
            buf.extend(cl_ms)
    if buf:
        chunks.append(buf)

    # 2. Optionally rebalance tiny orphan tail chunks near a midpoint conjunction
    if (
        min_tail_morphemes > 0
        and len(chunks) >= 2
        and len(chunks[-1]) < min_tail_morphemes
    ):
        merged = [*chunks[-2], *chunks[-1]]
        if len(merged) <= max_morphemes:
            chunks[-2:] = [merged]
        else:
            mid = len(merged) // 2
            lo = max(min_tail_morphemes, len(merged) - max_morphemes)
            hi = min(len(merged) - min_tail_morphemes, max_morphemes)
            if lo <= hi:
                best_idx = max(lo, min(mid, hi))
                best_dist = len(merged) + 1
                for idx in range(lo, hi + 1):
                    if legacy_clause_split:
                        is_boundary = _legacy_clause_boundary(merged, idx)
                    else:
                        is_boundary = _is_clean_clause_split_at(merged, idx)
                    if is_boundary and abs(idx - mid) < best_dist:
                        best_dist = abs(idx - mid)
                        best_idx = idx
                chunks[-2:] = [merged[:best_idx], merged[best_idx:]]
    return chunks


@dataclass(frozen=True)
class ParallelExample:
    """One clean Coptic <-> Koine parallel training/dev pair."""

    unit_id: str
    domain_tag: str
    coptic_morphemes: tuple[CopticMorpheme, ...]
    greek_target: str


@dataclass(frozen=True)
class ParallelCorpusBundle:
    """Complete zero-leakage datasets for training and dev validation."""

    nt_train: list[ParallelExample]
    nt_dev: list[ParallelExample]
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]]
    ot_train: list[ParallelExample]
    clause_aug: list[ParallelExample]
    lex_aug: list[tuple[str, str]]
    swete_unaligned_greek: list[str]
    all_clean_greek: list[str]
    all_clean_coptic_units: list[CopticUnit]
    # model-v3/v4 optional non-biblical, lexicon-bridge & multi-verse datasets
    apop_coptic_units: list[CopticUnit] = field(default_factory=list)
    apop_eng_pairs: list[tuple[CopticUnit, str]] = field(default_factory=list)
    patristic_greek: list[str] = field(default_factory=list)
    grc_eng_pairs: list[tuple[str, str]] = field(default_factory=list)
    native_gloss_hints: dict[str, str] = field(default_factory=dict)
    multiverse_aug: list[ParallelExample] = field(default_factory=list)


_VERSE_KEY_RE = re.compile(r"^(?:ot\.)?([a-zA-Z0-9]+)\.(\d+)\.(\d+)$")


def build_multiverse_windows(
    examples: Sequence[ParallelExample],
    *,
    min_morphemes: int = 36,
    max_morphemes: int = 72,
    max_windows: int = 5000,
) -> list[ParallelExample]:
    """Concatenate consecutive same-chapter TRAIN verses into 36-72 morph windows.

    Only merges strictly contiguous verse numbers ``(v, v+1)`` already inside
    ``examples`` so no window ever spans a DEV/HOLDOUT exclusion gap.
    """
    by_ch: dict[tuple[str, str, int], list[tuple[int, ParallelExample]]] = {}
    for ex in examples:
        m = _VERSE_KEY_RE.match(ex.unit_id)
        if m is None:
            continue
        bk, ch_s, vs_s = m.groups()
        by_ch.setdefault((ex.domain_tag, bk, int(ch_s)), []).append((int(vs_s), ex))

    windows: list[ParallelExample] = []
    for key in sorted(by_ch):
        items = sorted(by_ch[key], key=lambda x: x[0])
        n = len(items)
        i = 0
        while i + 1 < n and len(windows) < max_windows:
            v0, ex0 = items[i]
            v1, ex1 = items[i + 1]
            if v1 != v0 + 1:
                i += 1
                continue
            combined_m: list[CopticMorpheme] = []
            for m_obj in ex0.coptic_morphemes:
                combined_m.append(m_obj.model_copy(update={"seq": len(combined_m)}))
            for m_obj in ex1.coptic_morphemes:
                combined_m.append(m_obj.model_copy(update={"seq": len(combined_m)}))
            combined_g = f"{ex0.greek_target} {ex1.greek_target}".strip()
            uid = f"{ex0.unit_id}+{v1}"
            if min_morphemes <= len(combined_m) <= max_morphemes and combined_g:
                windows.append(
                    ParallelExample(
                        unit_id=uid,
                        domain_tag=ex0.domain_tag,
                        coptic_morphemes=tuple(combined_m),
                        greek_target=combined_g,
                    )
                )
                i += 2
                continue
            # Try 3-verse window when 2 short verses are still < min_morphemes
            if i + 2 < n and items[i + 2][0] == v1 + 1:
                v2, ex2 = items[i + 2]
                for m_obj in ex2.coptic_morphemes:
                    combined_m.append(m_obj.model_copy(update={"seq": len(combined_m)}))
                combined_g = f"{combined_g} {ex2.greek_target}".strip()
                if min_morphemes <= len(combined_m) <= max_morphemes and combined_g:
                    windows.append(
                        ParallelExample(
                            unit_id=f"{ex0.unit_id}+{v1}+{v2}",
                            domain_tag=ex0.domain_tag,
                            coptic_morphemes=tuple(combined_m),
                            greek_target=combined_g,
                        )
                    )
                    i += 3
                    continue
            i += 1
    return windows


def select_patristic_training_sentences(
    raw_sentences: Sequence[tuple[str, str]],
    *,
    blocked_nt_verses: Sequence[str],
    seen_greek: set[str],
    unaccented: bool = False,
) -> list[str]:
    """Filter patristic sentences excluding duplicates and excluded-NT 5-grams."""
    blocked_ngrams: set[str] = set()
    for verse in blocked_nt_verses:
        norm_v = normalize_greek_for_model(verse, unaccented=unaccented).lower()
        blocked_ngrams.update(greek_token_ngrams(norm_v))

    selected: list[str] = []
    for _uid, raw_sent in raw_sentences:
        g_txt = normalize_greek_for_model(raw_sent, unaccented=unaccented)
        if not g_txt or len(g_txt.split()) < 5 or g_txt in seen_greek:
            continue
        if blocked_ngrams and shares_greek_token_ngram(g_txt.lower(), blocked_ngrams):
            continue
        seen_greek.add(g_txt)
        selected.append(g_txt)
    return selected


def _extract_clause_subpairs(
    c_unit: CopticUnit,
    g_unit: GreekUnit,
    domain_tag: str,
    *,
    unaccented: bool = False,
) -> list[ParallelExample]:
    """Extract high-precision sub-verse clause pairs when boundaries align."""

    def _split_coptic(split_conj: bool) -> list[list[CopticMorpheme]]:
        segs: list[list[CopticMorpheme]] = []
        cur: list[CopticMorpheme] = []
        for m in c_unit.morphemes:
            if m.pos == "PUNCT":
                if cur:
                    segs.append(cur)
                    cur = []
                continue
            if (
                split_conj
                and len(cur) >= 4
                and normalize_coptic(m.norm).replace("\u2cff", "") == "ⲁⲩⲱ"
            ):
                segs.append(cur)
                cur = [m]
                continue
            cur.append(m)
        if cur:
            segs.append(cur)
        return segs

    def _split_greek(include_comma: bool, split_kai: bool) -> list[list[str]]:
        puncts = (
            (".", "·", ";", ";", "?", ",")
            if include_comma
            else (".", "·", ";", ";", "?")
        )
        segs: list[list[str]] = []
        cur: list[str] = []
        for tok in g_unit.tokens:
            raw_surf = tok.surface or ""
            norm_w = normalize_greek_for_model(
                tok.normalized or raw_surf, unaccented=unaccented
            )
            if tok.morph.pos == "X-":
                if cur:
                    segs.append(cur)
                    cur = []
                continue
            if split_kai and len(cur) >= 3 and norm_w.lower() in {"καί", "και"}:
                segs.append(cur)
                cur = [norm_w]
                continue
            if norm_w:
                cur.append(norm_w)
            if any(ch in raw_surf for ch in puncts):
                if cur:
                    segs.append(cur)
                    cur = []
        if cur:
            segs.append(cur)
        return segs

    c_segs: list[list[CopticMorpheme]] = []
    g_segs: list[list[str]] = []
    for split_conj, inc_comma, split_kai in (
        (False, False, False),
        (False, True, False),
        (True, False, True),
    ):
        cs_try = _split_coptic(split_conj)
        gs_try = _split_greek(inc_comma, split_kai)
        if 2 <= len(cs_try) == len(gs_try) <= 4:
            c_segs, g_segs = cs_try, gs_try
            break

    if not c_segs:
        return []

    out: list[ParallelExample] = []
    for idx, (cs, gs) in enumerate(zip(c_segs, g_segs, strict=True)):
        if len(cs) < 3 or len(gs) < 2:
            continue
        ratio = len(gs) / max(len(cs), 1)
        if ratio < 0.25 or ratio > 2.2:
            continue
        out.append(
            ParallelExample(
                unit_id=f"{c_unit.unit_id}#cl{idx}",
                domain_tag=domain_tag,
                coptic_morphemes=tuple(cs),
                greek_target=" ".join(gs),
            )
        )
    return out


def build_parallel_corpus_bundle(
    *,
    downloads_dir: Path,
    split_path: Path,
    coptic_analyzer: CopticAnalyzer,
    ccl_lexicon: CclLexicon,
    exclude_synoptic_thomas: bool = False,
    recover_ot_versification: bool = False,
    greekify: bool = False,
    unaccented_target: bool = False,
    include_apophthegmata: bool = False,
    include_patristics: bool = False,
    include_gloss_bridge: bool = False,
    target_tag: str | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    include_multiverse_windows: bool = False,
    strict_typed_gloss: bool = False,
    known_greek_lemmas: Mapping[str, tuple[str, str]] | None = None,
    patristic_af_only: bool = False,
) -> ParallelCorpusBundle:
    """Load leak-free NT train/dev, OT x Swete, Swete mono, CCL & v3 corpora."""
    split = load_nt_split(split_path)
    train_ids = clean_nt_train_ids(
        split, exclude_synoptic_thomas=exclude_synoptic_thomas
    )
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    morphgnt_dir = downloads_dir / "morphgnt-sblgnt"
    morphgnt_all = load_morphgnt_nt(morphgnt_dir)
    # Zero-holdout proper-noun bare forms (strictly NT TRAIN) for casing normalization
    proper_bare_lemmas: set[str] = set()
    for uid, g_u in morphgnt_all.items():
        if uid in train_ids:
            for tok in g_u.tokens:
                if tok.morph.pos == "N-" and tok.lemma and tok.lemma[0].isupper():
                    proper_bare_lemmas.add(strip_greek_to_bare(tok.lemma))
                    if tok.normalized:
                        proper_bare_lemmas.add(strip_greek_to_bare(tok.normalized))
    if known_greek_lemmas is not None:
        for bk, (kl_lem, kl_pos) in known_greek_lemmas.items():
            if kl_pos in {"N-", "NPROP"} and kl_lem and kl_lem[0].isupper():
                proper_bare_lemmas.add(bk)
                proper_bare_lemmas.add(strip_greek_to_bare(kl_lem))

    raw_nt = pair_horner_morphgnt(
        sword_root=downloads_dir / "sword",
        morphgnt_dir=morphgnt_dir,
    )
    train_raw = [(c, g) for c, g in raw_nt if g.unit_id in train_ids]
    dev_raw = [(c, g) for c, g in raw_nt if g.unit_id in dev_ids]

    analyzed_train_c = coptic_analyzer.analyze_units([c for c, _ in train_raw])
    analyzed_dev_c = coptic_analyzer.analyze_units([c for c, _ in dev_raw])

    nt_train: list[ParallelExample] = []
    clause_aug: list[ParallelExample] = []
    all_clean_greek: list[str] = []
    all_clean_coptic_units: list[CopticUnit] = []
    coptic_lemma_freq: Counter[str] = Counter()
    coptic_lemma_pos_freq: Counter[tuple[str, str]] = Counter()
    coptic_nprop_lemmas: set[str] = set()

    def _norm_pos_bucket(pos: str) -> str:
        if pos == "VSTAT":
            return "VS"
        if pos in {"V", "VBD", "VIMP"}:
            return "V"
        if pos in {"N", "NPROP"}:
            return "N"
        if pos == "NUM":
            return "NUM"
        if pos == "ADV":
            return "ADV"
        return pos

    def _fmt_g(u: GreekUnit, *, normalize_case: bool = False) -> str:
        txt = normalize_greek_unit_target(u)
        if normalize_case and not unaccented_target:
            txt = normalize_greek_sentence_casing(
                txt, proper_bare_lemmas=proper_bare_lemmas
            )
        return strip_greek_to_bare(txt) if unaccented_target else txt

    for c_u, (_, g_u) in zip(analyzed_train_c, train_raw, strict=True):
        assert_clean_training_unit(c_u.unit_id, source_id=c_u.source_id)
        assert_clean_training_unit(g_u.unit_id, source_id=g_u.source_id)
        g_txt = _fmt_g(g_u)
        if not c_u.morphemes or not g_txt:
            continue
        # Skip severely fragmentary Horner NT verses (e.g. 2 Coptic words vs 20 Greek)
        if len(c_u.morphemes) <= 3 and len(g_txt.split()) >= 10:
            all_clean_greek.append(g_txt)
            continue
        nt_train.append(
            ParallelExample(
                unit_id=g_u.unit_id,
                domain_tag="<DOM_NT>",
                coptic_morphemes=tuple(c_u.morphemes),
                greek_target=g_txt,
            )
        )
        all_clean_greek.append(g_txt)
        all_clean_coptic_units.append(c_u)
        for m in c_u.morphemes:
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if lem:
                coptic_lemma_freq[lem] += 1
                coptic_lemma_pos_freq[(lem, _norm_pos_bucket(m.pos))] += 1
                if m.pos == "NPROP":
                    coptic_nprop_lemmas.add(lem)
        clause_aug.extend(
            _extract_clause_subpairs(c_u, g_u, "<DOM_NT>", unaccented=unaccented_target)
        )

    nt_dev: list[ParallelExample] = []
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    for c_u, (_, g_u) in zip(analyzed_dev_c, dev_raw, strict=True):
        g_txt = _fmt_g(g_u)
        if c_u.morphemes and g_txt:
            nt_dev.append(
                ParallelExample(
                    unit_id=g_u.unit_id,
                    domain_tag="<DOM_NT>",
                    coptic_morphemes=tuple(c_u.morphemes),
                    greek_target=g_txt,
                )
            )
            nt_dev_units.append((c_u, g_u))

    # Also include MorphGNT TRAIN verses missing from Horner in monolingual Greek LM
    seen_nt_ids = {ex.unit_id for ex in nt_train}
    for uid, g_u in sorted(morphgnt_all.items()):
        if uid in train_ids and uid not in seen_nt_ids:
            g_txt = _fmt_g(g_u)
            if g_txt:
                all_clean_greek.append(g_txt)

    # Sahidic OT x Swete LXX (all clean, zero Thomas/NT overlap)
    ot_zip = next((downloads_dir / "sahidic-ot").rglob("*.zip"))
    swete_dir = downloads_dir / "lxx-swete"
    ot_pairs = load_ot_swete_pairs(
        tt_zip=ot_zip,
        swete_dir=swete_dir,
        recover_versification=recover_ot_versification,
    )
    ot_train: list[ParallelExample] = []
    aligned_ot_ids: set[str] = set()
    for c_u, g_u in ot_pairs:
        assert_clean_training_unit(c_u.unit_id, source_id=c_u.source_id)
        assert_clean_training_unit(g_u.unit_id, source_id=g_u.source_id)
        g_txt = _fmt_g(g_u, normalize_case=strict_typed_gloss)
        if not c_u.morphemes or not g_txt:
            continue
        aligned_ot_ids.add(g_u.unit_id)
        # Filter OT lacuna fragments, Swete OCR ASCII/ALL-CAPS, and extreme drift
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
        ot_train.append(
            ParallelExample(
                unit_id=g_u.unit_id,
                domain_tag="<DOM_OT>",
                coptic_morphemes=tuple(c_u.morphemes),
                greek_target=g_txt,
            )
        )
        all_clean_coptic_units.append(c_u)
        for m in c_u.morphemes:
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if lem:
                coptic_lemma_freq[lem] += 1
                coptic_lemma_pos_freq[(lem, _norm_pos_bucket(m.pos))] += 1
                if m.pos == "NPROP":
                    coptic_nprop_lemmas.add(lem)
        clause_aug.extend(
            _extract_clause_subpairs(c_u, g_u, "<DOM_OT>", unaccented=unaccented_target)
        )

    # All Swete LXX verses (aligned -> clean_greek, unaligned -> back-translation pool)
    sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    swete_unaligned_greek: list[str] = []
    seen_swete: set[str] = set()
    for p in sorted(sw_data.glob("*.txt")):
        parsed = parse_swete_file(p.read_text(encoding="utf-8"))
        for v_key, words in parsed.items():
            g_txt = normalize_greek_for_model(
                " ".join(words), unaccented=unaccented_target
            )
            if (
                not g_txt
                or len(g_txt.split()) < 3
                or not _is_clean_greek_sentence(g_txt)
            ):
                continue
            if strict_typed_gloss and not unaccented_target:
                g_txt = normalize_greek_sentence_casing(
                    g_txt, proper_bare_lemmas=proper_bare_lemmas
                )
            all_clean_greek.append(g_txt)
            if g_txt not in seen_swete and v_key not in aligned_ot_ids:
                seen_swete.add(g_txt)
                swete_unaligned_greek.append(g_txt)

    # Deduplicate unaligned Swete verses against aligned OT Greek targets
    aligned_g_set = {ex.greek_target for ex in ot_train}
    swete_unaligned_greek = [g for g in swete_unaligned_greek if g not in aligned_g_set]

    # Optional v3/v4/v5: Patristic Koine prose (minus NT holdout+dev 5-grams)
    patristic_greek: list[str] = []
    if include_patristics:
        blocked_ids = {
            uid
            for p in split.passages
            if p.role in {PassageRole.HOLDOUT, PassageRole.DEV}
            for uid in p.unit_ids
        }
        blocked_verses = [
            _fmt_g(u) for uid, u in sorted(morphgnt_all.items()) if uid in blocked_ids
        ]
        seen_pat = set(all_clean_greek)
        raw_pat = load_all_patristic_koine_sentences(
            downloads_dir, apostolic_fathers_only=patristic_af_only
        )
        raw_pat_selected = select_patristic_training_sentences(
            raw_pat,
            blocked_nt_verses=blocked_verses,
            seen_greek=seen_pat,
            unaccented=unaccented_target,
        )
        for p_txt in raw_pat_selected:
            if not _is_clean_greek_sentence(p_txt):
                continue
            if strict_typed_gloss and not unaccented_target:
                p_txt = normalize_greek_sentence_casing(
                    p_txt, proper_bare_lemmas=proper_bare_lemmas
                )
            patristic_greek.append(p_txt)
        all_clean_greek.extend(patristic_greek)

    # Optional v3: Sahidic Apophthegmata Patrum sayings + English translations
    apop_coptic_units: list[CopticUnit] = []
    apop_eng_pairs: list[tuple[CopticUnit, str]] = []
    ap_root = downloads_dir / "apophthegmata-patrum"
    if include_apophthegmata and ap_root.is_dir():
        for ap_u in load_apophthegmata_corpus(ap_root):
            if not ap_u.coptic.morphemes:
                continue
            apop_coptic_units.append(ap_u.coptic)
            all_clean_coptic_units.append(ap_u.coptic)
            if ap_u.english:
                apop_eng_pairs.append((ap_u.coptic, ap_u.english))

    # Verify & canonicalize Greek content glosses against zero-holdout MorphGNT+CCL
    def _canonical_content_gloss(raw_g: str, c_pos_tag: str) -> tuple[str, str] | None:
        g_norm = normalize_greek_for_model(raw_g, unaccented=unaccented_target)
        if not g_norm or len(g_norm) < 2 or " " in g_norm:
            return None
        if known_greek_lemmas is None:
            return (g_norm, "")
        bk = strip_greek_to_bare(g_norm)
        if len(bk) > 1 and bk.endswith("σ"):
            bk = bk[:-1] + "ς"
        hit = known_greek_lemmas.get(bk)
        if hit is None:
            return None
        canon_lem, g_pos = hit
        if g_pos not in {"N-", "V-", "A-", "D-"}:
            return None
        if c_pos_tag == "NPROP":
            if g_pos not in {"N-", "NPROP"} or not canon_lem[0].isupper():
                return None
            out_g = strip_greek_to_bare(canon_lem) if unaccented_target else canon_lem
            return (out_g, g_pos)
        if canon_lem[0].isupper():
            return None
        if c_pos_tag == "V" and g_pos != "V-":
            return None
        if c_pos_tag == "N" and g_pos not in {"N-", "A-"}:
            return None
        if c_pos_tag == "VS" and g_pos not in {"V-", "A-", "N-"}:
            return None
        if c_pos_tag == "ADV" and g_pos not in {"D-", "A-"}:
            return None
        if c_pos_tag == "NUM" and g_pos not in {"A-", "N-"}:
            return None
        out_g = strip_greek_to_bare(canon_lem) if unaccented_target else canon_lem
        return (out_g, g_pos)

    # CCL/DDGLC short lexical training examples (guarantees loanword vocab coverage)
    lex_aug: list[tuple[str, str]] = []
    seen_lex: set[tuple[str, str]] = set()
    tgt_prefix = f"{target_tag} " if target_tag else ""
    for c_key, entries in sorted(ccl_lexicon._loanwords.items()):
        if not entries:
            continue
        ent = entries[0]
        c_norm = normalize_coptic(c_key)
        c_disp = greekify_coptic(c_norm) if greekify else c_norm
        g_norm = normalize_greek_for_model(
            ent.greek_lemma, unaccented=unaccented_target
        )
        if not c_disp or not g_norm or (c_disp, g_norm) in seen_lex:
            continue
        seen_lex.add((c_disp, g_norm))
        if strict_typed_gloss:
            lex_aug.append((f"<DOM_LEX> {tgt_prefix}{c_disp} <LOAN> {g_norm}", g_norm))
        else:
            pos_tag = (
                "<POS_V>"
                if ent.greek_pos == "V-"
                else "<POS_ADV>"
                if ent.greek_pos == "D-"
                else "<POS_N>"
            )
            lex_aug.append(
                (f"<DOM_LEX> {tgt_prefix}{c_disp} {pos_tag} <LOAN> {g_norm}", g_norm)
            )

    # Load CCL x Strong's bridge upfront for zero-leakage eflomal cross-corroboration
    native_gloss_hints: dict[str, str] = {}
    grc_eng_pairs: list[tuple[str, str]] = []
    bridge_native_pairs: list[NativeGlossMatch] = []
    bridge_by_cpos: dict[tuple[str, str], dict[str, tuple[str, float]]] = {}
    strongs_xml = downloads_dir / "strongs-greek" / STRONGS_XML_FILENAME
    ccl_xml_cand = (
        downloads_dir / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    )
    if include_gloss_bridge and strongs_xml.is_file() and ccl_xml_cand.is_file():
        bridge = build_ccl_strongs_bridge(ccl_xml=ccl_xml_cand, strongs_xml=strongs_xml)
        bridge_native_pairs = list(bridge.native_pairs)
        for gl, en_gloss in bridge.grc_eng_pairs:
            g_norm = normalize_greek_for_model(gl, unaccented=unaccented_target)
            if g_norm and en_gloss:
                grc_eng_pairs.append((g_norm, en_gloss))
        for bm in bridge.native_pairs:
            if bm.score < 0.42:
                continue
            c_b = normalize_coptic(bm.coptic_lemma)
            br_pos = (
                "V" if bm.greek_pos == "V-" else "ADV" if bm.greek_pos == "D-" else "N"
            )
            ver = _canonical_content_gloss(bm.greek_lemma, br_pos)
            if ver is None:
                continue
            g_b, _ = ver
            b_key = strip_greek_to_bare(g_b)
            slot = bridge_by_cpos.setdefault((c_b, br_pos), {})
            prev_b = slot.get(b_key)
            if prev_b is None or bm.score > prev_b[1]:
                slot[b_key] = (g_b, bm.score)

    if lexical_model is not None:
        # Precompute orth/ao keys owned by attested (>=5x) lemmas so rare
        # orthographic variants NEVER collide with and poison frequent lemmas.
        orth_owners: dict[str, set[str]] = {}
        ao_owners: dict[str, set[str]] = {}
        for att_lem, att_cnt in coptic_lemma_freq.items():
            if att_cnt >= 5 and len(att_lem) >= 4:
                orth_owners.setdefault(_coptic_orth_key(att_lem), set()).add(att_lem)
                ao_owners.setdefault(_coptic_ao_key(att_lem), set()).add(att_lem)

        # Inject POS-disambiguated VSTAT + clean eflomal & corroborated native hints
        _cpos_to_tag = {
            "N": "N",
            "V": "V",
            "VS": "VS",
            "A": "ADV",
            "VBD": "V",
            "M": "NUM",
        }
        for (c_lem, c_cpos), cands in sorted(lexical_model._by_lemma_pos.items()):
            if not cands or c_cpos not in _cpos_to_tag:
                continue
            c_norm = normalize_coptic(c_lem).replace("\u2cff", "")
            if len(c_norm) < 2:
                continue
            pos_k = _cpos_to_tag[c_cpos]
            # Also extract zero-holdout |NPROP hints for attested TRAIN proper nouns
            # (e.g. `ⲛⲓⲕⲟⲇⲏⲙⲟⲥ|NPROP -> Νικόδημος`) without leaking onto `|N`.
            if c_cpos == "N" and c_norm in coptic_nprop_lemmas:
                for cand in cands[:4]:
                    ver_np = _canonical_content_gloss(cand.greek_lemma, "NPROP")
                    if ver_np is None:
                        continue
                    np_cnt = float(cand.count_nt) + float(cand.count_ot)
                    if np_cnt >= 1.0 and float(cand.prob_g_given_c) >= 0.40:
                        native_gloss_hints[f"{c_norm}|NPROP"] = ver_np[0]
                        break
            # Filter candidates to canonical, POS-compatible Greek content lemmas
            clean_cands: list[tuple[LexicalCandidate, str]] = []
            for cand in cands[:6]:
                if cand.provenance == "L":
                    continue
                ver = _canonical_content_gloss(cand.greek_lemma, pos_k)
                if ver is not None:
                    clean_cands.append((cand, ver[0]))
            if not clean_cands:
                continue
            top, g_norm = clean_cands[0]
            pos_freq = coptic_lemma_pos_freq.get(
                (c_norm, pos_k), coptic_lemma_freq.get(c_norm, 0)
            )
            tot_c = float(top.count_nt) + float(top.count_ot)
            is_vstat = c_cpos == "VS"
            if is_vstat:
                # Require >=2 occurrences and >=0.25 prob to drop singleton VSTAT noise
                min_vs_cnt = 2.0 if strict_typed_gloss else 1.0
                min_vs_prob = 0.25 if strict_typed_gloss else 0.15
                if tot_c >= min_vs_cnt and float(top.prob_g_given_c) >= min_vs_prob:
                    native_gloss_hints[f"{c_norm}|VS"] = g_norm
                    c_disp = greekify_coptic(c_norm) if greekify else c_norm
                    if (c_disp, g_norm) not in seen_lex:
                        seen_lex.add((c_disp, g_norm))
                        lex_aug.append(
                            (
                                f"<DOM_LEX> {tgt_prefix}{c_disp} "
                                f"<POS_VSTAT> <GLOSS> {g_norm}",
                                g_norm,
                            )
                        )
                continue

            # 1) Standard high-precision eflomal threshold
            chosen_g: str | None = None
            chosen_prob = float(top.prob_g_given_c)
            if (
                pos_freq < 120
                and tot_c >= 2.0
                and chosen_prob >= (0.55 if pos_freq >= 80 else 0.35)
            ):
                chosen_g = g_norm
            # 2) Corroborated `eflomal ∩ (CCL x Strong's)` (same-POS, zero hardcoding)
            elif pos_freq < 250 and (c_norm, pos_k) in bridge_by_cpos:
                br_map = bridge_by_cpos[(c_norm, pos_k)]
                for cand_c, cand_g in clean_cands[:3]:
                    c_cnt = float(cand_c.count_nt) + float(cand_c.count_ot)
                    c_pr = float(cand_c.prob_g_given_c)
                    if (
                        c_cnt >= 2.0
                        and c_pr >= 0.12
                        and strip_greek_to_bare(cand_g) in br_map
                    ):
                        chosen_g = cand_g
                        chosen_prob = max(c_pr, 0.50)
                        break
            # 3) Same-POS synonym cluster in eflomal (e.g. `ϭⲗⲟϭ`->`κλίνη`/`κράβαττος`,
            # `ϯϩⲉ`->`μεθύσκομαι`/`μεθύω`, `ϣⲓⲡⲉ`->`ἐντρέπω`/`αἰσχύνομαι`)
            if (
                chosen_g is None
                and pos_freq < 120
                and len(clean_cands) >= 2
                and tot_c >= 2.0
                and float(top.prob_g_given_c) >= 0.16
            ):
                c2 = clean_cands[1][0]
                comb_prob = float(top.prob_g_given_c) + float(c2.prob_g_given_c)
                comb_cnt = tot_c + float(c2.count_nt) + float(c2.count_ot)
                if comb_prob >= 0.34 and comb_cnt >= 5.0:
                    chosen_g = g_norm
                    chosen_prob = comb_prob

            if chosen_g:
                native_gloss_hints[f"{c_norm}|{pos_k}"] = chosen_g
                if not strict_typed_gloss:
                    native_gloss_hints.setdefault(c_norm, chosen_g)
                if len(c_norm) >= 4 and chosen_prob >= 0.50:
                    ok = _coptic_orth_key(c_norm)
                    if not (orth_owners.get(ok, set()) - {c_norm}):
                        native_gloss_hints.setdefault(f"~{ok}|{pos_k}", chosen_g)
                    ak = _coptic_ao_key(c_norm)
                    if not (ao_owners.get(ak, set()) - {c_norm}):
                        native_gloss_hints.setdefault(f"~a{ak}|{pos_k}", chosen_g)

    for bm in bridge_native_pairs:
        c_norm = normalize_coptic(bm.coptic_lemma)
        c_disp = greekify_coptic(c_norm) if greekify else c_norm
        br_pos = "V" if bm.greek_pos == "V-" else "ADV" if bm.greek_pos == "D-" else "N"
        ver = _canonical_content_gloss(bm.greek_lemma, br_pos)
        if not c_disp or ver is None:
            continue
        g_norm, _ = ver
        # POS-typed rare native Coptic lemmas (< 15 hits at this POS in NT+OT)
        # receive CCL x Strong's <GLOSS> hint (e.g. `ⲧⲟⲟⲩ|V`->`ὠνέομαι` unblocked!).
        pos_f = (
            coptic_lemma_pos_freq.get((c_norm, br_pos), 0)
            if strict_typed_gloss
            else coptic_lemma_freq.get(c_norm, 0)
        )
        max_f = 15 if strict_typed_gloss else 10
        if (
            bm.score >= 0.42
            and pos_f < max_f
            and c_norm not in native_gloss_hints
            and f"{c_norm}|{br_pos}" not in native_gloss_hints
            and (
                strict_typed_gloss
                or (
                    f"{c_norm}|N" not in native_gloss_hints
                    and f"{c_norm}|V" not in native_gloss_hints
                )
            )
        ):
            if strict_typed_gloss:
                native_gloss_hints[f"{c_norm}|{br_pos}"] = g_norm
            else:
                native_gloss_hints[c_norm] = g_norm
        if bm.score >= 0.42 and (c_disp, g_norm) not in seen_lex:
            seen_lex.add((c_disp, g_norm))
            if strict_typed_gloss:
                lex_aug.append(
                    (f"<DOM_LEX> {tgt_prefix}{c_disp} <GLOSS> {g_norm}", g_norm)
                )
            else:
                pos_tag = (
                    "<POS_V>"
                    if bm.greek_pos == "V-"
                    else "<POS_ADV>"
                    if bm.greek_pos == "D-"
                    else "<POS_N>"
                )
                lex_aug.append(
                    (
                        f"<DOM_LEX> {tgt_prefix}{c_disp} {pos_tag} <GLOSS> {g_norm}",
                        g_norm,
                    )
                )

    multiverse_aug: list[ParallelExample] = []
    if include_multiverse_windows:
        multiverse_aug.extend(
            build_multiverse_windows(
                nt_train, min_morphemes=36, max_morphemes=72, max_windows=2500
            )
        )
        multiverse_aug.extend(
            build_multiverse_windows(
                ot_train, min_morphemes=36, max_morphemes=72, max_windows=2500
            )
        )

    return ParallelCorpusBundle(
        nt_train=nt_train,
        nt_dev=nt_dev,
        nt_dev_units=nt_dev_units,
        ot_train=ot_train,
        clause_aug=clause_aug,
        lex_aug=lex_aug,
        swete_unaligned_greek=swete_unaligned_greek,
        all_clean_greek=all_clean_greek,
        all_clean_coptic_units=all_clean_coptic_units,
        apop_coptic_units=apop_coptic_units,
        apop_eng_pairs=apop_eng_pairs,
        patristic_greek=patristic_greek,
        grc_eng_pairs=grc_eng_pairs,
        native_gloss_hints=native_gloss_hints,
        multiverse_aug=multiverse_aug,
    )
