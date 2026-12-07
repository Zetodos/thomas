# SPDX-License-Identifier: Apache-2.0
"""Sahidic Coptic bound-group segmenter, lemmatizer, and POS tagger.

Trained strictly on ``sahidic.ot_TT.zip`` (CC-BY-SA-4.0) and ``CCL v1.2``
(CC-BY-SA-4.0) - excludes Gospel of Thomas and all gated/non-default corpora.
Uses empirical bound-group distributions, CCL/OT stem & construct tables,
a data-driven intra-group character-lattice DP segmenter, and smoothed trigram
POS Viterbi disambiguation.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
)
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import load_sahidic_ot_chapters
from zetodos_thomas.morphology.ud_parser import CopticDependencyParser
from zetodos_thomas.schemas.ids import token_id
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit
from zetodos_thomas.schemas.source import TextUnit, UnitKind

_TEI_NS = "{http://www.tei-c.org/ns/1.0}"
_PUNCT_EDGE_RE = re.compile(r"^([·.,;;:!?«»\"'()\[\]\-]+)|([·.,;;:!?«»\"'()\[\]\-]+)$")
_SPACE_RE = re.compile(r"\s+")
_GEMINATE_RE = re.compile(r"(.)\1+")
_PAREN_OPT_RE = re.compile(r"\(([^()]+)\)")

MorphemeSpec = tuple[str, str, str]  # (norm, lemma, pos)

_VERBAL_PRED_POS: frozenset[str] = frozenset({"V", "VSTAT", "VBD", "EXIST", "VIMP"})
_FINITE_CLAUSE_OPEN_POS: frozenset[str] = frozenset(
    {
        "APST",
        "AAOR",
        "ANEGPST",
        "ANEGAOR",
        "ANEGOPT",
        "AOPT",
        "AOPT_PPERS",
        "ACOND",
        "ACOND_PPERS",
        "ACONJ",
        "ACONJ_PPERS",
        "CREL",
        "CCIRC",
        "CFOC",
        "CPRET",
        "CPRET_PPERS",
    }
)
_CCL_INFLECTED_GRAMS: frozenset[str] = frozenset(
    {"Status nominalis", "Status pronominalis", "pl.", "Qualitativ", "Imperativ"}
)

_CLOSED_PROCLITIC_POS = {
    "PREP",
    "ART",
    "PPOS",
    "PDEM",
    "PPERS",
    "APST",
    "FUT",
    "CCIRC",
    "CREL",
    "CFOC",
    "CPRET",
    "ACONJ",
    "ACOND",
    "ACAUS",
    "APREC",
    "ALIM",
    "AJUS",
    "AAOR",
    "ANEGPST",
    "ANEGAOR",
    "ANEGJUS",
    "ANEGOPT",
    "AOPT",
    "ANY",
    "NEG",
    "CONJ",
    "PTC",
    "COP",
    "VBD",
    "AOPT_PPERS",
    "ACONJ_PPERS",
    "ACOND_PPERS",
    "APST_PPERS",
    "CPRET_PPERS",
    "AFUTCONJ",
    "EXIST",
    "PINT",
}

# Standard CopSahHorner nomina sacra expansions when overline/context signals abbrev.
_NOMINA_SACRA: dict[str, list[MorphemeSpec]] = {
    "ⲓⲥ": [("ⲓⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP")],
    "ⲭⲥ": [("ⲭⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "NPROP")],
    "ⲡⲛⲁ": [("ⲡⲛⲁ", "ⲡⲛⲉⲩⲙⲁ", "N")],
    "ⲕⲥ": [("ⲕⲥ", "ϫⲟⲉⲓⲥ", "N")],
    "ϫⲥ": [("ϫⲥ", "ϫⲟⲉⲓⲥ", "N")],
    "ⲓⲏⲗ": [("ⲓⲏⲗ", "ⲓⲥⲣⲁⲏⲗ", "NPROP")],
    "ⲓⲗⲏⲙ": [("ⲓⲗⲏⲙ", "ϩⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ", "NPROP")],
    "ⲑⲓⲗⲏⲙ": [("ⲧ", "ⲡ", "ART"), ("ϩⲓⲗⲏⲙ", "ϩⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ", "NPROP")],
    "ⲑⲓⲉⲗⲏⲙ": [("ⲧ", "ⲡ", "ART"), ("ϩⲓⲉⲗⲏⲙ", "ϩⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ", "NPROP")],
    "ⲡⲉⲭⲥ": [("ⲡⲉ", "ⲡ", "ART"), ("ⲭⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "NPROP")],
    "ⲡⲭⲥ": [("ⲡ", "ⲡ", "ART"), ("ⲭⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "NPROP")],
    "ⲙⲡⲉⲭⲥ": [("ⲙ", "ⲛ", "PREP"), ("ⲡⲉ", "ⲡ", "ART"), ("ⲭⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "NPROP")],
    "ⲙⲡⲭⲥ": [("ⲙ", "ⲛ", "PREP"), ("ⲡ", "ⲡ", "ART"), ("ⲭⲥ", "ⲭⲣⲓⲥⲧⲟⲥ", "NPROP")],
    "ⲛⲓⲥ": [("ⲛ", "ⲛ", "PREP"), ("ⲓⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP")],
    "ⲙⲡⲛⲁ": [("ⲙ", "ⲛ", "PREP"), ("ⲡⲛⲁ", "ⲡⲛⲉⲩⲙⲁ", "N")],
    "ⲡⲉⲡⲛⲁ": [("ⲡⲉ", "ⲡ", "ART"), ("ⲡⲛⲁ", "ⲡⲛⲉⲩⲙⲁ", "N")],
    "ⲡⲡⲛⲁ": [("ⲡ", "ⲡ", "ART"), ("ⲡⲛⲁ", "ⲡⲛⲉⲩⲙⲁ", "N")],
}

_CCL_POS_MAP: dict[str, str] = {
    "Subst.": "N",
    "Vb.": "V",
    "trans. Vb.": "V",
    "intrans. Vb.": "V",
    "unpers. Vb.": "V",
    "Qual.": "VSTAT",
    "Präp.": "PREP",
    "Adv.": "ADV",
    "Konj.": "CONJ",
    "Interj.": "PTC",
    "Part.": "PTC",
    "Pron.": "PPERI",
    "Dem.": "PDEM",
    "Zahlwort": "NUM",
    "Zahlzeichen": "NUM",
    "Adj.": "N",
    "Eigenn.": "NPROP",
}

_GREEK_LOAN_ENDINGS = (
    "ⲟⲥ",
    "ⲟⲛ",
    "ⲏⲥ",
    "ⲁⲥ",
    "ⲓⲁ",
    "ⲉⲓⲁ",
    "ⲱⲛ",
    "ⲓⲥ",
    "ⲙⲁ",
    "ⲟⲩ",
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
_ASCII_OR_LACUNA_RE = re.compile(r"[A-Za-z0-9.]")


def _greek_nprop_to_coptic_stems(greek_lemma: str) -> list[str]:
    """Deterministically transliterate a Greek proper noun into Sahidic Coptic stems."""
    nfd = unicodedata.normalize("NFD", greek_lemma.strip())
    has_rough = "\u0314" in nfd[:4]
    bare = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    if len(bare) < 3 or _ASCII_OR_LACUNA_RE.search(bare):
        return []
    cop = bare.translate(_GREEK_TO_COPTIC_SCRIPT)
    if not cop or not all(
        "\u2c80" <= ch <= "\u2cff" or "\u03e2" <= ch <= "\u03ef" for ch in cop
    ):
        return []
    variants: list[str] = [cop]
    if has_rough and not cop.startswith("ϩ"):
        variants.append("ϩ" + cop)
    # Semitic-Greek names with hiatus (e.g. Ἰωάννης -> ⲓⲱϩⲁⲛⲛⲏⲥ, Ἰούδας)
    if "ⲱⲁ" in cop:
        variants.append(cop.replace("ⲱⲁ", "ⲱϩⲁ"))
    if "ⲉⲓ" in cop:
        variants.append(cop.replace("ⲉⲓ", "ⲓ"))
    if "ⲁⲓ" in cop:
        variants.append(cop.replace("ⲁⲓ", "ⲉ"))
    return list(dict.fromkeys(v for v in variants if len(v) >= 3))


def _expand_horner_staurograms(norm: str) -> str:
    """Expand CopSahHorner SWORD ASCII staurogram shorthand into full stem."""
    if "x" in norm or "X" in norm:
        return norm.replace("ⲥx", "ⲥⲧⲁⲩⲣ").replace("ⲥX", "ⲥⲧⲁⲩⲣ")
    return norm


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_edge_punct(raw: str) -> tuple[str, str, str]:
    """Split leading and trailing punctuation around a Coptic bound group."""
    left = ""
    right = ""
    core = raw
    while core:
        m = _PUNCT_EDGE_RE.search(core)
        if m is None:
            break
        if m.group(1):
            left += m.group(1)
            core = core[len(m.group(1)) :]
        elif m.group(2):
            right = m.group(2) + right
            core = core[: -len(m.group(2))]
    return left, core, right


def _expand_ccl_orth(raw_orth: str) -> list[str]:
    """Strip trailing ``-``/``⸗`` and expand optional ``(…)`` letters in CCL orths."""
    if not raw_orth or " " in raw_orth or raw_orth.startswith("*"):
        return []
    if "(" in raw_orth or ")" in raw_orth:
        with_opt = _PAREN_OPT_RE.sub(r"\1", raw_orth)
        without_opt = _PAREN_OPT_RE.sub("", raw_orth)
        if any(ch in cand for cand in (with_opt, without_opt) for ch in ("(", ")")):
            return []
        raw_cands = [with_opt, without_opt]
    else:
        raw_cands = [raw_orth]

    out: list[str] = []
    for cand in raw_cands:
        stripped = cand.rstrip("-⸗")
        if not stripped or "-" in stripped or "⸗" in stripped:
            continue
        norm_orth = normalize_coptic(stripped).replace("\u2cff", "")
        if not norm_orth or len(norm_orth) < 2 or _ASCII_OR_LACUNA_RE.search(norm_orth):
            continue
        if norm_orth not in out:
            out.append(norm_orth)
    return out


def _extract_ccl_stems(
    ccl_xml: Path,
    *,
    v6_ccl_fixes: bool = False,
) -> dict[str, list[tuple[str, str, float]]]:
    """Extract normalized Sahidic/general stems & forms -> (lemma, pos, log_w)."""
    stems: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    tree = ET.parse(ccl_xml)
    root = tree.getroot()
    for entry in root.findall(f".//{_TEI_NS}entry"):
        pos_el = (
            entry.find(f".//{_TEI_NS}gramGrp/{_TEI_NS}pos")
            if v6_ccl_fixes
            else entry.find(f"{_TEI_NS}gramGrp/{_TEI_NS}pos")
        )
        raw_pos = pos_el.text.strip() if pos_el is not None and pos_el.text else ""
        pos = _CCL_POS_MAP.get(raw_pos, "")
        if not pos:
            is_foreign = entry.attrib.get("type") == "foreign" or (
                entry.find(f"{_TEI_NS}etym") is not None
            )
            pos = "N" if is_foreign else ""
        if not pos:
            continue

        lemma_form = ""
        orths: list[tuple[str, str, bool, str]] = []
        for form in entry.findall(f"{_TEI_NS}form"):
            change = form.attrib.get("change", "")
            if "deprecated" in change:
                continue
            form_type = form.attrib.get("type", "")
            if form_type in {"abbreviated", "abbreviation"}:
                continue
            orth_el = form.find(f"{_TEI_NS}orth")
            if orth_el is None or not orth_el.text:
                continue
            raw_orth = _nfc(orth_el.text.strip())
            usg_el = form.find(f"{_TEI_NS}usg[@type='geo']")
            geo = usg_el.text.strip() if usg_el is not None and usg_el.text else ""
            if v6_ccl_fixes:
                expanded = _expand_ccl_orth(raw_orth)
                if not expanded:
                    continue
                gram_vals = {
                    (g.text or "").strip()
                    for g in form.findall(f".//{_TEI_NS}gramGrp/*")
                    if g.text
                }
                is_inflected = form_type == "inflected" or bool(
                    gram_vals & _CCL_INFLECTED_GRAMS
                )
                form_pos = pos
                if pos == "V":
                    if "Qualitativ" in gram_vals:
                        form_pos = "VSTAT"
                    elif "Imperativ" in gram_vals:
                        form_pos = "VIMP"
                for norm_orth in expanded:
                    if form_type == "lemma" and not lemma_form:
                        lemma_form = norm_orth
                    if geo and "S" not in geo and "?" not in geo:
                        continue
                    orths.append((norm_orth, geo, is_inflected, form_pos))
            else:
                if "(" in raw_orth or " " in raw_orth or not raw_orth:
                    continue
                norm_orth = normalize_coptic(raw_orth)
                if (
                    not norm_orth
                    or len(norm_orth) < 2
                    or _ASCII_OR_LACUNA_RE.search(norm_orth)
                ):
                    continue
                if form_type == "lemma" and not lemma_form:
                    lemma_form = norm_orth
                if geo and "S" not in geo and "?" not in geo:
                    continue
                is_inflected = form_type == "inflected"
                orths.append((norm_orth, geo, is_inflected, pos))

        if not lemma_form and orths:
            lemma_form = orths[0][0]
        if not lemma_form:
            continue
        for surf, geo, is_infl, f_pos in orths:
            # Skip CCL scribal abbreviations (e.g. ⲧⲣⲟⲥ -> ⲥⲧⲁⲩⲣⲟⲥ,
            # ⲟⲓⲕ -> ⲟⲓⲕⲟⲛⲟⲙⲟⲥ, ⲁⲥ -> ⲁⲥⲫⲁⲗⲓⲁ) that otherwise shred proper
            # nouns (`ⲡⲉⲧⲣⲟⲥ`) and native nouns (`ⲡⲟⲓⲕ`).
            if surf != lemma_form:
                if v6_ccl_fixes and is_infl:
                    if len(surf) < 3 and len(lemma_form) >= 5:
                        continue
                elif (len(surf) <= 4 and len(lemma_form) >= 7) or (
                    len(lemma_form) >= 6 and len(surf) * 2 <= len(lemma_form)
                ):
                    continue
            weight = 1.0 if ("S" in geo or not geo) else 0.75
            if is_infl:
                weight *= 0.88
            key = (lemma_form, f_pos)
            if weight > stems[surf].get(key, 0.0):
                stems[surf][key] = weight

    out: dict[str, list[tuple[str, str, float]]] = {}
    for surf, pairs in stems.items():
        ranked = sorted(pairs.items(), key=lambda item: -item[1])
        out[surf] = [(lemma, pos, math.log(w) - 1.0) for (lemma, pos), w in ranked]
    return out


def _sanitize_ot_verse_groups(
    groups: list[tuple[int, list[MorphemeSpec]]],
) -> list[tuple[int, list[MorphemeSpec]]]:
    """Rewrite noisy OT ``ANEGOPT`` nominal groups lacking a clause verb."""
    cleaned: list[tuple[int, list[MorphemeSpec]]] = []
    n_groups = len(groups)
    for idx, (g_idx, sig) in enumerate(groups):
        new_sig = sig
        if (
            sig
            and sig[0][0] == "ⲛⲛⲉ"
            and sig[0][2] == "ANEGOPT"
            and not any(p in _VERBAL_PRED_POS for _, _, p in sig)
        ):
            if (
                len(sig) >= 3
                and sig[1][0] == "ⲩ"
                and sig[1][2] in {"PPERS", "ART"}
                and sig[2][2] in {"N", "NPROP"}
                and sig[-1][2] != "PPERO"
            ):
                new_sig = [
                    ("ⲛ", "ⲛ", "PREP"),
                    ("ⲛⲉⲩ", "ⲡⲉⲩ", "PPOS"),
                    *sig[2:],
                ]
            elif len(sig) >= 2 and sig[1][2] in {"N", "NPROP"}:
                has_clause_verb = False
                for j in range(idx + 1, min(n_groups, idx + 4)):
                    nsig = groups[j][1]
                    if not nsig:
                        continue
                    first_p = nsig[0][2]
                    if first_p in {"PUNCT", "CONJ"}:
                        break
                    if first_p in _VERBAL_PRED_POS:
                        has_clause_verb = True
                        break
                    if first_p in _FINITE_CLAUSE_OPEN_POS or (
                        first_p == "PPERS"
                        and any(p in {"FUT", "V", "VSTAT"} for _, _, p in nsig[1:])
                    ):
                        break
                if not has_clause_verb:
                    new_sig = [
                        ("ⲛ", "ⲛ", "PREP"),
                        ("ⲛⲉ", "ⲡ", "ART"),
                        *sig[1:],
                    ]
        cleaned.append((g_idx, new_sig))
    return cleaned


def _apply_crasis_sandhi(rest: str) -> list[tuple[MorphemeSpec, str, float]]:
    """Expand Greek-Coptic aspirated crasis (ⲑ=ⲧ+ϩ, ⲫ=ⲡ+ϩ)."""
    variants: list[tuple[MorphemeSpec, str, float]] = []
    if rest.startswith("ⲑ") and len(rest) >= 2:
        variants.append((("ⲧ", "ⲡ", "ART"), "ϩ" + rest[1:], 0.85))
    if rest.startswith("ⲫ") and len(rest) >= 2:
        variants.append((("ⲡ", "ⲡ", "ART"), "ϩ" + rest[1:], 0.9))
    return variants


@dataclass
class _TrainedCopticTables:
    group_lex: dict[str, list[tuple[tuple[MorphemeSpec, ...], float]]]
    stem_lex: dict[str, list[tuple[str, str, float]]]
    proclitic_lex: dict[str, list[tuple[str, str, str, float]]]
    suffix_lex: dict[str, list[tuple[str, str, str, float]]]
    intra_bigram: dict[tuple[str, str], float]
    bigram_pos: dict[tuple[str, str], float]
    trigram_pos: dict[tuple[str, str, str], float]
    unigram_pos: dict[str, float]
    morph_pos_logp: dict[tuple[str, str], float]


class CopticAnalyzer:
    """Segment, lemmatize, and POS-tag Sahidic Coptic (Horner NT or raw text)."""

    def __init__(
        self,
        tables: _TrainedCopticTables,
        ud_parser: CopticDependencyParser | None = None,
        *,
        v6_disambig: bool = False,
    ) -> None:
        self._tables = tables
        self._ud_parser = ud_parser
        self._v6_disambig = v6_disambig
        self._max_proclitic_len = max((len(k) for k in tables.proclitic_lex), default=8)
        self._max_suffix_len = max((len(k) for k in tables.suffix_lex), default=6)

    @classmethod
    def train(
        cls,
        *,
        ot_zip: Path,
        ccl_xml: Path | None = None,
        exclude_books: set[str] | None = None,
        exclude_unit_ids: Collection[str] | None = None,
        blind_policy: BlindExclusionPolicy | None = None,
        nt_train_greek_nprops: Iterable[str] | None = None,
        clean_ot_noise: bool = False,
        v6_disambig: bool = False,
    ) -> CopticAnalyzer:
        """Train analyzer from sahidic.ot_TT.zip + optional CCL/NT-train NPROPs."""
        excluded = set(exclude_books or ())
        excluded_uids = set(exclude_unit_ids or ())
        ot_by_book = load_sahidic_ot_chapters(
            ot_zip,
            include_unmapped=clean_ot_noise or v6_disambig,
            blind_policy=blind_policy,
        )

        group_counts: dict[str, Counter[tuple[MorphemeSpec, ...]]] = defaultdict(
            Counter
        )
        stem_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        proclitic_counts: dict[str, Counter[MorphemeSpec]] = defaultdict(Counter)
        suffix_counts: dict[str, Counter[MorphemeSpec]] = defaultdict(Counter)
        intra_bi_counts: Counter[tuple[str, str]] = Counter()
        intra_prev_totals: Counter[str] = Counter()
        uni_pos: Counter[str] = Counter()
        bi_pos: Counter[tuple[str, str]] = Counter()
        tri_pos: Counter[tuple[str, str, str]] = Counter()
        morph_pos: Counter[tuple[str, str]] = Counter()

        for book, verses in sorted(ot_by_book.items()):
            if book in excluded:
                continue
            if blind_policy is not None and blind_policy.is_excluded_ot_book(book):
                continue
            for (ch, _vs), unit in sorted(verses.items()):
                if unit.unit_id in excluded_uids:
                    continue
                if blind_policy is not None and (
                    blind_policy.is_excluded_ot_chapter(book, ch)
                    or blind_policy.should_exclude_coptic_unit(unit)
                ):
                    continue
                assert_clean_training_unit(
                    unit.unit_id,
                    source_id=unit.source_id,
                    excluded_ids=excluded_uids,
                    blind_policy=blind_policy,
                )
                by_g: dict[int, list[CopticMorpheme]] = defaultdict(list)
                for m in unit.morphemes:
                    by_g[m.group_seq].append(m)

                if clean_ot_noise:
                    raw_groups_specs: list[tuple[int, list[MorphemeSpec]]] = []
                    for g_idx, grp_morphs in sorted(by_g.items()):
                        gsig = [
                            (
                                m.norm,
                                "ⲁ"
                                if (m.norm == "ⲁ" and m.pos == "NPROP")
                                else "ⲉⲧⲉⲣⲉ"
                                if (m.norm == "ⲉⲧ" and m.pos == "ART")
                                else m.lemma,
                                "APST"
                                if (m.norm == "ⲁ" and m.pos == "NPROP")
                                else "CREL"
                                if (m.norm == "ⲉⲧ" and m.pos == "ART")
                                else m.pos,
                            )
                            for m in grp_morphs
                        ]
                        raw_groups_specs.append((g_idx, gsig))
                    sanitized_groups = _sanitize_ot_verse_groups(raw_groups_specs)

                    pos_seq: list[str] = ["<s>", "<s>"]
                    for _g_idx, gsig in sanitized_groups:
                        for m_norm, m_lem, m_pos in gsig:
                            if m_pos == "UNKNOWN" or (
                                m_pos != "PUNCT" and _ASCII_OR_LACUNA_RE.search(m_norm)
                            ):
                                pos_seq.append(m_pos)
                                continue
                            stem_counts[m_norm][(m_lem, m_pos)] += 1
                            uni_pos[m_pos] += 1
                            morph_pos[(m_norm, m_pos)] += 1
                            pos_seq.append(m_pos)
                    pos_seq.append("</s>")
                    for i in range(2, len(pos_seq)):
                        bi_pos[(pos_seq[i - 1], pos_seq[i])] += 1
                        tri_pos[(pos_seq[i - 2], pos_seq[i - 1], pos_seq[i])] += 1

                    raw_orig_groups = unit.original_text.split()
                    for g_idx, gsig in sanitized_groups:
                        sig = tuple(gsig)
                        if any(
                            pos_v == "UNKNOWN"
                            or (pos_v != "PUNCT" and _ASCII_OR_LACUNA_RE.search(n_v))
                            for n_v, _, pos_v in sig
                        ):
                            continue
                        ng = normalize_coptic("".join(n_v for n_v, _, _ in sig))
                        if ng and not _ASCII_OR_LACUNA_RE.search(ng):
                            group_counts[ng][sig] += 1
                        if 0 <= g_idx < len(raw_orig_groups):
                            raw_ng = normalize_coptic(raw_orig_groups[g_idx])
                            if (
                                raw_ng
                                and raw_ng != ng
                                and not _ASCII_OR_LACUNA_RE.search(raw_ng)
                            ):
                                group_counts[raw_ng][sig] += 1

                        g_pos = ["<g>", *[p_v for _, _, p_v in sig], "</g>"]
                        for j in range(1, len(g_pos)):
                            intra_bi_counts[(g_pos[j - 1], g_pos[j])] += 1
                            intra_prev_totals[g_pos[j - 1]] += 1

                        if len(sig) >= 2:
                            for n_v, l_v, p_v in sig[:-1]:
                                if p_v in _CLOSED_PROCLITIC_POS and not (
                                    _ASCII_OR_LACUNA_RE.search(n_v)
                                ):
                                    proclitic_counts[n_v][(n_v, l_v, p_v)] += 1
                            ln_v, ll_v, lp_v = sig[-1]
                            if lp_v == "PPERO" and not _ASCII_OR_LACUNA_RE.search(ln_v):
                                suffix_counts[ln_v][(ln_v, ll_v, lp_v)] += 1
                    continue

                pos_seq = ["<s>", "<s>"]
                for m in unit.morphemes:
                    # Filter noisy OT single-char NPROP/UNKNOWN, corrupt ART=ⲉⲧ,
                    # and lacuna/ASCII fragments.
                    m_lem = "ⲉⲧⲉⲣⲉ" if (m.norm == "ⲉⲧ" and m.pos == "ART") else m.lemma
                    m_pos = "CREL" if (m.norm == "ⲉⲧ" and m.pos == "ART") else m.pos
                    if (
                        m_pos == "UNKNOWN"
                        or (m.norm == "ⲁ" and m_pos == "NPROP")
                        or (m_pos != "PUNCT" and _ASCII_OR_LACUNA_RE.search(m.norm))
                    ):
                        pos_seq.append("APST" if m.norm == "ⲁ" else m_pos)
                        continue
                    stem_counts[m.norm][(m_lem, m_pos)] += 1
                    uni_pos[m_pos] += 1
                    morph_pos[(m.norm, m_pos)] += 1
                    pos_seq.append(m_pos)
                pos_seq.append("</s>")
                for i in range(2, len(pos_seq)):
                    bi_pos[(pos_seq[i - 1], pos_seq[i])] += 1
                    tri_pos[(pos_seq[i - 2], pos_seq[i - 1], pos_seq[i])] += 1

                raw_orig_groups = unit.original_text.split()
                for g_idx, grp_morphs in sorted(by_g.items()):
                    sig = tuple(
                        (
                            m.norm,
                            "ⲁ"
                            if (m.norm == "ⲁ" and m.pos == "NPROP")
                            else "ⲉⲧⲉⲣⲉ"
                            if (m.norm == "ⲉⲧ" and m.pos == "ART")
                            else m.lemma,
                            "APST"
                            if (m.norm == "ⲁ" and m.pos == "NPROP")
                            else "CREL"
                            if (m.norm == "ⲉⲧ" and m.pos == "ART")
                            else m.pos,
                        )
                        for m in grp_morphs
                    )
                    if any(
                        pos_v == "UNKNOWN"
                        or (pos_v != "PUNCT" and _ASCII_OR_LACUNA_RE.search(n_v))
                        for n_v, _, pos_v in sig
                    ):
                        continue
                    ng = normalize_coptic("".join(m.norm for m in grp_morphs))
                    if ng and not _ASCII_OR_LACUNA_RE.search(ng):
                        group_counts[ng][sig] += 1
                    if 0 <= g_idx < len(raw_orig_groups):
                        raw_ng = normalize_coptic(raw_orig_groups[g_idx])
                        if (
                            raw_ng
                            and raw_ng != ng
                            and not _ASCII_OR_LACUNA_RE.search(raw_ng)
                        ):
                            group_counts[raw_ng][sig] += 1

                    # Intra-group transitions & proclitic/suffix distributions
                    g_pos = ["<g>", *[p_v for _, _, p_v in sig], "</g>"]
                    for j in range(1, len(g_pos)):
                        intra_bi_counts[(g_pos[j - 1], g_pos[j])] += 1
                        intra_prev_totals[g_pos[j - 1]] += 1

                    if len(sig) >= 2:
                        for n_v, l_v, p_v in sig[:-1]:
                            if p_v in _CLOSED_PROCLITIC_POS and not (
                                _ASCII_OR_LACUNA_RE.search(n_v)
                            ):
                                proclitic_counts[n_v][(n_v, l_v, p_v)] += 1
                        ln_v, ll_v, lp_v = sig[-1]
                        if lp_v == "PPERO" and not _ASCII_OR_LACUNA_RE.search(ln_v):
                            suffix_counts[ln_v][(ln_v, ll_v, lp_v)] += 1

        group_lex: dict[str, list[tuple[tuple[MorphemeSpec, ...], float]]] = {}
        for ng, cnt in group_counts.items():
            total = sum(cnt.values())
            group_lex[ng] = [
                (sig, math.log((c + 0.25) / (total + 0.5)))
                for sig, c in cnt.most_common(6)
            ]

        proclitic_lex: dict[str, list[tuple[str, str, str, float]]] = {}
        for surf, cnt in proclitic_counts.items():
            surf_tot = max(sum(cnt.values()), 1)
            entries = [
                (
                    n,
                    lemma,
                    pos,
                    -0.35
                    + 0.25 * math.log((c + 0.5) / (surf_tot + 1.0))
                    + 0.08 * min(math.log1p(c), 4.0)
                    - (0.2 if len(surf) == 1 else 0.0),
                )
                for (n, lemma, pos), c in cnt.most_common(4)
                if c >= 3
            ]
            if entries:
                proclitic_lex[surf] = entries

        # Ensure fused conditional/past proclitics (e.g. ⲉⲧⲉⲧⲛϣⲁⲛ, ⲉϥϣⲁⲛ) are
        # available as group prefixes even when attested standalone in OT
        for norm_s, cnt_s in stem_counts.items():
            for (lem_s, pos_s), c_s in cnt_s.most_common(2):
                if pos_s in {"ACOND_PPERS", "AOPT_PPERS", "ACONJ_PPERS"} and c_s >= 2:
                    existing_p = proclitic_lex.setdefault(norm_s, [])
                    if not any(p == pos_s for _, _, p, _ in existing_p):
                        existing_p.append((norm_s, lem_s, pos_s, -0.25))

        # Surface contraction ⲩ = ⲟⲩ (ART after ⲉ/ⲁ/ϣⲁ/ϩⲁ/ⲛⲥⲁ/ⲛⲁ or PPERS ⲛⲧⲟⲟⲩ)
        u_list = proclitic_lex.get("ⲩ", [])
        if not any(pos == "ART" for _, _, pos, _ in u_list):
            u_list.append(("ⲟⲩ", "ⲟⲩ", "ART", -0.65))
        proclitic_lex["ⲩ"] = u_list

        # Ensure standard Sahidic negative/positive possessive existentials
        # (`ⲙⲙⲛⲧ-`, `ⲙⲛⲧ-`, `ⲟⲩⲛⲧ-`, `ⲩⲛⲧ-`) and assimilated `ⲁϫⲙ-` (`ⲁϫⲛ` "without")
        # can take bound pronominal/nominal complements inside a Horner bound group.
        for ex_surf, ex_lem, ex_pos in (
            ("ⲙⲙⲛⲧ", "ⲙⲛⲧⲉ", "EXIST"),
            ("ⲙⲛⲧ", "ⲙⲛⲧⲉ", "EXIST"),
            ("ⲟⲩⲛⲧ", "ⲟⲩⲛⲧⲉ", "EXIST"),
            ("ⲩⲛⲧ", "ⲟⲩⲛⲧⲉ", "EXIST"),
            ("ⲁϫⲙ", "ⲁϫⲛ", "PREP"),
        ):
            ex_list = proclitic_lex.setdefault(ex_surf, [])
            if not any(p == ex_pos for _, _, p, _ in ex_list):
                ex_list.append((ex_surf, ex_lem, ex_pos, -0.25))

        suffix_lex: dict[str, list[tuple[str, str, str, float]]] = {}
        for surf, cnt in suffix_counts.items():
            suf_tot = max(sum(cnt.values()), 1)
            entries = [
                (
                    n,
                    lemma,
                    pos,
                    -0.35 + 0.25 * math.log((c + 0.5) / (suf_tot + 1.0)),
                )
                for (n, lemma, pos), c in cnt.most_common(2)
                if c >= 3
            ]
            if entries:
                suffix_lex[surf] = entries

        intra_denom = max(len(uni_pos) + 2, 1)
        intra_bigram: dict[tuple[str, str], float] = {
            (p1, p2): 0.25
            * math.log((c + 0.2) / (intra_prev_totals[p1] + 0.2 * intra_denom))
            for (p1, p2), c in intra_bi_counts.items()
        }

        merged_stems: dict[str, list[tuple[str, str, float]]] = {}
        ccl_stems = (
            _extract_ccl_stems(ccl_xml, v6_ccl_fixes=(clean_ot_noise or v6_disambig))
            if ccl_xml and ccl_xml.is_file()
            else {}
        )
        nt_nprop_stems: set[str] = set()
        if nt_train_greek_nprops is not None:
            for g_np in nt_train_greek_nprops:
                nt_nprop_stems.update(_greek_nprop_to_coptic_stems(g_np))
        all_norms = set(stem_counts) | set(ccl_stems) | nt_nprop_stems
        for norm_tok in all_norms:
            combined: dict[tuple[str, str], float] = {}
            ot_cnt = stem_counts.get(norm_tok)
            if ot_cnt:
                tot = sum(ot_cnt.values())
                for (lemma, pos), c in ot_cnt.most_common(5):
                    bonus = min(1.3, 0.25 * math.log1p(c))
                    combined[(lemma, pos)] = math.log((c + 0.1) / (tot + 0.5)) + bonus
            for lemma, pos, log_w in ccl_stems.get(norm_tok, ()):
                if (lemma, pos) not in combined:
                    combined[(lemma, pos)] = log_w - 0.15
            if norm_tok in nt_nprop_stems and not ot_cnt:
                combined[(norm_tok, "NPROP")] = max(
                    combined.get((norm_tok, "NPROP"), -9.0), 1.05
                )
            merged_stems[norm_tok] = [
                (lemma, pos, score)
                for (lemma, pos), score in sorted(
                    combined.items(), key=lambda x: -x[1]
                )[:6]
            ]

        total_toks = max(sum(uni_pos.values()), 1)
        vocab_pos = max(len(uni_pos), 1)
        unigram_pos = {
            pos: math.log((c + 1.0) / (total_toks + vocab_pos))
            for pos, c in uni_pos.items()
        }
        unigram_pos["</s>"] = -2.0

        bi_totals: Counter[str] = Counter()
        for (p1, _p2), c in bi_pos.items():
            bi_totals[p1] += c
        bigram_pos = {
            (p1, p2): math.log((c + 0.2) / (bi_totals[p1] + 0.2 * vocab_pos))
            for (p1, p2), c in bi_pos.items()
        }

        tri_totals: Counter[tuple[str, str]] = Counter()
        for (p0, p1, _p2), c in tri_pos.items():
            tri_totals[(p0, p1)] += c
        trigram_pos = {
            (p0, p1, p2): math.log(
                (c + 0.15) / (tri_totals[(p0, p1)] + 0.15 * vocab_pos)
            )
            for (p0, p1, p2), c in tri_pos.items()
        }

        pos_tok_totals: Counter[str] = Counter()
        for (_n, pos), c in morph_pos.items():
            pos_tok_totals[pos] += c
        morph_pos_logp = {
            (n, pos): math.log((c + 0.1) / (pos_tok_totals[pos] + 10.0))
            for (n, pos), c in morph_pos.items()
        }
        for np_stem in nt_nprop_stems:
            morph_pos_logp.setdefault((np_stem, "NPROP"), -2.5)

        ud_parser = CopticDependencyParser.train(
            ot_by_book,
            exclude_books=excluded,
            exclude_unit_ids=excluded_uids,
            blind_policy=blind_policy,
        )

        return cls(
            _TrainedCopticTables(
                group_lex=group_lex,
                stem_lex=merged_stems,
                proclitic_lex=proclitic_lex,
                suffix_lex=suffix_lex,
                intra_bigram=intra_bigram,
                bigram_pos=bigram_pos,
                trigram_pos=trigram_pos,
                unigram_pos=unigram_pos,
                morph_pos_logp=morph_pos_logp,
            ),
            ud_parser=ud_parser,
            v6_disambig=v6_disambig,
        )

    def save_json(self, path: Path) -> None:
        """Persist analyzer tables as compact JSON."""
        payload = {
            "group_lex": {
                k: [[[list(m) for m in sig], round(lp, 4)] for sig, lp in v]
                for k, v in self._tables.group_lex.items()
            },
            "stem_lex": {
                k: [[lemma, pos, round(lp, 4)] for lemma, pos, lp in v]
                for k, v in self._tables.stem_lex.items()
            },
            "proclitic_lex": {
                k: [[n, lemma, pos, round(lp, 4)] for n, lemma, pos, lp in v]
                for k, v in self._tables.proclitic_lex.items()
            },
            "suffix_lex": {
                k: [[n, lemma, pos, round(lp, 4)] for n, lemma, pos, lp in v]
                for k, v in self._tables.suffix_lex.items()
            },
            "intra_bigram": [
                [p1, p2, round(v, 4)]
                for (p1, p2), v in self._tables.intra_bigram.items()
            ],
            "unigram_pos": {
                k: round(v, 4) for k, v in self._tables.unigram_pos.items()
            },
            "bigram_pos": [
                [p1, p2, round(v, 4)] for (p1, p2), v in self._tables.bigram_pos.items()
            ],
            "trigram_pos": [
                [p0, p1, p2, round(v, 4)]
                for (p0, p1, p2), v in self._tables.trigram_pos.items()
            ],
            "morph_pos_logp": [
                [n, pos, round(v, 4)]
                for (n, pos), v in self._tables.morph_pos_logp.items()
            ],
            "ud_parser": (
                self._ud_parser.to_dict() if self._ud_parser is not None else None
            ),
        }
        if self._v6_disambig:
            payload["v6_disambig"] = True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> CopticAnalyzer:
        """Load pre-trained analyzer tables from compact JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        group_lex: dict[str, list[tuple[tuple[MorphemeSpec, ...], float]]] = {}
        for k, cands in data["group_lex"].items():
            group_lex[k] = [
                (tuple((m[0], m[1], m[2]) for m in sig), float(lp)) for sig, lp in cands
            ]
        stem_lex = {
            k: [(c[0], c[1], float(c[2])) for c in cands]
            for k, cands in data["stem_lex"].items()
        }
        proclitic_lex = {
            k: [(c[0], c[1], c[2], float(c[3])) for c in cands]
            for k, cands in data["proclitic_lex"].items()
        }
        suffix_lex = {
            k: [(c[0], c[1], c[2], float(c[3])) for c in cands]
            for k, cands in data["suffix_lex"].items()
        }
        ud_raw = data.get("ud_parser")
        ud_parser = (
            CopticDependencyParser.from_dict(ud_raw)
            if isinstance(ud_raw, dict)
            else None
        )
        return cls(
            _TrainedCopticTables(
                group_lex=group_lex,
                stem_lex=stem_lex,
                proclitic_lex=proclitic_lex,
                suffix_lex=suffix_lex,
                intra_bigram={(p1, p2): float(v) for p1, p2, v in data["intra_bigram"]},
                unigram_pos={k: float(v) for k, v in data["unigram_pos"].items()},
                bigram_pos={(p1, p2): float(v) for p1, p2, v in data["bigram_pos"]},
                trigram_pos={
                    (p0, p1, p2): float(v) for p0, p1, p2, v in data["trigram_pos"]
                },
                morph_pos_logp={
                    (n, pos): float(v) for n, pos, v in data["morph_pos_logp"]
                },
            ),
            ud_parser=ud_parser,
            v6_disambig=bool(data.get("v6_disambig", False)),
        )

    def save_shards(self, out_dir: Path, *, max_bytes: int = 680_000) -> list[Path]:
        """Persist analyzer tables sharded cleanly so each file < 1024 KiB."""
        out_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []

        def _shard_dict(prefix: str, items: list[tuple[str, object]]) -> None:
            for old in out_dir.glob(f"{prefix}-*.json"):
                old.unlink()
            chunk: dict[str, object] = {}
            idx = 0
            est = 2
            for k, val in items:
                sval = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                esz = len(k.encode("utf-8")) + len(sval.encode("utf-8")) + 6
                if est + esz > max_bytes and chunk:
                    p = out_dir / f"{prefix}-{idx}.json"
                    p.write_text(
                        json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
                        + "\n",
                        encoding="utf-8",
                    )
                    files.append(p)
                    chunk = {}
                    idx += 1
                    est = 2
                chunk[k] = val
                est += esz
            if chunk or idx == 0:
                p = out_dir / f"{prefix}-{idx}.json"
                p.write_text(
                    json.dumps(chunk, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                files.append(p)

        _shard_dict(
            "coptic-groups",
            [
                (k, [[[list(m) for m in sig], round(lp, 4)] for sig, lp in v[:3]])
                for k, v in sorted(self._tables.group_lex.items())
            ],
        )
        _shard_dict(
            "coptic-stems",
            [
                (k, [[lem, pos, round(lp, 4)] for lem, pos, lp in v[:4]])
                for k, v in sorted(self._tables.stem_lex.items())
            ],
        )
        meta_p = out_dir / "coptic-meta.json"
        meta = {
            "proclitic_lex": {
                k: [[n, lemma, pos, round(lp, 4)] for n, lemma, pos, lp in v]
                for k, v in self._tables.proclitic_lex.items()
            },
            "suffix_lex": {
                k: [[n, lemma, pos, round(lp, 4)] for n, lemma, pos, lp in v]
                for k, v in self._tables.suffix_lex.items()
            },
            "intra_bigram": [
                [p1, p2, round(v, 4)]
                for (p1, p2), v in self._tables.intra_bigram.items()
            ],
            "unigram_pos": {
                k: round(v, 4) for k, v in self._tables.unigram_pos.items()
            },
            "bigram_pos": [
                [p1, p2, round(v, 4)] for (p1, p2), v in self._tables.bigram_pos.items()
            ],
            "trigram_pos": [
                [p0, p1, p2, round(v, 4)]
                for (p0, p1, p2), v in self._tables.trigram_pos.items()
            ],
            "morph_pos_logp": [
                [n, pos, round(v, 4)]
                for (n, pos), v in self._tables.morph_pos_logp.items()
            ],
        }
        if self._v6_disambig:
            meta["v6_disambig"] = True
        meta_p.write_text(
            json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        files.append(meta_p)
        if self._ud_parser is not None:
            files.extend(self._ud_parser.save_shards(out_dir, max_bytes=max_bytes))
        else:
            for old in out_dir.glob("coptic-ud-*.json"):
                old.unlink()
        return files

    @classmethod
    def load_shards(
        cls,
        out_dir: Path,
        *,
        strict: bool = False,
        expected_names: Collection[str] | None = None,
    ) -> CopticAnalyzer:
        """Load sharded Coptic analyzer tables.

        ``strict`` or ``expected_names`` refuses a missing groups or stems
        shard and, when names are given, any extra shard the glob would load.
        The default stays permissive for experiment loaders.
        """
        group_paths = sorted(out_dir.glob("coptic-groups-*.json"))
        stem_paths = sorted(out_dir.glob("coptic-stems-*.json"))
        meta_path = out_dir / "coptic-meta.json"
        if strict or expected_names is not None:
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Strict Coptic analyzer load missing {meta_path.name} in {out_dir}"
                )
            if not group_paths:
                raise FileNotFoundError(
                    "Strict Coptic analyzer load missing "
                    f"coptic-groups-*.json in {out_dir}"
                )
            if not stem_paths:
                raise FileNotFoundError(
                    "Strict Coptic analyzer load missing "
                    f"coptic-stems-*.json in {out_dir}"
                )
            if expected_names is not None:
                found = {p.name for p in (*group_paths, *stem_paths, meta_path)}
                expected = set(expected_names)
                if found != expected:
                    missing = sorted(expected - found)
                    extra = sorted(found - expected)
                    raise FileNotFoundError(
                        "Coptic analyzer shard set does not match the manifest: "
                        f"missing={missing} extra={extra}"
                    )
        group_lex: dict[str, list[tuple[tuple[MorphemeSpec, ...], float]]] = {}
        for p in group_paths:
            for k, cands in json.loads(p.read_text(encoding="utf-8")).items():
                group_lex[k] = [
                    (tuple((m[0], m[1], m[2]) for m in sig), float(lp))
                    for sig, lp in cands
                ]
        stem_lex: dict[str, list[tuple[str, str, float]]] = {}
        for p in stem_paths:
            for k, cands in json.loads(p.read_text(encoding="utf-8")).items():
                stem_lex[k] = [(c[0], c[1], float(c[2])) for c in cands]
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        ud_parser = CopticDependencyParser.load_shards(out_dir)
        return cls(
            _TrainedCopticTables(
                group_lex=group_lex,
                stem_lex=stem_lex,
                proclitic_lex={
                    k: [(c[0], c[1], c[2], float(c[3])) for c in cands]
                    for k, cands in data["proclitic_lex"].items()
                },
                suffix_lex={
                    k: [(c[0], c[1], c[2], float(c[3])) for c in cands]
                    for k, cands in data["suffix_lex"].items()
                },
                intra_bigram={(p1, p2): float(v) for p1, p2, v in data["intra_bigram"]},
                unigram_pos={k: float(v) for k, v in data["unigram_pos"].items()},
                bigram_pos={(p1, p2): float(v) for p1, p2, v in data["bigram_pos"]},
                trigram_pos={
                    (p0, p1, p2): float(v) for p0, p1, p2, v in data["trigram_pos"]
                },
                morph_pos_logp={
                    (n, pos): float(v) for n, pos, v in data["morph_pos_logp"]
                },
            ),
            ud_parser=ud_parser,
            v6_disambig=bool(data.get("v6_disambig", False)),
        )

    def _intra(self, p1: str, p2: str) -> float:
        return self._tables.intra_bigram.get((p1, p2), -6.0)

    def _stem_hits(self, seg: str) -> list[tuple[str, str, float]]:
        hits = self._tables.stem_lex.get(seg)
        if hits:
            return hits
        # Standard Sahidic diphthong variants (`ⲟⲓ`/`ⲩⲓ`/`ⲁⲉⲓ` <-> `ⲟⲉⲓ`/`ⲩⲉⲓ`/`ⲁⲓ`)
        if len(seg) >= 4:
            for src_s, dst_s in (("ⲟⲓ", "ⲟⲉⲓ"), ("ⲩⲓ", "ⲩⲉⲓ"), ("ⲁⲉⲓ", "ⲁⲓ")):
                if src_s in seg:
                    alt_v = self._tables.stem_lex.get(seg.replace(src_s, dst_s))
                    if alt_v:
                        return [(lemma, pos, sc - 0.35) for lemma, pos, sc in alt_v]
        if len(seg) >= 5:
            simplified = _GEMINATE_RE.sub(r"\1", seg)
            if simplified != seg:
                alt = self._tables.stem_lex.get(simplified)
                if alt:
                    return [(lemma, pos, sc - 0.5) for lemma, pos, sc in alt]
        return []

    def _terminal_candidates(
        self,
        rest: str,
        prev_pos: str,
        start_idx: int,
        doc_bare_stems: set[str],
    ) -> list[tuple[tuple[MorphemeSpec, ...], float]]:
        """Score stem/suffix completions from ``rest`` (char offset ``start_idx``)."""
        ends: list[tuple[tuple[MorphemeSpec, ...], float]] = []

        # 1. Exact stem (or orthographic/geminate-relaxed stem)
        exact_hits = self._stem_hits(rest)
        if self._v6_disambig:
            iter_hits = list(exact_hits[:4])
            seen_hit_keys = {(lem, pos) for lem, pos, _ in iter_hits}
            for lem, pos, stem_lp in exact_hits[4:]:
                if pos == "NUM" and (lem, pos) not in seen_hit_keys:
                    iter_hits.append((lem, pos, stem_lp))
                    seen_hit_keys.add((lem, pos))
            has_ppers_shadow = any(p == "PPERS" for _, p, _ in exact_hits)
        else:
            iter_hits = exact_hits[:3]
            has_ppers_shadow = False
        for lemma, pos, stem_lp in iter_hits:
            # After PPERS (e.g. `ⲁ ϥ ϯ`), `ϯ` is verb "give", never PDEM/PPERS.
            if prev_pos == "PPERS" and rest == "ϯ" and pos in {"PPERS", "PDEM"}:
                continue
            # Inside a bound group, a transitive verb (`V`) or `EXIST + PPERO`
            # takes a nominal complement, never a trailing subject `PPERS`.
            if prev_pos == "V" and pos == "PPERS":
                continue
            if self._v6_disambig and prev_pos in {"PREP", "ART"} and pos == "PPERS":
                continue
            eff_stem_lp = stem_lp
            if self._v6_disambig and pos == "NUM" and has_ppers_shadow:
                if prev_pos in {"PREP", "ART"}:
                    eff_stem_lp = max(eff_stem_lp, -1.5)
                elif prev_pos == "<g>":
                    eff_stem_lp = max(eff_stem_lp, -2.5)
            tr_in = (
                -0.3
                if (prev_pos == "PPERO" and pos in {"N", "ART", "NPROP", "NUM"})
                else self._intra(prev_pos, pos)
            )
            # Possessive articles (`PPOS`, e.g. `ⲛⲉⲩ`, `ⲡⲉⲧⲛ`) take nouns;
            # before verbs (`ⲛⲛⲉⲩⲕⲣⲓⲛⲉ`, `ⲡⲉⲧⲛⲥⲟⲟⲩⲛ`) prefer `ANEGOPT+PPERS`
            # or `ART+CREL+PPERS`.
            if prev_pos == "PPOS" and pos in {"V", "VSTAT"}:
                tr_in -= 2.8
            sc = eff_stem_lp + tr_in + self._intra(pos, "</g>")
            ends.append((((rest, lemma, pos),), sc))

        # Penalize splitting an intact >=3-char known stem into `stem + 1-char suffix`
        # (prevents shredding `ϫⲱⲕ` -> `ϫⲱ + ⲕ`).
        intact_known_stem = len(rest) >= 3 and any(
            pos in {"N", "NPROP", "V", "VSTAT", "VIMP", "ADV", "NUM"}
            for _, pos, _ in exact_hits
        )

        # 2. Stem + pronominal suffix (suffix_lex at end)
        max_s = min(self._max_suffix_len, len(rest) - 2)
        for k in range(max_s, 0, -1):
            suf = rest[-k:]
            stem = rest[:-k]
            suf_hits = self._tables.suffix_lex.get(suf)
            if not suf_hits:
                continue
            split_pen = -0.85 if (intact_known_stem and k == 1) else 0.0
            for s_norm, s_lemma, s_pos, s_lp in suf_hits:
                end_tr = self._intra(s_pos, "</g>")
                for lemma, pos, stem_lp in self._stem_hits(stem)[:2]:
                    if pos in {
                        "V",
                        "PREP",
                        "N",
                        "PDEM",
                        "PPOS",
                        "IMOD",
                        "NUM",
                        "EXIST",
                    }:
                        ppos_v_pen = (
                            -2.8 if (prev_pos == "PPOS" and pos == "V") else 0.0
                        )
                        sc = (
                            stem_lp
                            + s_lp
                            + split_pen
                            + ppos_v_pen
                            + self._intra(prev_pos, pos)
                            + self._intra(pos, s_pos)
                            + end_tr
                        )
                        ends.append(
                            (((stem, lemma, pos), (s_norm, s_lemma, s_pos)), sc)
                        )
                # Direct prepositional/modal/existential base from proclitic_lex
                for p_n, p_lem, p_pos, p_lp in self._tables.proclitic_lex.get(stem, ()):
                    if p_pos in {"PREP", "IMOD", "PPOS", "EXIST"}:
                        sc = (
                            p_lp
                            + s_lp
                            + split_pen
                            + self._intra(prev_pos, p_pos)
                            + self._intra(p_pos, s_pos)
                            + end_tr
                            - 0.2
                        )
                        ends.append(
                            (((p_n, p_lem, p_pos), (s_norm, s_lemma, s_pos)), sc)
                        )

        # 3. Crasis ⲑ->ⲧ+ϩ, ⲫ->ⲡ+ϩ
        for (a_n, a_l, a_p), uncrased, c_cost in _apply_crasis_sandhi(rest):
            for lemma, pos, stem_lp in self._stem_hits(uncrased)[:2]:
                sc = (
                    -c_cost
                    + stem_lp
                    + self._intra(prev_pos, a_p)
                    + self._intra(a_p, pos)
                    + self._intra(pos, "</g>")
                )
                ends.append((((a_n, a_l, a_p), (uncrased, lemma, pos)), sc))

        # 4. Ordinal ⲙⲉϩ + known NUM or light verb ⲣ + known content/Greek-loan stem
        if rest.startswith("ⲙⲉϩ") and len(rest) >= 5:
            inner = rest[3:]
            if any(p == "NUM" for _, p, _ in self._stem_hits(inner)):
                sc = -1.1 + self._intra(prev_pos, "NUM") + self._intra("NUM", "</g>")
                ends.append((((rest, rest, "NUM"),), sc))
        if (
            rest.startswith("ⲣ")
            or (self._v6_disambig and rest.startswith("ϯ") and not exact_hits)
        ) and len(rest) >= 4:
            inner = rest[1:]
            inner_hits = self._stem_hits(inner)
            if rest.startswith("ϯ"):
                allow_lv = any(p in {"N", "NPROP", "V"} for _, p, _ in inner_hits)
            else:
                has_content_inner = any(
                    p in {"N", "NPROP", "V", "VSTAT", "ADV"} for _, p, _ in inner_hits
                )
                allow_lv = has_content_inner or (
                    len(inner) >= 4
                    and any(inner.endswith(e) for e in _GREEK_LOAN_ENDINGS)
                )
            if allow_lv:
                sc = -1.2 + self._intra(prev_pos, "V") + self._intra("V", "</g>")
                ends.append((((rest, rest, "V"),), sc))

        # 5. Chapter-verified bare proper noun (never self-match at i==0!)
        if rest in doc_bare_stems and (start_idx > 0 or prev_pos == "<g>"):
            guess_p = (
                "N" if any(rest.endswith(e) for e in _GREEK_LOAN_ENDINGS) else "NPROP"
            )
            sc = (
                (-0.9 if start_idx > 0 else -1.8)
                + self._intra(prev_pos, guess_p)
                + self._intra(guess_p, "</g>")
            )
            ends.append((((rest, rest, guess_p),), sc))

        # 6. Length-proportional OOV fallback so multi-char proclitics strip cleanly
        if len(rest) >= 3 or start_idx == 0:
            guess_pos = (
                "N"
                if any(rest.endswith(e) for e in _GREEK_LOAN_ENDINGS)
                else "V"
                if prev_pos in {"PPERS", "FUT", "ACAUS", "ACONJ", "APST", "ACOND_PPERS"}
                else "NPROP"
            )
            # Strongly discourage stripping short/spurious proclitics off an
            # unattested OOV word (prevents shredding e.g. ⲛⲓⲕⲟⲇⲏⲙⲟⲥ -> ⲛ+ⲓ+ⲕ+ⲟⲇⲏⲙⲟⲥ).
            single_char_pen = (
                4.2
                if (0 < start_idx <= 2 and prev_pos != "<g>")
                else 2.2
                if (
                    start_idx >= 3
                    and prev_pos not in {"PREP", "ART", "PPOS", "VBD", "NEG", "FUT"}
                )
                else 0.0
            )
            oov_sc = (
                -2.8
                - 1.6 * len(rest)
                - single_char_pen
                + self._intra(prev_pos, guess_pos)
                + self._intra(guess_pos, "</g>")
            )
            ends.append((((rest, rest, guess_pos),), oov_sc))

        return ends

    def _lattice_candidates(
        self,
        norm_group: str,
        *,
        doc_bare_stems: set[str],
    ) -> list[tuple[tuple[MorphemeSpec, ...], float]]:
        """Intra-group character-lattice DP over Sahidic proclitics, stems, suffixes."""
        L = len(norm_group)
        if L == 0:
            return []

        # beam per char offset i: (pos_tag) -> top-K paths (score, spec_tuple)
        states: list[dict[str, list[tuple[float, tuple[MorphemeSpec, ...]]]]] = [
            defaultdict(list) for _ in range(L + 1)
        ]
        states[0]["<g>"] = [(0.0, ())]
        completed: dict[tuple[MorphemeSpec, ...], float] = {}

        for i in range(L):
            bucket = states[i]
            if not bucket:
                continue
            rest = norm_group[i:]
            for prev_pos, paths in bucket.items():
                # Keep top 4 partial paths per (i, prev_pos)
                paths_sorted = sorted(paths, key=lambda x: -x[0])[:4]

                # Terminal arcs i -> L
                ends = self._terminal_candidates(rest, prev_pos, i, doc_bare_stems)
                for p_score, p_seq in paths_sorted:
                    if len(p_seq) >= 7:
                        continue
                    for end_seq, end_sc in ends:
                        full = p_seq + end_seq
                        tot = p_score + end_sc
                        if self._v6_disambig and full:
                            if (
                                len(full) >= 3
                                and full[0][2] == "ANEGOPT"
                                and full[1][2] == "PPERS"
                                and full[2][2] in {"N", "NPROP"}
                                and not any(p in _VERBAL_PRED_POS for _, _, p in full)
                            ):
                                continue
                            if (
                                full[0][0] == "ⲛⲛ"
                                and full[0][2] == "ANEGOPT"
                                and (
                                    len(full) < 2
                                    or full[1][2] != "PPERS"
                                    or full[-1][0] not in self._tables.stem_lex
                                )
                            ):
                                tot -= 3.5
                        prior = completed.get(full)
                        if prior is None or tot > prior:
                            completed[full] = tot

                # Non-final proclitic transitions i -> j (0 < i < L - 1)
                max_k = min(self._max_proclitic_len, L - i - 1)
                for k in range(max_k, 0, -1):
                    piece = norm_group[i : i + k]
                    proc_hits = self._tables.proclitic_lex.get(piece)
                    if not proc_hits:
                        continue
                    nxt = norm_group[i + k :]
                    for p_norm, p_lemma, p_pos, p_lp in proc_hits:
                        if p_norm == "ⲙ" and (
                            not nxt.startswith(("ⲡ", "ⲫ", "ⲙ", "ⲃ", "ⲯ"))
                            or nxt.startswith("ⲙⲛ")
                        ):
                            continue
                        if piece in {"ϩⲙ", "ⲁϫⲙ"} and not nxt.startswith(
                            ("ⲡ", "ⲫ", "ⲙ")
                        ):
                            continue
                        if piece == "ⲩ" and not (
                            i > 0 and norm_group[i - 1] in {"ⲉ", "ⲁ", "ⲏ"}
                        ):
                            continue
                        if piece == "ⲅ" and prev_pos not in {
                            "CONJ",
                            "CREL",
                            "CCIRC",
                            "ACONJ",
                            "NEG",
                            "ANEGPST",
                            "ANEGAOR",
                            "ANEGOPT",
                        }:
                            continue
                        if p_pos == "PPERS" and prev_pos in {
                            "ART",
                            "PPOS",
                            "PDEM",
                            "PPERS",
                            "PREP",
                            "COP",
                        }:
                            continue
                        # Grammatically illegal Sahidic intra-group sequences:
                        # 1) `ⲙⲡⲉ` (ANEGPST) never precedes present `ϯ` (1sg PPERS);
                        # 2) `ⲙⲡ` (ANEGPST) + `ⲣ` is always negative imperative `ⲙⲡⲣ`;
                        # 3) `PPERS` never precedes `ϯ` as PDEM (`ⲁ ϥ ϯ` = verb "give");
                        # 4) Circumstantial `ⲉ` never precedes conjunctive `ACONJ`
                        #    (`ⲉⲛⲅ`/`ⲉⲛϥ`/`ⲉⲛⲧⲉⲧⲛ` = `CCIRC + NEG + PPERS`);
                        # 5) `PREP`/`ART` never precedes `CPRET` (`ⲛⲛⲉⲩ`=`ANEGOPT`);
                        # 6) Consecutive `ART` (`ⲛⲉ+ⲧ`) are illegal (`ⲛⲉⲧ`=`ART+CREL`);
                        # 7) After `CREL`, `ⲛ` is `PPERS` ("we") or `NEG`, never `PREP`.
                        if prev_pos == "ANEGPST" and piece == "ϯ":
                            continue
                        if piece == "ⲙⲡ" and p_pos == "ANEGPST" and nxt.startswith("ⲣ"):
                            continue
                        if prev_pos == "PPERS" and piece == "ϯ" and p_pos == "PDEM":
                            continue
                        if p_pos == "ACONJ" and prev_pos in {"CCIRC", "PREP"}:
                            continue
                        if p_pos == "CPRET" and prev_pos in {"PREP", "ART"}:
                            continue
                        if p_pos == "ART" and prev_pos == "ART":
                            continue
                        if prev_pos == "CREL" and piece == "ⲛ" and p_pos == "PREP":
                            continue
                        tr = self._intra(prev_pos, p_pos)
                        for p_score, p_seq in paths_sorted:
                            if len(p_seq) >= 6:
                                continue
                            sc = p_score + p_lp + tr
                            states[i + k][p_pos].append(
                                (sc, (*p_seq, (p_norm, p_lemma, p_pos)))
                            )

                # Possessive existential `ⲙⲙⲛⲧ`/`ⲙⲛⲧ`/`ⲟⲩⲛⲧ` + pronominal subject
                # + bound nominal object (`ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ` -> `ⲙⲙⲛⲧ + ⲟⲩ + ⲛⲟⲩⲛⲉ`).
                if prev_pos == "EXIST":
                    max_sk = min(self._max_suffix_len, L - i - 2)
                    for sk in range(max_sk, 0, -1):
                        s_piece = norm_group[i : i + sk]
                        s_hits = self._tables.suffix_lex.get(s_piece)
                        if not s_hits:
                            continue
                        for s_norm, s_lem, s_pos, s_lp in s_hits[:1]:
                            tr_s = max(self._intra(prev_pos, s_pos), -0.3)
                            for p_score, p_seq in paths_sorted:
                                if len(p_seq) >= 5:
                                    continue
                                states[i + sk][s_pos].append(
                                    (
                                        p_score + s_lp + tr_s + 0.85,
                                        (*p_seq, (s_norm, s_lem, s_pos)),
                                    )
                                )

                # Standard Sahidic haplologies:
                # 1) `ⲧⲉⲧⲛⲁ` = `ⲧⲉⲧⲛ` (PPERS) + `ⲛⲁ` (FUT)
                # 2) `ⲡⲉϯ` = `ⲡ` (ART) + `ⲉⲧ` (CREL) + `ⲓ` (PPERS) (e.g. `ⲙⲡⲉϯϫⲱ`)
                if (
                    rest.startswith("ⲧⲉⲧⲛⲁ")
                    and len(rest) >= 7
                    and prev_pos in {"<g>", "CCIRC", "CREL", "CFOC", "CONJ"}
                ):
                    tr_p = self._intra(prev_pos, "PPERS") + self._intra("PPERS", "FUT")
                    for p_score, p_seq in paths_sorted:
                        if len(p_seq) >= 5:
                            continue
                        states[i + 5]["FUT"].append(
                            (
                                p_score - 0.55 + tr_p,
                                (
                                    *p_seq,
                                    ("ⲧⲉⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERS"),
                                    ("ⲛⲁ", "ⲛⲁ", "FUT"),
                                ),
                            )
                        )
                if (
                    rest.startswith("ⲡⲉϯ")
                    and len(rest) >= 5
                    and prev_pos in {"<g>", "PREP", "CONJ"}
                ):
                    tr_p = (
                        self._intra(prev_pos, "ART")
                        + self._intra("ART", "CREL")
                        + self._intra("CREL", "PPERS")
                    )
                    for p_score, p_seq in paths_sorted:
                        if len(p_seq) >= 4:
                            continue
                        states[i + 3]["PPERS"].append(
                            (
                                p_score - 0.45 + tr_p,
                                (
                                    *p_seq,
                                    ("ⲡ", "ⲡ", "ART"),
                                    ("ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL"),
                                    ("ⲓ", "ⲁⲛⲟⲕ", "PPERS"),
                                ),
                            )
                        )

                # Construct transitive verb + bound object inside a single group
                # (e.g. `ⲉϣⲁⲩⲥⲟⲩⲛⲡϣⲏⲛ`, `ϣⲁⲥⲣⲟⲩⲛⲟϭ` = ... + ⲣ + ⲟⲩ + ⲛⲟϭ)
                if prev_pos in {
                    "<g>",
                    "PPERS",
                    "FUT",
                    "APST",
                    "AAOR",
                    "ACOND_PPERS",
                    "ACONJ",
                    "NEG",
                    "ACAUS",
                    "CCIRC",
                    "CREL",
                    "CFOC",
                }:
                    max_vk = min(8, L - i - 2)
                    for vk in range(max_vk, 0, -1):
                        v_piece = norm_group[i : i + vk]
                        if vk == 1 and v_piece not in {"ⲣ", "ϯ"}:
                            continue
                        v_hits = self._tables.stem_lex.get(v_piece)
                        if not v_hits:
                            continue
                        for v_lem, v_pos, v_lp in v_hits[:2]:
                            if v_pos != "V" or v_lp < 0.15:
                                continue
                            tr_v = self._intra(prev_pos, "V")
                            for p_score, p_seq in paths_sorted:
                                if len(p_seq) >= 5:
                                    continue
                                states[i + vk]["V"].append(
                                    (
                                        p_score + v_lp - 0.55 + tr_v,
                                        (*p_seq, (v_piece, v_lem, "V")),
                                    )
                                )

        ranked = sorted(completed.items(), key=lambda x: (-x[1], x[0]))
        top = ranked[:8]
        if self._v6_disambig and not any(
            any(p == "NUM" for _, _, p in sig) for sig, _ in top
        ):
            for cand in ranked[8:]:
                if any(p == "NUM" for _, _, p in cand[0]):
                    top = [*top[:7], cand] if len(top) >= 8 else [*top, cand]
                    break
        return top

    def _candidates_for_group(
        self,
        raw_group: str,
        *,
        doc_bare_stems: set[str],
    ) -> list[tuple[tuple[MorphemeSpec, ...], float]]:
        _left, core, _right = _strip_edge_punct(raw_group)
        if not core:
            return [(((raw_group, raw_group, "PUNCT"),), 0.0)]
        norm = _expand_horner_staurograms(normalize_coptic(core))
        if not norm:
            return [(((raw_group, raw_group, "PUNCT"),), 0.0)]

        if (
            "\u0305" in raw_group or norm in {"ⲓⲥ", "ⲭⲥ", "ⲡⲛⲁ", "ⲓⲏⲗ", "ⲓⲗⲏⲙ"}
        ) and norm in _NOMINA_SACRA:
            return [(tuple(_NOMINA_SACRA[norm]), 0.0)]

        seen = self._tables.group_lex.get(norm)
        # Sahidic diphthong spelling variants for attested bound groups
        # (e.g. Horner `ⲛⲉⲩⲓⲟⲧⲉ` -> `ⲛⲉⲩⲉⲓⲟⲧⲉ`, `ⲛⲁⲉⲓ` -> `ⲛⲁⲓ` alongside `ⲛⲁ + ⲉⲓ`).
        alt_seen: list[tuple[tuple[MorphemeSpec, ...], float]] = []
        for src_s, dst_s in (("ⲩⲓ", "ⲩⲉⲓ"), ("ⲟⲓ", "ⲟⲉⲓ"), ("ⲁⲉⲓ", "ⲁⲓ")):
            if src_s in norm:
                v_hit = self._tables.group_lex.get(norm.replace(src_s, dst_s))
                if v_hit:
                    alt_seen.extend((sig, lp - 0.25) for sig, lp in v_hit)
        lat = self._lattice_candidates(norm, doc_bare_stems=doc_bare_stems)
        has_exact_content_stem = any(
            pos in {"N", "NPROP", "V", "VSTAT", "VIMP", "ADV", "NUM"}
            for _, pos, _ in self._stem_hits(norm)
        )
        merged: dict[tuple[MorphemeSpec, ...], float] = {}
        if seen:
            has_seen_prep_art = any(
                len(s) >= 2 and s[0][2] == "PREP" and s[1][2] in {"ART", "PPOS"}
                for s, _ in seen
            )
            for sig, lp in seen:
                if (
                    self._v6_disambig
                    and sig
                    and sig[0][2] == "ANEGOPT"
                    and not any(p in _VERBAL_PRED_POS for _, _, p in sig)
                ):
                    if (
                        len(sig) >= 3
                        and sig[1][2] in {"PPERS", "ART"}
                        and sig[2][2] in {"N", "NPROP"}
                        and sig[-1][2] != "PPERO"
                    ):
                        continue
                    merged[sig] = lp + (2.2 if has_seen_prep_art else 1.2)
                else:
                    merged[sig] = lp + 2.2
        for sig, lp in alt_seen:
            cand_sc = lp + 2.15
            prev = merged.get(sig)
            if prev is None or cand_sc > prev:
                merged[sig] = cand_sc
        # Horner demonstrative `ⲛⲁⲉⲓ` = `ⲛⲁⲓ` ("these") when no subject precedes `ⲛⲁ`.
        if norm == "ⲛⲁⲉⲓ":
            pdem_sig: tuple[MorphemeSpec, ...] = (("ⲛⲁⲓ", "ⲡⲁⲓ", "PDEM"),)
            merged[pdem_sig] = max(merged.get(pdem_sig, -9.0), 2.15)
        for sig, lp in lat:
            adj_lp = lp
            # Penalize pure-proclitic chains (no content stem at all) when the
            # whole group is already a known content stem (e.g. `ϩⲁⲙⲏⲛ` vs `ϩⲁ+ⲙⲏ+ⲛ`).
            if (
                has_exact_content_stem
                and len(sig) >= 3
                and all(p in _CLOSED_PROCLITIC_POS for _, _, p in sig)
            ):
                adj_lp -= 2.5
            prev = merged.get(sig)
            if prev is None or adj_lp > prev:
                merged[sig] = adj_lp
        ranked_m = sorted(merged.items(), key=lambda item: -item[1])
        top_m = ranked_m[:8]
        if self._v6_disambig:
            if not any(any(p == "NUM" for _, _, p in sig) for sig, _ in top_m):
                for cand in ranked_m[8:]:
                    if any(p == "NUM" for _, _, p in cand[0]):
                        top_m = (
                            [*top_m[:7], cand] if len(top_m) >= 8 else [*top_m, cand]
                        )
                        break
            if any(sig and sig[0][2] == "ANEGOPT" for sig, _ in top_m) and not any(
                len(sig) >= 2 and sig[0][2] == "PREP" and sig[1][2] in {"ART", "PPOS"}
                for sig, _ in top_m
            ):
                for cand in ranked_m[8:]:
                    csig = cand[0]
                    if (
                        len(csig) >= 2
                        and csig[0][2] == "PREP"
                        and csig[1][2] in {"ART", "PPOS"}
                    ):
                        top_m = (
                            [*top_m[:7], cand] if len(top_m) >= 8 else [*top_m, cand]
                        )
                        break
        return top_m

    def _collect_bare_doc_stems(self, all_raw_groups: Iterable[str]) -> set[str]:
        """Identify genuine bare OOV proper nouns verified by p + stem pairs."""
        norms: set[str] = set()
        for raw_grp in all_raw_groups:
            _l, core, _r = _strip_edge_punct(raw_grp)
            norm = normalize_coptic(core)
            if norm:
                norms.add(norm)

        verified: set[str] = set()
        for cand in norms:
            if (
                len(cand) < 3
                or cand in self._tables.group_lex
                or cand in self._tables.stem_lex
            ):
                continue
            # Check if cand also appears prefixed by an observed proclitic
            for full in norms:
                if full == cand or not full.endswith(cand):
                    continue
                prefix = full[: -len(cand)]
                if prefix in self._tables.proclitic_lex:
                    verified.add(cand)
                    break
        return verified

    def _transition_score(self, p0: str, p1: str, p2: str) -> float:
        tri = self._tables.trigram_pos.get((p0, p1, p2))
        if tri is not None:
            return tri
        bi = self._tables.bigram_pos.get((p1, p2))
        if bi is not None:
            return bi - 0.5
        return self._tables.unigram_pos.get(p2, -6.5) - 1.2

    def analyze_groups(
        self,
        raw_groups: Iterable[str],
        *,
        unit_id: str = "coptic.0",
        source_id: str = "copsahhorner",
        doc_bare_stems: set[str] | None = None,
    ) -> list[CopticMorpheme]:
        """Segment and POS-tag a sequence of Coptic bound groups via Viterbi."""
        raw_list = list(raw_groups)
        bare_stems = (
            doc_bare_stems
            if doc_bare_stems is not None
            else self._collect_bare_doc_stems(raw_list)
        )
        groups_with_cands: list[
            tuple[int, str, list[tuple[tuple[MorphemeSpec, ...], float]]]
        ] = []
        for g_idx, raw_grp in enumerate(raw_list):
            left, core, right = _strip_edge_punct(raw_grp)
            if left:
                groups_with_cands.append(
                    (g_idx, left, [(((left, left, "PUNCT"),), 0.0)])
                )
            if core:
                groups_with_cands.append(
                    (
                        g_idx,
                        core,
                        self._candidates_for_group(raw_grp, doc_bare_stems=bare_stems),
                    )
                )
            if right:
                groups_with_cands.append(
                    (g_idx, right, [(((right, right, "PUNCT"),), 0.0)])
                )

        if not groups_with_cands:
            return []

        n_groups = len(groups_with_cands)
        has_following_bare_verb = [False] * n_groups
        has_following_verb_any = [False] * n_groups
        has_neighbor_num = [False] * n_groups
        next_is_prep_n_noun = [False] * n_groups
        is_clause_final_or_break = [False] * n_groups

        if self._v6_disambig:
            is_punct = [
                all(len(s) == 1 and s[0][2] == "PUNCT" for s, _ in cands)
                for _, _, cands in groups_with_cands
            ]
            is_conj = [
                bool(cands and cands[0][0] and cands[0][0][0][2] == "CONJ")
                for _, _, cands in groups_with_cands
            ]
            can_be_bare_verb = [
                any(bool(s) and s[0][2] in _VERBAL_PRED_POS for s, _ in cands[:4])
                for _, _, cands in groups_with_cands
            ]
            can_be_verb_or_pred = [
                any(
                    any(p in _VERBAL_PRED_POS or p == "FUT" for _, _, p in s)
                    for s, _ in cands[:4]
                )
                for _, _, cands in groups_with_cands
            ]
            starts_finite_clause = [
                bool(cands)
                and all(
                    bool(s)
                    and (
                        s[0][2] in _FINITE_CLAUSE_OPEN_POS
                        or (
                            s[0][2] == "PPERS"
                            and any(p in {"FUT", "V", "VSTAT"} for _, _, p in s[1:])
                        )
                    )
                    for s, _ in cands[:2]
                )
                for _, _, cands in groups_with_cands
            ]
            is_strong_num = [
                any(any(p == "NUM" for _, _, p in s) for s, _ in cands[:2])
                for _, _, cands in groups_with_cands
            ]
            for k in range(n_groups):
                for j in range(k + 1, min(n_groups, k + 4)):
                    if is_punct[j] or is_conj[j]:
                        break
                    if can_be_bare_verb[j]:
                        has_following_bare_verb[k] = True
                        break
                    if starts_finite_clause[j]:
                        break
                for j in range(k + 1, min(n_groups, k + 4)):
                    if is_punct[j] or is_conj[j]:
                        break
                    if can_be_verb_or_pred[j]:
                        has_following_verb_any[k] = True
                        break
                for j in range(max(0, k - 3), min(n_groups, k + 4)):
                    if j != k and is_strong_num[j]:
                        has_neighbor_num[k] = True
                        break
                if k + 1 < n_groups:
                    nxt_cands = groups_with_cands[k + 1][2][:3]
                    if any(
                        len(s) >= 2
                        and s[0][1] == "ⲛ"
                        and s[0][2] == "PREP"
                        and s[1][2] in {"N", "NPROP"}
                        for s, _ in nxt_cands
                    ):
                        next_is_prep_n_noun[k] = True
                    elif (
                        k + 2 < n_groups
                        and any(
                            len(s) == 1 and s[0][1] == "ⲛ" and s[0][2] == "PREP"
                            for s, _ in nxt_cands
                        )
                        and any(
                            bool(s) and s[0][2] in {"N", "NPROP"}
                            for s, _ in groups_with_cands[k + 2][2][:3]
                        )
                    ):
                        next_is_prep_n_noun[k] = True
                is_clause_final_or_break[k] = (
                    k + 1 >= n_groups
                    or is_punct[k + 1]
                    or is_conj[k + 1]
                    or next_is_prep_n_noun[k]
                )

        State = tuple[str, str]
        beams: dict[State, tuple[float, list[tuple[int, str, MorphemeSpec]]]] = {
            ("<s>", "<s>"): (0.0, [])
        }
        for step_k, (g_idx, orig_slice, cands) in enumerate(groups_with_cands):
            next_beams: dict[
                State, tuple[float, list[tuple[int, str, MorphemeSpec]]]
            ] = {}
            for (p0, p1), (cur_score, hist) in beams.items():
                for sig, seg_score in cands:
                    sc = cur_score + seg_score
                    s0, s1 = p0, p1
                    # Sahidic `FUT` (`ⲛⲁ`) requires a preceding subject; cannot open
                    # a clause immediately after <s>/PUNCT/COP/CONJ.
                    if (
                        sig
                        and sig[0][2] == "FUT"
                        and s1 in {"<s>", "PUNCT", "COP", "CONJ"}
                    ):
                        sc -= 2.5
                    if self._v6_disambig and sig:
                        has_anegopt = any(p == "ANEGOPT" for _, _, p in sig)
                        if has_anegopt and not any(
                            p in _VERBAL_PRED_POS for _, _, p in sig
                        ):
                            follows_pp_chain = s1 == "PREP" or (
                                s1 == "ADV" and bool(hist) and hist[-1][2][1] == "ⲉⲃⲟⲗ"
                            )
                            if not has_following_bare_verb[step_k] or follows_pp_chain:
                                sc -= 3.0
                        if (
                            sig[-1][2] in {"PPERS", "AOPT_PPERS"}
                            and sig[-1][0] in {"ⲥⲉ", "ⲉⲥⲉ"}
                            and is_clause_final_or_break[step_k]
                            and not has_following_verb_any[step_k]
                        ):
                            sc -= 3.5
                        if any(p == "NUM" for _, _, p in sig):
                            recent_hist_num = any(
                                g_idx - m_g <= 3 and m_spec[2] == "NUM"
                                for m_g, _, m_spec in hist[-8:]
                            )
                            if (
                                has_neighbor_num[step_k]
                                or next_is_prep_n_noun[step_k]
                                or recent_hist_num
                            ):
                                sc += 3.5
                    ctx_sc = 0.0
                    for norm_m, _lemma_m, pos_m in sig:
                        if pos_m == "PUNCT":
                            ctx_sc += self._transition_score(s0, s1, "PUNCT")
                        else:
                            emit = self._tables.morph_pos_logp.get(
                                (norm_m, pos_m), -6.5
                            )
                            ctx_sc += self._transition_score(s0, s1, pos_m) + 0.4 * emit
                        s0, s1 = s1, pos_m
                    sc += 0.45 * (ctx_sc / max(len(sig), 1))
                    state = (s0, s1)
                    prev_best = next_beams.get(state)
                    if prev_best is None or sc > prev_best[0]:
                        extra = [
                            (g_idx, orig_slice if i == 0 else spec[0], spec)
                            for i, spec in enumerate(sig)
                        ]
                        next_beams[state] = (sc, hist + extra)
            ordered = sorted(
                next_beams.items(),
                key=lambda item: (-item[1][0], item[0]),
            )[:12]
            beams = dict(ordered)

        best_path: list[tuple[int, str, MorphemeSpec]] = []
        best_score = -1e18
        for (p0, p1), (sc, hist) in sorted(beams.items()):
            tot = sc + 0.25 * self._transition_score(p0, p1, "</s>")
            if tot > best_score:
                best_score = tot
                best_path = hist

        morphemes: list[CopticMorpheme] = []
        for seq, (g_idx, orig_val, (norm_val, lemma_val, pos_val)) in enumerate(
            best_path
        ):
            morphemes.append(
                CopticMorpheme(
                    id=token_id(source_id, unit_id, seq),
                    unit_id=unit_id,
                    seq=seq,
                    group_seq=g_idx,
                    orig=orig_val,
                    norm=norm_val,
                    lemma=lemma_val,
                    pos=pos_val,
                )
            )
        if self._ud_parser is not None and morphemes:
            self._ud_parser.annotate_in_place(morphemes)
        return morphemes

    def analyze_unit(
        self,
        unit: TextUnit,
        *,
        doc_bare_stems: set[str] | None = None,
    ) -> CopticUnit:
        """Analyze a raw ``TextUnit`` (e.g. CopSahHorner NT) into ``CopticUnit``."""
        raw_groups = [g for g in _SPACE_RE.split(unit.original_text.strip()) if g]
        morphemes = self.analyze_groups(
            raw_groups,
            unit_id=unit.unit_id,
            source_id=unit.source_id,
            doc_bare_stems=doc_bare_stems,
        )
        return CopticUnit(
            unit_id=unit.unit_id,
            source_id=unit.source_id,
            book=unit.book,
            chapter=unit.chapter,
            verse=unit.verse,
            kind=UnitKind(unit.kind),
            original_text=unit.original_text,
            normalized_text=" ".join(m.norm for m in morphemes),
            morphemes=morphemes,
        )

    def analyze_units(self, units: Iterable[TextUnit]) -> list[CopticUnit]:
        """Analyze related units (e.g. a book) sharing bare proper nouns."""
        unit_list = list(units)
        by_book: dict[str, list[TextUnit]] = defaultdict(list)
        for u in unit_list:
            by_book[u.book].append(u)
        results: dict[str, CopticUnit] = {}
        for bk_units in by_book.values():
            all_groups = [
                g
                for u in bk_units
                for g in _SPACE_RE.split(u.original_text.strip())
                if g
            ]
            bare_stems = self._collect_bare_doc_stems(all_groups)
            for u in bk_units:
                results[u.unit_id] = self.analyze_unit(u, doc_bare_stems=bare_stems)
        return [results[u.unit_id] for u in unit_list]
