# SPDX-License-Identifier: Apache-2.0
"""Zero-leakage Koine Greek morphological agreement critic.

Built strictly from zero-holdout MorphGNT-train + Swete analyzer/paradigm tables
already carried by ``NeuralKoineDecoder`` (zero Thomas or holdout material).
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures

# Complete Koine Greek definite article table: lowercase -> all (case, num, gen)
_ARTICLE_PARSES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "ὁ": (("N", "S", "M"),),
    "ἡ": (("N", "S", "F"),),
    "τό": (("N", "S", "N"), ("A", "S", "N")),
    "τοῦ": (("G", "S", "M"), ("G", "S", "N")),
    "τῆς": (("G", "S", "F"),),
    "τῷ": (("D", "S", "M"), ("D", "S", "N")),
    "τῇ": (("D", "S", "F"),),
    "τόν": (("A", "S", "M"),),
    "τήν": (("A", "S", "F"),),
    "οἱ": (("N", "P", "M"),),
    "αἱ": (("N", "P", "F"),),
    "τά": (("N", "P", "N"), ("A", "P", "N")),
    "τῶν": (("G", "P", "M"), ("G", "P", "F"), ("G", "P", "N")),
    "τοῖς": (("D", "P", "M"), ("D", "P", "N")),
    "ταῖς": (("D", "P", "F"),),
    "τούς": (("A", "P", "M"),),
    "τάς": (("A", "P", "F"),),
}


# Strictly single-case prepositions in Koine Greek (MorphGNT-invariant)
_STRICT_PREP_CASE: dict[str, str] = {
    "ἐκ": "G",
    "ἐξ": "G",
    "ἀπό": "G",
    "ἀπ’": "G",
    "ἀφ’": "G",
    "πρό": "G",
    "χωρίς": "G",
    "ἄνευ": "G",
    "ἀντί": "G",
    "εἰς": "A",
    "ἀνά": "A",
    "ἐν": "D",
    "σύν": "D",
}

# Indeclinable Greek numerals & biblical proper names never flagged for case/number
_INDECLINABLE: frozenset[str] = frozenset(
    {
        "δύο",
        "πέντε",
        "ἕξ",
        "ἑπτά",
        "ὀκτώ",
        "ἐννέα",
        "δέκα",
        "δώδεκα",
        "ἑκατόν",
        "Ἀδάμ",
        "Ἀβραάμ",
        "Ἰσραήλ",
        "Ἰερουσαλήμ",
        "Δαυίδ",
        "Μωϋσῆς",
        "Ἰσαάκ",
        "Ἰακώβ",
        "Ἰωσήφ",
        "Σαλώμη",
        "Θωμᾶς",
        "Μαριάμ",
        "Καπερναούμ",
        "Βηθλεέμ",
        "Ναζαρέθ",
        "Ναζαρέτ",
    }
)

# Common-gender (M or F) Koine nouns attested with both masculine and feminine articles
_COMMON_GENDER_LEMMAS: frozenset[str] = frozenset(
    {
        "βοῦς",
        "ἄνθρωπος",
        "παῖς",
        "θεός",
        "κύων",
        "λίθος",
        "στάμνος",
        "ὄνος",
        "λιμός",
        "βάτος",
        "ἔρημος",
        "παρθένος",
    }
)

# Nominative personal pronouns. Gender is unspecified, so only number is required.
_NOM_PERSONAL_PRONOUNS: dict[str, tuple[str, str | None]] = {
    "ἐγώ": ("S", None),
    "σύ": ("S", None),
    "ἡμεῖς": ("P", None),
    "ὑμεῖς": ("P", None),
}

# Clause boundary tokens that reset local subject-predicate tracking
_CLAUSE_BREAKS: frozenset[str] = frozenset(
    {
        "καί",
        "ἀλλά",
        "δέ",
        "ὅτι",
        "ἵνα",
        "ἐάν",
        "ὅταν",
        "εἰ",
        "ἤ",
        "οὐδέ",
        "οὔτε",
        "ὥστε",
        "ὅτε",
        "ὅπου",
        "ὅς",
        "ἥ",
        "ὅ",
        "οἵ",
        "αἵ",
        "ἅ",
    }
)


def _strip_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        .lower()
        .replace("ς", "σ")
    )


def _norm_accent(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word).replace("\u0300", "\u0301")
    return unicodedata.normalize("NFC", nfd)


@dataclass(frozen=True)
class AgreementViolation:
    """One concrete morphological agreement violation in a Greek token sequence."""

    kind: str  # "art_head" | "prep_case" | "homoios_case" | "pred_gender"
    index: int  # primary token index (e.g. article or prep or predicate)
    target_index: int  # dependent token index (e.g. head noun or predicate)
    detail: str


class KoineAgreementCritic:
    """Syncretism-aware Koine Greek morph agreement scorer."""

    def __init__(
        self,
        analyzer_inflector: GreekInflector,
        paradigm_inflector: GreekInflector,
    ) -> None:
        self._analyzer = analyzer_inflector
        self._paradigm = paradigm_inflector
        multi: dict[str, list[tuple[str, GreekMorphFeatures]]] = defaultdict(list)
        seen: dict[str, set[tuple[str, str]]] = defaultdict(set)

        def _add(key: str, lem: str, mf: GreekMorphFeatures) -> None:
            sig = mf.signature()
            if (lem, sig) not in seen[key]:
                seen[key].add((lem, sig))
                multi[key].append((lem, mf))

        for (lem, sig), surf in paradigm_inflector._paradigms.items():
            mf = GreekInflector.parse_signature(sig)
            s_norm = _norm_accent(surf)
            _add(s_norm, lem, mf)
            _add(s_norm.lower(), lem, mf)

        for surf, plist in analyzer_inflector._surface_analyses.items():
            s_norm = _norm_accent(surf)
            for lem, sig, _ in plist:
                mf = GreekInflector.parse_signature(sig)
                _add(s_norm, lem, mf)
                _add(s_norm.lower(), lem, mf)

        self._multi: dict[str, list[tuple[str, GreekMorphFeatures]]] = dict(multi)
        self._parse_cache: dict[str, tuple[tuple[str, GreekMorphFeatures], ...]] = {}

    def parses(self, word: str) -> tuple[tuple[str, GreekMorphFeatures], ...]:
        """Return all syncretic ``(lemma, GreekMorphFeatures)`` parses for ``word``."""
        hit = self._parse_cache.get(word)
        if hit is not None:
            return hit
        w_norm = _norm_accent(word)
        low = w_norm.lower()
        if low in _ARTICLE_PARSES:
            out = tuple(
                ("ὁ", GreekMorphFeatures(pos="RA", case=c, number=n, gender=g))
                for c, n, g in _ARTICLE_PARSES[low]
            )
            self._parse_cache[word] = out
            return out

        base = list(self._multi.get(w_norm) or self._multi.get(low) or [])
        if not base:
            for lem, mf, _ in self._analyzer.analyze_surface(w_norm):
                base.append((lem, mf))

        expanded: list[tuple[str, GreekMorphFeatures]] = list(base)
        seen = {(lem, mf.signature()) for lem, mf in base}

        def _push(lem: str, mf: GreekMorphFeatures) -> None:
            k = (lem, mf.signature())
            if k not in seen:
                seen.add(k)
                expanded.append((lem, mf))

        for lem, mf in base:
            # Neuter Nominative <-> Accusative syncretism across all declensions
            if mf.gender == "N" and mf.case in {"N", "A"}:
                other = "A" if mf.case == "N" else "N"
                _push(lem, mf.model_copy(update={"case": other}))
            # Common-gender nouns (e.g. βοῦς, στάμνος, παρθένος) allow M and F
            if lem in _COMMON_GENDER_LEMMAS and mf.gender in {"M", "F"}:
                _push(
                    lem,
                    mf.model_copy(update={"gender": "F" if mf.gender == "M" else "M"}),
                )
            # 1st-declension masculine nouns in -ης (μαθητής, προφήτης, ψευδοπροφήτης)
            # take -αις in Dative Plural (`τοῖς ψευδοπροφήταις`).
            if (
                mf.pos == "N-"
                and low.endswith(("αις", "αῖς"))
                and (lem.endswith(("ης", "ής")) or low.endswith(("ταις", "ταῖς")))
            ):
                _push(
                    lem,
                    mf.model_copy(update={"case": "D", "number": "P", "gender": "M"}),
                )
            # Unambiguous Koine 1st/2nd-declension iota-subscript dative singular
            if mf.pos in {"N-", "A-"} and low.endswith(("ᾳ", "ῃ", "ᾴ", "ῄ", "ᾷ", "ῇ")):
                _push(
                    lem,
                    mf.model_copy(update={"case": "D", "number": "S", "gender": "F"}),
                )
            elif mf.pos in {"N-", "A-"} and low.endswith(("ῳ", "ῴ", "ῷ")):
                _push(
                    lem,
                    mf.model_copy(update={"case": "D", "number": "S", "gender": "M"}),
                )
                _push(
                    lem,
                    mf.model_copy(update={"case": "D", "number": "S", "gender": "N"}),
                )
            # Feminine 1st-declension genitive singular in -ᾶς / -ῆς (e.g. πλευρᾶς)
            if (
                mf.pos in {"N-", "A-"}
                and mf.gender == "F"
                and low.endswith(("ᾶς", "ῆς", "άς", "ής"))
                and lem.endswith(("α", "ά", "η", "ή"))
            ):
                _push(
                    lem,
                    mf.model_copy(update={"case": "G", "number": "S", "gender": "F"}),
                )
            # 2-termination / masculine-neuter adjective -ον and -μενον participles
            # (ASN = NSN = ASM)
            if (
                (
                    (mf.pos == "A-" and lem.endswith(("ος", "ός")))
                    or (
                        mf.pos == "V-"
                        and mf.mood == "P"
                        and low.endswith(("μενον", "μένον"))
                    )
                )
                and low.endswith(("ον", "όν"))
                and mf.number == "S"
            ):
                for c2, g2 in (("A", "M"), ("N", "N"), ("A", "N")):
                    _push(
                        lem,
                        mf.model_copy(update={"case": c2, "number": "S", "gender": g2}),
                    )
            # Genitive plural -ων adjectives/participles take all 3 genders
            if (
                (mf.pos == "A-" or (mf.pos == "V-" and mf.mood == "P"))
                and mf.case == "G"
                and mf.number == "P"
                and low.endswith(("ων", "ῶν"))
            ):
                for g2 in ("M", "F", "N"):
                    _push(lem, mf.model_copy(update={"gender": g2}))
            # Dative/Genitive singular M/N adjectives & participles share -ου/-ῳ/-οις
            if (
                (mf.pos == "A-" or (mf.pos == "V-" and mf.mood == "P"))
                and mf.gender in {"M", "N"}
                and mf.case in {"G", "D"}
            ):
                _push(
                    lem,
                    mf.model_copy(update={"gender": "N" if mf.gender == "M" else "M"}),
                )

        # Contract present active participle NSM in circumflex -ῶν (e.g. ὁ βλασφημῶν)
        # when the underlying -έω / -άω verb lemma is attested in the known lexicon.
        if low.endswith("ῶν") and len(low) >= 5:
            bare_w = _strip_bare(low)
            stem_w = bare_w[:-2]
            for suf in ("εω", "αω"):
                v_entry = self._analyzer._known_lemmas.get(stem_w + suf)
                if v_entry is not None and v_entry[1] == "V-":
                    _push(
                        v_entry[0],
                        GreekMorphFeatures(
                            pos="V-",
                            tense="P",
                            voice="A",
                            mood="P",
                            case="N",
                            number="S",
                            gender="M",
                        ),
                    )
                    break

        res = tuple(expanded)
        self._parse_cache[word] = res
        return res

    @staticmethod
    def _cng_match(a: GreekMorphFeatures, b: GreekMorphFeatures) -> bool:
        if a.case != b.case or a.number != b.number:
            return False
        if a.gender and b.gender and a.gender != b.gender:
            return False
        return True

    def detect_violations(self, words: Sequence[str]) -> list[AgreementViolation]:
        """Detect high-precision morphological agreement violations in ``words``."""
        n = len(words)
        if n < 2:
            return []
        ps = [self.parses(w) for w in words]
        violations: list[AgreementViolation] = []

        for i in range(n - 1):
            w0, w1 = words[i], words[i + 1]
            p0, p1 = ps[i], ps[i + 1]
            low0 = _norm_accent(w0).lower()
            low1 = _norm_accent(w1).lower()

            # 1. Definite Article + Head Nominal/Adj/Participle
            if low0 in _ARTICLE_PARSES and w1 not in _INDECLINABLE:
                hd1 = [
                    (lem, m)
                    for lem, m in p1
                    if m.pos in {"N-", "A-"} or (m.pos == "V-" and m.mood == "P")
                ]
                non_hd1 = [
                    (lem, m)
                    for lem, m in p1
                    if m.pos not in {"N-", "A-"}
                    and not (m.pos == "V-" and m.mood == "P")
                ]
                if hd1 and not non_hd1:
                    ok = any(self._cng_match(r, h) for _, r in p0 for _, h in hd1)
                    # Allow elliptic `RA + Genitive NPROP` (`τῶν Χλόης`)
                    if (
                        not ok
                        and w1[0].isupper()
                        and any(h.case == "G" for _, h in hd1)
                    ):
                        ok = True
                    # Allow sandwiched attributive modifier/object when words[i+2]
                    # (e.g., head noun or ptcp in `ὁ φαῦλα πράσσων`) agrees with RA.
                    if not ok and i + 2 < n:
                        hd2 = [
                            m
                            for _, m in ps[i + 2]
                            if m.pos in {"N-", "A-"}
                            or (m.pos == "V-" and m.mood == "P")
                        ]
                        if any(self._cng_match(r, h2) for _, r in p0 for h2 in hd2):
                            ok = True
                    if not ok:
                        violations.append(
                            AgreementViolation(
                                kind="art_head",
                                index=i,
                                target_index=i + 1,
                                detail=f"{w0} {w1}",
                            )
                        )

            # 2. Strict Single-Case Preposition + Following Nominal / Article
            pr_lemmas = [
                lem for lem, m in p0 if m.pos == "P-" and lem in _STRICT_PREP_CASE
            ]
            if pr_lemmas and w1 not in _INDECLINABLE:
                req = _STRICT_PREP_CASE[pr_lemmas[0]]
                # Skip articular infinitive (`εἰς τό φαγεῖν`, `ἐν τῷ εἶναι`)
                is_art_inf = (
                    low1 in _ARTICLE_PARSES
                    and i + 2 < n
                    and any(m.pos == "V-" and m.mood == "N" for _, m in ps[i + 2])
                )
                if not is_art_inf:
                    # Only check when w1 is unambiguously case-bearing (not adv/conj).
                    case_parses = [m for _, m in p1 if m.case is not None]
                    non_case_parses = [
                        m for _, m in p1 if m.case is None and m.pos != "UNK"
                    ]
                    if case_parses and not non_case_parses:
                        if not any(m.case == req for m in case_parses):
                            violations.append(
                                AgreementViolation(
                                    kind="prep_case",
                                    index=i,
                                    target_index=i + 1,
                                    detail=f"{w0}({req}) {w1}",
                                )
                            )

            # 3. `ὅμοιος` + [ἐστίν]? + bare Nominative noun (governs Dative in Koine)
            if (
                any(lem == "ὅμοιος" and m.pos == "A-" for lem, m in p0)
                and w1 not in _INDECLINABLE
            ):
                n1 = [
                    m
                    for lem, m in p1
                    if m.pos == "N-"
                    and lem not in {"θεός", "κύριος", "Χριστός", "Ἰησοῦς"}
                ]
                non_n1 = [m for _, m in p1 if m.pos != "N-"]
                if n1 and not non_n1 and all(m.case == "N" for m in n1):
                    violations.append(
                        AgreementViolation(
                            kind="homoios_case",
                            index=i,
                            target_index=i + 1,
                            detail=f"{w0} {w1}",
                        )
                    )
                # Also catch `ὅμοιος + ἐστίν/ἐστί + bare Nom N-` (`ὁμοία ἐστίν γυνή`)
                elif (
                    i + 2 < n
                    and low1 in {"ἐστίν", "ἐστί"}
                    and words[i + 2] not in _INDECLINABLE
                ):
                    n2_c = [
                        m
                        for lem, m in ps[i + 2]
                        if m.pos == "N-"
                        and lem not in {"θεός", "κύριος", "Χριστός", "Ἰησοῦς"}
                    ]
                    non_n2_c = [m for _, m in ps[i + 2] if m.pos != "N-"]
                    if n2_c and not non_n2_c and all(m.case == "N" for m in n2_c):
                        violations.append(
                            AgreementViolation(
                                kind="homoios_case",
                                index=i,
                                target_index=i + 2,
                                detail=f"{w0} {w1} {words[i + 2]}",
                            )
                        )
                # Catch `ὅμοιος + Dat.Sg N- + Nom.Pl or Acc.Sg appositive N-`
                # (e.g., `ὁμοία ἀνθρώπῳ ἔμποροι`, `ὁμοία ἀνθρώπῳ ποιμένα`).
                elif (
                    i + 2 < n
                    and n1
                    and any(m.case == "D" and m.number == "S" for m in n1)
                    and words[i + 2] not in _INDECLINABLE
                ):
                    n2 = [m for _, m in ps[i + 2] if m.pos == "N-"]
                    non_n2 = [m for _, m in ps[i + 2] if m.pos != "N-"]
                    if (
                        n2
                        and not non_n2
                        and (
                            all(m.case == "N" and m.number == "P" for m in n2)
                            or all(m.case == "A" and m.number == "S" for m in n2)
                        )
                    ):
                        violations.append(
                            AgreementViolation(
                                kind="app_dative",
                                index=i + 1,
                                target_index=i + 2,
                                detail=f"{w1} {words[i + 2]}",
                            )
                        )

            # 3c. Predicate `μακάριος`/`ταλαίπωρος` + copula + NP subject
            # (e.g. `μακαρία ἐστίν ὁ ἄνθρωπος`, `ταλαίπωρος ἐστίν τό σῶμα`).
            # v5 also flags an anarthrous nominative subject
            # (`μακαρία ἐστίν μοναχός`). An oblique NP is not the subject.
            if (
                i + 2 < n
                and any(
                    lem in {"μακάριος", "ταλαίπωρος"} and m.pos == "A-" for lem, m in p0
                )
                and low1 in {"ἐστίν", "ἐστί", "εἰσίν", "εἰσί"}
            ):
                low2 = _norm_accent(words[i + 2]).lower()
                if low2 in {"ὁ", "ἡ", "τό", "οἱ", "αἱ", "τά"} and i + 3 < n:
                    ra_cng = _ARTICLE_PARSES[low2][0]
                    n3 = [
                        m
                        for _, m in ps[i + 3]
                        if m.pos == "N-"
                        and m.case == "N"
                        and m.number == ra_cng[1]
                        and m.gender == ra_cng[2]
                    ]
                    if n3 and not any(
                        m.pos == "A-"
                        and m.case == "N"
                        and m.number == ra_cng[1]
                        and m.gender == ra_cng[2]
                        for _, m in p0
                    ):
                        violations.append(
                            AgreementViolation(
                                kind="pred_gender",
                                index=i + 3,
                                target_index=i,
                                detail=f"{w0} .. {words[i + 2]} {words[i + 3]}",
                            )
                        )
                elif low2 not in _ARTICLE_PARSES and words[i + 2] not in _INDECLINABLE:
                    n2_nom = [
                        m
                        for _, m in ps[i + 2]
                        if m.pos == "N-" and m.case == "N" and m.number and m.gender
                    ]
                    non_n2 = [m for _, m in ps[i + 2] if m.pos != "N-"]
                    specs = {(m.number, m.gender) for m in n2_nom}
                    if (
                        n2_nom
                        and not non_n2
                        and specs
                        and not any(
                            m.pos == "A-"
                            and m.case == "N"
                            and (m.number, m.gender) in specs
                            for _, m in p0
                        )
                    ):
                        violations.append(
                            AgreementViolation(
                                kind="pred_gender",
                                index=i + 2,
                                target_index=i,
                                detail=f"{w0} .. {words[i + 2]}",
                            )
                        )

            # 3d. Direct numeral or post-nominal modifier agreement:
            # - `τρεῖς`/`τρία` + following noun (`τρεῖς ῥήματα` -> `τρία ῥήματα`)
            # - noun + following `εἷς`/`μία`/`ἕν` (`μαργαρίτην ἕν` -> `ἕνα`)
            # - noun + immediately following unambiguous post-nominal adj/ptcp
            #   (`περιτομή ἀληθινῆς`, `στάμνος μεστόν`, `πῦρ ἐξελθών`,
            #    `θησαυρόν ἀποκεκρυμμένη`).
            if low0 in {"τρεῖς", "τρία"} and w1 not in _INDECLINABLE:
                n1_t = [m for _, m in p1 if m.pos == "N-"]
                non_n1_t = [m for _, m in p1 if m.pos != "N-"]
                if (
                    n1_t
                    and not non_n1_t
                    and not any(self._cng_match(r, h) for _, r in p0 for h in n1_t)
                ):
                    violations.append(
                        AgreementViolation(
                            kind="noun_mod",
                            index=i + 1,
                            target_index=i,
                            detail=f"{w0} {w1}",
                        )
                    )
            if (
                w0 not in _INDECLINABLE
                and w1 not in _INDECLINABLE
                and not w0[0].isupper()
            ):
                n0_m = [
                    (lem, m)
                    for lem, m in p0
                    if m.pos == "N-"
                    and m.case in {"N", "A"}
                    and m.number == "S"
                    and lem not in {"θεός", "κύριος", "Χριστός", "Ἰησοῦς"}
                ]
                non_n0_m = [m for _, m in p0 if m.pos != "N-"]
                if n0_m and not non_n0_m:
                    # Noun + unambiguous post-nominal attributive adj or participle
                    mod1 = [
                        (lem, m)
                        for lem, m in p1
                        if (
                            (
                                m.pos == "A-"
                                and lem
                                not in {
                                    "εἷς",
                                    "ὅμοιος",
                                    "μακάριος",
                                    "ταλαίπωρος",
                                    "πολύς",
                                    "πᾶς",
                                    "οὐδείς",
                                    "μηδείς",
                                    "ἄξιος",
                                    "πρῶτος",
                                    "ἔσχατος",
                                    "μόνος",
                                    "ἄλλος",
                                    "ἕτερος",
                                    "μέγας",
                                    "μικρός",
                                    "θαυμαστός",
                                    "κενός",
                                    "πλήρης",
                                    "φανερός",
                                }
                            )
                            or (
                                m.pos == "V-"
                                and m.mood == "P"
                                and m.case in {"N", "A"}
                                and m.number == "S"
                            )
                        )
                    ]
                    non_mod1 = [
                        m
                        for _, m in p1
                        if m.pos != "A-" and not (m.pos == "V-" and m.mood == "P")
                    ]
                    if (
                        mod1
                        and not non_mod1
                        and not any(
                            self._cng_match(h, r) for _, h in n0_m for _, r in mod1
                        )
                        and not (
                            i + 2 < n
                            and _norm_accent(words[i + 2]).lower()
                            in {"ἐστίν", "ἐστί", "ἦν", "ἔσται"}
                        )
                        and not (
                            i + 2 < n
                            and any(
                                h2.pos == "N-"
                                and any(self._cng_match(r, h2) for _, r in mod1)
                                for _, h2 in ps[i + 2]
                            )
                        )
                    ):
                        # Check same-case/number gender clash (e.g.
                        # `στάμνος μεστόν`, `πῦρ ἐξελθών`), or Acc noun +
                        # passive ptcp (`θησαυρόν ἀποκεκρυμμένη` — never
                        # active/middle `ἐξουσίαν ἔχων` or `ὡς N ptcp`),
                        # or Nom.Sg noun + Gen.Sg adj (`περιτομή ἀληθινῆς`).
                        prev_is_hos = i > 0 and _norm_accent(words[i - 1]).lower() in {
                            "ὡς",
                            "ὡσεί",
                        }
                        has_gender_clash = not prev_is_hos and any(
                            h.number == r.number
                            and h.gender != r.gender
                            and (
                                h.case == r.case
                                or (
                                    h.case == "A"
                                    and r.case == "N"
                                    and r.pos == "V-"
                                    and r.voice == "P"
                                )
                            )
                            for _, h in n0_m
                            for _, r in mod1
                        )
                        has_nom_gen_adj = all(
                            r.pos == "A-" and r.case == "G" and r.number == "S"
                            for _, r in mod1
                        ) and any(
                            h.case == "N" and h.gender == r.gender
                            for _, h in n0_m
                            for _, r in mod1
                        )
                        if has_gender_clash or has_nom_gen_adj:
                            violations.append(
                                AgreementViolation(
                                    kind="noun_mod",
                                    index=i,
                                    target_index=i + 1,
                                    detail=f"{w0} {w1}",
                                )
                            )

            # 3b. Direct anarthrous Nom.Sg Adj (`κακός`, `ἀγαθός`, ...) + Gen.Sg Noun
            # of same gender (e.g. `κακός ἀνθρώπου` modifying `ἄνθρωπος`), excluding
            # quantifiers/partitives like `πολλοί`, `πᾶς`, `εἷς`, `ἄξιος`, `μεστός`.
            if (
                w0 not in _INDECLINABLE
                and w1 not in _INDECLINABLE
                and not (
                    i > 0 and _norm_accent(words[i - 1]).lower() in _ARTICLE_PARSES
                )
            ):
                a0 = [
                    (lem, m)
                    for lem, m in p0
                    if m.pos == "A-"
                    and m.case == "N"
                    and m.number == "S"
                    and m.gender in {"M", "F"}
                    and lem
                    not in {
                        "ὅμοιος",
                        "πᾶς",
                        "πολύς",
                        "εἷς",
                        "ἕκαστος",
                        "ἄξιος",
                        "μεστός",
                        "πλήρης",
                        "ἔρημος",
                        "κενός",
                        "μέγας",
                        "μικρός",
                        "πρῶτος",
                        "ἔσχατος",
                        "μόνος",
                        "ἄλλος",
                        "ἕτερος",
                    }
                ]
                non_a0 = [m for _, m in p0 if m.pos != "A-"]
                n1 = [
                    m
                    for lem, m in p1
                    if m.pos == "N-"
                    and lem not in {"θεός", "κύριος", "Χριστός", "Ἰησοῦς"}
                ]
                non_n1 = [m for _, m in p1 if m.pos != "N-"]
                if (
                    a0
                    and not non_a0
                    and n1
                    and not non_n1
                    and all(m.case == "G" and m.number == "S" for m in n1)
                    and any(m.gender == a0[0][1].gender for m in n1)
                    and not (
                        i + 2 < n
                        and any(
                            m.pos == "N-" and m.case == "N" and m.number == "S"
                            for _, m in ps[i + 2]
                        )
                    )
                ):
                    violations.append(
                        AgreementViolation(
                            kind="adj_noun",
                            index=i,
                            target_index=i + 1,
                            detail=f"{w0} {w1}",
                        )
                    )

        # 4. Clause-local Nominative subject (`ἡ βασιλεία`, `ἥτις`, `οἱ ἄνδρες`) vs
        # predicate adj/ptcp gender clash OR M/F plural subject vs 3sg verb clash.
        subj: tuple[int, str, str | None] | None = None  # (idx, number, gender)
        for i in range(n):
            w = words[i]
            low = _norm_accent(w).lower()
            p = ps[i]
            if low in _CLAUSE_BREAKS or low in {"οὐαί", "ἰδού", "ἀμήν"}:
                subj = None
                # Feminine/Masculine relative pronouns (`ἥτις`, `ὅστις`) start a subject
                if low == "ἥτις":
                    subj = (i, "S", "F")
                elif low == "ὅστις":
                    subj = (i, "S", "M")
                continue
            if low == "ἥτις":
                subj = (i, "S", "F")
                continue
            if low == "ὅστις":
                subj = (i, "S", "M")
                continue
            if low in _NOM_PERSONAL_PRONOUNS:
                p_num, p_gen = _NOM_PERSONAL_PRONOUNS[low]
                subj = (i, p_num, p_gen)
                continue
            # Speech-introducer verbs (`εἶπεν`, `λέγει`, etc.) end the framing clause
            if any(
                lem in {"λέγω", "εἶπον", "λαλέω", "ἀποκρίνομαι"} and m.pos == "V-"
                for lem, m in p
            ):
                subj = None
                continue
            if low in {"πολλοί", "πολλαί"}:
                subj = (i, "P", "M" if low == "πολλοί" else "F")
                continue
            if i + 1 < n and low in {"ὁ", "ἡ", "οἱ", "αἱ"}:
                # Allow postpositive `δέ`/`γάρ`/`μέν` between article and noun
                # (e.g. `οἱ δέ μαθηταί σου εἶπεν`).
                n_pos = i + 1
                if i + 2 < n and _norm_accent(words[i + 1]).lower() in {
                    "δέ",
                    "γάρ",
                    "μέν",
                }:
                    n_pos = i + 2
                if words[n_pos] not in {
                    "Ἰησοῦς",
                    "Χριστός",
                    "Κύριος",
                    "Πέτρος",
                    "Θωμᾶς",
                } and not any(m.pos == "V-" and m.mood == "P" for _, m in ps[n_pos]):
                    ra_cng = _ARTICLE_PARSES[low][0]
                    n_hits = [
                        m
                        for _, m in ps[n_pos]
                        if m.pos == "N-"
                        and m.case == "N"
                        and m.number == ra_cng[1]
                        and m.gender == ra_cng[2]
                    ]
                    if n_hits:
                        subj = (n_pos, ra_cng[1], ra_cng[2])
                continue
            if subj is not None and i > subj[0]:
                # M/F Plural Nom subject followed closely by [poss/neg]? + 3sg verb
                # (Never flag neuter plural subjects — neuter plural + 3sg is valid!)
                between_ok = i - subj[0] <= 2 or (
                    i - subj[0] == 3
                    and all(
                        _norm_accent(words[k]).lower()
                        in {
                            "μου",
                            "σου",
                            "αὐτοῦ",
                            "αὐτῆς",
                            "ἡμῶν",
                            "ὑμῶν",
                            "αὐτῶν",
                            "οὐ",
                            "μή",
                            "δέ",
                            "γάρ",
                            "οὖν",
                        }
                        for k in range(subj[0] + 1, i)
                    )
                )
                if (
                    subj[1] == "P"
                    and subj[2] in {"M", "F"}
                    and between_ok
                    and any(
                        m.pos == "V-"
                        and m.mood in {"I", "S"}
                        and m.person == "3"
                        and m.number == "S"
                        for _, m in p
                    )
                    and not any(m.pos == "V-" and m.number == "P" for _, m in p)
                ):
                    violations.append(
                        AgreementViolation(
                            kind="subj_verb_num",
                            index=subj[0],
                            target_index=i,
                            detail=f"{words[subj[0]]}(P/{subj[2]}) .. {w}(3S)",
                        )
                    )
                    subj = None
                    continue
                is_homoios_w = any(lem == "ὅμοιος" and m.pos == "A-" for lem, m in p)
                is_makarios_w = any(
                    lem in {"μακάριος", "ταλαίπωρος"} and m.pos == "A-" for lem, m in p
                )
                if (
                    i <= subj[0] + 1
                    and not is_homoios_w
                    and not is_makarios_w
                    and words[subj[0]].lower() not in {"ἥτις", "ὅστις"}
                ):
                    continue
                # Reset if a transitive/non-copula finite verb intervenes
                if any(
                    lem not in {"εἰμί", "γίνομαι"}
                    and m.pos == "V-"
                    and m.mood in {"I", "S", "M", "O"}
                    for lem, m in p
                ):
                    subj = None
                    continue
                # Check predicate adjective (`ὅμοιος`, or adj directly before copula
                # `ἐστίν`/`ἦν`/`ἔσται`, e.g. `ἡ εἰκών ... φανερόν ἐστίν`) or
                # middle/passive participle (`ἐστρωμένον`, `κρεμάμενον`).
                next_is_cop = i + 1 < n and _norm_accent(words[i + 1]).lower() in {
                    "ἐστίν",
                    "ἐστί",
                    "εἰσίν",
                    "εἰσί",
                    "ἦν",
                    "ἔσται",
                }
                pred_cands = [
                    (lem, m)
                    for lem, m in p
                    if (
                        (lem == "ὅμοιος" and m.pos == "A-")
                        or (lem in {"μακάριος", "ταλαίπωρος"} and m.pos == "A-")
                        or (
                            next_is_cop
                            and m.pos == "A-"
                            and lem
                            in {
                                "φανερός",
                                "κρυπτός",
                                "ἄξιος",
                                "καλός",
                                "ἀγαθός",
                                "δίκαιος",
                                "μέγας",
                                "μικρός",
                                "πλήρης",
                                "κενός",
                            }
                        )
                        or (m.pos == "V-" and m.mood == "P" and m.voice in {"P", "M"})
                    )
                    and m.case in {"N", "A"}
                ]
                prev_low = _norm_accent(words[i - 1]).lower() if i > 0 else ""
                if (
                    pred_cands
                    and prev_low not in _ARTICLE_PARSES
                    and not any(m.pos == "P-" for _, m in ps[i - 1])
                ):
                    s_num, s_gen = subj[1], subj[2]
                    if s_gen is None and not any(
                        m.case == "N" and m.number == s_num for _, m in pred_cands
                    ):
                        violations.append(
                            AgreementViolation(
                                kind="pred_gender",
                                index=subj[0],
                                target_index=i,
                                detail=f"{words[subj[0]]}({s_num}) .. {w}",
                            )
                        )
                        subj = None
                    elif s_gen in {"M", "F"} and not any(
                        m.case == "N" and m.number == s_num and m.gender == s_gen
                        for _, m in pred_cands
                    ):
                        if all(
                            m.gender != s_gen or m.number != s_num
                            for _, m in pred_cands
                        ):
                            violations.append(
                                AgreementViolation(
                                    kind="pred_gender",
                                    index=subj[0],
                                    target_index=i,
                                    detail=f"{words[subj[0]]}({s_num}/{s_gen}) .. {w}",
                                )
                            )
                            subj = None
                    elif is_homoios_w:
                        # Once `ἡ βασιλεία ὁμοία ...` has been checked, subsequent
                        # participles modify the parable noun, not `ἡ βασιλεία`.
                        subj = None

        return violations
