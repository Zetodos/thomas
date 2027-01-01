# SPDX-License-Identifier: Apache-2.0
"""Uniform v2 morphologically-aware Coptic input representation.

Replaces legacy heuristic canonicalizers and ad-hoc prefix splitters with ONE
clean, POS-aware representation shared identically across:
- Neural-analyzed Horner NT
- Scriptorium Sahidic OT & Literary Sahidic
- Any test Coptic (whether from Scriptorium XML or ``NeuralCopticAnalyzer``)

Design principles:
1. Unified lowercase Greek+Demotic script (via ``greekify_coptic``).
2. Five atomic disambiguating POS markers (``<V>``, ``<VS>``, ``<NUM>``,
   ``<NEG>``, ``<EX>``) resolving cross-POS homographs cleanly without token
   bloat (e.g. ``<V> τοου`` 'buy' vs ``τοου`` 'mountain'; ``<NUM> σε`` '60'
   vs ``σε`` 'they'; ``<NEG> τμ`` vs ``ετετν``; ``<VS> ειϣε`` vs ``οϣ``).
3. Frequency-principled lemma canonicalization keyed by ``(norm, coarse_pos)``
   so rare/stative/construct/plural forms automatically project to their
   well-attested same-POS lemma without destroying high-frequency statives.
4. Uniform Nag Hammadi / Sahidic light-verb & derivational splitting
   (``ρ <V> <greek_verb>``, ``ϯ <V> <noun>``, OOV ``ρεϥ-``/``μντ-``/``ατ-``).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from zetodos_thomas.greek.text import greekify_coptic
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

TAG_V = "<V>"
TAG_VS = "<VS>"
TAG_NUM = "<NUM>"
TAG_NEG = "<NEG>"
TAG_EX = "<EX>"

MORPH_SPECIAL_TOKENS: tuple[str, ...] = (
    TAG_V,
    TAG_VS,
    TAG_NUM,
    TAG_NEG,
    TAG_EX,
)

_VERB_POS: frozenset[str] = frozenset({"V", "VIMP", "VBD"})
_NEG_POS: frozenset[str] = frozenset(
    {"NEG", "ANEGPST", "ANEGJUS", "ANEGOPT", "ANEGAOR", "ANEGCOND"}
)
_CANON_ELIGIBLE_POS: frozenset[str] = frozenset(
    {
        "N",
        "NPROP",
        "V",
        "ADV",
    }
)
_COMBINING_RE = re.compile(r"[\u0300-\u036f\ufe20-\ufe2f\u2cef-\u2cf1\u02be\u02bf]")
_STRIP_NOISE_RE = re.compile(r"[\u2cff\u2e00-\u2e7f\[\]<>()\"'·.,;;:!?/—\-]+")
_DERIV_PREFIXES: tuple[str, ...] = ("ⲣⲉϥ", "ⲙⲛⲧ", "ϭⲓⲛ", "ⲁⲧ")


def clean_coptic_token(raw: str) -> str:
    """Normalize a single Coptic morpheme surface/lemma cleanly."""
    if not raw:
        return ""
    txt = unicodedata.normalize("NFD", raw.strip())
    txt = _COMBINING_RE.sub("", txt)
    txt = unicodedata.normalize("NFC", txt)
    txt = normalize_coptic(txt)
    txt = _STRIP_NOISE_RE.sub("", txt).strip()
    return txt


def coarse_coptic_pos(pos: str) -> str:
    """Collapse fine Scriptorium POS into disambiguating coarse classes."""
    if pos == "VSTAT":
        return "VSTAT"
    if pos in _VERB_POS:
        return "V"
    if pos == "NUM":
        return "NUM"
    if pos in _NEG_POS:
        return "NEG"
    if pos == "EXIST":
        return "EXIST"
    if pos in {"N", "NPROP"}:
        return "N"
    return pos or "OTHER"


def pos_marker_for(pos: str) -> str | None:
    """Return the compact atomic marker for ``pos``, or ``None`` if unmarked."""
    cp = coarse_coptic_pos(pos)
    if cp == "V":
        return TAG_V
    if cp == "VSTAT":
        return TAG_VS
    if cp == "NUM":
        return TAG_NUM
    if cp == "NEG":
        return TAG_NEG
    if cp == "EXIST":
        return TAG_EX
    return None


def _subakhmimic_candidates(form: str) -> list[str]:
    """Generate general Sahidic/Subakhmimic orthographic variants."""
    cands: list[str] = []
    seen: set[str] = {form}

    def _add(w: str) -> None:
        if w and w not in seen:
            seen.add(w)
            cands.append(w)

    # 1. Trailing epenthetic -ⲉ (`ⲉⲓⲱⲉ` -> `ⲉⲓⲱ`)
    if len(form) >= 4 and form.endswith("ⲉ"):
        _add(form[:-1])

    # 2. Lost nasal before dental (`ϩⲟⲙⲧ` -> `ϩⲟⲙⲛⲧ`, `ϣⲟⲙⲧ` -> `ϣⲟⲙⲛⲧ`)
    if "ⲙⲧ" in form:
        _add(form.replace("ⲙⲧ", "ⲙⲛⲧ"))

    # 3. Single-position general Sahidic vowel alternations:
    #    Subakhmimic `ⲉ` <-> `ⲁ` (`ⲧⲉⲗⲟ`->`ⲧⲁⲗⲟ`, `ⲧⲥⲉⲃⲟ`->`ⲧⲥⲁⲃⲟ`),
    #    `ⲁ` <-> `ⲟ` (`ϣⲁϣⲧ`->`ϣⲟϣⲧ`), `ⲓ` <-> `ⲉⲓ`, single <-> double vowel.
    #    Guard short 3-4 letter words from `ⲟ->ⲁ` / `ⲉ->ⲁ` false edits
    #    (`ⲟⲙⲟⲩ` "ate them" != `ⲁⲙⲟⲩ` "come!"; `ⲧⲣⲉ` != `ⲧⲣⲁ`).
    for i, ch in enumerate(form):
        if ch == "ⲉ":
            if len(form) >= 4:
                _add(form[:i] + "ⲁ" + form[i + 1 :])
        elif ch == "ⲁ":
            _add(form[:i] + "ⲟ" + form[i + 1 :])
            _add(form[:i] + "ⲁⲁ" + form[i + 1 :])
        elif ch == "ⲟ":
            if len(form) >= 5:
                _add(form[:i] + "ⲁ" + form[i + 1 :])
            _add(form[:i] + "ⲟⲟ" + form[i + 1 :])
        elif ch == "ⲓ":
            if i == 0 or form[i - 1] != "ⲉ":
                _add(form[:i] + "ⲉⲓ" + form[i + 1 :])
        if i + 1 < len(form) and form[i : i + 2] == "ⲉⲓ":
            _add(form[:i] + "ⲓ" + form[i + 2 :])
        if i + 1 < len(form) and ch == form[i + 1] and ch in {"ⲁ", "ⲟ", "ⲉ", "ⲱ"}:
            _add(form[:i] + ch + form[i + 2 :])

    return cands


class V2CopticFormatter:
    """Clean, POS-aware Coptic formatter trained purely on clean train frequencies."""

    def __init__(
        self,
        *,
        norm_pos_counts: dict[tuple[str, str], int],
        greek_verb_stems: frozenset[str],
        greek_noun_stems: frozenset[str] = frozenset(),
        stative_keep_min_freq: int = 20,
        rare_norm_threshold: int = 5,
        use_pos_tags: bool = False,
        homograph_num_forms: frozenset[str] = frozenset(),
        homograph_nv_forms: frozenset[str] = frozenset(),
    ) -> None:
        self.norm_pos_counts = norm_pos_counts
        self.greek_verb_stems = greek_verb_stems
        self.greek_noun_stems = greek_noun_stems
        self.stative_keep_min_freq = stative_keep_min_freq
        self.rare_norm_threshold = rare_norm_threshold
        self.use_pos_tags = use_pos_tags
        self.homograph_num_forms = homograph_num_forms
        self.homograph_nv_forms = homograph_nv_forms

    @classmethod
    def fit(
        cls,
        train_units: Iterable[CopticUnit],
        *,
        greek_verb_stems: Iterable[str] = (),
        greek_noun_stems: Iterable[str] = (),
        stative_keep_min_freq: int = 20,
        rare_norm_threshold: int = 5,
        use_pos_tags: bool = False,
        homograph_num_forms: Iterable[str] = (),
        homograph_nv_forms: Iterable[str] = (),
    ) -> V2CopticFormatter:
        """Fit frequency statistics strictly from clean training units."""
        counts: Counter[tuple[str, str]] = Counter()
        for unit in train_units:
            for m in unit.morphemes:
                if m.pos == "PUNCT":
                    continue
                nc = clean_coptic_token(m.norm)
                if not nc:
                    continue
                cp = coarse_coptic_pos(m.pos)
                counts[(nc, cp)] += 1
        stems = frozenset(
            clean_coptic_token(s) for s in greek_verb_stems if clean_coptic_token(s)
        )
        n_stems = frozenset(
            clean_coptic_token(s)
            for s in greek_noun_stems
            if len(clean_coptic_token(s)) >= 4
        )
        h_num = frozenset(
            clean_coptic_token(s) for s in homograph_num_forms if clean_coptic_token(s)
        )
        h_nv = frozenset(
            clean_coptic_token(s) for s in homograph_nv_forms if clean_coptic_token(s)
        )
        return cls(
            norm_pos_counts=dict(counts),
            greek_verb_stems=stems,
            greek_noun_stems=n_stems,
            stative_keep_min_freq=stative_keep_min_freq,
            rare_norm_threshold=rare_norm_threshold,
            use_pos_tags=use_pos_tags,
            homograph_num_forms=h_num,
            homograph_nv_forms=h_nv,
        )

    def _freq(self, form: str, cpos: str) -> int:
        if cpos == "VSTAT":
            # Statives share lemma frequency with their parent verb class V
            return self.norm_pos_counts.get((form, "VSTAT"), 0)
        return self.norm_pos_counts.get((form, cpos), 0)

    def _lemma_freq(self, lem: str, cpos: str) -> int:
        if cpos == "VSTAT":
            return self.norm_pos_counts.get((lem, "V"), 0) + self.norm_pos_counts.get(
                (lem, "VSTAT"), 0
            )
        return self.norm_pos_counts.get((lem, cpos), 0)

    def canonicalize_morpheme(self, m: CopticMorpheme) -> tuple[str, str]:
        """Return ``(canonical_coptic_form, coarse_pos)`` for one morpheme."""
        norm = clean_coptic_token(m.norm)
        lem = clean_coptic_token(m.lemma) or norm
        cpos = coarse_coptic_pos(m.pos)
        if not norm:
            return "", cpos

        # 1. Labial assimilation of 2pl subject `ⲉⲧⲙ` / `ⲧⲙ` when tagged PPERS
        if (
            cpos == "PPERS"
            and norm in {"ⲉⲧⲙ", "ⲧⲙ"}
            and lem in {"ⲛⲧⲱⲧⲛ", "ⲧⲉⲧⲛ", "ⲉⲧⲛ"}
        ):
            return "ⲉⲧⲉⲧⲛ", cpos

        # 1b. Authentic Sahidic negative/positive existential disambiguation:
        #     `ⲙⲛ` (EXIST "there is not") -> `ⲙⲙⲛ` (separate from PREP `ⲙⲛ` "with")
        #     `ⲩⲛ` / `ⲩⲙ` / `ⲟⲩⲙ` (EXIST) -> `ⲟⲩⲛ`
        if cpos == "EXIST":
            if norm.startswith("ⲙⲛ") and not norm.startswith("ⲙⲙⲛ"):
                return "ⲙ" + norm, cpos
            if norm in {"ⲩⲛ", "ⲩⲙ", "ⲟⲩⲙ"}:
                return "ⲟⲩⲛ", cpos
            if norm in {"ⲩⲛⲧ", "ⲩⲛⲧⲁ", "ⲩⲛⲧⲏ"}:
                return "ⲟ" + norm, cpos

        # 2. Stative verbs: preserve every attested stative (`VSTAT` encodes passive
        #    voice / perfect aspect in Coptic, e.g. `ϩⲟⲃⲥ` "covered", `ⲃⲏⲧ`
        #    "abominable", `ⲧⲟⲟⲃⲉ` "sealed"). When `use_pos_tags=False`, NEVER
        #    collapse an attested stative to its active infinitive lemma; only
        #    canonicalize truly unseen statives (`freq == 0`).
        if cpos == "VSTAT":
            sf = self._freq(norm, "VSTAT")
            vf = self._freq(norm, "V")
            if self.use_pos_tags:
                if (
                    lem != norm
                    and sf < self.stative_keep_min_freq
                    and self._lemma_freq(lem, "VSTAT") > sf
                ):
                    return lem, cpos
            elif (
                lem != norm
                and sf == 0
                and vf == 0
                and self._lemma_freq(lem, "VSTAT") >= self.rare_norm_threshold
            ):
                return lem, cpos
            return norm, cpos

        # 3. Same-POS lemma canonicalization strictly for UNSEEN (`nf == 0`) rare
        #    variants (`ⲉϩⲱⲣ`->`ⲁϩⲟ`, `ⲃⲗⲗⲉⲉⲩ`->`ⲃⲗⲗⲉ`, `ⲙⲟⲩⲧ`->`ⲙⲟⲩⲟⲩⲧ`) so
        #    attested plurals (`ⲥϩⲓⲟⲙⲉ`, `ⲉⲣⲣⲱⲟⲩ`), imperatives (`VIMP`),
        #    suffix-conjugated verbs (`VBD`), and statives are NEVER overwritten.
        if cpos in _CANON_ELIGIBLE_POS and m.pos not in {"VIMP", "VBD"} and lem != norm:
            nf = self._freq(norm, cpos)
            lf = self._lemma_freq(lem, cpos)
            if nf == 0 and lf >= self.rare_norm_threshold:
                return lem, cpos

        # 4. General phonological fallback ONLY for unseen (cf == 0) content forms
        #    (`ⲧⲉⲗⲟ`->`ⲧⲁⲗⲟ`, `ⲧⲥⲉⲃⲟ`->`ⲧⲥⲁⲃⲟ`, `ⲉⲓⲱⲉ`->`ⲉⲓⲱ`, `ϩⲟⲙⲧ`->`ϩⲟⲙⲛⲧ`,
        #    `ϭⲣⲟⲙⲡⲉ`->`ϭⲣⲟⲟⲙⲡⲉ`, `ϣⲁϣⲧ`->`ϣⲟϣⲧ`, `ⲙⲁϫⲉ`->`ⲙⲁⲁϫⲉ`).
        if cpos in {"N", "V", "ADV"} and self._freq(norm, cpos) == 0:
            best_c = ""
            best_f = 0
            for cand in _subakhmimic_candidates(norm):
                cf = self._freq(cand, cpos)
                if cf >= self.rare_norm_threshold and cf > best_f:
                    best_f = cf
                    best_c = cand
            if best_c:
                return best_c, cpos

        return norm, cpos

    def format_morpheme(
        self,
        m: CopticMorpheme,
        *,
        force_split_deriv: bool = False,
    ) -> list[str]:
        """Format one morpheme into unified-script tokens (tag-free by default)."""
        if m.pos == "PUNCT":
            return []
        form, cpos = self.canonicalize_morpheme(m)
        if not form:
            return []

        tag_v = [TAG_V] if self.use_pos_tags else []

        # A. Nag Hammadi / Sahidic Greek light-verb splitting:
        #    `ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ` -> `ρ παρατηρει` (or `ρ <V> παρατηρει` when tagged)
        if cpos == "V" and len(form) >= 4 and form.startswith("ⲣ"):
            stem = form[1:]
            is_grk_verb = (
                m.lang == "Greek"
                or stem in self.greek_verb_stems
                or (stem.startswith("ϩ") and stem[1:] in self.greek_verb_stems)
            )
            if is_grk_verb:
                return ["ρ", *tag_v, greekify_coptic(stem)]
            # Rare native `ⲣ-` verb compound (`ⲣϩⲟⲟⲩⲧ`, `ⲣϣⲉⲗⲉⲉⲧ`) whose noun is known
            if (
                self._freq(form, "V") < 3
                and len(stem) >= 3
                and self._freq(stem, "N") >= self.rare_norm_threshold
            ):
                return ["ρ", *tag_v, greekify_coptic(stem)]

        # B. `ϯ-` / `ϫⲓ-` light-verb compounds:
        #    - ALWAYS split `ϯ-`/`ϫⲓ-` + verified Greek loanword stems (`ϯⲕⲁⲣⲡⲟⲥ`
        #      -> `ϯ καρπος`, `ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ` -> `ϯ ελεημοσυνη`) so Greek loan nouns
        #      always share pretrained Greek subwords regardless of frequency!
        #    - Split rare native `ϯ-`/`ϫⲓ-` compounds (`freq < 3`) if stem is known.
        if cpos == "V":
            for lv in ("ϯ", "ϫⲓ"):
                if form.startswith(lv) and len(form) >= len(lv) + 3:
                    rest = form[len(lv) :]
                    is_greek_rest = (
                        m.lang == "Greek"
                        or rest in self.greek_noun_stems
                        or rest in self.greek_verb_stems
                        or (
                            rest.startswith("ϩ")
                            and (
                                rest[1:] in self.greek_noun_stems
                                or rest[1:] in self.greek_verb_stems
                            )
                        )
                    )
                    if is_greek_rest or (
                        self._freq(form, "V") < 3
                        and (
                            self._freq(rest, "N") >= self.rare_norm_threshold
                            or self._freq(rest, "V") >= self.rare_norm_threshold
                        )
                    ):
                        return [*tag_v, greekify_coptic(lv), greekify_coptic(rest)]

        # B2. General Sahidic fused definite-article crasis `ⲡⲉⲓⲱⲧ` (`ⲡ` + `ⲉⲓⲱⲧ`
        #     "the father", when an unsplit witness fuses `ⲡ` into `ⲉⲓⲱⲧ`)
        if cpos == "N" and form == "ⲡⲉⲓⲱⲧ":
            return ["π", "ειωτ"]

        # C. Derivational noun prefixes (`ⲣⲉϥⲧⲟⲟⲩ` -> `ρεϥ τοου`,
        #    `ⲣⲉϥⲡⲱϣⲉ` -> `ρεϥ πωϣ`, `ⲣⲙⲟⲩⲟⲉⲓⲛ` -> `ρμ ουοειν`):
        #    always split rare compounds (`freq < 3`); when `force_split_deriv=True`
        #    (training aug), also split attested compounds for compositionality!
        if cpos == "N" and (force_split_deriv or self._freq(form, "N") < 3):
            for pref in _DERIV_PREFIXES:
                if form.startswith(pref) and len(form) >= len(pref) + 2:
                    rest = form[len(pref) :]
                    if self._freq(rest, "V") == 0 and rest.endswith("ⲉ"):
                        alt = rest[:-1]
                        if self._freq(alt, "V") >= 3:
                            rest = alt
                    if pref == "ⲣⲉϥ" and self._freq(rest, "V") >= 3:
                        use_v = self.use_pos_tags or rest in self.homograph_nv_forms
                        return [
                            greekify_coptic(pref),
                            *([TAG_V] if use_v else []),
                            greekify_coptic(rest),
                        ]
                    if self._freq(rest, "N") >= 3 or self._freq(rest, "V") >= 3:
                        return [greekify_coptic(pref), greekify_coptic(rest)]
            if form.startswith("ⲣⲙ") and len(form) >= 5:
                rest = form[2:]
                if self._freq(rest, "N") >= self.rare_norm_threshold:
                    return ["ρμ", greekify_coptic(rest)]

        g_tok = greekify_coptic(form)
        if self.use_pos_tags:
            marker = pos_marker_for(m.pos)
            if marker is not None:
                return [marker, g_tok]
        else:
            if cpos == "NUM" and form in self.homograph_num_forms:
                return [TAG_NUM, g_tok]
            if cpos == "V" and form in self.homograph_nv_forms:
                return [TAG_V, g_tok]
        return [g_tok]

    def format_morphemes(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        force_split_deriv: bool = False,
    ) -> str:
        """Format a sequence of Coptic morphemes into the clean v2 source string."""
        toks: list[str] = []
        for m in morphemes:
            toks.extend(self.format_morpheme(m, force_split_deriv=force_split_deriv))
        return " ".join(toks)

    def format_unit(self, unit: CopticUnit, *, force_split_deriv: bool = False) -> str:
        """Format a complete ``CopticUnit`` into the clean v2 source string."""
        return self.format_morphemes(
            unit.morphemes, force_split_deriv=force_split_deriv
        )

    def format_unit_structured(
        self,
        unit: CopticUnit,
        *,
        group_sep: str = "|",
        force_split_deriv: bool = False,
    ) -> str:
        """Format a ``CopticUnit`` preserving both morpheme & bound-group boundaries.

        Morphemes inside each bound group remain space-separated (keeping leading
        wordpiece prefixes on Greek loanwords intact), while distinct prosodic
        bound groups are separated by ``group_sep`` (default ``|``).
        """
        by_group: list[list[CopticMorpheme]] = []
        for m in unit.morphemes:
            if m.pos == "PUNCT":
                continue
            if by_group and by_group[-1][0].group_seq == m.group_seq:
                by_group[-1].append(m)
            else:
                by_group.append([m])
        rendered_groups: list[str] = []
        for grp in by_group:
            toks: list[str] = []
            for m in grp:
                toks.extend(
                    self.format_morpheme(m, force_split_deriv=force_split_deriv)
                )
            if toks:
                rendered_groups.append(" ".join(toks))
        return f" {group_sep} ".join(rendered_groups)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stative_keep_min_freq": self.stative_keep_min_freq,
            "rare_norm_threshold": self.rare_norm_threshold,
            "use_pos_tags": self.use_pos_tags,
            "norm_pos_counts": [
                [norm, pos, cnt]
                for (norm, pos), cnt in sorted(self.norm_pos_counts.items())
            ],
            "greek_verb_stems": sorted(self.greek_verb_stems),
            "greek_noun_stems": sorted(self.greek_noun_stems),
            "homograph_num_forms": sorted(self.homograph_num_forms),
            "homograph_nv_forms": sorted(self.homograph_nv_forms),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: Path) -> V2CopticFormatter:
        data = json.loads(path.read_text(encoding="utf-8"))
        counts = {
            (str(norm), str(pos)): int(cnt)
            for norm, pos, cnt in data["norm_pos_counts"]
        }
        return cls(
            norm_pos_counts=counts,
            greek_verb_stems=frozenset(str(s) for s in data["greek_verb_stems"]),
            greek_noun_stems=frozenset(
                str(s) for s in data.get("greek_noun_stems", ())
            ),
            stative_keep_min_freq=int(data.get("stative_keep_min_freq", 20)),
            rare_norm_threshold=int(data.get("rare_norm_threshold", 5)),
            # Legacy v2 json files without `use_pos_tags` were trained with tags=True
            use_pos_tags=bool(data.get("use_pos_tags", True)),
            homograph_num_forms=frozenset(
                str(s) for s in data.get("homograph_num_forms", ())
            ),
            homograph_nv_forms=frozenset(
                str(s) for s in data.get("homograph_nv_forms", ())
            ),
        )


_PURE_GREEK_RE = re.compile(r"^[α-ως]+$")


def repair_bound_group_loan_oversplits(
    unit: CopticUnit,
    *,
    known_greek_bare_words: frozenset[str],
    attested_coptic_words: frozenset[str] = frozenset(),
) -> CopticUnit:
    """Re-join analyzer over-splits inside a single bound group matching Greek words.

    Fixes proper-noun and Greek-loanword over-splits such as ``ⲛⲓ + ⲕⲟⲇⲏⲙⲟⲥ``
    -> ``ⲛⲓⲕⲟⲇⲏⲙⲟⲥ``, ``ⲕⲁⲫⲁⲣⲛⲁ + ⲟⲩⲙ`` -> ``ⲕⲁⲫⲁⲣⲛⲁⲟⲩⲙ``, and
    ``ⲃⲁⲣ + ⲛ + ⲁⲃⲁⲥ`` -> ``ⲃⲁⲣⲛⲁⲃⲁⲥ`` without ever merging genuine
    article/preposition + noun sequences (e.g. ``ⲡ + ⲛⲟⲙⲟⲥ``, ``ⲛ + ⲁⲅⲅⲉⲗⲟⲥ``).
    """
    if not unit.morphemes or not known_greek_bare_words:
        return unit

    # Partition morphemes into contiguous same-group_seq runs
    groups: list[list[CopticMorpheme]] = []
    for m in unit.morphemes:
        if groups and groups[-1][0].group_seq == m.group_seq:
            groups[-1].append(m)
        else:
            groups.append([m])

    new_morphs: list[CopticMorpheme] = []
    changed = False
    for grp in groups:
        if len(grp) < 2:
            new_morphs.extend(grp)
            continue
        i = 0
        n = len(grp)
        while i < n:
            merged_end: int | None = None
            # Try longest contiguous span inside this bound group first
            for j in range(n, i + 1, -1):
                if any(grp[k].pos == "PUNCT" for k in range(i, j)):
                    continue
                parts = [clean_coptic_token(grp[k].norm) for k in range(i, j)]
                if any(not p for p in parts):
                    continue
                joined_c = "".join(parts)
                if len(joined_c) < 5:
                    continue
                joined_g = greekify_coptic(joined_c).lower()
                if not _PURE_GREEK_RE.match(joined_g):
                    continue
                if joined_g not in known_greek_bare_words:
                    continue
                # Never merge when any component tail/head is already a valid Greek
                # or attested native Coptic word (protects `ⲡ+ⲛⲟⲙⲟⲥ`, `ⲛ+ⲁⲅⲅⲉⲗⲟⲥ`!).
                tail_c = "".join(parts[1:])
                tail_g = greekify_coptic(tail_c).lower()
                head_c = "".join(parts[:-1])
                head_g = greekify_coptic(head_c).lower()
                if (
                    tail_g in known_greek_bare_words
                    or tail_g in attested_coptic_words
                    or (len(head_g) >= 4 and head_g in known_greek_bare_words)
                    or (len(head_g) >= 4 and head_g in attested_coptic_words)
                ):
                    continue
                # Require at least one truly unattested orphan fragment (len >= 3,
                # neither attested Coptic nor known Greek, e.g. `ⲕⲟⲇⲏⲙⲟⲥ`,
                # `ⲕⲁⲫⲁⲣⲛⲁ`, `ⲁⲃⲁⲥ`, `ⲛⲉⲩⲙⲁⲧⲓⲕⲟⲥ`) so valid native sequences like
                # `ⲁ+ⲩ+ⲧⲁⲁ+ⲥ` or `ⲉⲧ+ⲉⲣⲟ+ⲛ` can NEVER be falsely merged!
                has_orphan_frag = any(
                    len(p) >= 3
                    and greekify_coptic(p).lower() not in attested_coptic_words
                    and greekify_coptic(p).lower() not in known_greek_bare_words
                    for p in parts
                )
                if not has_orphan_frag:
                    continue
                if any(
                    grp[k].pos in {"V", "VSTAT", "VBD", "VIMP", "PPERO", "CREL"}
                    for k in range(i, j)
                ) and not any(grp[k].pos == "NPROP" for k in range(i, j)):
                    continue
                merged_end = j
                break
            if merged_end is not None:
                span = grp[i:merged_end]
                joined_norm = "".join(clean_coptic_token(m.norm) for m in span)
                joined_orig = "".join(m.orig for m in span)
                keep_pos = (
                    "NPROP"
                    if any(m.pos == "NPROP" for m in span)
                    else ("N" if span[-1].pos in {"N", "NPROP", "V"} else span[-1].pos)
                )
                new_morphs.append(
                    span[0].model_copy(
                        update={
                            "orig": joined_orig,
                            "norm": joined_norm,
                            "lemma": joined_norm,
                            "pos": keep_pos,
                            "lang": "Greek",
                        }
                    )
                )
                changed = True
                i = merged_end
            else:
                new_morphs.append(grp[i])
                i += 1

    if not changed:
        return unit
    reindexed = [m.model_copy(update={"seq": idx}) for idx, m in enumerate(new_morphs)]
    return unit.model_copy(update={"morphemes": reindexed})


TAG_RAW_VIEW = "<RAW>"
TAG_MORPH_VIEW = "<MORPH>"


def format_raw_bound_groups_from_text(original_text: str) -> str:
    """Format raw Coptic text into minimally-normalized Greekified bound groups.

    Zero upstream morphological analyzer dependency: expands overlined nomina
    sacra, strips combining strokes/punctuation, and Greekifies each bound group
    so prosodic word boundaries are preserved losslessly by whitespace.
    """
    from zetodos_thomas.coptic.horner_norm import extract_horner_bound_groups

    groups = extract_horner_bound_groups(original_text)
    toks = [greekify_coptic(g).lower() for g in groups if g]
    return " ".join(t for t in toks if t)


def format_raw_bound_groups_from_unit(
    unit: CopticUnit,
    *,
    prefer_original_text: bool = False,
) -> str:
    """Format a ``CopticUnit`` into minimally-normalized Greekified bound groups.

    When ``prefer_original_text=True`` and ``unit.original_text`` contains Coptic
    text (e.g. raw Horner NT), bypasses any analyzer morphemes completely.
    Otherwise reconstructs exact bound groups from ``group_seq`` morpheme spans
    (identical granularity for Scriptorium OT, Bohairic, Literary, and Thomas).
    """
    if prefer_original_text and unit.original_text.strip():
        raw_out = format_raw_bound_groups_from_text(unit.original_text)
        if raw_out:
            return raw_out
    by_group: list[list[str]] = []
    last_seq: int | None = None
    for m in unit.morphemes:
        if m.pos == "PUNCT":
            continue
        cleaned = clean_coptic_token(m.norm)
        if not cleaned:
            continue
        if last_seq is not None and m.group_seq == last_seq and by_group:
            by_group[-1].append(cleaned)
        else:
            by_group.append([cleaned])
            last_seq = m.group_seq
    toks = [greekify_coptic("".join(parts)).lower() for parts in by_group if parts]
    return " ".join(t for t in toks if t)


def format_dual_coptic(
    raw_bound_groups: str,
    structured_morphemes: str | None = None,
) -> str:
    """Combine minimally-normalized bound groups with optional structured analysis."""
    raw_clean = raw_bound_groups.strip()
    if not structured_morphemes or not structured_morphemes.strip():
        return f"{TAG_RAW_VIEW} {raw_clean}".strip()
    return f"{TAG_RAW_VIEW} {raw_clean} {TAG_MORPH_VIEW} {structured_morphemes.strip()}"
