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
        "VSTAT",
        "VIMP",
        "VBD",
        "ADV",
        "NUM",
        "EXIST",
        "PPERI",
        "PPERS",
        "PDEM",
    }
)
_COMBINING_RE = re.compile(r"[\u0300-\u036f\ufe20-\ufe2f\u2cef-\u2cf1\u02be\u02bf]")
_STRIP_NOISE_RE = re.compile(r"[\u2cff\[\]<>()\"'·.,;;:!?/—\-]+")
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
    #    `ⲁ` <-> `ⲟ` (`ϣⲁϣⲧ`->`ϣⲟϣⲧ`), `ⲓ` <-> `ⲉⲓ`, single <-> double vowel
    for i, ch in enumerate(form):
        if ch == "ⲉ":
            _add(form[:i] + "ⲁ" + form[i + 1 :])
        elif ch == "ⲁ":
            _add(form[:i] + "ⲟ" + form[i + 1 :])
            _add(form[:i] + "ⲁⲁ" + form[i + 1 :])
        elif ch == "ⲟ":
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
        stative_keep_min_freq: int = 20,
        rare_norm_threshold: int = 5,
    ) -> None:
        self.norm_pos_counts = norm_pos_counts
        self.greek_verb_stems = greek_verb_stems
        self.stative_keep_min_freq = stative_keep_min_freq
        self.rare_norm_threshold = rare_norm_threshold

    @classmethod
    def fit(
        cls,
        train_units: Iterable[CopticUnit],
        *,
        greek_verb_stems: Iterable[str] = (),
        stative_keep_min_freq: int = 20,
        rare_norm_threshold: int = 5,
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
        return cls(
            norm_pos_counts=dict(counts),
            greek_verb_stems=stems,
            stative_keep_min_freq=stative_keep_min_freq,
            rare_norm_threshold=rare_norm_threshold,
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

        # 2. Stative verbs: keep frequent idiomatic statives (`ϣⲟⲟⲡ`, `ⲟⲩⲁⲁⲃ`,
        #    `ⲛⲏⲩ`, `ⲟ`, `ⲙⲉϩ`), canonicalize rare statives (`ⲟϣⲉ`->`ⲉⲓϣⲉ`,
        #    `ⲧⲟϩⲉ`->`ϯϩⲉ`, `ⲥⲃⲃⲏⲩ`->`ⲥⲃⲃⲉ`, `ⲡⲏϣ`->`ⲡⲱϣ`) to `<VS> lemma`.
        if cpos == "VSTAT":
            sf = self._freq(norm, "VSTAT")
            if (
                lem != norm
                and sf < self.stative_keep_min_freq
                and self._lemma_freq(lem, "VSTAT") > sf
            ):
                return lem, cpos
            return norm, cpos

        # 3. Same-POS lemma canonicalization for rare/construct/plural variants
        #    (`ⲉϩⲱⲣ`->`ⲁϩⲟ`, `ⲕⲉⲕ`->`ⲕⲱⲕ`, `ⲛⲉϩ/V`->`ⲛⲟⲩϩⲉ`, `ⲙⲣⲣⲉ/V`->`ⲙⲉ`,
        #    `ⲥϩⲓⲟⲙⲉ`->`ⲥϩⲓⲙⲉ`, `ⲃⲗⲗⲉⲉⲩ`->`ⲃⲗⲗⲉ`, `ⲙⲟⲩⲧ`->`ⲙⲟⲩⲟⲩⲧ`)
        if cpos in _CANON_ELIGIBLE_POS and lem != norm:
            nf = self._freq(norm, cpos)
            lf = self._lemma_freq(lem, cpos)
            if nf < self.rare_norm_threshold and (
                lf >= self.rare_norm_threshold or lf >= 3 * max(nf, 1)
            ):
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

    def format_morpheme(self, m: CopticMorpheme) -> list[str]:
        """Format one morpheme into unified-script tokens with compact POS tag."""
        if m.pos == "PUNCT":
            return []
        form, cpos = self.canonicalize_morpheme(m)
        if not form:
            return []

        # A. Nag Hammadi / Sahidic Greek light-verb splitting:
        #    `ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ` -> `ρ <V> παρατηρει`
        #    `ⲣⲉⲡⲓⲑⲩⲙⲉⲓ`  -> `ρ <V> επιθυμει`
        #    `ⲣⲭⲣⲱ`       -> `ρ <V> χρω`
        if cpos == "V" and len(form) >= 4 and form.startswith("ⲣ"):
            stem = form[1:]
            is_grk_verb = (
                m.lang == "Greek"
                or stem in self.greek_verb_stems
                or (stem.startswith("ϩ") and stem[1:] in self.greek_verb_stems)
            )
            if is_grk_verb:
                return ["ρ", TAG_V, greekify_coptic(stem)]
            # Rare native `ⲣ-` verb compound (`ⲣϩⲟⲟⲩⲧ`, `ⲣϣⲉⲗⲉⲉⲧ`) whose noun is known
            if (
                self._freq(form, "V") < 3
                and len(stem) >= 3
                and self._freq(stem, "N") >= self.rare_norm_threshold
            ):
                return ["ρ", TAG_V, greekify_coptic(stem)]

        # B. Rare `ϯ-` / `ϫⲓ-` light-verb compounds (`ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ`, `ϫⲓⲉⲣⲱⲧⲉ`)
        if cpos == "V" and self._freq(form, "V") < 3:
            for lv in ("ϯ", "ϫⲓ"):
                if form.startswith(lv) and len(form) >= len(lv) + 3:
                    rest = form[len(lv) :]
                    if (
                        m.lang == "Greek"
                        or self._freq(rest, "N") >= self.rare_norm_threshold
                        or self._freq(rest, "V") >= self.rare_norm_threshold
                    ):
                        return [TAG_V, greekify_coptic(lv), greekify_coptic(rest)]

        # C. Rare derivational noun prefixes (`ⲣⲉϥⲧⲟⲟⲩ` -> `ρεϥ <V> τοου`,
        #    `ⲣⲉϥⲡⲱϣⲉ` -> `ρεϥ <V> πωϣ`, `ⲣⲙⲟⲩⲟⲉⲓⲛ` -> `ρμ ουοειν`)
        if cpos == "N" and self._freq(form, "N") < 3:
            for pref in _DERIV_PREFIXES:
                if form.startswith(pref) and len(form) >= len(pref) + 2:
                    rest = form[len(pref) :]
                    # Normalize trailing -ⲉ if base verb exists (`ⲡⲱϣⲉ` -> `ⲡⲱϣ`)
                    if self._freq(rest, "V") == 0 and rest.endswith("ⲉ"):
                        alt = rest[:-1]
                        if self._freq(alt, "V") >= 3:
                            rest = alt
                    if pref == "ⲣⲉϥ" and self._freq(rest, "V") >= 3:
                        return [greekify_coptic(pref), TAG_V, greekify_coptic(rest)]
                    if self._freq(rest, "N") >= 3 or self._freq(rest, "V") >= 3:
                        return [greekify_coptic(pref), greekify_coptic(rest)]
            if form.startswith("ⲣⲙ") and len(form) >= 5:
                rest = form[2:]
                if self._freq(rest, "N") >= self.rare_norm_threshold:
                    return ["ρμ", greekify_coptic(rest)]

        marker = pos_marker_for(m.pos)
        g_tok = greekify_coptic(form)
        if marker is not None:
            return [marker, g_tok]
        return [g_tok]

    def format_morphemes(self, morphemes: Sequence[CopticMorpheme]) -> str:
        """Format a sequence of Coptic morphemes into the clean v2 source string."""
        toks: list[str] = []
        for m in morphemes:
            toks.extend(self.format_morpheme(m))
        return " ".join(toks)

    def format_unit(self, unit: CopticUnit) -> str:
        """Format a complete ``CopticUnit`` into the clean v2 source string."""
        return self.format_morphemes(unit.morphemes)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stative_keep_min_freq": self.stative_keep_min_freq,
            "rare_norm_threshold": self.rare_norm_threshold,
            "norm_pos_counts": [
                [norm, pos, cnt]
                for (norm, pos), cnt in sorted(self.norm_pos_counts.items())
            ],
            "greek_verb_stems": sorted(self.greek_verb_stems),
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
            stative_keep_min_freq=int(data.get("stative_keep_min_freq", 20)),
            rare_norm_threshold=int(data.get("rare_norm_threshold", 5)),
        )
