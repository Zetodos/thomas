# SPDX-License-Identifier: Apache-2.0
"""Clean, balanced, zero-leakage v2 dataset builder for Stage-1 & Stage-2 MT.

Key design guarantees:
1. Strict zero-leakage enforcement via ``clean_nt_train_ids`` + ``BlindExclusionPolicy``
   across every single source (Horner NT, Sahidic OT, Swete LXX, Apostolic Fathers,
   First1K Epictetus & Philo, Scriptorium literary Sahidic, CCL, Strong's).
2. Balanced sampling (no 5-7x NT overfitting) + counterfactual antonym-swap
   augmentation so the decoder must attend to Coptic source words instead of
   auto-completing biblical collocations.
3. Multi-sense CCL grounding: direct ``<COP2GRC>`` anchors ONLY for monosemous
   ``(orth, pos)`` entries; polysemous entries use multi-sense ``<COP2EN>`` glosses.
4. Universal Koine ``unacc / ϩ / ρ <V>`` loanword coverage across all ~2,300+
   Koine citation verbs and rough-breathing forms.
"""

from __future__ import annotations

import html
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.coptic.representation import (
    V2CopticFormatter,
    clean_coptic_token,
    coarse_coptic_pos,
    pos_marker_for,
    repair_bound_group_loan_oversplits,
)
from zetodos_thomas.greek.text import (
    degreekify_coptic,
    format_greek_natural_lower,
    format_greek_natural_text,
    greekify_coptic,
    has_greek_ocr_defect,
    is_clean_greek_sentence,
    normalize_greek_target,
    strip_greek_to_bare,
)
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import (
    load_apostolic_fathers_sentences,
    load_first1k_koine_sentences,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import (
    _TT_NAME_RE,
    load_ot_swete_pairs,
    parse_swete_file,
)
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.ingest.scriptorium_lit import load_scriptorium_lit_sentences
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, build_canonical_greek_lemmas
from zetodos_thomas.lexicon.ccl_multisense import (
    MultiSenseCclLexicon,
    load_strongs_english_greek_pairs,
)
from zetodos_thomas.lexicon.koine_loan_gen import (
    CORE_NATIVE_COPTIC_WORDS,
    KoineLoanInventory,
    build_koine_loan_training_pairs,
    corrupt_greek_sentence_for_stage1,
    extract_verb_bare_forms,
    fold_greek_itacism,
    is_greek_loan_token,
)
from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    _guess_gender_from_suffix,
)
from zetodos_thomas.mt.tokenizer import (
    TASK_COP2EN,
    TASK_COP2GRC,
    TASK_EN2GRC,
    TASK_GRC2COP,
    TASK_LEX2GRC,
    TASK_UNACC2GRC,
)
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit


@dataclass(frozen=True, slots=True)
class Seq2SeqExample:
    uid: str
    domain: str
    src: str
    tgt: str


@dataclass(frozen=True, slots=True)
class V2DatasetBundle:
    nt_train: list[tuple[str, str, str]]  # (uid, cop_v2, grc_natural_lower)
    nt_dev: list[tuple[str, str, str]]
    ot_train: list[tuple[str, str, str]]
    ot_dev: list[tuple[str, str, str]]
    clause_train: list[tuple[str, str, str]]  # all aligned sub-verse clauses (NT + OT)
    nt_clause_train: list[tuple[str, str, str]]  # NT sub-verse clauses (100% used/ep)
    ot_clause_train: list[tuple[str, str, str]]  # OT sub-verse clauses (balanced slice)
    window_train: list[tuple[str, str, str]]  # (uid, cop_2verse, grc_2verse)
    lit_cop_en: list[tuple[str, str, str]]  # non-biblical Scriptorium + Apophthegmata
    ot_cop_en: list[tuple[str, str, str]]  # Brenton OT Coptic -> English
    en_grc_bridge: list[tuple[str, str]]  # (en_lower, grc_natural_lower)
    bt_train: list[tuple[str, str, str]]  # (uid, cop_v2, grc_natural_lower)
    ccl_mono_cop_grc: list[tuple[str, str]]  # empirical + DDGLC loans -> <LEX2GRC>
    ccl_rare_cop_grc: list[tuple[str, str]]  # empirical native anchors -> <COP2GRC>
    ccl_multisense_cop_en: list[tuple[str, str]]  # (cop_v2, en_senses)
    ccl_native_lemmas: list[str]  # verified non-Greek native Coptic lemmas
    ccl_loan_forms: frozenset[str]  # unified-script DDGLC Greek loanword forms
    koine_loan_pairs: list[tuple[str, str]]  # (cop_loan_v2, grc)
    koine_priority_loan_pairs: list[tuple[str, str]]  # DDGLC + rough-ϩ/ρ priority loans
    empirical_init_map: dict[str, list[tuple[str, float]]]  # NT+OT IBM-1 semantic inits
    formatter: V2CopticFormatter
    koine_inventory: KoineLoanInventory


_VERSE_N_TAG_RE = re.compile(r"<verse_n\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z0-9_:\-]+)="([^"]*)"')
_WS_RE = re.compile(r"\s+")
_ASCII_OCR_RE = re.compile(r"[A-Za-z0-9]")


_IBM1_NULL = "<NULL>"
_IBM1_CONTENT_POS: frozenset[str] = frozenset({"N-", "V-", "A-", "D-"})


def _ccl_entry_num(entry_id: str) -> int:
    return (
        int(entry_id[1:])
        if entry_id.startswith("C") and entry_id[1:].isdigit()
        else -999
    )


def discover_homograph_disambiguations(
    bitext_units: Sequence[tuple[CopticUnit, GreekUnit]],
    inflector: GreekInflector,
    ccl_ms: MultiSenseCclLexicon | None,
    *,
    ccl_loan_forms: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[str]]:
    """Discover genuine cross-POS homographs data-driven from train bitext + CCL.

    Returns ``(homograph_num_forms, homograph_nv_forms)`` in Coptic script:
    - ``NUM`` homographs: ``freq(NUM) >= 10`` and ``freq(non-NUM) >= 10``.
    - ``N/V`` homographs: ``freq(N) >= 15``, ``freq(V) >= 15``, not a Greek loan,
      disjoint top-1 content Greek 4-char PMI stems, AND at least one CCL ``N``
      entry independent of the ``V`` entry (not ``N_id in [V_id, V_id+2]``).
    """
    pos_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    for cu, _gu in bitext_units:
        for m in cu.morphemes:
            if m.pos == "PUNCT":
                continue
            f = clean_coptic_token(m.norm)
            if len(f) >= 2:
                pos_cnt[f][coarse_coptic_pos(m.pos)] += 1

    num_forms = frozenset(
        f
        for f, cnt in pos_cnt.items()
        if cnt["NUM"] >= 10 and sum(v for k, v in cnt.items() if k != "NUM") >= 10
    )
    nv_cands = {
        f
        for f, cnt in pos_cnt.items()
        if cnt["N"] >= 15
        and cnt["V"] >= 15
        and greekify_coptic(f).lower() not in ccl_loan_forms
    }
    if not nv_cands:
        return num_forms, frozenset()

    g_df: Counter[str] = Counter()
    fp_df: Counter[tuple[str, str]] = Counter()
    co: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for cu, gu in bitext_units:
        g_content: set[str] = set()
        for t in gu.tokens:
            if t.morph.pos in _IBM1_CONTENT_POS:
                lem = strip_greek_to_bare(t.lemma or t.normalized or t.surface)
                if len(lem) >= 3:
                    g_content.add(lem)
            elif t.morph.pos == "UNK":
                ana = inflector.analyze_surface(t.normalized or t.surface)
                if ana and ana[0][1].pos in _IBM1_CONTENT_POS:
                    lem = strip_greek_to_bare(ana[0][0])
                    if len(lem) >= 3:
                        g_content.add(lem)
        for g in g_content:
            g_df[g] += 1
        seen_fp: set[tuple[str, str]] = set()
        for m in cu.morphemes:
            if m.pos == "PUNCT":
                continue
            f = clean_coptic_token(m.norm)
            cp = coarse_coptic_pos(m.pos)
            if f in nv_cands and cp in {"N", "V"}:
                seen_fp.add((f, cp))
        for fp in seen_fp:
            fp_df[fp] += 1
            for g in g_content:
                co[fp][g] += 1

    nv_forms: set[str] = set()
    for f in sorted(nv_cands):
        co_n = co.get((f, "N"))
        co_v = co.get((f, "V"))
        if not co_n or not co_v or fp_df[(f, "N")] == 0 or fp_df[(f, "V")] == 0:
            continue
        top_n = max(
            co_n.items(),
            key=lambda kv: (kv[1] ** 1.5) / (fp_df[(f, "N")] * (g_df[kv[0]] + 10)),
        )[0]
        top_v = max(
            co_v.items(),
            key=lambda kv: (kv[1] ** 1.5) / (fp_df[(f, "V")] * (g_df[kv[0]] + 10)),
        )[0]
        if top_n[:4] == top_v[:4]:
            continue
        if ccl_ms is not None:
            n_nums = {
                _ccl_entry_num(s.entry_id)
                for s in ccl_ms.senses_by_key.get((f, "N"), ())
            }
            v_nums = {
                _ccl_entry_num(s.entry_id)
                for s in ccl_ms.senses_by_key.get((f, "V"), ())
            }
            if not any(not any(0 <= (n - v) <= 2 for v in v_nums) for n in n_nums):
                continue
        nv_forms.add(f)

    return num_forms, frozenset(nv_forms)


def _regular_noun_acc_sg(g_nom: str, gender: str) -> str | None:
    """Return exact regular Koine accusative singular, or ``None`` if uncertain."""
    bare = strip_greek_to_bare(g_nom)
    if len(bare) < 3:
        return None
    if gender == "N" and (bare.endswith("ον") or bare.endswith("μα")):
        return g_nom
    if gender in {"M", "F"} and bare.endswith("ος"):
        return g_nom[:-1] + "ν"
    if gender == "M" and (bare.endswith("ης") or bare.endswith("ας")):
        return g_nom[:-1] + "ν"
    if gender == "F" and bare.endswith("ις"):
        return g_nom[:-1] + "ν"
    if gender == "F" and (bare.endswith("α") or bare.endswith("η")):
        return g_nom + "ν"
    if gender == "M" and g_nom.endswith("ών"):
        return g_nom[:-2] + "ῶνα"
    return None


def _regular_verb_pres_3s_inf(g_lem: str) -> tuple[str | None, str | None]:
    """Return exact regular Koine ``(3s_pres, pres_inf)``, or ``(None, None)``."""
    bare = strip_greek_to_bare(g_lem)
    if len(bare) < 3:
        return None, None
    if g_lem.endswith("έω"):
        stem = g_lem[:-2]
        return stem + "εῖ", stem + "εῖν"
    if g_lem.endswith("άω"):
        stem = g_lem[:-2]
        return stem + "ᾷ", stem + "ᾶν"
    if g_lem.endswith("όω"):
        stem = g_lem[:-2]
        return stem + "οῖ", stem + "οῦν"
    if g_lem.endswith("έομαι"):
        stem = g_lem[:-5]
        return stem + "εῖται", stem + "εῖσθαι"
    if g_lem.endswith("άομαι"):
        stem = g_lem[:-5]
        return stem + "ᾶται", stem + "ᾶσθαι"
    if g_lem.endswith("ομαι") and not g_lem.endswith("όομαι"):
        stem = g_lem[:-4]
        return stem + "εται", stem + "εσθαι"
    if g_lem.endswith("ω") and not g_lem.endswith(("έω", "άω", "όω")):
        stem = g_lem[:-1]
        return stem + "ει", stem + "ειν"
    return None, None


def build_contextual_loan_frames(
    ccl_loans: CclLexicon,
    train_inf: GreekInflector,
    bitext_word_freq: dict[str, int],
    *,
    max_bitext_freq: int = 5,
    max_frames_per_entry: int = 4,
) -> list[tuple[str, str]]:
    """Synthesize grammatical Sahidic<->Koine carrier frames for rare DDGLC loans."""
    frames: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    nom_art_map = {"M": "ὁ", "F": "ἡ", "N": "τὸ"}
    acc_art_map = {"M": "τὸν", "F": "τὴν", "N": "τὸ"}

    def _add(src: str, tgt_raw: str) -> int:
        tgt = format_greek_natural_text(tgt_raw)
        if not src or not tgt or has_greek_ocr_defect(tgt):
            return 0
        key = (src, tgt)
        if key in seen:
            return 0
        seen.add(key)
        frames.append(key)
        return 1

    for c_key, entries in sorted(ccl_loans._loanwords.items()):
        if not entries or entries[0].coptic_lemma != c_key:
            continue
        g_key = greekify_coptic(clean_coptic_token(c_key)).lower()
        if (
            len(g_key) < 3
            or g_key in CORE_NATIVE_COPTIC_WORDS
            or bitext_word_freq.get(g_key, 0) >= max_bitext_freq
        ):
            continue
        entry = entries[0]
        g_lem_acute = normalize_greek_target(entry.greek_lemma)
        if not g_lem_acute or " " in g_lem_acute:
            continue

        added = 0
        if entry.greek_pos == "N-":
            gender = (
                train_inf.lemma_gender(g_lem_acute)
                or entry.gender
                or _guess_gender_from_suffix(g_lem_acute)
                or "M"
            )
            c_art = "τ" if gender == "F" else "π"
            c_cop = "τε" if gender == "F" else "πε"
            g_nom_art = nom_art_map.get(gender, "ὁ")
            g_acc_art = acc_art_map.get(gender, "τὸν")
            g_acc = train_inf._paradigms.get(
                (g_lem_acute, f"N-:--AS{gender}-")
            ) or _regular_noun_acc_sg(g_lem_acute, gender)

            cand_frames: list[tuple[str, str]] = [
                (f"{c_art} {g_key}", f"{g_nom_art} {g_lem_acute}"),
                (f"{c_art} {g_key} {c_cop}", f"{g_nom_art} {g_lem_acute} ἐστίν"),
                (f"ουν ου {g_key} μμαυ", f"ἔστιν {g_lem_acute} ἐκεῖ"),
            ]
            if g_acc:
                cand_frames.extend(
                    [
                        (f"α ϥ ναυ ε υ {g_key}", f"εἶδεν {g_acc}"),
                        (
                            f"α ϥ ϭινε μ {c_art} {g_key}",
                            f"εὗρεν {g_acc_art} {g_acc}",
                        ),
                    ]
                )
            for s, t in cand_frames:
                if added >= max_frames_per_entry:
                    break
                added += _add(s, t)
        elif entry.greek_pos == "V-" and not g_key.startswith("ρ"):
            g_3s = (
                train_inf._paradigms.get((g_lem_acute, "V-:3PAI-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3PMI-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3PDI-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3PMS-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3PDS-S--"))
            )
            g_inf = (
                train_inf._paradigms.get((g_lem_acute, "V-:PAN------"))
                or train_inf._paradigms.get((g_lem_acute, "V-:PMN------"))
                or train_inf._paradigms.get((g_lem_acute, "V-:PDN------"))
            )
            reg_3s, reg_inf = _regular_verb_pres_3s_inf(g_lem_acute)
            g_3s = g_3s or reg_3s
            g_inf = g_inf or reg_inf
            g_3aor = (
                train_inf._paradigms.get((g_lem_acute, "V-:3AAI-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3AMI-S--"))
                or train_inf._paradigms.get((g_lem_acute, "V-:3ADI-S--"))
            )
            cand_v: list[tuple[str, str]] = []
            if g_3s:
                cand_v.append((f"ϥ ρ {g_key}", g_3s))
                cand_v.append((f"ϥ {g_key}", g_3s))
            if g_inf:
                cand_v.append((f"ϥ ουωϣ ε ρ {g_key}", f"θέλει {g_inf}"))
            if g_3aor:
                cand_v.append((f"α ϥ ρ {g_key}", g_3aor))
            for s, t in cand_v:
                if added >= max_frames_per_entry:
                    break
                added += _add(s, t)
    return frames


def build_empirical_cop_grc_lexicon(
    bitext_pairs: Sequence[tuple[str, str, str]],
    inflector: GreekInflector,
    *,
    ccl_loan_forms: frozenset[str] = frozenset(),
    known_greek_bare_words: frozenset[str] = frozenset(),
    iterations: int = 3,
) -> tuple[dict[str, list[tuple[str, float]]], list[tuple[str, str]]]:
    """Run leak-free content-only IBM-1 EM on clean NT+OT bitext.

    Returns ``(empirical_init_map, high_precision_native_pairs)`` strictly from
    parallel NT+OT training pairs (zero English-keyword Strong's hallucinations
    and zero function-word alignment pollution).
    """
    surf_cache: dict[str, tuple[str, str]] = {}

    def _analyze_grc(word: str) -> tuple[str, str]:
        cached = surf_cache.get(word)
        if cached is not None:
            return cached
        ana = inflector.analyze_surface(word)
        if ana:
            lem = format_greek_natural_text(ana[0][0]) or word
            res = (lem, ana[0][1].pos)
        else:
            res = (word, "UNK")
        surf_cache[word] = res
        return res

    sent_pairs: list[tuple[list[str], list[str]]] = []
    c_counts: Counter[str] = Counter()
    g_pos_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cooc: dict[str, set[str]] = defaultdict(set)

    for _uid, cop_s, grc_s in bitext_pairs:
        c_toks = list(
            dict.fromkeys(
                w for w in cop_s.split() if len(w) >= 2 and not w.startswith("<")
            )
        )
        g_lems: list[str] = []
        seen_g: set[str] = set()
        for gw in grc_s.split():
            lem, pos = _analyze_grc(gw)
            if not lem:
                continue
            g_pos_counts[lem][pos] += 1
            if (
                pos in _IBM1_CONTENT_POS or (pos == "UNK" and len(lem) >= 4)
            ) and lem not in seen_g:
                seen_g.add(lem)
                g_lems.append(lem)
        if not c_toks or not g_lems:
            continue
        c_toks.append(_IBM1_NULL)
        sent_pairs.append((c_toks, g_lems))
        for ct in c_toks:
            c_counts[ct] += 1
            cooc[ct].update(g_lems)

    # Uniform initialization over observed co-occurrences
    t_prob: dict[str, dict[str, float]] = {}
    for ct, gset in cooc.items():
        if c_counts[ct] < 2 or not gset:
            continue
        inv_n = 1.0 / float(len(gset))
        t_prob[ct] = {g: inv_n for g in gset}

    for _ in range(iterations):
        counts: dict[str, dict[str, float]] = {ct: {} for ct in t_prob}
        totals: dict[str, float] = {ct: 0.0 for ct in t_prob}
        for c_toks, g_lems in sent_pairs:
            active_c = [ct for ct in c_toks if ct in t_prob]
            if not active_c:
                continue
            for gl in g_lems:
                z = 0.15
                for ct in active_c:
                    z += t_prob[ct].get(gl, 0.0)
                inv_z = 1.0 / z
                for ct in active_c:
                    p = t_prob[ct].get(gl, 0.0)
                    if p > 0.0:
                        delta = p * inv_z
                        c_map = counts[ct]
                        c_map[gl] = c_map.get(gl, 0.0) + delta
                        totals[ct] += delta
        for ct, c_map in counts.items():
            tot = totals[ct]
            if tot <= 0.0:
                continue
            inv_t = 1.0 / tot
            # Prune tiny tail probabilities for speed & crisp alignment
            t_prob[ct] = {
                gl: val * inv_t for gl, val in c_map.items() if (val * inv_t) >= 0.01
            }

    known_ita = frozenset(
        fold_greek_itacism(w) for w in known_greek_bare_words if len(w) >= 5
    )
    init_map: dict[str, list[tuple[str, float]]] = {}
    native_pairs: list[tuple[str, str]] = []

    for ct, dist in sorted(t_prob.items()):
        if not dist or ct == _IBM1_NULL:
            continue
        ranked = sorted(dist.items(), key=lambda kv: -kv[1])
        top_init = [(gl, round(p, 4)) for gl, p in ranked[:3] if p >= 0.08]
        if top_init:
            init_map[ct] = top_init
        top_g, top_p = ranked[0]
        dom_pos = (
            g_pos_counts[top_g].most_common(1)[0][0] if g_pos_counts[top_g] else "UNK"
        )
        if (
            top_p >= 0.40
            and c_counts[ct] >= 3
            and dom_pos in _IBM1_CONTENT_POS
            and ct not in CORE_NATIVE_COPTIC_WORDS
            and ct not in ccl_loan_forms
            and not is_greek_loan_token(
                ct,
                known_greek_bare_words=known_greek_bare_words,
                known_greek_itacism=known_ita,
            )
        ):
            native_pairs.append((ct, top_g))

    return init_map, native_pairs


def _load_ot_brenton_english_map(
    ot_zip: Path, *, blind_policy: BlindExclusionPolicy
) -> dict[str, str]:
    """Extract clean Public Domain Brenton English translations from OT zip."""
    out: dict[str, str] = {}
    if not ot_zip.is_file():
        return out
    with zipfile.ZipFile(ot_zip) as archive:
        for info in archive.infolist():
            m = _TT_NAME_RE.match(Path(info.filename).name)
            if m is None:
                continue
            book, chapter = m.group(2), int(m.group(3))
            if blind_policy.is_excluded_ot_chapter(book, chapter):
                continue
            txt = archive.read(info).decode("utf-8", errors="replace")
            for vm in _VERSE_N_TAG_RE.finditer(txt):
                attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(vm.group(1))}
                vs_s = attrs.get("verse_n", "").strip()
                tr_raw = attrs.get("translation", "").strip()
                if not vs_s.isdigit() or not tr_raw or tr_raw == "...":
                    continue
                uid = f"ot.{book}.{chapter}.{int(vs_s)}"
                if blind_policy.is_excluded_unit_id(uid):
                    continue
                eng = _WS_RE.sub(" ", tr_raw).strip().lower()
                if 3 <= len(eng.split()) <= 55:
                    out[uid] = eng
    return out


def _extract_aligned_clause_subpairs(
    cu: CopticUnit,
    gu: GreekUnit,
    formatter: V2CopticFormatter,
) -> list[tuple[str, str, str]]:
    """Extract high-precision sub-verse clause pairs when punct or `ⲁⲩⲱ`/`καὶ` align."""

    def _split_coptic(split_conj: bool) -> list[list[CopticMorpheme]]:
        segs: list[list[CopticMorpheme]] = []
        cur: list[CopticMorpheme] = []
        for m in cu.morphemes:
            if m.pos == "PUNCT":
                if cur:
                    segs.append(cur)
                    cur = []
                continue
            if (
                split_conj
                and len(cur) >= 4
                and clean_coptic_token(m.norm)
                in {
                    "ⲁⲩⲱ",
                    "ⲁⲗⲗⲁ",
                }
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
        for tok in gu.tokens:
            raw_surf = tok.surface or ""
            if tok.morph.pos == "X-":
                if cur:
                    segs.append(cur)
                    cur = []
                continue
            w = format_greek_natural_text(tok.surface or tok.normalized or "")
            if split_kai and len(cur) >= 3 and w in {"καὶ", "καί", "ἀλλὰ", "ἀλλά"}:
                segs.append(cur)
                cur = [w]
                continue
            if w:
                cur.append(w)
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

    if not c_segs or len(c_segs) != len(g_segs):
        return []

    out: list[tuple[str, str, str]] = []
    for idx, (cm, gw) in enumerate(zip(c_segs, g_segs, strict=True)):
        if len(cm) < 4 or len(gw) < 3:
            continue
        ratio = len(cm) / max(len(gw), 1)
        if ratio < 0.6 or ratio > 4.2:
            continue
        c_s = formatter.format_morphemes(cm)
        g_s = " ".join(gw)
        if c_s and g_s:
            out.append((f"{cu.unit_id}.cl{idx}", c_s, g_s))
    return out


def load_resegmented_horner_nt(jsonl_path: Path) -> dict[str, CopticUnit]:
    """Load neural-analyzed Horner NT units from ``horner_nt_v2.jsonl``."""
    out: dict[str, CopticUnit] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            unit = CopticUnit.model_validate_json(line)
            out[unit.unit_id] = unit
    return out


# General Sahidic <-> Koine antonym pairs for counterfactual swap augmentation
# (breaks fixed biblical collocations like `οἶνον νέον`, `οἱ πρῶτοι`, `μισεῖ/ἀγαπᾷ`).
_ANTONYM_SWAPS: tuple[tuple[str, str, str, str], ...] = (
    ("βρρε", "ας", "καινὸς", "παλαιὸς"),
    ("βρρε", "ας", "καινός", "παλαιός"),
    ("βρρε", "ας", "νέος", "παλαιός"),
    ("βρρε", "ας", "καινὸν", "παλαιὸν"),
    ("βρρε", "ας", "καινόν", "παλαιόν"),
    ("βρρε", "ας", "νέον", "παλαιόν"),
    ("ϣορπ", "ϩαε", "πρῶτος", "ἔσχατος"),
    ("ϣορπ", "ϩαε", "πρῶτοι", "ἔσχατοι"),
    ("ουοειν", "κακε", "φῶς", "σκότος"),
    ("ωνϩ", "μου", "ζωὴ", "θάνατος"),
    ("ωνϩ", "μου", "ζωή", "θάνατος"),
    ("ωνϩ", "μου", "ζωὴν", "θάνατον"),
    ("ωνϩ", "μου", "ζωήν", "θάνατον"),
    ("<V> με", "<V> μοστε", "ἀγαπᾷ", "μισεῖ"),
    ("<V> με", "<V> μοστε", "ἀγαπῶσιν", "μισοῦσιν"),
    ("με", "μοστε", "ἀγαπᾷ", "μισεῖ"),
    ("με", "μοστε", "ἀγαπῶσιν", "μισοῦσιν"),
    ("νοϭ", "κουι", "μέγας", "μικρός"),
    ("νοϭ", "κουι", "μέγαν", "μικρόν"),
)


def _has_whole_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\S){re.escape(phrase)}(?!\S)", text) is not None


def _replace_whole_phrase(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<!\S){re.escape(old)}(?!\S)", new, text, count=1)


def maybe_counterfactual_swap(
    cop_v2: str, grc: str, rng: random.Random
) -> tuple[str, str] | None:
    """Swap one matching whole-token antonym pair on both Coptic & Greek sides."""
    del rng
    for c1, c2, g1, g2 in _ANTONYM_SWAPS:
        if (
            _has_whole_phrase(cop_v2, c1)
            and _has_whole_phrase(grc, g1)
            and not _has_whole_phrase(cop_v2, c2)
            and not _has_whole_phrase(grc, g2)
        ):
            return (
                _replace_whole_phrase(cop_v2, c1, c2),
                _replace_whole_phrase(grc, g1, g2),
            )
        if (
            _has_whole_phrase(cop_v2, c2)
            and _has_whole_phrase(grc, g2)
            and not _has_whole_phrase(cop_v2, c1)
            and not _has_whole_phrase(grc, g1)
        ):
            return (
                _replace_whole_phrase(cop_v2, c2, c1),
                _replace_whole_phrase(grc, g2, g1),
            )
    return None


def collect_stage1_koine_sentences(
    *,
    repo_root: Path,
    blind_policy: BlindExclusionPolicy,
    seed: int = 42,
    val_size: int = 500,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], frozenset[str]]:
    """Collect clean Stage-1 Koine train/val sentences & MorphGNT bare verb stems."""
    dl = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    nt_train_ids = clean_nt_train_ids(split)
    verb_bare = extract_verb_bare_forms(dl / "morphgnt-sblgnt", nt_train_ids)

    raw_sentences: list[tuple[str, str, str]] = []  # (uid, domain, polytonic_grc)

    mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    for uid in sorted(nt_train_ids):
        gu = mg.get(uid)
        if gu is None:
            continue
        txt = format_greek_natural_lower(gu)
        if (
            txt
            and len(txt.split()) >= 3
            and not blind_policy.has_blocked_greek_overlap(txt)
        ):
            raw_sentences.append((uid, "nt", txt))

    sw_dir = dl / "lxx-swete" / "data"
    if sw_dir.is_dir():
        for txt_path in sorted(sw_dir.glob("*.txt")):
            parsed = parse_swete_file(
                txt_path, v6_hygiene=True, blind_policy=blind_policy
            )
            for (ch, vs), words in sorted(parsed.items()):
                txt = format_greek_natural_text(" ".join(words))
                if (
                    txt
                    and 4 <= len(txt.split()) <= 45
                    and is_clean_greek_sentence(txt, strict_v6=True)
                    and not has_greek_ocr_defect(txt)
                    and not blind_policy.has_blocked_greek_overlap(txt)
                ):
                    raw_sentences.append(
                        (f"sw.{txt_path.stem}.{ch}.{vs}", "swete", txt)
                    )

    for dom, sents in (
        ("af", load_apostolic_fathers_sentences(dl / "apostolic-fathers")),
        ("first1k", load_first1k_koine_sentences(dl / "first1k-koine-prose")),
    ):
        for uid, s in sents:
            txt = format_greek_natural_text(s)
            if (
                txt
                and 4 <= len(txt.split()) <= 45
                and is_clean_greek_sentence(txt, strict_v6=True)
                and not blind_policy.has_blocked_greek_overlap(txt)
            ):
                raw_sentences.append((uid, dom, txt))

    rng = random.Random(seed)
    rng.shuffle(raw_sentences)
    return raw_sentences[val_size:], raw_sentences[:val_size], verb_bare


def make_stage1_epoch_examples(
    *,
    raw_sentences: Sequence[tuple[str, str, str]],
    verb_bare: frozenset[str],
    koine_inventory: KoineLoanInventory | None,
    epoch_seed: int,
    include_loan_pairs: bool = True,
) -> list[Seq2SeqExample]:
    """Generate freshly corrupted Stage-1 examples for one training epoch."""
    rng = random.Random(epoch_seed)
    out: list[Seq2SeqExample] = []
    for uid, dom, grc in raw_sentences:
        corrupted = corrupt_greek_sentence_for_stage1(
            grc,
            rng,
            rough_h_prob=0.65,
            light_verb_rho_prob=0.25,
            verb_bare_stems=verb_bare,
        )
        out.append(
            Seq2SeqExample(
                uid=uid,
                domain=dom,
                src=f"{TASK_UNACC2GRC} {corrupted}",
                tgt=grc,
            )
        )
    if include_loan_pairs and koine_inventory is not None:
        loan_pairs = build_koine_loan_training_pairs(
            koine_inventory, seed=epoch_seed, max_rough_pairs=8000
        )
        for idx, (src_l, tgt_l) in enumerate(loan_pairs):
            out.append(
                Seq2SeqExample(
                    uid=f"loan.{idx}",
                    domain="koine_loan",
                    src=f"{TASK_UNACC2GRC} {src_l}",
                    tgt=tgt_l,
                )
            )
    rng.shuffle(out)
    return out


def build_v2_dataset_bundle(
    *,
    repo_root: Path,
    horner_nt_jsonl: Path,
    blind_policy: BlindExclusionPolicy,
    koine_inventory: KoineLoanInventory,
    bt_jsonl: Path | None = None,
    ot_dev_size: int = 150,
    seed: int = 42,
) -> V2DatasetBundle:
    """Build the complete zero-leakage v2 Stage-2 Coptic<->Koine dataset bundle."""
    dl = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    nt_train_ids = clean_nt_train_ids(split)
    nt_dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }

    # 1. Load Sahidic OT x Swete LXX + Brenton Public Domain English
    #    (strictly filtering out "..." lacunae and ASCII OCR garbage!)
    ot_zip = dl / "sahidic-ot" / "sahidic.ot_TT.zip"
    ot_brenton = _load_ot_brenton_english_map(ot_zip, blind_policy=blind_policy)
    ot_pairs = load_ot_swete_pairs(
        tt_zip=ot_zip,
        swete_dir=dl / "lxx-swete",
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=blind_policy,
    )
    rng = random.Random(seed)
    ot_clean: list[tuple[CopticUnit, GreekUnit]] = []
    for cu, gu in ot_pairs:
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in cu.morphemes
            if m.pos != "PUNCT"
        ):
            continue
        g_txt = format_greek_natural_lower(gu)
        if (
            not g_txt
            or not is_clean_greek_sentence(g_txt, strict_v6=True)
            or has_greek_ocr_defect(g_txt)
        ):
            continue
        if blind_policy.should_exclude_coptic_unit(cu):
            continue
        if blind_policy.should_exclude_greek_text(g_txt, unit_id=gu.unit_id):
            continue
        n_gw = len(g_txt.split())
        n_cm = sum(1 for m in cu.morphemes if m.pos != "PUNCT")
        if n_gw >= 6 and (n_cm / max(n_gw, 1) < 0.45 or n_cm / max(n_gw, 1) > 4.5):
            continue
        ot_clean.append((cu, gu))
    rng.shuffle(ot_clean)
    ot_dev_units = ot_clean[:ot_dev_size]
    ot_train_units = ot_clean[ot_dev_size:]

    # 2. Load open-licensed Scriptorium literary Sahidic + Apophthegmata (`cop <-> en`)
    lit_sents = load_scriptorium_lit_sentences(
        dl / "scriptorium-sahidic-lit", blind_policy=blind_policy
    )
    lit_coptic_units: list[tuple[CopticUnit, str]] = []
    for s_idx, sent in enumerate(lit_sents):
        en = (sent.english_translation or "").strip()
        if not en or len(en.split()) < 3 or len(en.split()) > 60:
            continue
        morphs: list[CopticMorpheme] = []
        for g_seq, grp in enumerate(sent.groups):
            for norm, lem, pos, lang in grp.morphemes:
                morphs.append(
                    CopticMorpheme(
                        group_seq=g_seq, norm=norm, lemma=lem, pos=pos, lang=lang
                    )
                )
        if not morphs:
            continue
        cu = CopticUnit(
            unit_id=f"{sent.doc_id}.s{s_idx}",
            source_id=sent.source_id,
            book=sent.corpus,
            chapter=0,
            verse=s_idx,
            original_text="",
            normalized_text="",
            morphemes=morphs,
        )
        lit_coptic_units.append((cu, en))

    ap_dir = dl / "apophthegmata-patrum"
    if ap_dir.is_dir():
        for ap_u in load_apophthegmata_corpus(ap_dir, blind_policy=blind_policy):
            en = (ap_u.english or "").strip()
            if en and 3 <= len(en.split()) <= 60 and ap_u.coptic.morphemes:
                lit_coptic_units.append((ap_u.coptic, en))

    # Build attested native Coptic word set from clean OT + Lit to guard bound-group
    # proper-noun/loanword over-split repair on Horner NT (`ⲛⲓ+ⲕⲟⲇⲏⲙⲟⲥ`, etc.).
    attested_coptic_counts: Counter[str] = Counter()
    for cu_tmp in [c for c, _ in ot_train_units] + [c for c, _ in lit_coptic_units]:
        for m in cu_tmp.morphemes:
            if m.pos != "PUNCT":
                g_m = greekify_coptic(clean_coptic_token(m.norm)).lower()
                if g_m:
                    attested_coptic_counts[g_m] += 1
    attested_coptic_words = frozenset(
        w for w, cnt in attested_coptic_counts.items() if cnt >= 3
    )

    # 3. Load neural-analyzed Horner NT & MorphGNT Greek (repairing bound-group splits)
    horner_by_id = load_resegmented_horner_nt(horner_nt_jsonl)
    mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    nt_train_units: list[tuple[CopticUnit, GreekUnit]] = []
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    for uid in sorted(horner_by_id):
        cu = repair_bound_group_loan_oversplits(
            horner_by_id[uid],
            known_greek_bare_words=koine_inventory.bare_greek_words,
            attested_coptic_words=attested_coptic_words,
        )
        gu = mg.get(uid)
        if gu is None:
            continue
        if uid in nt_train_ids:
            assert_clean_training_unit(
                uid, source_id="copsahhorner", blind_policy=blind_policy
            )
            nt_train_units.append((cu, gu))
        elif uid in nt_dev_ids:
            nt_dev_units.append((cu, gu))

    # 4. Pre-load train-only MorphGNT inflector & canonicalized CCL lexicons
    #    so selective data-driven homograph disambiguation is fit strictly on
    #    clean train units BEFORE formatting any bitext!
    ccl_xml = dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    strongs_xml = dl / "strongs-greek" / "strongsgreek.xml"
    canon_grc_lemmas = build_canonical_greek_lemmas(
        dl / "morphgnt-sblgnt", nt_train_ids
    )
    train_inf = GreekInflector.build(
        morphgnt_dir=dl / "morphgnt-sblgnt",
        exclude_unit_ids=set(mg) - nt_train_ids,
    )
    ccl_loans: CclLexicon | None = None
    ccl_ms: MultiSenseCclLexicon | None = None
    ccl_loan_forms_set: set[str] = set()
    if ccl_xml.is_file():
        ccl_loans = CclLexicon.from_tei_xml(
            ccl_xml,
            canonical_greek_lemmas=canon_grc_lemmas,
            clean_abbrevs=True,
            canonicalize_euo_verbs=True,
            clean_short_stubs=True,
        )
        for c_key, entries in ccl_loans._loanwords.items():
            g_key = greekify_coptic(clean_coptic_token(c_key)).lower()
            if g_key and entries and g_key not in CORE_NATIVE_COPTIC_WORDS:
                ccl_loan_forms_set.add(g_key)
        ccl_ms = MultiSenseCclLexicon.from_tei_xml(ccl_xml)
        for (orth_raw, _cpos), s_recs in ccl_ms.senses_by_key.items():
            if any(sr.greek_etym is not None for sr in s_recs):
                g_l = greekify_coptic(orth_raw).lower()
                if g_l and g_l not in CORE_NATIVE_COPTIC_WORDS:
                    ccl_loan_forms_set.add(g_l)

    homograph_num_forms, homograph_nv_forms = discover_homograph_disambiguations(
        [*nt_train_units, *ot_train_units],
        train_inf,
        ccl_ms,
        ccl_loan_forms=frozenset(ccl_loan_forms_set),
    )

    # Fit clean selectively-disambiguated V2CopticFormatter on clean train units!
    # Pass Greek noun/loan stems (in Coptic script) so `ϯⲕⲁⲣⲡⲟⲥ` -> `ϯ καρπος`
    # always splits cleanly regardless of corpus frequency.
    greek_coptic_nouns: set[str] = set()
    for bw in koine_inventory.bare_greek_words:
        if len(bw) >= 4:
            cs = clean_coptic_token(degreekify_coptic(bw))
            if len(cs) >= 4:
                greek_coptic_nouns.add(cs)
    formatter = V2CopticFormatter.fit(
        [c for c, _ in nt_train_units]
        + [c for c, _ in ot_train_units]
        + [c for c, _ in lit_coptic_units],
        greek_verb_stems=koine_inventory.coptic_verb_stems,
        greek_noun_stems=greek_coptic_nouns,
        use_pos_tags=False,
        homograph_num_forms=homograph_num_forms,
        homograph_nv_forms=homograph_nv_forms,
    )

    def _fmt_pairs(
        pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    ) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for cu, gu in pairs:
            c_str = formatter.format_unit(cu)
            g_str = format_greek_natural_lower(gu)
            if c_str and g_str:
                out.append((cu.unit_id, c_str, g_str))
        return out

    nt_train = _fmt_pairs(nt_train_units)
    nt_dev = _fmt_pairs(nt_dev_units)
    ot_train = _fmt_pairs(ot_train_units)
    ot_dev = _fmt_pairs(ot_dev_units)

    # Extract high-precision aligned clause sub-pairs separately for NT & OT
    nt_clause_train: list[tuple[str, str, str]] = []
    for cu, gu in nt_train_units:
        nt_clause_train.extend(_extract_aligned_clause_subpairs(cu, gu, formatter))
    ot_clause_train: list[tuple[str, str, str]] = []
    for cu, gu in ot_train_units:
        ot_clause_train.extend(_extract_aligned_clause_subpairs(cu, gu, formatter))
    clause_train = [*nt_clause_train, *ot_clause_train]

    # Extract consecutive 2-verse windows (strictly within train units, same book+ch!)
    window_train: list[tuple[str, str, str]] = []
    for unit_pool in (nt_train_units, ot_train_units):
        by_bcv: dict[tuple[str, int, int], tuple[str, str, str]] = {}
        for cu, gu in unit_pool:
            c_str = formatter.format_unit(cu)
            g_str = format_greek_natural_lower(gu)
            if c_str and g_str and cu.chapter > 0 and cu.verse > 0:
                by_bcv[(cu.book, cu.chapter, cu.verse)] = (cu.unit_id, c_str, g_str)
        for (bk, ch, vs), (uid1, c1, g1) in sorted(by_bcv.items()):
            nxt = by_bcv.get((bk, ch, vs + 1))
            if nxt is None:
                continue
            uid2, c2, g2 = nxt
            comb_c = f"{c1} {c2}"
            comb_g = f"{g1} {g2}"
            if len(comb_c.split()) <= 95 and len(comb_g.split()) <= 65:
                window_train.append((f"{uid1}+{uid2}", comb_c, comb_g))

    # Keep non-biblical literary/Apophthegmata Coptic-English SEPARATE from Brenton OT!
    lit_cop_en = [
        (cu.unit_id, formatter.format_unit(cu), en.lower())
        for cu, en in lit_coptic_units
        if formatter.format_unit(cu)
    ]
    ot_cop_en: list[tuple[str, str, str]] = []
    en_grc_bridge: list[tuple[str, str]] = []
    for uid, c_str, g_str in ot_train:
        eng = ot_brenton.get(uid)
        if eng:
            en_grc_bridge.append((eng, g_str))
            ot_cop_en.append((f"ot_en.{uid}", c_str, eng))

    # 5. Optional Patristic/First1K/unaligned-Swete back-translation pairs
    bt_train: list[tuple[str, str, str]] = []
    if bt_jsonl is not None and bt_jsonl.is_file():
        with bt_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                uid = str(rec["uid"])
                cop_v2 = str(rec["cop_v2"]).strip()
                grc = format_greek_natural_text(str(rec["grc"]).strip())
                if not cop_v2 or not grc:
                    continue
                if blind_policy.has_blocked_greek_overlap(grc):
                    continue
                bt_train.append((uid, cop_v2, grc))

    # 6. Empirical NT+OT IBM-1 native grounding + DDGLC Greek loans + clean EN bridge
    #    (ZERO noisy CCL->Strong's English-keyword Coptic->Greek pairs!)
    ccl_multisense_cop_en: list[tuple[str, str]] = []
    ccl_native_set: set[str] = set()
    ccl_verified_loan_pairs: list[tuple[str, str]] = []
    ccl_headword_loan_pairs: list[tuple[str, str]] = []
    known_grc_itacism = frozenset(
        fold_greek_itacism(w) for w in koine_inventory.bare_greek_words if len(w) >= 5
    )
    bitext_word_freq: dict[str, int] = {}
    bitext_grc_word_freq: dict[str, int] = {}
    for _, c_s, _ in nt_train + ot_train:
        for w in c_s.split():
            bitext_grc_word_freq[w] = bitext_grc_word_freq.get(w, 0) + 1
            bitext_word_freq[w] = bitext_word_freq.get(w, 0) + 1
    for _, c_s, _ in lit_cop_en:
        for w in c_s.split():
            bitext_word_freq[w] = bitext_word_freq.get(w, 0) + 1

    # 6a. Collect verified canonicalized DDGLC Greek loanwords + contextual frames
    contextual_loan_frames: list[tuple[str, str]] = []
    if ccl_loans is not None:
        seen_cl: set[tuple[str, str]] = set()
        seen_hw: set[tuple[str, str]] = set()
        for c_key, entries in sorted(ccl_loans._loanwords.items()):
            g_key = greekify_coptic(clean_coptic_token(c_key)).lower()
            if not g_key or not entries or g_key in CORE_NATIVE_COPTIC_WORDS:
                continue
            g_lem = format_greek_natural_text(entries[0].greek_lemma)
            if not g_lem or len(g_key) < 3:
                continue
            is_headword = entries[0].coptic_lemma == c_key
            if (g_key, g_lem) not in seen_cl:
                seen_cl.add((g_key, g_lem))
                ccl_verified_loan_pairs.append((g_key, g_lem))
            if is_headword and (g_key, g_lem) not in seen_hw:
                seen_hw.add((g_key, g_lem))
                ccl_headword_loan_pairs.append((g_key, g_lem))
            # Also include Nag Hammadi `ρ <verb_stem>` frame for DDGLC verb loanwords
            if entries[0].greek_pos == "V-" and not g_key.startswith("ρ"):
                rho_pair = (f"ρ {g_key}", g_lem)
                if rho_pair not in seen_cl:
                    seen_cl.add(rho_pair)
                    ccl_verified_loan_pairs.append(rho_pair)
                if is_headword and rho_pair not in seen_hw:
                    seen_hw.add(rho_pair)
                    ccl_headword_loan_pairs.append(rho_pair)
        contextual_loan_frames = build_contextual_loan_frames(
            ccl_loans,
            train_inf,
            bitext_grc_word_freq,
            max_bitext_freq=5,
            max_frames_per_entry=4,
        )

    # 6b. Clean authentic English bridge: CCL English glosses (<COP2EN>) + Strong's
    #     English -> Greek (<EN2GRC>). NEVER synthesize 1-to-1 Coptic->Greek via
    #     English keyword matching!
    if strongs_xml.is_file():
        en_grc_bridge.extend(load_strongs_english_greek_pairs(strongs_xml))

    if ccl_ms is not None:
        seen_ccl_en: set[tuple[str, str]] = set()
        for (orth_raw, cpos), s_recs in sorted(ccl_ms.senses_by_key.items()):
            g_o = greekify_coptic(orth_raw).lower()
            if not g_o or len(g_o) < 2:
                continue
            en_senses: list[str] = []
            for sr in s_recs:
                for g_en in sr.english_glosses:
                    if g_en not in en_senses:
                        en_senses.append(g_en)
            if en_senses:
                c_tok = (
                    f"{pos_marker_for(cpos)} {g_o}"
                    if (formatter.use_pos_tags and pos_marker_for(cpos))
                    else g_o
                )
                en_str = " ; ".join(en_senses[:5]).lower()
                if (c_tok, en_str) not in seen_ccl_en:
                    seen_ccl_en.add((c_tok, en_str))
                    ccl_multisense_cop_en.append((c_tok, en_str))
            if (
                " " not in g_o
                and all(ch.isalpha() and not ch.isascii() for ch in g_o)
                and g_o not in ccl_loan_forms_set
                and not any(sr.greek_etym is not None for sr in s_recs)
                and not is_greek_loan_token(
                    g_o,
                    known_greek_bare_words=koine_inventory.bare_greek_words,
                    known_greek_itacism=known_grc_itacism,
                )
            ):
                ccl_native_set.add(g_o)
        ccl_native_set.difference_update(ccl_loan_forms_set)

    # 6c. Leak-free content-only IBM-1 alignment on NT+OT train (grounds semantic
    #     inits for corpus-attested native tokens + clean native <COP2GRC> anchors!)
    empirical_init_map, empirical_native_cop_grc = build_empirical_cop_grc_lexicon(
        [*nt_train, *ot_train],
        train_inf,
        ccl_loan_forms=frozenset(ccl_loan_forms_set),
        known_greek_bare_words=koine_inventory.bare_greek_words,
        iterations=3,
    )
    ccl_rare_cop_grc = list(empirical_native_cop_grc)
    ccl_mono_cop_grc = [*empirical_native_cop_grc, *ccl_verified_loan_pairs]

    # Build native Coptic blocklist so synthesized koine_loan_pairs NEVER collides
    # with native Coptic words (`αν`, `ει`, `εις`, `εν`, `ουν`, `ου`, `ϩεν`, `ϩε`),
    # while NEVER blocking verified DDGLC loanwords (`αρνα`, `παραγε`, `μεγιστανος`).
    native_coptic_blocklist = (
        {
            w
            for w, cnt in bitext_word_freq.items()
            if cnt >= 5 and w not in ccl_loan_forms_set
        }
        | ccl_native_set
    ) - ccl_loan_forms_set

    koine_loan_pairs = [
        (src_l, format_greek_natural_text(tgt_l))
        for src_l, tgt_l in build_koine_loan_training_pairs(
            koine_inventory,
            seed=seed,
            max_rough_pairs=6000,
            use_pos_tags=formatter.use_pos_tags,
            native_coptic_blocklist=native_coptic_blocklist,
        )
        if format_greek_natural_text(tgt_l)
    ]
    # Add ALL verified DDGLC CCL Greek loanword pairs cleanly (never blocked except
    # by CORE_NATIVE_COPTIC_WORDS so `αρνα` / `μεγιστανος` / `παραγε` stay guaranteed!)
    seen_kl = set(koine_loan_pairs)
    for pair in ccl_verified_loan_pairs:
        if pair not in seen_kl:
            seen_kl.add(pair)
            koine_loan_pairs.append(pair)

    # True priority loan pool: primary DDGLC headword loanwords (+ `ρ <v>` frames)
    # + contextualized carrier frames for rare DDGLC headwords + 1,200 rough-`ϩ` /
    # `ρ`-verb Koine pairs so rare loanwords appear in real grammatical clauses!
    priority_seen = set(ccl_headword_loan_pairs)
    ctx_dedup: list[tuple[str, str]] = []
    for pair in contextual_loan_frames:
        if pair not in priority_seen:
            priority_seen.add(pair)
            ctx_dedup.append(pair)
    extra_priority = [
        pair
        for pair in koine_loan_pairs
        if pair not in priority_seen and (pair[0].startswith("ρ ") or "ϩ" in pair[0])
    ]
    random.Random(seed + 71).shuffle(extra_priority)
    koine_priority_loan_pairs = [
        *ccl_headword_loan_pairs,
        *ctx_dedup,
        *extra_priority[:1200],
    ]

    return V2DatasetBundle(
        nt_train=nt_train,
        nt_dev=nt_dev,
        ot_train=ot_train,
        ot_dev=ot_dev,
        clause_train=clause_train,
        nt_clause_train=nt_clause_train,
        ot_clause_train=ot_clause_train,
        window_train=window_train,
        lit_cop_en=lit_cop_en,
        ot_cop_en=ot_cop_en,
        en_grc_bridge=en_grc_bridge,
        bt_train=bt_train,
        ccl_mono_cop_grc=ccl_mono_cop_grc,
        ccl_rare_cop_grc=ccl_rare_cop_grc,
        ccl_multisense_cop_en=ccl_multisense_cop_en,
        ccl_native_lemmas=sorted(ccl_native_set),
        ccl_loan_forms=frozenset(ccl_loan_forms_set),
        koine_loan_pairs=koine_loan_pairs,
        koine_priority_loan_pairs=koine_priority_loan_pairs,
        empirical_init_map=empirical_init_map,
        formatter=formatter,
        koine_inventory=koine_inventory,
    )


_DEMOTIC_CH = frozenset("ϣϥϧϩϫϭϯ")
_LOAN_V_SUF = ("ει", "αζε", "ιζε", "ευε", "υε")
_GREEK_DERIV_PREFS: tuple[str, ...] = ("ρεϥ", "μντ", "ϭιν", "ατ")


def _rotating_slice[T](
    items: Sequence[T],
    count: int,
    epoch_idx: int,
    *,
    shuffle_seed: int = 1009,
) -> list[T]:
    """Deterministic rotating slice guaranteeing 100% pool coverage across epochs."""
    n = len(items)
    if n == 0 or count <= 0:
        return []
    if count >= n:
        return list(items)
    perm = list(items)
    random.Random(shuffle_seed).shuffle(perm)
    start = (epoch_idx * count) % n
    end = start + count
    if end <= n:
        return perm[start:end]
    return [*perm[start:], *perm[: end - n]]


def _augment_sahidic_source(
    cop_v2: str,
    rng: random.Random,
    *,
    known_greek_bare: frozenset[str],
    known_greek_v_stems: frozenset[str],
    known_coptic_bases: frozenset[str],
    lv_aug_prob: float = 0.25,
    itacism_prob: float = 0.10,
    deriv_aug_prob: float = 0.15,
) -> str:
    """General Sahidic light-verb (`ρ`), loan itacism, & derivational prefix aug."""
    do_lv = rng.random() < lv_aug_prob
    do_deriv = deriv_aug_prob > 0.0 and rng.random() < deriv_aug_prob
    if not do_lv and not do_deriv:
        return cop_v2
    toks = cop_v2.split()
    out: list[str] = []
    changed = False
    n = len(toks)
    i = 0
    while i < n:
        tok = toks[i]
        # 1. Compositional derivational prefix splitting (`ρεϥ-`/`μντ-`/`ϭιν-`/`ατ-`)
        if do_deriv and len(tok) >= 5 and not tok.startswith("<"):
            split_done = False
            for pref in _GREEK_DERIV_PREFS:
                if tok.startswith(pref) and len(tok) >= len(pref) + 2:
                    rest = tok[len(pref) :]
                    if rest in known_coptic_bases:
                        out.append(pref)
                        out.append(rest)
                        changed = True
                        split_done = True
                        break
            if split_done:
                i += 1
                continue
        # 2. Nag Hammadi light-verb `ρ` before borrowed Greek verb + mild itacism
        if do_lv and len(tok) >= 5 and not tok.startswith("<"):
            prev_is_rho = bool(out and out[-1] == "ρ")
            no_dem = not any(ch in _DEMOTIC_CH for ch in tok)
            if no_dem and (
                tok in known_greek_v_stems
                or (tok in known_greek_bare and tok.endswith(_LOAN_V_SUF))
            ):
                if not prev_is_rho and not tok.startswith("ρ") and rng.random() < 0.65:
                    out.append("ρ")
                    changed = True
            if no_dem and tok in known_greek_bare and rng.random() < itacism_prob:
                if "ει" in tok:
                    tok = tok.replace("ει", "ι", 1)
                    changed = True
                elif "ι" in tok:
                    tok = tok.replace("ι", "ει", 1)
                    changed = True
        out.append(tok)
        i += 1
    return " ".join(out) if changed else cop_v2


def sample_epoch_examples(
    bundle: V2DatasetBundle,
    *,
    direction: str = "both",  # "fwd" | "rev" | "both"
    epoch_seed: int = 42,
    epoch_idx: int | None = None,
    include_english_bridge: bool = True,
    stage1_koine_pool: tuple[Sequence[tuple[str, str, str]], frozenset[str]]
    | None = None,
    n_unacc_per_epoch: int = 4000,
) -> list[Seq2SeqExample]:
    """Assemble ONE balanced training epoch (~61-68% forward bitext, 100% rotating)."""
    rng = random.Random(epoch_seed)
    ep_i = epoch_idx if epoch_idx is not None else max(0, epoch_seed)
    known_grc = bundle.koine_inventory.bare_greek_words
    known_v_stems = frozenset(
        greekify_coptic(s).lower() for s in bundle.koine_inventory.coptic_verb_stems
    )
    known_cop_bases = frozenset(
        greekify_coptic(norm).lower()
        for (norm, pos), cnt in bundle.formatter.norm_pos_counts.items()
        if cnt >= 3 and pos in {"N", "V", "VSTAT"}
    )
    out: list[Seq2SeqExample] = []

    def _add_fwd_rows(
        rows: Sequence[tuple[str, str, str]],
        domain: str,
        *,
        allow_counterfactual: bool = False,
        allow_aug: bool = True,
    ) -> None:
        for uid, cop, grc in rows:
            c_in = (
                _augment_sahidic_source(
                    cop,
                    rng,
                    known_greek_bare=known_grc,
                    known_greek_v_stems=known_v_stems,
                    known_coptic_bases=known_cop_bases,
                )
                if allow_aug
                else cop
            )
            out.append(
                Seq2SeqExample(
                    uid=uid, domain=domain, src=f"{TASK_COP2GRC} {c_in}", tgt=grc
                )
            )
            if allow_counterfactual and rng.random() < 0.50:
                swapped = maybe_counterfactual_swap(cop, grc, rng)
                if swapped is not None:
                    out.append(
                        Seq2SeqExample(
                            uid=f"{uid}.cf",
                            domain=f"{domain}_cf",
                            src=f"{TASK_COP2GRC} {swapped[0]}",
                            tgt=swapped[1],
                        )
                    )

    # 1. Forward <COP2GRC> bitext (~44k/ep): ~1:1 NT:OT + 100% NT clauses + 3k win
    if direction in {"fwd", "both"}:
        _add_fwd_rows(bundle.nt_train, "nt", allow_counterfactual=True)
        _add_fwd_rows(
            _rotating_slice(
                bundle.nt_train,
                int(len(bundle.nt_train) * 0.75),
                ep_i,
                shuffle_seed=101,
            ),
            "nt",
            allow_counterfactual=False,
        )
        _add_fwd_rows(bundle.ot_train, "ot", allow_counterfactual=True)
        if bundle.nt_clause_train:
            _add_fwd_rows(
                bundle.nt_clause_train,
                "nt_clause",
                allow_counterfactual=False,
            )
        if bundle.ot_clause_train:
            _add_fwd_rows(
                _rotating_slice(bundle.ot_clause_train, 3500, ep_i, shuffle_seed=103),
                "ot_clause",
                allow_counterfactual=False,
            )
        elif bundle.clause_train and not bundle.nt_clause_train:
            _add_fwd_rows(
                _rotating_slice(bundle.clause_train, 8500, ep_i, shuffle_seed=103),
                "clause",
                allow_counterfactual=False,
            )
        if bundle.window_train:
            _add_fwd_rows(
                _rotating_slice(bundle.window_train, 3000, ep_i, shuffle_seed=105),
                "window",
                allow_counterfactual=False,
            )
        if bundle.bt_train:
            _add_fwd_rows(
                _rotating_slice(bundle.bt_train, 8000, ep_i, shuffle_seed=107),
                "bt",
                allow_counterfactual=False,
                allow_aug=False,
            )

    # 2. Reverse <GRC2COP> (~8.8k/ep, 100% rotating across NT+OT+clauses+lex)
    if direction in {"rev", "both"}:
        rev_nt = (
            bundle.nt_train
            if direction == "rev"
            else _rotating_slice(bundle.nt_train, 3500, ep_i, shuffle_seed=401)
        )
        rev_ot = (
            bundle.ot_train
            if direction == "rev"
            else _rotating_slice(bundle.ot_train, 3500, ep_i, shuffle_seed=402)
        )
        rev_cl = (
            _rotating_slice(bundle.clause_train, 6000, ep_i, shuffle_seed=403)
            if direction == "rev"
            else _rotating_slice(bundle.clause_train, 1200, ep_i, shuffle_seed=403)
        )
        for uid, cop, grc in rev_nt:
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="nt_rev", src=f"{TASK_GRC2COP} {grc}", tgt=cop
                )
            )
        for uid, cop, grc in rev_ot:
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="ot_rev", src=f"{TASK_GRC2COP} {grc}", tgt=cop
                )
            )
        for uid, cop, grc in rev_cl:
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="clause_rev", src=f"{TASK_GRC2COP} {grc}", tgt=cop
                )
            )
        for idx, (c_tok, g_lem) in enumerate(
            _rotating_slice(bundle.ccl_rare_cop_grc, 300, ep_i, shuffle_seed=404)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"ccl_rev.{idx}",
                    domain="lex_rev",
                    src=f"{TASK_GRC2COP} {g_lem}",
                    tgt=c_tok,
                )
            )
        for idx, (src_l, tgt_l) in enumerate(
            _rotating_slice(
                bundle.koine_priority_loan_pairs, 300, ep_i, shuffle_seed=405
            )
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"loan_rev.{idx}",
                    domain="lex_rev",
                    src=f"{TASK_GRC2COP} {tgt_l}",
                    tgt=src_l,
                )
            )

    # 3. Trilingual Scriptorium+Apophthegmata/Brenton Coptic -> English -> Greek
    if include_english_bridge and direction in {"fwd", "both"}:
        for uid, cop, en in _rotating_slice(
            bundle.lit_cop_en, 5000, ep_i, shuffle_seed=501
        ):
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="lit_en", src=f"{TASK_COP2EN} {cop}", tgt=en
                )
            )
        for uid, cop, en in _rotating_slice(
            bundle.ot_cop_en, 1500, ep_i, shuffle_seed=504
        ):
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="ot_en", src=f"{TASK_COP2EN} {cop}", tgt=en
                )
            )
        for idx, (en, grc) in enumerate(
            _rotating_slice(bundle.en_grc_bridge, 3500, ep_i, shuffle_seed=502)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"en_grc.{idx}",
                    domain="en_grc",
                    src=f"{TASK_EN2GRC} {en}",
                    tgt=grc,
                )
            )
        for idx, (c_tok, en_g) in enumerate(
            _rotating_slice(bundle.ccl_multisense_cop_en, 2000, ep_i, shuffle_seed=503)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"ccl_en.{idx}",
                    domain="ccl_en",
                    src=f"{TASK_COP2EN} {c_tok}",
                    tgt=en_g,
                )
            )

    # 4. In-task rare anchors (3.0k) + Dedicated <LEX2GRC> (4.0k) + <UNACC2GRC>
    if direction in {"fwd", "both"}:
        # 4a. Strictly rare/unseen CCL (<COP2GRC>, never overrides high-freq!)
        for idx, (c_tok, g_lem) in enumerate(
            _rotating_slice(bundle.ccl_rare_cop_grc, 1200, ep_i, shuffle_seed=201)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"ccl_rare.{idx}",
                    domain="ccl_rare",
                    src=f"{TASK_COP2GRC} {c_tok}",
                    tgt=g_lem,
                )
            )
        # 4b. Priority DDGLC + contextual frames + rough-`ϩ`/`ρ` loan anchors
        for idx, (src_l, tgt_l) in enumerate(
            _rotating_slice(
                bundle.koine_priority_loan_pairs, 2500, ep_i, shuffle_seed=202
            )
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"loan.{idx}",
                    domain="koine_loan",
                    src=f"{TASK_COP2GRC} {src_l}",
                    tgt=tgt_l,
                )
            )
        # 4c. Dedicated <LEX2GRC> task: 100% rotating coverage of ALL CCL & Koine loans
        for idx, (c_tok, g_lem) in enumerate(
            _rotating_slice(bundle.ccl_mono_cop_grc, 1800, ep_i, shuffle_seed=204)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"lex_ccl.{idx}",
                    domain="lex_ccl",
                    src=f"{TASK_LEX2GRC} {c_tok}",
                    tgt=g_lem,
                )
            )
        for idx, (src_l, tgt_l) in enumerate(
            _rotating_slice(bundle.koine_loan_pairs, 2200, ep_i, shuffle_seed=205)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"lex_loan.{idx}",
                    domain="lex_loan",
                    src=f"{TASK_LEX2GRC} {src_l}",
                    tgt=tgt_l,
                )
            )
        # 4d. Continuous in-epoch <UNACC2GRC> Koine restoration (unacc + ϩ + ρ)
        if stage1_koine_pool is not None and n_unacc_per_epoch > 0:
            raw_sents, verb_bare = stage1_koine_pool
            sampled_raw = _rotating_slice(
                raw_sents, n_unacc_per_epoch, ep_i, shuffle_seed=301
            )
            out.extend(
                make_stage1_epoch_examples(
                    raw_sentences=sampled_raw,
                    verb_bare=verb_bare,
                    koine_inventory=None,
                    epoch_seed=epoch_seed + 777,
                    include_loan_pairs=False,
                )
            )

    rng.shuffle(out)
    return out
