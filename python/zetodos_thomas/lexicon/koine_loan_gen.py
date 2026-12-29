# SPDX-License-Identifier: Apache-2.0
"""Universal Koine Greek loanword stem harvester & Coptic-orthography generator.

Solves Coptic Greek-loanword translation from first principles (zero dictionary
lookup at inference!):
1. Harvests the FULL allowlisted Koine Greek vocabulary (~30k+ lemmas, ~3.5k+
   verbs) from MorphGNT train + Swete LXX train + Apostolic Fathers + First1K
   (Epictetus, Philo) + CCL TEI XML — strictly respecting NT holdout/dev and
   ``BlindExclusionPolicy``.
2. Deterministically maps polytonic Greek -> Coptic-orthography loan forms:
   - Unaccented lowercase Greek
   - Rough-breathing ``\u0314`` -> ``ϩ``-prefixed Coptic loan orthography
     (``ὅλως -> ϩολως``, ``ἡμέρα -> ϩημερα``, ``ὑβρίζω -> ϩυβριζε``,
      ``ἑρμηνεία -> ϩερμηνεια``)
   - Sahidic verbal borrowing endings + Nag Hammadi ``ρ <V> <stem>`` frames
     across ALL ~3,500+ Koine verbs (including zero-NT-frequency verbs!).
3. Provides ``is_greek_loan_token()`` — the accent-safe tokenizer guard that
   strips leading ``ϩ`` before checking Greek script/stems, preventing Greek
   loanwords from ever leaking into ungrounded Coptic-only vocabulary tokens.
"""

from __future__ import annotations

import random
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.coptic.representation import TAG_V, clean_coptic_token
from zetodos_thomas.greek.text import (
    degreekify_coptic,
    normalize_greek_target,
    strip_greek_to_bare,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import (
    load_apostolic_fathers_sentences,
    load_first1k_koine_sentences,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import parse_swete_file
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, build_canonical_greek_lemmas

_DEMOTIC_NON_H_RE = re.compile(r"[ϣϥϧϫϭϯ]")
_GREEK_ALPHA_ONLY_RE = re.compile(r"^[α-ως]+$")
_ROUGH_BREATHING = "\u0314"

# Core native Sahidic Coptic function words / short morphemes that happen to
# share spelling with Greek particles/letters (`αν` "not", `ει` "come",
# `εις` "behold!", `ουν` "there is", `ου` "a/an", `ϩν/ϩμ` "in", `ϩεν` "some",
# `να/νε` future/plural, `σε` "they/60", `με` "love/truth", `τε/πε` copula).
CORE_NATIVE_COPTIC_WORDS: frozenset[str] = frozenset(
    {
        "π",
        "τ",
        "ν",
        "μ",
        "α",
        "ε",
        "υ",
        "ι",
        "ρ",
        "σ",
        "κ",
        "ο",
        "ου",
        "να",
        "νε",
        "αν",
        "ετ",
        "ντ",
        "εντ",
        "ϩν",
        "ϩμ",
        "ϩε",
        "ϩεν",
        "ϩοου",
        "ϩι",
        "ϩα",
        "ϩω",
        "ει",
        "εις",
        "εν",
        "ετε",
        "ουν",
        "ουα",
        "μα",
        "τα",
        "πα",
        "πε",
        "τε",
        "σε",
        "με",
        "ναι",
        "παι",
        "ται",
        "μν",
        "μμν",
        "μμντ",
        "κω",
        "κα",
        "μο",
        "μου",
        "ον",
        "ερε",
        "νη",
        "τν",
        "πν",
    }
)


def fold_greek_itacism(word: str) -> str:
    """Fold Koine/Coptic vowel itacisms (`ει/η/υ->ι`, `αι->ε`, `οι->υ`) for matching."""
    return (
        word.lower()
        .replace("ς", "σ")
        .replace("ει", "ι")
        .replace("αι", "ε")
        .replace("οι", "ι")
        .replace("η", "ι")
        .replace("υ", "ι")
    )


def has_initial_rough_breathing(polytonic_word: str) -> bool:
    """Return True iff the first vowel/diphthong/rho carries Greek rough breathing."""
    if not polytonic_word:
        return False
    nfd = unicodedata.normalize("NFD", polytonic_word.lower())
    # Check initial cluster (first 2 base chars covers diphthongs like αἱ/οὑ/εὑ + ῥ)
    base_seen = 0
    for ch in nfd:
        if unicodedata.category(ch) == "Mn":
            if ch == _ROUGH_BREATHING and base_seen <= 2:
                return True
        else:
            if ch.isalpha():
                base_seen += 1
                if base_seen > 2:
                    break
    return False


def polytonic_to_coptic_loan_surface(
    polytonic_word: str, *, include_rough_h: bool = True
) -> str:
    """Map polytonic Koine Greek word to unified-script Coptic loanword surface."""
    bare = strip_greek_to_bare(polytonic_word)
    if not bare:
        return ""
    if include_rough_h and has_initial_rough_breathing(polytonic_word):
        return "ϩ" + bare
    return bare


def verb_lemma_to_coptic_borrowing_stems(polytonic_lemma: str) -> list[str]:
    """Generate authentic Sahidic Coptic loan-verb borrowing stems from a Greek lemma.

    Examples:
    - ``παρατηρέω`` -> ``['παρατηρει', 'παρατηρε']``
    - ``ἐπιθυμέω``  -> ``['επιθυμει', 'επιθυμε']``
    - ``ὑβρίζω``    -> ``['ϩυβριζε', 'υβριζε']``
    - ``παράγω``    -> ``['παραγε']``
    - ``χράομαι`` / ``χράω`` -> ``['χρω', 'χρα']``
    - ``παραιτέομαι`` -> ``['παραιτει', 'παραιτι']``
    - ``παραδέχομαι`` -> ``['παραδεχε']``
    - ``τιμάω`` -> ``['τιμα']``
    """
    bare = strip_greek_to_bare(polytonic_lemma)
    if len(bare) < 3:
        return []
    rough = has_initial_rough_breathing(polytonic_lemma)
    stems: list[str] = []

    def _add(s: str) -> None:
        if len(s) >= 2:
            if rough:
                hs = "ϩ" + s
                if hs not in stems:
                    stems.append(hs)
            if s not in stems:
                stems.append(s)

    if bare.endswith("εομαι"):
        root = bare[:-5]
        _add(root + "ει")
        _add(root + "ι")
    elif bare.endswith("αομαι"):
        root = bare[:-5]
        _add(root + "ω")
        _add(root + "α")
    elif bare.endswith("οομαι"):
        root = bare[:-5]
        _add(root + "ου")
    elif bare.endswith("ομαι"):
        root = bare[:-4]
        _add(root + "ε")
    elif bare.endswith("εω"):
        root = bare[:-2]
        _add(root + "ει")
        _add(root + "ε")
    elif bare.endswith("αω"):
        root = bare[:-2]
        _add(root + "α")
        _add(root + "ω")
    elif bare.endswith("οω"):
        root = bare[:-2]
        _add(root + "ου")
        _add(root + "ω")
    elif bare.endswith("υω"):
        root = bare[:-1]
        _add(root + "ε")
    elif bare.endswith("ω"):
        root = bare[:-1]
        _add(root + "ε")
    else:
        _add(bare)
    return stems


def is_greek_loan_token(
    unified_token: str,
    *,
    known_greek_bare_words: Collection[str] | None = None,
    known_greek_itacism: Collection[str] | None = None,
) -> bool:
    """Bulletproof tokenizer guard preventing Greek loans from entering Coptic vocab.

    Protects core native Coptic function words (`ϩν`, `ϩμ`, `ϩε`, `ϩεν`, `να`,
    `νε`, `αν`, `ετ`, `ου`, `ει`, `ουν`, `σε`, `με`, etc.) from false positives
    while catching rough-breathing `ϩ`-loans (`ϩολως`, `ϩυβριζε`, `ϩερμηνεια`),
    Greek verb stems (`παραγε`, `αναχωρει`), and itacism variants (`εξουσεια`,
    `παραδισος`, `επηθυμια`).
    """
    w = unified_token.lstrip("▁").strip().lower()
    if not w or w.startswith("<") or w in CORE_NATIVE_COPTIC_WORDS:
        return False
    # Any non-ϩ Demotic character (`ϣ ϥ ϧ ϫ ϭ ϯ`) marks a genuine native Coptic token
    if _DEMOTIC_NON_H_RE.search(w):
        return False
    # Handle rough-breathing `ϩ` + pure Greek letters (`ϩολως`, `ϩυβριζε`, `ϩημερα`)
    if w.startswith("ϩ"):
        tail = w[1:]
        if len(tail) < 3 or not _GREEK_ALPHA_ONLY_RE.match(tail):
            return False
        if known_greek_bare_words is None:
            return len(tail) >= 4
        if (
            tail in known_greek_bare_words
            or (tail.endswith("ε") and (tail[:-1] + "ω") in known_greek_bare_words)
            or (tail.endswith("ει") and (tail[:-2] + "εω") in known_greek_bare_words)
            or (tail.endswith("ει") and (tail[:-2] + "εομαι") in known_greek_bare_words)
        ):
            return True
        if known_greek_itacism is not None and len(tail) >= 5:
            return fold_greek_itacism(tail) in known_greek_itacism
        return False
    # Pure Greek-letter word (`παραγε`, `δυναμις`, `αναγκη`, `εμπορος`, `μεγιστανος`)
    if _GREEK_ALPHA_ONLY_RE.match(w):
        if len(w) < 3:
            return False
        if known_greek_bare_words is None:
            return len(w) >= 4
        if (
            w in known_greek_bare_words
            or (w.endswith("ε") and (w[:-1] + "ω") in known_greek_bare_words)
            or (w.endswith("ει") and (w[:-2] + "εω") in known_greek_bare_words)
            or (w.endswith("ει") and (w[:-2] + "εομαι") in known_greek_bare_words)
            or (w.endswith("α") and (w[:-1] + "αω") in known_greek_bare_words)
            or (w.endswith("ω") and (w[:-1] + "αω") in known_greek_bare_words)
            or (w.endswith("ι") and (w[:-1] + "εω") in known_greek_bare_words)
            or (w.endswith("ι") and (w[:-1] + "εομαι") in known_greek_bare_words)
        ):
            return True
        if known_greek_itacism is not None and len(w) >= 5:
            return fold_greek_itacism(w) in known_greek_itacism
        return False
    return False


@dataclass(frozen=True, slots=True)
class KoineLoanInventory:
    """Full allowlisted Koine Greek vocabulary harvested for v2 loanword training."""

    verb_lemmas: frozenset[str]  # Polytonic Koine Greek verb lemmas
    noun_adj_lemmas: frozenset[str]  # Polytonic Koine Greek noun/adj/adv lemmas
    function_words: frozenset[str]  # Polytonic Greek conjunctions/particles/preps
    rough_breathing_surfaces: frozenset[
        str
    ]  # Polytonic Koine words with rough breathing
    coptic_verb_stems: frozenset[str]  # Coptic-script verb stems for V2CopticFormatter
    bare_greek_words: frozenset[str]  # Bare Greek words/lemmas for tokenizer guard


def harvest_koine_loan_inventory(
    *,
    repo_root: Path,
    blind_policy: BlindExclusionPolicy,
) -> KoineLoanInventory:
    """Harvest the full allowlisted Koine vocabulary (zero holdout/blind leakage)."""
    dl = repo_root / "data" / "downloads"
    split = load_nt_split(
        repo_root / "data" / "training" / "splits" / "nt-split-v1.json"
    )
    nt_train_ids = clean_nt_train_ids(split)

    verbs: set[str] = set()
    nouns_adj: set[str] = set()
    func_words: set[str] = set()
    rough_words: set[str] = set()
    bare_words: set[str] = set()

    # 1. MorphGNT clean train (exact POS + lemma + surface)
    morphgnt = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    for uid, gu in sorted(morphgnt.items()):
        if uid not in nt_train_ids:
            continue
        for tok in gu.tokens:
            lem = normalize_greek_target(tok.lemma)
            surf = normalize_greek_target(tok.normalized or tok.surface)
            for w in (lem, surf):
                if not w:
                    continue
                bare = strip_greek_to_bare(w)
                if bare:
                    bare_words.add(bare)
                if has_initial_rough_breathing(w) and len(bare) >= 2:
                    rough_words.add(w)
            if not lem:
                continue
            pos = tok.morph.pos
            if pos == "V-":
                verbs.add(lem)
            elif pos in {"N-", "A-", "D-"}:
                nouns_adj.add(lem)
            elif pos in {"C-", "P-", "X-", "I-"}:
                func_words.add(lem)

    # 2. CCL TEI XML Greek loanword lemmas (DDGLC — cleaned of scribal stubs/abbrevs)
    ccl_xml = dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    if ccl_xml.is_file():
        canon_grc_lemmas = build_canonical_greek_lemmas(
            dl / "morphgnt-sblgnt", nt_train_ids
        )
        ccl = CclLexicon.from_tei_xml(
            ccl_xml,
            canonical_greek_lemmas=canon_grc_lemmas,
            clean_abbrevs=True,
            canonicalize_euo_verbs=True,
            clean_short_stubs=True,
        )
        for entries in ccl._loanwords.values():
            for e in entries:
                lem = normalize_greek_target(e.greek_lemma)
                if not lem:
                    continue
                bare = strip_greek_to_bare(lem)
                if bare:
                    bare_words.add(bare)
                if has_initial_rough_breathing(lem):
                    rough_words.add(lem)
                if e.greek_pos == "V-":
                    verbs.add(lem)
                elif e.greek_pos in {"C-", "P-", "I-"}:
                    func_words.add(lem)
                else:
                    nouns_adj.add(lem)

    # 2b. Strong's Greek XML (CC0 1.0 — ~5,600 clean Koine citation lemmas!)
    strongs_xml = dl / "strongs-greek" / "strongsgreek.xml"
    if strongs_xml.is_file():
        st_root = ET.parse(strongs_xml).getroot()
        for entry in st_root.iter("entry"):
            grk_el = entry.find("greek")
            if grk_el is None:
                continue
            raw_lem = grk_el.attrib.get("unicode", "").strip()
            lem = normalize_greek_target(raw_lem)
            if not lem or " " in lem:
                continue
            bare = strip_greek_to_bare(lem)
            if bare:
                bare_words.add(bare)
            if has_initial_rough_breathing(lem) and len(bare) >= 2:
                rough_words.add(lem)
            sdef_el = entry.find("strongs_def")
            sdef = (
                "".join(sdef_el.itertext()).strip().lower()
                if sdef_el is not None
                else ""
            )
            if bare.endswith(
                ("ω", "ομαι", "αμαι", "εμαι", "υμαι", "μι")
            ) or sdef.startswith("to "):
                verbs.add(lem.lower())
            elif len(bare) >= 2:
                nouns_adj.add(lem)

    # 3. Clean Swete LXX train (excluding locked Blind OT 120!)
    _infl_fut_sufs = ("θησομαι", "ησομαι", "σομαι", "ξομαι", "ψομαι")
    swete_dir = dl / "lxx-swete" / "data"
    if swete_dir.is_dir():
        for txt_path in sorted(swete_dir.glob("*.txt")):
            parsed = parse_swete_file(
                txt_path, v6_hygiene=True, blind_policy=blind_policy
            )
            for words in parsed.values():
                for raw_w in words:
                    w = normalize_greek_target(raw_w)
                    if not w:
                        continue
                    bare = strip_greek_to_bare(w)
                    if bare:
                        bare_words.add(bare)
                    if has_initial_rough_breathing(w) and len(bare) >= 2:
                        rough_words.add(w)
                    # Harvest citation-like Koine verb shapes (skipping future passives)
                    if (
                        bare.endswith(("εω", "ευω", "ιζω", "αζω", "εομαι", "αομαι"))
                        and not bare.endswith(_infl_fut_sufs)
                        and len(bare) >= 5
                    ):
                        verbs.add(w.lower())

    # 4. Non-biblical Koine prose (Apostolic Fathers + First1K Epictetus & Philo)
    for sent_list in (
        load_apostolic_fathers_sentences(dl / "apostolic-fathers"),
        load_first1k_koine_sentences(dl / "first1k-koine-prose"),
    ):
        for _uid, sent in sent_list:
            if blind_policy.has_blocked_greek_overlap(sent):
                continue
            for raw_w in normalize_greek_target(sent).split():
                bare = strip_greek_to_bare(raw_w)
                if bare:
                    bare_words.add(bare)
                if has_initial_rough_breathing(raw_w) and len(bare) >= 2:
                    rough_words.add(raw_w)
                if (
                    bare.endswith(("εω", "ευω", "ιζω", "αζω", "εομαι", "αομαι"))
                    and not bare.endswith(_infl_fut_sufs)
                    and len(bare) >= 5
                ):
                    verbs.add(raw_w.lower())

    # Build Coptic-script verb stem set for V2CopticFormatter's `ρ <V> <stem>` splitter
    coptic_stems: set[str] = set()
    for v_lem in verbs:
        for st in verb_lemma_to_coptic_borrowing_stems(v_lem):
            cs = clean_coptic_token(degreekify_coptic(st))
            if cs:
                coptic_stems.add(cs)
            bare_words.add(st.lstrip("ϩ"))

    return KoineLoanInventory(
        verb_lemmas=frozenset(verbs),
        noun_adj_lemmas=frozenset(nouns_adj),
        function_words=frozenset(func_words),
        rough_breathing_surfaces=frozenset(rough_words),
        coptic_verb_stems=frozenset(coptic_stems),
        bare_greek_words=frozenset(bare_words),
    )


def build_koine_loan_training_pairs(
    inv: KoineLoanInventory,
    *,
    seed: int = 42,
    max_rough_pairs: int = 8000,
    use_pos_tags: bool = False,
    native_coptic_blocklist: Collection[str] = (),
) -> list[tuple[str, str]]:
    """Build universal ``(coptic_v2_src, polytonic_greek_tgt)`` loanword pairs.

    Strictly skips short/native-Coptic homographs (`αν`, `ει`, `εις`, `εν`, `ου`,
    `ουν`, `ϩεν`, `ϩε`, `να`, `νε`, `σε`, `με`, etc.) so single-word loan pairs
    never poison core Coptic grammar.
    """
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    blocked = set(CORE_NATIVE_COPTIC_WORDS) | set(native_coptic_blocklist)
    # Authentic Coptic-borrowed Greek discourse particles allowed even at len<=3
    allowed_short_particles = frozenset({"δε", "γαρ", "μεν", "η", "ϩως", "γε"})

    def _add(src: str, tgt: str) -> None:
        if not src or not tgt:
            return
        if not src.startswith("ρ "):
            if src in blocked and src not in allowed_short_particles:
                return
            if len(src) <= 3 and src not in allowed_short_particles:
                return
        key = (src, tgt)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    # 1. Universal Koine verbs (`stem` + `ρ stem`, or `<V>`-tagged when requested)
    for v_lem in sorted(inv.verb_lemmas):
        for st in verb_lemma_to_coptic_borrowing_stems(v_lem):
            if len(st.lstrip("ϩ")) < 3:
                continue
            if use_pos_tags:
                _add(f"{TAG_V} {st}", v_lem)
                _add(f"ρ {TAG_V} {st}", v_lem)
            else:
                _add(st, v_lem)
                _add(f"ρ {st}", v_lem)

    # 2. Universal rough-breathing `ϩ` -> polytonic Greek (`ϩολως -> ὅλως`, etc.)
    rough_sorted = sorted(inv.rough_breathing_surfaces)
    rng.shuffle(rough_sorted)
    for rw in rough_sorted[:max_rough_pairs]:
        src = polytonic_to_coptic_loan_surface(rw, include_rough_h=True)
        if src.startswith("ϩ") and len(src) >= 4:
            _add(src, rw)

    # 3. Koine nouns / adjectives / adverbs (unaccented -> polytonic)
    for n_lem in sorted(inv.noun_adj_lemmas):
        src_h = polytonic_to_coptic_loan_surface(n_lem, include_rough_h=True)
        src_b = polytonic_to_coptic_loan_surface(n_lem, include_rough_h=False)
        _add(src_h, n_lem)
        if src_b != src_h:
            _add(src_b, n_lem)

    # 4. Greek conjunctions / particles / adverbs (`αλλα`, `ουτε`, `επει`, `ταχα`, etc.)
    for fw in sorted(inv.function_words):
        src_h = polytonic_to_coptic_loan_surface(fw, include_rough_h=True)
        src_b = polytonic_to_coptic_loan_surface(fw, include_rough_h=False)
        _add(src_h, fw)
        if src_b != src_h:
            _add(src_b, fw)

    return pairs


def corrupt_greek_sentence_for_stage1(
    polytonic_sentence: str,
    rng: random.Random,
    *,
    rough_h_prob: float = 0.65,
    light_verb_rho_prob: float = 0.25,
    verb_bare_stems: Collection[str] = (),
    use_pos_tags: bool = False,
) -> str:
    """Create a Stage-1 unaccented + ``ϩ`` + ``ρ`` input from a Koine sentence."""
    out: list[str] = []
    for tok in polytonic_sentence.split():
        bare = strip_greek_to_bare(tok)
        if not bare:
            continue
        use_h = has_initial_rough_breathing(tok) and rng.random() < rough_h_prob
        surf = ("ϩ" + bare) if use_h else bare
        if (
            light_verb_rho_prob > 0.0
            and bare in verb_bare_stems
            and rng.random() < light_verb_rho_prob
        ):
            if use_pos_tags:
                out.extend(["ρ", TAG_V, surf])
            else:
                out.extend(["ρ", surf])
        else:
            out.append(surf)
    return " ".join(out)


def extract_verb_bare_forms(
    morphgnt_dir: Path,
    allowed_nt_ids: Iterable[str],
) -> frozenset[str]:
    """Return bare lowercase surfaces of inflected verbs in clean MorphGNT train."""
    allowed = set(allowed_nt_ids)
    mg = load_morphgnt_nt(morphgnt_dir)
    out: set[str] = set()
    for uid, gu in mg.items():
        if uid not in allowed:
            continue
        for tok in gu.tokens:
            if tok.morph.pos == "V-":
                b = strip_greek_to_bare(tok.normalized or tok.surface)
                if len(b) >= 3:
                    out.add(b)
    return frozenset(out)
