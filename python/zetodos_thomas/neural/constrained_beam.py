# SPDX-License-Identifier: Apache-2.0
"""Lexically-constrained banked beam search, coverage scoring & span alignment.

Implements deterministic faithfulness guarantees for Coptic -> Koine decoding:
1. Dynamic Banked Lexically-Constrained Beam Search (Hokamp & Liu / Post & Vilar
   DBA-style) over SentencePiece BPE prefix tries of valid Koine inflected forms
   for explicit Greek loanwords (<LOAN>) and proper nouns (<POS_NPROP>).
2. Exact maximum bipartite matching (Kuhn) between source content Coptic
   morphemes and candidate Greek content lemmas (multiset- & synonym-aware).
3. Wu et al. (Google NMT) source-content cross-attention coverage penalty.
4. Bound-group multi-morpheme ``coptic_seqs`` attribution.
"""

from __future__ import annotations

import contextvars
import math
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.corpus import (
    greekify_coptic,
    normalize_greek_for_model,
    resolve_morpheme_loan_hint,
)
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer
from zetodos_thomas.schemas.linguistic import CopticMorpheme

# Legacy tracks set this so v5 beam/negation/window changes do not alter v1–v4.
_LEGACY_INFERENCE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "thomas_legacy_inference", default=False
)


def bind_legacy_inference(enabled: bool) -> contextvars.Token[bool]:
    """Select the pre-v5 constrained-beam behavior for the current context."""
    return _LEGACY_INFERENCE.set(enabled)


def reset_legacy_inference(token: contextvars.Token[bool]) -> None:
    """Restore the previous constrained-beam engine selection."""
    _LEGACY_INFERENCE.reset(token)


def legacy_inference() -> bool:
    """Return True when the caller asked for pre-v5 beam behavior."""
    return _LEGACY_INFERENCE.get()


CONTENT_COPTIC_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VBD", "VIMP", "ADV", "NUM"}
)
_HARD_LOAN_POS: frozenset[str] = frozenset({"N", "NPROP", "V", "VSTAT", "VIMP"})
# Decode-time structural constraint surfaces matching model-v1 `_clause_to_slots`:
# 1) Coptic copula (`COP` ⲡⲉ/ⲧⲉ/ⲛⲉ) -> present indicative forms of εἰμί (tense="P")
# 2) Object-resumptive relative (`CREL` without ART + PPERO) -> accusative forms of ὅς
_COPULA_EIMI_SURFACES: tuple[str, ...] = (
    "ἐστίν",
    "ἐστί",
    "εἰσίν",
    "εἰσί",
    "εἰμί",
    "εἶ",
    "ἐσμέν",
    "ἐστέ",
)
_RESUMPTIVE_HOS_ACC_SURFACES: tuple[str, ...] = (
    "ὅν",
    "ἥν",
    "ὅ",
    "οὕς",
    "ἅς",
    "ἅ",
)
# Coptic body-part nouns grammaticalized into compound prepositions when NOT
# preceded by a determiner (e.g. ⲛ-ϩⲏⲧ-ⲥ "in it", ⲥⲱⲕ ϩⲏⲧ-ϥ "lead before him",
# ⲛ-ⲧⲟⲟⲧ-ϥ "by him", ϩⲁ-ⲣⲁⲧ-ϥ "under him") — never lexical καρδία/χείρ/πούς.
COMPOUND_PREP_NOUNS: frozenset[str] = frozenset(
    {"ϩⲏⲧ", "ⲧⲟⲟⲧ", "ⲣⲁⲧ", "ϩⲣⲁ", "ϩⲏ", "ⲙⲧⲟ", "ⲣⲱ"}
)
_DETERMINER_POS: frozenset[str] = frozenset({"ART", "PPOS", "PDEM"})
_GENERIC_REPAIR_ADVS: frozenset[str] = frozenset(
    {"ⲉⲃⲟⲗ", "ⲉϩⲟⲩⲛ", "ⲉϩⲣⲁⲓ", "ⲉⲡⲉⲥⲏⲧ", "ⲙⲙⲁⲩ", "ⲧⲏⲣ", "ⲟⲛ", "ϭⲉ"}
)


def _prev_non_punct(
    morphemes: Sequence[CopticMorpheme], idx: int
) -> CopticMorpheme | None:
    """Return the nearest non-PUNCT morpheme preceding ``idx``, or ``None``."""
    for j in range(idx - 1, -1, -1):
        if morphemes[j].pos != "PUNCT":
            return morphemes[j]
    return None


def _is_sok_het(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if ``morphemes[idx]`` is ``ϩⲏⲧ`` directly following verb ``ⲥⲱⲕ``."""
    m = morphemes[idx]
    if m.pos != "N":
        return False
    key = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
    if key != "ϩⲏⲧ":
        return False
    prev = _prev_non_punct(morphemes, idx)
    if prev is None or prev.pos != "V":
        return False
    p_lem = normalize_coptic(prev.lemma or prev.norm).replace("\u2cff", "")
    return p_lem == "ⲥⲱⲕ"


def native_nprop_gloss_kind(coptic_form: str, greek_gloss: str) -> str:
    """Return ``hard`` only when ``greek_gloss`` transliterates ``coptic_form``.

    A capitalized ``|NPROP`` gloss is soft by itself. ``ⲥⲟⲗⲟⲙⲱⲛ`` glossed as
    Σαλώμη does not transliterate, so it must not become a mandatory trie.
    """
    if not coptic_form or not greek_gloss or not greek_gloss[:1].isupper():
        return "soft"
    coptic_key = normalize_coptic(coptic_form).replace("\u2cff", "")
    trans = _strip_bare(greekify_coptic(coptic_key))
    gloss = _strip_bare(greek_gloss)
    if len(trans) < 3 or trans != gloss:
        return "soft"
    return "hard"


def singular_name_surfaces(
    inflector: GreekInflector,
    lemma: str,
    *,
    analyzer: GreekInflector | None = None,
) -> list[str]:
    """Inflect a known individual in the singular only.

    Always retains the citation singular ``lemma`` itself (even if ``inflector``
    was shard-loaded without ``_surface_analyses`` and would misparse ``-ους``
    or ``-ων`` names like ``Ἰησοῦς`` / ``Σίμων`` as plural via suffix rules).
    Plural lookalikes such as genitive plurals are filtered using ``analyzer``
    (or ``inflector`` when no separate analyzer is passed).
    """
    forms = inflector.all_inflected_forms(lemma, pos="NPROP", max_forms=24)
    bare_lemma = _strip_bare(lemma)
    check_inf = analyzer if analyzer is not None else inflector
    kept: list[str] = []
    for form in forms:
        if _strip_bare(form) == bare_lemma:
            kept.append(form)
            continue
        numbers = {
            mf.number
            for _lem, mf, _lp in check_inf.analyze_surface(form)
            if mf.number in {"S", "P"}
        }
        if numbers == {"P"}:
            continue
        kept.append(form)
    return kept


def _chunk_has_fall_context(morphemes: Sequence[CopticMorpheme]) -> bool:
    """Return True if chunk has pit/downward context disambiguating ``ϩⲉ``='fall'.

    ``ϩⲁⲧⲛ`` means beside/near. It does not by itself remove ``εὑρίσκω``: finding
    something beside a person or place is a real sense of ``ϩⲉ``.
    """
    for m in morphemes:
        lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
        if lem in {"ϩⲓⲉⲓⲧ", "ⲉⲥⲏⲧ"}:
            return True
    return False


def is_grammaticalized_prep_noun(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if ``morphemes[idx]`` is a grammaticalized prep/locative noun."""
    m = morphemes[idx]
    if m.pos != "N":
        return False
    lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
    norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
    key = lem_s or norm_s
    prev = _prev_non_punct(morphemes, idx)
    prev_pos = prev.pos if prev is not None else None
    # Demonstrative locative idiom `ⲡⲓ/ⲡⲉⲓ ⲥⲁ` ("here/there" -> ὧδε/ἐκεῖ),
    # never lexical `μέρος` or homonymous `κάλλος` ("beauty").
    if not legacy_inference() and key == "ⲥⲁ" and prev_pos == "PDEM":
        return True
    if key not in COMPOUND_PREP_NOUNS:
        return False
    # `ⲥⲱⲕ ϩⲏⲧ-` ("lead/guide") is a verbal phrasal idiom, not a PREP+ϩⲏⲧ locative.
    if _is_sok_het(morphemes, idx):
        return False
    return prev_pos not in _DETERMINER_POS


def _strip_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        .lower()
        .replace("ς", "σ")
    )


_DEMOTIC_CHARS: frozenset[str] = frozenset("ϣϥϧϩϫϭϯⳉ")
_UNACCENTED_ALLOWED_CLITICS: frozenset[str] = frozenset(
    {
        "ο",
        "η",
        "οι",
        "αι",
        "εν",
        "εκ",
        "εξ",
        "εισ",
        "ει",
        "ωσ",
        "ου",
        "ουκ",
        "ουχ",
        "τε",
        "γε",
        "μου",
        "μοι",
        "με",
        "σου",
        "σοι",
        "σε",
        "τισ",
        "τι",
        "τινοσ",
        "τινι",
        "τινα",
        "τινεσ",
        "τινων",
        "τισι",
        "τισιν",
        "τινασ",
        "πωσ",
        "που",
        "ποτε",
        "ειμι",
        "εστι",
        "εστιν",
        "εσμεν",
        "εστε",
        "εισι",
        "εισιν",
        "φησι",
        "φησιν",
    }
)


def is_bare_coptic_copy_word(word: str) -> bool:
    """Return True if a Greek token (>=3 letters) has zero polytonic diacritics."""
    nfd = unicodedata.normalize("NFD", word)
    alpha = [ch for ch in nfd if ch.isalpha()]
    if len(alpha) < 3:
        return False
    has_diac = any(unicodedata.category(ch) == "Mn" for ch in nfd)
    if has_diac:
        return False
    return _strip_bare(word) not in _UNACCENTED_ALLOWED_CLITICS


def has_local_loop_repeat(seq: list[int], next_id: int) -> bool:
    """Block immediate stuttering loops without forbidding parallel clause repeats."""
    n = len(seq)
    if n >= 2 and seq[-1] == next_id and seq[-2] == next_id:
        return True
    for span in range(2, 9):
        if n >= 2 * span - 1 and tuple(seq[-(2 * span - 1) : -(span - 1)]) == (
            *seq[-(span - 1) :],
            next_id,
        ):
            return True
    if n >= 15:
        eight = (*seq[-7:], next_id)
        for i in range(n - 7):
            if tuple(seq[i : i + 8]) == eight:
                return True
    # Block a 3rd occurrence of any identical 4-token span within a tight 22-token
    # local window (prevents neural phrase-stutter loops like 3x `ἐν ταῖς χώραις`
    # while allowing legitimate wide parallelisms like Lk 6:42 `ἐν τῷ ὀφθαλμῷ`).
    if n >= 8:
        four = (*seq[-3:], next_id)
        hits = 0
        win_start = max(0, n - 22)
        for i in range(win_start, n - 3):
            if tuple(seq[i : i + 4]) == four:
                hits += 1
                if hits >= 2:
                    return True
    return False


def count_spurious_adjacent_word_repeats(
    greek_words: Sequence[str],
    morphemes: Sequence[CopticMorpheme],
) -> int:
    """Count consecutive identical Greek words unsupported by source repeats."""
    if len(greek_words) < 2:
        return 0
    # Only exempt adjacent repeats when Coptic has an immediate same-lemma
    # reduplication within 2 non-punct morphs (e.g. ϩⲁⲙⲏⲛ ϩⲁⲙⲏⲛ, ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛ
    # ⲥⲁⲃⲃⲁⲧⲟⲛ), never distant clause echoes like `ⲃⲁⲗ ... ⲃⲁⲗ` across 5 morphs.
    src_has_adj_repeat = False
    non_punct = [
        normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
        for m in morphemes
        if m.pos in CONTENT_COPTIC_POS
    ]
    for i, lem in enumerate(non_punct):
        if len(lem) >= 3 and i + 1 < len(non_punct) and non_punct[i + 1] == lem:
            src_has_adj_repeat = True
            break
    if src_has_adj_repeat:
        return 0
    dup = 0
    for i in range(1, len(greek_words)):
        w_cur = _strip_bare(greek_words[i])
        w_prev = _strip_bare(greek_words[i - 1])
        if len(w_cur) >= 3 and w_cur == w_prev:
            dup += 1
    return dup


def count_spurious_phrase_repeats(
    greek_words: Sequence[str],
    morphemes: Sequence[CopticMorpheme],
) -> int:
    """Count repeated 3-word/4-word phrases exceeding Coptic content multiplicity."""
    if len(greek_words) < 6:
        return 0
    c_counts: dict[str, int] = defaultdict(int)
    c_seq: list[str] = []
    for m in morphemes:
        if m.pos in CONTENT_COPTIC_POS:
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if lem:
                c_counts[lem] += 1
                c_seq.append(lem)
    max_cop_mult = max(c_counts.values(), default=1)
    bare_w = [_strip_bare(w) for w in greek_words]
    tri_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for i in range(len(bare_w) - 2):
        tri = (bare_w[i], bare_w[i + 1], bare_w[i + 2])
        if any(len(tok) >= 4 for tok in tri):
            tri_counts[tri] += 1
    cap = max(max_cop_mult, 1)
    excess = 0
    for cnt in tri_counts.values():
        if cnt > cap and cnt >= 2:
            excess += cnt - cap
    # Catch intra-chunk clause loops (>=4-word span repeating when Coptic has no
    # repeated 2-content-lemma bigram, even if an unrelated noun appears twice).
    if not legacy_inference() and len(bare_w) >= 8:
        bi_counts: dict[tuple[str, str], int] = defaultdict(int)
        for i in range(len(c_seq) - 1):
            bi_counts[(c_seq[i], c_seq[i + 1])] += 1
        quad_cap = max(max(bi_counts.values(), default=1), 1)
        quad_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
        for i in range(len(bare_w) - 3):
            quad = (bare_w[i], bare_w[i + 1], bare_w[i + 2], bare_w[i + 3])
            if (
                sum(1 for tok in quad if len(tok) >= 4 and tok not in _ARTICLE_BARE)
                >= 2
            ):
                quad_counts[quad] += 1
        for cnt in quad_counts.values():
            if cnt > quad_cap and cnt >= 2:
                excess += cnt - quad_cap
    return excess


_GREEK_NEG_BARE: frozenset[str] = frozenset(
    {
        "ου",
        "ουκ",
        "ουχ",
        "μη",
        "ουδεισ",
        "ουδεν",
        "ουδενα",
        "ουδενοσ",
        "ουδενι",
        "ουδεμια",
        "μηδεισ",
        "μηδεν",
        "μηδενα",
        "ουδε",
        "ουτε",
        "μηδε",
        "μητε",
        "ουκετι",
        "ουπω",
        "ουδαμωσ",
        "ουδεποτε",
        "μηκετι",
        "μηπω",
        "μηποτε",
        "μηπωσ",
        "ουχι",
        "μητι",
    }
)
_NEG_REPAIR_SURFACES: tuple[str, ...] = (
    "οὐ",
    "οὐκ",
    "οὐχ",
    "μή",
    "οὐδείς",
    "οὐδένα",
    "οὐδέν",
    "οὐδενός",
    "οὐδενί",
    "οὐδεμία",
    "οὐδέ",
    "οὔτε",
    "οὐκέτι",
    "οὔπω",
    "οὐχί",
    "μηδείς",
    "μηδένα",
    "μηδέν",
    "μηδέ",
    "μήτε",
)


def _ou_sandhi_variant(next_word: str) -> str:
    """Return Koine sandhi form ``οὐ`` / ``οὐκ`` / ``οὐχ`` before ``next_word``."""
    if not next_word:
        return "οὐ"
    nfd = unicodedata.normalize("NFD", next_word)
    base_chars = [ch.lower() for ch in nfd if ch.isalpha()]
    if not base_chars or base_chars[0] not in {"α", "ε", "η", "ι", "ο", "υ", "ω"}:
        return "οὐ"
    # Check rough breathing (U+0314) on the initial vowel/diphthong cluster
    has_rough = False
    alpha_seen = 0
    for ch in nfd:
        if ch.isalpha():
            alpha_seen += 1
            if alpha_seen > 2:
                break
        elif ch == "\u0314":
            has_rough = True
            break
    return "οὐχ" if has_rough else "οὐκ"


def extract_coptic_negation_events(
    morphemes: Sequence[CopticMorpheme],
) -> list[tuple[int, int, str]]:
    """Return ``(m_idx, m.seq, kind)`` for distinct Coptic negation markers.

    Skips circumfix proclitic ``ⲛ`` (paired with ``ⲁⲛ``), collapses ``ⲁⲛ``
    that reinforces a preceding negative conjugation within 6 morphemes, and
    skips Horner unsegmented ``ⲙ-ⲡ-ⲉ`` (``ANEGPST`` immediately after ``ⲁⲛ``)
    so clause-level polarity counts match Koine Greek (51/51 exact on NT DEV).
    """
    events: list[tuple[int, int, str]] = []
    last_neg_conj_idx = -100
    last_neg_coord_idx = -100
    last_an_idx = -100
    for idx, m in enumerate(morphemes):
        if m.pos == "PUNCT":
            last_neg_conj_idx = -100
            last_neg_coord_idx = -100
            last_an_idx = -100
            continue
        lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
        if m.pos in {"ANEGAOR", "ANEGPST"}:
            if m.pos == "ANEGPST" and idx - last_an_idx == 1:
                continue
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "indic"))
        elif m.pos in {"ANEGOPT", "ANEGJUS"}:
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "prohib"))
        elif m.pos == "EXIST" and lem in (
            {"ⲙⲛ", "ⲙⲙⲛ"}
            if legacy_inference()
            else {
                "ⲙⲛ",
                "ⲙⲙⲛ",
                "ⲙⲛⲧⲉ",
                "ⲙⲛⲧⲁ",
                "ⲙⲙⲛⲧⲉ",
                "ⲙⲙⲛⲧⲁ",
            }
        ):
            last_neg_conj_idx = idx
            if idx - last_neg_coord_idx <= 2:
                continue
            events.append((idx, m.seq, "indic"))
        elif m.pos == "NEG":
            if lem == "ⲛ":
                continue
            if lem == "ⲁⲛ":
                last_an_idx = idx
                if idx - last_neg_conj_idx <= 6 or (
                    not legacy_inference() and idx - last_neg_coord_idx <= 5
                ):
                    continue
            kind = "prohib" if lem in {"ⲙⲡⲣ", "ⲧⲙ"} else "indic"
            events.append((idx, m.seq, kind))
        elif m.pos == "CONJ" and lem in {"ⲟⲩⲇⲉ", "ⲟⲩⲧⲉ", "ⲙⲏⲇⲉ", "ⲙⲏⲧⲉ"}:
            kind = "prohib" if lem in {"ⲙⲏⲇⲉ", "ⲙⲏⲧⲉ"} else "indic"
            events.append((idx, m.seq, kind))
            last_neg_coord_idx = idx
        elif not legacy_inference() and m.pos == "CONJ" and lem in {"ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏ"}:
            events.append((idx, m.seq, "prohib"))
            last_neg_conj_idx = idx
        elif not legacy_inference() and lem == "ⲙⲏⲡⲱⲥ":
            # ``ⲙⲏⲡⲱⲥ`` ("lest") is one prohibitive negation, like Greek μήποτε.
            events.append((idx, m.seq, "prohib"))
            last_neg_conj_idx = idx
    return events


def _is_counted_greek_negation(word: str) -> bool:
    """Return True if ``word`` is a negation, not accented relative ``οὗ``."""
    bare = _strip_bare(word)
    if bare not in _GREEK_NEG_BARE:
        return False
    # Circumflex ``οὗ`` is the relative/adverb, not proclitic ``οὐ``.
    if (
        not legacy_inference()
        and bare == "ου"
        and "\u0342" in unicodedata.normalize("NFD", word)
    ):
        return False
    return True


def count_greek_negations(greek_words: Sequence[str]) -> int:
    """Count distinct Greek negation units (collapsing emphatic ``οὐ μή`` to 1)."""
    bare = [_strip_bare(w) for w in greek_words]
    cnt = 0
    i = 0
    while i < len(bare):
        if _is_counted_greek_negation(greek_words[i]):
            cnt += 1
            if (
                bare[i] in {"ου", "ουκ", "ουχ"}
                and i + 1 < len(bare)
                and bare[i + 1] == "μη"
            ):
                i += 2
                continue
        i += 1
    return cnt


def negation_count_penalty(
    n_coptic: int,
    n_greek: int,
    *,
    strict: bool = False,
) -> float:
    """Penalty when Greek negation count drifts from Coptic negation events.

    Legacy tracks penalize only missing negations. v5 also penalizes extras.
    A total inversion (Coptic negations, zero Greek) keeps the stronger weight.
    """
    if legacy_inference():
        if n_coptic <= 0 or n_greek >= n_coptic:
            return 0.0
        if n_greek == 0:
            return 1.35 * min(n_coptic, 2)
        return (1.15 if strict else 0.15) * (n_coptic - n_greek)
    if n_greek == n_coptic:
        return 0.0
    if n_coptic > 0 and n_greek == 0:
        return 1.35 * min(n_coptic, 2)
    return (1.15 if strict else 0.15) * abs(n_coptic - n_greek)


def build_missing_negation_constraints(
    morphemes: Sequence[CopticMorpheme],
    *,
    predicted_greek_words: Sequence[str],
    tokenizer: BilingualTokenizer,
    unaccented: bool = False,
    max_added: int = 3,
    est_tgt_len: int | None = None,
) -> list[ConstraintTrie]:
    """Build positional Pass-2 tries for Coptic negations dropped in Pass-1.

    Handles both total polarity inversions (``g_negs == 0``) and partial
    negation deficits (``0 < g_negs < len(events)``) by matching each emitted
    Greek negation to its closest Coptic negation event and injecting tight
    clause-local repair tries only for the unmatched Coptic events.
    """
    events = extract_coptic_negation_events(morphemes)
    if not events:
        return []
    bare_g = [_strip_bare(w) for w in predicted_greek_words]
    # Collect positions of distinct Greek negation units (collapsing `οὐ μή`)
    g_neg_pos: list[float] = []
    raw_neg_words = 0
    n_g = max(len(bare_g), 1)
    i = 0
    while i < len(bare_g):
        if _is_counted_greek_negation(predicted_greek_words[i]):
            g_neg_pos.append((i + 0.5) / n_g)
            if (
                bare_g[i] in {"ου", "ουκ", "ουχ"}
                and i + 1 < len(bare_g)
                and bare_g[i + 1] == "μη"
            ):
                raw_neg_words += 2
                i += 2
                continue
            raw_neg_words += 1
        i += 1
    deficit = len(events) - len(g_neg_pos)
    # Use Pass-2 constrained beam negation tries ONLY on total polarity
    # inversions (`len(g_neg_pos) == 0`, e.g. `thomas.4`, `thomas.21` ch0,
    # `thomas.31`). Partial deficits (`0 < g_negs < len(events)`) are handled
    # cleanly without tail-looping by `propose_polarity_repairs` + joint
    # neural ensemble / LM rescoring.
    if deficit <= 0 or len(g_neg_pos) > 0:
        return []

    n_morphs = max(len(morphemes), 1)
    n_np = max(sum(1 for m in morphemes if m.pos != "PUNCT"), 1)
    if est_tgt_len is not None and not legacy_inference():
        est_tgt = max(int(est_tgt_len), 1)
    else:
        est_tgt = max(int(n_np * 0.85), 8)
    added: list[ConstraintTrie] = []
    for r_idx, (m_idx, sq, kind) in enumerate(events[: min(max_added, 2)], start=1):
        rel_p = (m_idx + 0.5) / n_morphs
        min_st = max(0, int((rel_p - 0.20) * est_tgt))
        max_st = (
            None
            if rel_p >= 0.70
            else max(min_st + 10, int((rel_p + 0.22) * est_tgt) + 6)
        )
        trie = ConstraintTrie.from_surfaces(
            label="μή" if kind == "prohib" else "οὐ",
            lemma="μή" if kind == "prohib" else "οὐ",
            surfaces=_NEG_REPAIR_SURFACES,
            tokenizer=tokenizer,
            source_seq=sq,
            rel_pos=rel_p,
            unaccented=unaccented,
            is_repair=True,
            min_step=min_st,
            max_step=max_st,
            min_count=r_idx,
        )
        if trie is not None:
            added.append(trie)
    return added


_SUBJ_CONJ_BARE: frozenset[str] = frozenset({"ινα", "οπως", "εαν", "οταν", "ει"})
_ARTICLE_BARE: frozenset[str] = frozenset(
    {
        "ο",
        "η",
        "το",
        "του",
        "τησ",
        "τω",
        "τη",
        "τον",
        "την",
        "οι",
        "αι",
        "τα",
        "των",
        "τοισ",
        "ταισ",
        "τουσ",
        "τασ",
    }
)


_POSTPOSITIVE_BARE: frozenset[str] = frozenset({"γαρ", "δε", "μεν", "ουν", "τε", "αν"})


def propose_polarity_repairs(
    words: Sequence[str],
    morphemes: Sequence[CopticMorpheme],
    inflector: GreekInflector,
    *,
    max_candidates: int = 10,
) -> list[list[str]]:
    """Propose syntactically valid 1-token Koine negations for missing polarity.

    Matches emitted Greek negations against ``extract_coptic_negation_events``
    by relative position and proposes Koine-grammatical insertions (e.g.
    ``ὁ [μή] μισῶν``, ``ἵνα [μή] ποιῶσιν``, ``[οὐ] βάλλουσιν``, ``[οὐδείς]``)
    around the first unmatched Coptic negation event so the full neural
    forward ensemble + reverse model + Koine LM chooses the best slot/particle.
    """
    if not words:
        return []
    events = extract_coptic_negation_events(morphemes)
    if not events:
        return []
    bare_w = [_strip_bare(w) for w in words]
    n_w = len(bare_w)
    g_neg_pos: list[float] = []
    g_neg_widx: list[int] = []
    neg_idxs: set[int] = set()
    i = 0
    while i < n_w:
        if _is_counted_greek_negation(words[i]):
            g_neg_pos.append((i + 0.5) / n_w)
            g_neg_widx.append(i)
            neg_idxs.add(i)
            if (
                bare_w[i] in {"ου", "ουκ", "ουχ"}
                and i + 1 < n_w
                and bare_w[i + 1] == "μη"
            ):
                neg_idxs.add(i + 1)
                i += 2
                continue
        i += 1
    if len(g_neg_pos) >= len(events):
        return []

    n_morphs = max(len(morphemes), 1)
    matched_ev_to_widx: dict[int, int] = {}
    matched_g: set[int] = set()
    pairs: list[tuple[float, int, int]] = []
    for e_i, (m_idx, _sq, _kind) in enumerate(events):
        ev_rel = (m_idx + 0.5) / n_morphs
        for g_i, g_rel in enumerate(g_neg_pos):
            pairs.append((abs(ev_rel - g_rel), e_i, g_i))
    pairs.sort(key=lambda item: item[0])
    for _dist, e_i, g_i in pairs:
        if e_i not in matched_ev_to_widx and g_i not in matched_g:
            matched_ev_to_widx[e_i] = g_neg_widx[g_i]
            matched_g.add(g_i)
    unmatched = [
        (e_i, ev) for e_i, ev in enumerate(events) if e_i not in matched_ev_to_widx
    ]
    if not unmatched:
        return []

    target_e_i, (m_idx, _sq, kind) = unmatched[0]
    # Monotonicity bounds: keep the restored negation strictly between its
    # nearest preceding and following already-matched Greek negations so it
    # never jumps across an existing negation into an unrelated positive clause
    # (e.g. `thomas.45` `ἀγαθός ἄνθρωπος φέρει ἀγαθόν`).
    lo_w = max(
        (w_i + 1 for e_k, w_i in matched_ev_to_widx.items() if e_k < target_e_i),
        default=0,
    )
    hi_w = min(
        (w_i for e_k, w_i in matched_ev_to_widx.items() if e_k > target_e_i),
        default=n_w,
    )
    if lo_w >= hi_w:
        lo_w, hi_w = 0, n_w
    # Speech-introduction guard: when the unmatched Coptic negation lies inside
    # a reported saying after an opening `ⲡⲉϫⲉ`/`ⲡⲉϫⲁ` frame, never negate the
    # Greek speech-intro verb itself (e.g. `οὐ λέγει ὁ Ἰησοῦς`).
    has_opening_speech_intro = m_idx >= 2 and any(
        normalize_coptic(morphemes[k].lemma or morphemes[k].norm).replace("\u2cff", "")
        in {"ⲡⲉϫⲉ", "ⲡⲉϫⲁ"}
        for k in range(min(m_idx, 3))
    )
    if not legacy_inference() and has_opening_speech_intro and lo_w == 0:
        _speech_verbs = frozenset(
            {"ειπεν", "ειπαν", "ειπον", "λεγει", "λεγουσιν", "λεγουσι"}
        )
        _speech_fill = frozenset(
            {
                "και",
                "δε",
                "ουν",
                "γαρ",
                "προσ",
                "αυτω",
                "αυτοισ",
                "αυτη",
                "αυτον",
                "αυτουσ",
                "ο",
                "οι",
                "η",
                "ιησουσ",
                "μαθηται",
                "κυριοσ",
                "αυτου",
                "οτι",
            }
        )
        s_idx = 0
        if s_idx < n_w and bare_w[s_idx] == "και":
            s_idx += 1
        if s_idx < n_w and bare_w[s_idx] in _speech_verbs:
            s_idx += 1
            while s_idx < n_w and bare_w[s_idx] in _speech_fill:
                s_idx += 1
            if 0 < s_idx < hi_w:
                lo_w = s_idx
    m_obj = morphemes[m_idx]
    m_lem = normalize_coptic(m_obj.lemma or m_obj.norm).replace("\u2cff", "")
    is_exist_neg = m_obj.pos == "EXIST" and m_lem in (
        {"ⲙⲛ", "ⲙⲙⲛ"}
        if legacy_inference()
        else {
            "ⲙⲛ",
            "ⲙⲙⲛ",
            "ⲙⲛⲧⲉ",
            "ⲙⲛⲧⲁ",
            "ⲙⲙⲛⲧⲉ",
            "ⲙⲙⲛⲧⲁ",
        }
    )
    rel_p = (m_idx + 0.5) / n_morphs

    parsed = [inflector.analyze_surface(w)[0] for w in words]

    def _is_blocked_slot(pos_idx: int, cur_mf: object) -> bool:
        # Never insert adjacent to an existing negation (avoids `οὐ οὐ`, `μή μή`,
        # or turning `οὐ` into `οὐ μή` which does not add a negation unit).
        if pos_idx in neg_idxs or (pos_idx - 1) in neg_idxs:
            return True
        # Never double-negate across a postpositive particle (`οὐ γάρ [οὐ] ἐστίν`).
        if (
            pos_idx >= 2
            and (pos_idx - 2) in neg_idxs
            and bare_w[pos_idx - 1] in _POSTPOSITIVE_BARE
        ):
            return True
        if pos_idx > 0:
            prev_mf = parsed[pos_idx - 1][1]
            c_pos = getattr(cur_mf, "pos", "")
            c_case = getattr(cur_mf, "case", None)
            c_mood = getattr(cur_mf, "mood", None)
            # Never split a preposition from its object (`ἐκ οὐ ἀκανθῶν`)
            if prev_mf.pos == "P-":
                return True
            # Never split a noun from its immediately following dependent genitive
            # noun (`ἐν γεννήμασιν [οὐ] γυναικῶν`).
            if prev_mf.pos == "N-" and c_pos == "N-" and c_case == "G":
                return True
            # Never insert between definite article and a plain noun (`τόν οὐ πατέρα`);
            # only allow `RA + μή + participle/adjective` (`ὁ μή μισῶν`).
            if bare_w[pos_idx - 1] in _ARTICLE_BARE:
                if not ((c_pos == "V-" and c_mood == "P") or c_pos == "A-"):
                    return True
        return False

    # Collect (priority, dist, insert_idx, particle) in progressively wider
    # clause windows within `[lo_w, hi_w)` so local verbs/participles are always
    # preferred over neighboring clauses.
    proposals: list[tuple[int, float, int, str]] = []
    for win in (0.15, 0.28, 0.45):
        for idx in range(lo_w, hi_w):
            w_rel = (idx + 0.5) / n_w
            dist = abs(w_rel - rel_p)
            if dist > win:
                continue
            _lem, mf, _ = parsed[idx]
            if _is_blocked_slot(idx, mf):
                continue
            prev_b = bare_w[idx - 1] if idx > 0 else ""
            # 1. Right after final/conditional conjunction (`ἵνα [μή] ποιῶσιν`)
            if prev_b in _SUBJ_CONJ_BARE and mf.pos == "V-":
                proposals.append((0, dist, idx, "μή"))
            # 2. Articular participle (`ὁ [μή] μισῶν`)
            elif prev_b in _ARTICLE_BARE and mf.pos == "V-" and mf.mood == "P":
                proposals.append((0, dist, idx, "μή"))
            # 3. Finite verb, infinitive, or bare participle
            elif mf.pos == "V-":
                if kind == "prohib" or mf.mood in {"S", "D"}:
                    proposals.append((1, dist, idx, "μή"))
                    proposals.append((2, dist, idx, "οὐ"))
                elif mf.mood == "P":
                    proposals.append((1, dist, idx, "μή"))
                    proposals.append((1, dist + 0.01, idx, "οὐ"))
                else:
                    proposals.append((1, dist, idx, "οὐ"))
                    if m_lem == "ⲟⲩⲭ":
                        proposals.append((1, dist + 0.01, idx, "οὐχί"))
                    proposals.append((2, dist, idx, "μή"))
            # 4. Existential `ⲙⲛ`/`ⲙⲙⲛ` before noun/adj/pronoun (`οὐδείς`)
            elif is_exist_neg and mf.pos in {"N-", "A-", "RA"}:
                proposals.append((1, dist, idx, "οὐδείς"))
                proposals.append((2, dist, idx, "οὐ"))
        if proposals:
            break

    # Fallback: clause-local insertion within `[lo_w, hi_w)` before non-blocked word
    if not proposals:
        for idx in range(lo_w, hi_w):
            w_rel = (idx + 0.5) / n_w
            dist = abs(w_rel - rel_p)
            _lem, mf, _ = parsed[idx]
            if _is_blocked_slot(idx, mf) or mf.pos == "C-":
                continue
            part = "μή" if kind == "prohib" else ("οὐδείς" if is_exist_neg else "οὐ")
            proposals.append((3, dist, idx, part))
            if part != "οὐ":
                proposals.append((4, dist, idx, "οὐ"))

    proposals.sort(key=lambda item: (item[0], item[1], item[2]))
    cands: list[list[str]] = []
    seen: set[tuple[str, ...]] = {tuple(words)}
    for _prio, _dist, idx, particle in proposals:
        variants: list[str] = []
        if particle == "οὐ" and idx < n_w:
            sandhi = _ou_sandhi_variant(words[idx])
            if sandhi != "οὐ":
                variants.append(sandhi)
        variants.append(particle)
        for p_surf in variants:
            cand = [*words[:idx], p_surf, *words[idx:]]
            key = tuple(cand)
            if key not in seen:
                seen.add(key)
                cands.append(cand)
                if len(cands) >= max_candidates:
                    return cands
    return cands


def build_cross_pos_homograph_bans(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Return bare Greek noun lemmas that are cross-POS homograph traps for chunk verbs.

    Strictly data-driven from ``lexical_model._by_lemma_pos``: when a chunk has
    a Coptic verb (``V``/``VSTAT``/``VIMP``) whose lemma/norm also has a strong
    unrelated ``N`` entry (e.g. ``ⲧⲟⲟⲩ`` V 'buy' vs N 'mountain' ``ὄρος``,
    ``ⲕⲟⲧ`` V 'build/turn' vs N 'basket' ``κόφινος``), return that noun lemma
    if it is absent from every actual chunk morpheme's candidate set.
    """
    if lexical_model is None:
        return frozenset()
    cand_sets = build_coptic_content_candidate_sets(
        morphemes,
        ccl_lexicon=ccl_lexicon,
        lexical_model=lexical_model,
        native_gloss_hints=native_gloss_hints,
    )
    valid_all: set[str] = set()
    for _sq, cs in cand_sets:
        valid_all.update(cs)
    banned: set[str] = set()
    by_lp = getattr(lexical_model, "_by_lemma_pos", None)
    if not isinstance(by_lp, dict):
        return frozenset()
    for m in morphemes:
        if m.pos not in {"V", "VSTAT", "VIMP"}:
            continue
        keys = {
            normalize_coptic(x).replace("\u2cff", "") for x in (m.lemma, m.norm) if x
        }
        v_hits = [
            c
            for k in keys
            for c in lexical_model.lookup(coptic_lemma=k, coptic_pos=m.pos)[:8]
        ]
        v_cands = {_strip_bare(c.greek_lemma) for c in v_hits}
        v_cnt = sum(float(c.count_nt) + float(c.count_ot) for c in v_hits[:3])
        for k in keys:
            for nc in by_lp.get((k, "N"), [])[:2]:
                n_cnt = float(nc.count_nt) + float(nc.count_ot)
                if (
                    nc.greek_pos == "N-"
                    and nc.prob_g_given_c >= 0.75
                    and n_cnt >= 20.0
                    and n_cnt >= 5.0 * max(v_cnt, 1.0)
                ):
                    nb = _strip_bare(nc.greek_lemma)
                    if nb and nb not in v_cands and nb not in valid_all:
                        banned.add(nb)
    return frozenset(banned)


def _has_trigram_repeat(seq: list[int], next_id: int) -> bool:
    return has_local_loop_repeat(seq, next_id)


@dataclass(frozen=True)
class ConstraintTrie:
    """Compact BPE token prefix trie for one mandatory Greek lexical constraint."""

    label: str
    lemma_bare: str
    edges: dict[int, dict[int, int]]
    terminals: frozenset[int]
    token_tuples: frozenset[tuple[int, ...]]
    bare_surfaces: frozenset[str]
    source_seq: int
    rel_pos: float = 0.5
    is_repair: bool = False
    is_hard_loan: bool = False
    min_step: int = 0
    max_step: int | None = None
    min_count: int = 1
    is_optional: bool = False

    @property
    def root_children(self) -> dict[int, int]:
        return self.edges.get(0, {})

    @classmethod
    def from_surfaces(
        cls,
        *,
        label: str,
        lemma: str,
        surfaces: Sequence[str],
        tokenizer: BilingualTokenizer,
        source_seq: int,
        rel_pos: float = 0.5,
        unaccented: bool = False,
        is_repair: bool = False,
        is_hard_loan: bool = False,
        min_step: int = 0,
        max_step: int | None = None,
        min_count: int = 1,
        is_optional: bool = False,
    ) -> ConstraintTrie | None:
        edges: dict[int, dict[int, int]] = {0: {}}
        terminals: set[int] = set()
        token_tuples: set[tuple[int, ...]] = set()
        bare_surfaces: set[str] = set()
        next_node = 1

        for raw in surfaces:
            norm = normalize_greek_for_model(raw, unaccented=unaccented)
            if not norm or " " in norm:
                continue
            ids = tokenizer.encode(norm, add_bos=False, add_eos=False)
            if not ids or len(ids) > 8:
                continue
            if any(tid == tokenizer.unk_id for tid in ids):
                continue
            token_tuples.add(tuple(ids))
            bare_surfaces.add(_strip_bare(norm))
            node = 0
            for tid in ids:
                ch = edges.setdefault(node, {})
                nxt = ch.get(tid)
                if nxt is None:
                    nxt = next_node
                    next_node += 1
                    ch[tid] = nxt
                    edges[nxt] = {}
                node = nxt
            terminals.add(node)

        if not token_tuples:
            return None
        return cls(
            label=label,
            lemma_bare=_strip_bare(lemma),
            edges=edges,
            terminals=frozenset(terminals),
            token_tuples=frozenset(token_tuples),
            bare_surfaces=frozenset(bare_surfaces),
            source_seq=source_seq,
            rel_pos=rel_pos,
            is_repair=is_repair,
            is_hard_loan=is_hard_loan,
            min_step=min_step,
            max_step=max_step,
            min_count=min_count,
            is_optional=is_optional,
        )


def _cop_is_nominal_predicate(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if ``COP`` (ⲡⲉ/ⲧⲉ/ⲛⲉ) heads a nominal clause (not imperfect)."""
    if morphemes[idx].pos != "COP":
        return False
    # Walk backward inside the same clause: if an imperfect converter (CPRET) or
    # finite non-VBD verb precedes COP, it is a verbal/cleft auxiliary, not εἰμί.
    for k in range(idx - 1, max(-1, idx - 8), -1):
        pos_k = morphemes[k].pos
        if pos_k in {"PUNCT", "CONJ", "VBD"}:
            break
        if pos_k in {"CPRET", "V", "VIMP"}:
            return False
    return True


_THIRD_PERSON_PPERO_LEMMAS: frozenset[str] = frozenset(
    {"ⲛⲧⲟϥ", "ⲛⲧⲟⲥ", "ⲛⲧⲟⲟⲩ", "ϥ", "ⲥ", "ⲟⲩ"}
)


def _crel_has_resumptive_obj(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if bare ``CREL`` has a 3rd-person verbal resumptive ``PPERO``."""
    if morphemes[idx].pos != "CREL":
        return False
    # Articular relatives (`ⲡⲉⲧ-`) and clefts (`ⲡⲉ ⲛⲧ-`) are not oblique ὅν clauses.
    if idx > 0 and morphemes[idx - 1].pos in {"ART", "COP"}:
        return False
    if idx + 1 >= len(morphemes):
        return False
    # Non-verbal/adjectival/demonstrative relative heads (`ⲉⲧ ⲟⲛϩ`, `ⲉⲧ ⲙⲙⲁⲩ`,
    # `ⲉⲧ ϩⲛ`, `ⲉⲧ ⲛⲁⲛⲟⲩϥ`, `ⲉⲧⲉⲩⲛⲧⲁϥ`) do not take a verbal resumptive object.
    if morphemes[idx + 1].pos in {"VSTAT", "ADV", "PREP", "VBD", "EXIST"}:
        return False
    limit = min(idx + 9, len(morphemes))
    seen_subj = False
    k = idx + 1
    while k < limit:
        pos_k = morphemes[k].pos
        if pos_k in {
            "PUNCT",
            "CONJ",
            "VBD",
            "EXIST",
            "ANEGPST",
            "CCIRC",
            "AJUS",
            "ACONJ",
            "ACOND",
            "APREC",
        }:
            return False
        if pos_k == "CREL":
            # Allow an embedded attributive `CREL + VSTAT` inside the subject NP
            # (e.g., `ⲓⲏⲥⲟⲩⲥ ⲉⲧ ⲟⲛϩ`), otherwise a new relative clause started.
            if k + 1 < limit and morphemes[k + 1].pos == "VSTAT":
                k += 2
                continue
            return False
        if pos_k in {"PPERS", "N", "NPROP", "PPERI", "PDEM"}:
            seen_subj = True
        if pos_k == "V":
            # Stop at the clause's first finite verb so we never cross into a
            # following clause; require an overt clause subject and a 3rd-person
            # direct-object suffix pronoun resuming the antecedent.
            if not seen_subj or k + 1 >= len(morphemes):
                return False
            nxt = morphemes[k + 1]
            if nxt.pos != "PPERO":
                return False
            p_lem = normalize_coptic(nxt.lemma or nxt.norm).replace("\u2cff", "")
            return p_lem in _THIRD_PERSON_PPERO_LEMMAS
        k += 1
    return False


def build_chunk_lexical_constraints(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon,
    inflector: GreekInflector,
    tokenizer: BilingualTokenizer,
    lexical_model: LexicalTranslationModel | None = None,
    unaccented: bool = False,
    max_constraints: int | None = None,
    native_gloss_hints: Mapping[str, str] | None = None,
    analyzer_inflector: GreekInflector | None = None,
) -> list[ConstraintTrie]:
    """Build BPE prefix tries for mandatory chunk loanwords, COP, & resumptive CREL.

    Covers:
    - Unambiguous content Greek loanwords (``N``, ``NPROP``, ``V``, ``VSTAT``,
      ``VIMP``) whose CCL Greek lemma is >= 3 chars.
    - Coptic copula ``COP`` (``ⲡⲉ``/``ⲧⲉ``/``ⲛⲉ``) -> finite ``εἰμί`` forms.
    - Bare object-resumptive ``CREL`` (``has_resumptive_obj``) -> accusative ``ὅς``.
    - High-confidence lexical interjection ``PTC`` (``greek_pos == "X-"``, e.g.
      ``ⲟⲩⲟⲓ`` -> ``οὐαί``) when ``lexical_model`` is provided.
    """
    constraints: list[ConstraintTrie] = []
    n_morphs = max(len(morphemes), 1)
    n_np = max(sum(1 for x in morphemes if x.pos != "PUNCT"), 1)
    est_tgt = max(int(n_np * 0.85), 8)
    prec_content = 0
    for m_idx, m in enumerate(morphemes):
        cur_prec_content = prec_content
        if m.pos in CONTENT_COPTIC_POS and not is_grammaticalized_prep_noun(
            morphemes, m_idx
        ):
            prec_content += 1

        rel_p = (m_idx + 0.5) / n_morphs
        min_st = (
            0
            if cur_prec_content == 0 or (not legacy_inference() and n_np <= 10)
            else max(cur_prec_content, int((rel_p - 0.16) * est_tgt))
        )

        # Decode-time structural slots from model-v1 `_clause_to_slots`:
        # nominal COP -> present εἰμί; object-resumptive CREL -> accusative ὅς.
        if m.pos == "COP" and _cop_is_nominal_predicate(morphemes, m_idx):
            trie = ConstraintTrie.from_surfaces(
                label="εἰμί",
                lemma="εἰμί",
                surfaces=_COPULA_EIMI_SURFACES,
                tokenizer=tokenizer,
                source_seq=m.seq,
                rel_pos=rel_p,
                unaccented=unaccented,
                min_step=min_st,
                is_optional=True,
            )
            if trie is not None:
                constraints.append(trie)
                if max_constraints is not None and len(constraints) >= max_constraints:
                    break
            continue

        if m.pos == "CREL" and _crel_has_resumptive_obj(morphemes, m_idx):
            trie = ConstraintTrie.from_surfaces(
                label="ὅς",
                lemma="ὅς",
                surfaces=_RESUMPTIVE_HOS_ACC_SURFACES,
                tokenizer=tokenizer,
                source_seq=m.seq,
                rel_pos=rel_p,
                unaccented=unaccented,
                min_step=min_st,
                is_optional=True,
            )
            if trie is not None:
                constraints.append(trie)
                if max_constraints is not None and len(constraints) >= max_constraints:
                    break
            continue

        if m.pos == "PTC" and _is_interjection_ptc(
            morphemes, m_idx, lexical_model, ccl_lexicon
        ):
            assert lexical_model is not None
            norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
            lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
            # Restrict Pass-1 PTC tries to non-presentative exclamations
            # (e.g. `ⲟⲩⲟⲓ` -> `οὐαί`); leave `ⲉⲓⲥ`/`ϩⲏⲏⲧⲉ` (`ἰδού`) free so
            # NT verses that translate `ⲉⲓⲥ` as `ἴδε` or omit it stay exact.
            if (lem_s or norm_s) in {"ⲉⲓⲥ", "ϩⲏⲏⲧⲉ"}:
                continue
            p_hits = lexical_model.lookup(
                coptic_lemma=lem_s or norm_s,
                coptic_pos=m.pos,
                coptic_norm=norm_s,
                lang=m.lang,
                ccl_lexicon=ccl_lexicon,
            )
            if p_hits:
                g_lem = p_hits[0].greek_lemma
                forms = inflector.all_inflected_forms(g_lem, pos=None, max_forms=16)
                if not forms:
                    forms = [g_lem]
                trie = ConstraintTrie.from_surfaces(
                    label=g_lem,
                    lemma=g_lem,
                    surfaces=forms,
                    tokenizer=tokenizer,
                    source_seq=m.seq,
                    rel_pos=rel_p,
                    unaccented=unaccented,
                    min_step=min_st,
                )
                if trie is not None:
                    constraints.append(trie)
                    if (
                        max_constraints is not None
                        and len(constraints) >= max_constraints
                    ):
                        break
            continue

        if m.pos not in _HARD_LOAN_POS:
            continue
        g_hint = resolve_morpheme_loan_hint(m, ccl_lexicon, legacy=legacy_inference())
        gloss_nprop = False
        if (
            not g_hint
            and not legacy_inference()
            and m.pos == "NPROP"
            and native_gloss_hints
        ):
            norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
            lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
            for key in dict.fromkeys(k for k in (lem_s, norm_s) if k):
                cand = native_gloss_hints.get(f"{key}|NPROP")
                if cand and native_nprop_gloss_kind(key, cand) == "hard":
                    g_hint = cand
                    gloss_nprop = True
                    break
        if not g_hint:
            continue
        bare_h = _strip_bare(g_hint)
        if len(bare_h) < 3:
            continue
        # Map Coptic POS to coarse Greek POS for paradigm expansion
        g_pos = (
            "V-"
            if m.pos in {"V", "VSTAT", "VIMP"}
            else "NPROP"
            if m.pos == "NPROP"
            else None
        )
        # Check CCL entry for explicit Greek POS (e.g., A- vs N- vs V-)
        c_hits = ccl_lexicon.resolve(
            norm=normalize_coptic(m.norm).replace("\u2cff", "") or m.norm,
            lemma=normalize_coptic(m.lemma).replace("\u2cff", "") or m.lemma,
            pos=m.pos,
            lang=m.lang,
        )
        if c_hits and c_hits[0].greek_pos in {"N-", "A-", "V-", "NPROP"}:
            g_pos = c_hits[0].greek_pos

        if gloss_nprop:
            # A corroborated proper name is one person: singular forms only.
            # Do not expand the lowercase common-noun paradigm into the plural.
            surfaces = singular_name_surfaces(
                inflector, g_hint, analyzer=analyzer_inflector
            )
        else:
            surfaces = inflector.all_inflected_forms(
                g_hint, pos=g_pos, max_forms=96 if g_pos == "V-" else 48
            )
            # Also include lowercase variant if lemma was capitalized (e.g. Φαρισαῖος)
            if g_hint[0].isupper():
                surfaces.extend(
                    inflector.all_inflected_forms(
                        g_hint.lower(), pos=g_pos, max_forms=16
                    )
                )
            # Also include capitalized variant if Coptic POS is NPROP
            if m.pos == "NPROP" and g_hint[0].islower():
                cap = unicodedata.normalize("NFC", g_hint[0].upper() + g_hint[1:])
                surfaces.extend(
                    inflector.all_inflected_forms(cap, pos="NPROP", max_forms=16)
                )

        if legacy_inference():
            hard_min_st = min_st
        else:
            hard_min_st = (
                0
                if cur_prec_content == 0 or n_np <= 10
                else max(0, int((rel_p - 0.35) * est_tgt))
            )
        trie = ConstraintTrie.from_surfaces(
            label=g_hint,
            lemma=g_hint,
            surfaces=surfaces,
            tokenizer=tokenizer,
            source_seq=m.seq,
            rel_pos=rel_p,
            unaccented=unaccented,
            is_hard_loan=True,
            min_step=hard_min_st,
        )
        if trie is not None:
            constraints.append(trie)
            if max_constraints is not None and len(constraints) >= max_constraints:
                break
    return constraints


def _last_word_tuple(seq: list[int], word_starts: list[bool]) -> tuple[int, ...]:
    """Return the BPE token tuple of the trailing word in ``seq`` (after BOS)."""
    n = len(seq)
    if n <= 1:
        return ()
    idx = n - 1
    while idx > 1 and not word_starts[seq[idx]]:
        idx -= 1
    return tuple(seq[idx:])


def _count_trie_words(
    seq: list[int],
    token_tuples: frozenset[tuple[int, ...]],
    word_starts: list[bool],
    *,
    end_is_boundary: bool = True,
) -> int:
    """Count completed word-boundary-delimited matches in ``seq`` (after BOS).

    A match is counted only when it starts at a word boundary and ends at a
    word boundary (either the next token starts a new word, or the sequence
    itself ends at a completed word boundary when ``end_is_boundary=True``).
    This prevents fused subwords such as ``φορτίοντίον`` (``▁φορ`` + ``τίον`` +
    ``τίον``) from ever being credited as a ``φορτίον`` match.
    """
    n = len(seq)
    if n <= 1:
        return 0
    cnt = 0
    w_start = 1
    for i in range(2, n):
        if word_starts[seq[i]]:
            if (w_start == 1 or word_starts[seq[w_start]]) and tuple(
                seq[w_start:i]
            ) in token_tuples:
                cnt += 1
            w_start = i
    if (
        end_is_boundary
        and (w_start == 1 or word_starts[seq[w_start]])
        and tuple(seq[w_start:n]) in token_tuples
    ):
        cnt += 1
    return cnt


def _verified_bank(
    seq: list[int],
    mask: int,
    constraints: Sequence[ConstraintTrie],
    word_starts: list[bool],
) -> int:
    """Count satisfied constraints verified as complete word-boundary matches.

    Verifies every satisfied constraint (including multiplicity across repeated
    constraints sharing the same ``token_tuples``) against completed word spans.
    """
    ok = 0
    group_counts: dict[frozenset[tuple[int, ...]], int] = {}
    group_used: dict[frozenset[tuple[int, ...]], int] = defaultdict(int)
    for c_idx, ct in enumerate(constraints):
        if not (mask & (1 << c_idx)):
            continue
        found = group_counts.get(ct.token_tuples)
        if found is None:
            found = _count_trie_words(
                seq, ct.token_tuples, word_starts, end_is_boundary=True
            )
            group_counts[ct.token_tuples] = found
        needed = max(ct.min_count, group_used[ct.token_tuples] + 1)
        if found >= needed:
            ok += 1
            group_used[ct.token_tuples] += 1
    return ok


def satisfies_hard_loans(
    seq: list[int],
    constraints: Sequence[ConstraintTrie],
    word_starts: list[bool],
    *,
    eos_id: int | None = None,
) -> bool:
    """Return True if ``seq`` satisfies every hard-loan trie at word boundaries."""
    body = seq[:-1] if (eos_id is not None and seq and seq[-1] == eos_id) else seq
    req_by_group: dict[frozenset[tuple[int, ...]], int] = defaultdict(int)
    min_by_group: dict[frozenset[tuple[int, ...]], int] = defaultdict(int)
    for ct in constraints:
        if not ct.is_hard_loan:
            continue
        req_by_group[ct.token_tuples] += 1
        if ct.min_count > min_by_group[ct.token_tuples]:
            min_by_group[ct.token_tuples] = ct.min_count
    if not req_by_group:
        return True
    for tup_set, grp_cnt in req_by_group.items():
        needed = max(grp_cnt, min_by_group[tup_set])
        if _count_trie_words(body, tup_set, word_starts, end_is_boundary=True) < needed:
            return False
    return True


def pass1_min_keep_bank(
    *,
    n_constraints: int,
    has_full: bool,
    has_repair: bool,
    n_optional: int,
) -> int:
    """Lowest finished bank kept after hard-loan filtering.

    Optional Pass-1 constraints (``εἰμί`` / ``ὅς``) must not drop a higher-scoring
    hypothesis that already satisfies every hard loan. Legacy tracks keep the
    full-bank requirement.
    """
    if has_full and has_repair and n_constraints > 6:
        min_keep = n_constraints - 1
    elif has_full:
        min_keep = n_constraints
    else:
        min_keep = 0
    if not legacy_inference() and n_optional > 0:
        min_keep = max(0, min_keep - n_optional)
    return min_keep


def finished_hypothesis_bpe_len(seq: Sequence[int]) -> int:
    """Content BPE length of a finished hypothesis, excluding BOS and EOS."""
    return max(len(seq) - 2, 1)


def select_constrained_hypotheses(
    finished_by_bank: Mapping[int, Sequence[tuple[list[int], float]]],
    constraints: Sequence[ConstraintTrie],
    word_starts: list[bool],
    *,
    beam_size: int,
    eos_id: int | None,
    n_constraints: int,
) -> list[tuple[list[int], float]]:
    """Keep hard-loan-valid hypotheses from every eligible bank, then rank by score.

    Walking banks from the top and stopping at ``beam_size + 4`` can fill the
    budget with full-bank completions and drop a higher-scoring hypothesis that
    missed only optional ``εἰμί`` / ``ὅς`` constraints. Reserve one hypothesis
    from each eligible bank, then fill the rest by score.
    """
    has_hard_loans = any(ct.is_hard_loan for ct in constraints)
    any_hard_loan_pass = has_hard_loans and any(
        satisfies_hard_loans(seq, constraints, word_starts, eos_id=eos_id)
        for hyps_bk in finished_by_bank.values()
        for seq, _ in hyps_bk
    )
    filtered_by_bank: dict[int, list[tuple[list[int], float]]] = {}
    for bk, hyps in finished_by_bank.items():
        if any_hard_loan_pass:
            kept = [
                h
                for h in hyps
                if satisfies_hard_loans(h[0], constraints, word_starts, eos_id=eos_id)
            ]
            if kept:
                filtered_by_bank[bk] = kept
        elif hyps:
            filtered_by_bank[bk] = list(hyps)

    has_repair = any(ct.is_repair for ct in constraints)
    has_full = bool(filtered_by_bank.get(n_constraints))
    n_optional = sum(1 for ct in constraints if ct.is_optional)
    min_keep_bk = pass1_min_keep_bank(
        n_constraints=n_constraints,
        has_full=has_full,
        has_repair=has_repair,
        n_optional=n_optional,
    )
    eligible = [
        bk
        for bk in range(n_constraints, min_keep_bk - 1, -1)
        if filtered_by_bank.get(bk)
    ]
    pools = {
        bk: sorted(filtered_by_bank[bk], key=lambda item: item[1], reverse=True)
        for bk in eligible
    }
    budget = beam_size + 4
    selected: list[tuple[list[int], float]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(seq: list[int], score: float) -> None:
        key = tuple(seq)
        if key in seen or len(selected) >= budget:
            return
        seen.add(key)
        selected.append((seq, score))

    for bk in eligible:
        top = pools[bk][0]
        _add(top[0], top[1])
    ranked = sorted(
        (item for hyps in pools.values() for item in hyps),
        key=lambda item: item[1],
        reverse=True,
    )
    for seq, score in ranked:
        if len(selected) >= budget:
            break
        _add(seq, score)
    selected.sort(key=lambda item: item[1], reverse=True)
    return selected


def filter_hard_loan_hyps(
    hyps: Sequence[tuple[list[int], float]],
    constraints: Sequence[ConstraintTrie],
    word_starts: list[bool],
    *,
    eos_id: int | None = None,
) -> list[tuple[list[int], float]]:
    """Drop beams that failed a hard-loan trie whenever any beam passed all."""
    if not hyps or not any(ct.is_hard_loan for ct in constraints):
        return list(hyps)
    passing = [
        item
        for item in hyps
        if satisfies_hard_loans(item[0], constraints, word_starts, eos_id=eos_id)
    ]
    return passing if passing else list(hyps)


def _apply_passive_match(
    seq: list[int],
    mask: int,
    constraints: Sequence[ConstraintTrie],
    word_starts: list[bool],
    *,
    est_tgt_len: int = 16,
) -> int:
    """If the trailing completed word matches an unsatisfied constraint, set bit."""
    w_tup = _last_word_tuple(seq, word_starts)
    if not w_tup:
        return mask
    word_start_step = max(len(seq) - 1 - len(w_tup), 0)
    cur_frac = max(len(seq) - 1, 0) / max(est_tgt_len, 1)
    best_idx = -1
    best_dist = 1e9
    for c_idx, ct in enumerate(constraints):
        if (mask & (1 << c_idx)) or w_tup not in ct.token_tuples:
            continue
        # Positional repair constraints only passively match inside their step window
        if ct.is_repair:
            if word_start_step < ct.min_step:
                continue
            if ct.max_step is not None and word_start_step > ct.max_step:
                continue
        dist = abs(cur_frac - ct.rel_pos)
        if dist < best_dist:
            best_dist = dist
            best_idx = c_idx
    if best_idx >= 0:
        ct_hit = constraints[best_idx]
        if (
            ct_hit.min_count <= 1
            or _count_trie_words(seq, ct_hit.token_tuples, word_starts)
            >= ct_hit.min_count
        ):
            mask |= 1 << best_idx
    return mask


@torch.no_grad()
def constrained_ensemble_beam_search(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    constraints: Sequence[ConstraintTrie],
    beam_size: int,
    max_new_tokens: int,
    min_new_tokens: int,
    len_alpha: float,
    device: torch.device,
    max_total_beams: int = 24,
    est_tgt_len: int | None = None,
    word_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    prefix_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
) -> list[tuple[list[int], float]]:
    """Deterministic Banked Lexically-Constrained Ensemble Beam Search.

    Guarantees that hypotheses satisfying all ``constraints`` (e.g., mandatory
    Greek loanwords) are explored alongside unconstrained hypotheses, choosing
    the highest-probability inflected surface form in context.
    """
    n_c = len(constraints)
    full_mask = (1 << n_c) - 1
    word_starts = tokenizer.word_start_flags()

    src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
    encoded = [m.encode(src_t) for m in forward_models]
    cross_kvs = [
        m.precompute_cross_kv(mem)
        for m, (mem, _spm) in zip(forward_models, encoded, strict=True)
    ]
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in forward_models]
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    pad_id = tokenizer.pad_id
    n_models = len(forward_models)

    # Beam item: (seq, raw_score, satisfied_mask, active_c, active_node)
    # active_c == -1 -> free decoding; active_c >= 0 -> mid-trie
    active: list[tuple[list[int], float, int, int, int]] = [([bos_id], 0.0, 0, -1, 0)]
    finished_by_bank: dict[int, list[tuple[list[int], float]]] = defaultdict(list)

    def _norm(raw_sc: float, length: int) -> float:
        return raw_sc / (max(length, 1) ** len_alpha)

    tgt_len_est = (
        est_tgt_len if est_tgt_len is not None else max(min_new_tokens * 2, 10)
    )

    def _in_force_window(c_idx: int, cur_step: int) -> bool:
        """Allow forced injection near constraint source pos (passive always on)."""
        ct = constraints[c_idx]
        lo = ct.min_step
        if legacy_inference() and lo == 0 and ct.rel_pos >= 0.08:
            lo = max(2, int((ct.rel_pos - 0.16) * tgt_len_est) - 1)
        if cur_step < lo:
            return False
        if ct.max_step is not None and cur_step > ct.max_step:
            return False
        return True

    # Precompute banned Demotic/control-tag IDs so output stays strictly Greek
    banned_set: set[int] = {pad_id, bos_id}
    if tokenizer.unk_id >= 0:
        banned_set.add(tokenizer.unk_id)
    for tid in range(tokenizer.vocab_size):
        if tid in {pad_id, bos_id, eos_id, tokenizer.unk_id}:
            continue
        p_str = tokenizer.id_to_piece(tid)
        if (p_str.startswith("<") and not p_str.startswith("<0x")) or any(
            ch in _DEMOTIC_CHARS for ch in p_str
        ):
            banned_set.add(tid)
    banned_t = torch.tensor(sorted(banned_set), dtype=torch.long, device=device)

    for step in range(max_new_tokens):
        if not active:
            break
        seq_len = len(active[0][0])
        last_toks = torch.tensor(
            [item[0][-1] for item in active], dtype=torch.long, device=device
        )

        lp_list: list[Tensor] = []
        step_kvs: list[list[tuple[Tensor, Tensor]]] = []
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(forward_models, encoded, cross_kvs, strict=True)
        ):
            logits, _hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        if n_models == 1:
            step_lp = lp_list[0]
        else:
            step_lp = torch.logsumexp(torch.stack(lp_list, dim=0), dim=0) - math.log(
                n_models
            )
        step_lp[:, banned_t] = -1e9

        top_k = min(beam_size * 2, step_lp.size(-1))
        top_vals, top_idx = torch.topk(step_lp, k=top_k, dim=-1)
        top_vals_cpu = top_vals.cpu().tolist()
        top_idx_cpu = top_idx.cpu().tolist()
        step_lp_cpu = step_lp.cpu()

        # Bucket candidate continuations by bank = popcount(mask) + (0.5 if active_c>=0)
        # Item: (seq, raw_score, satisfied_mask, active_c, active_node, parent_b_i)
        next_free: dict[int, list[tuple[list[int], float, int, int, int, int]]] = (
            defaultdict(list)
        )
        next_inprog: dict[int, list[tuple[list[int], float, int, int, int, int]]] = (
            defaultdict(list)
        )

        rem_steps = max_new_tokens - step

        for b_i, (seq, score, mask, act_c, act_node) in enumerate(active):
            row_lp = step_lp_cpu[b_i]

            if act_c >= 0:
                ct = constraints[act_c]
                # 1. If at terminal node, complete word on word_start or EOS
                if act_node in ct.terminals:
                    if (
                        ct.min_count <= 1
                        or _count_trie_words(seq, ct.token_tuples, word_starts)
                        >= ct.min_count
                    ):
                        done_mask = mask | (1 << act_c)
                    else:
                        done_mask = mask
                    done_bank = done_mask.bit_count()
                    for val, tid in zip(
                        top_vals_cpu[b_i], top_idx_cpu[b_i], strict=True
                    ):
                        itid = int(tid)
                        if itid in banned_set:
                            continue
                        if itid == eos_id:
                            if seq_len >= min_new_tokens:
                                fin_bk = _verified_bank(
                                    seq, done_mask, constraints, word_starts
                                )
                                finished_by_bank[fin_bk].append(
                                    ([*seq, eos_id], _norm(score + float(val), seq_len))
                                )
                            continue
                        if not word_starts[itid]:
                            continue
                        if _has_trigram_repeat(seq, itid):
                            continue
                        next_free[done_bank].append(
                            ([*seq, itid], score + float(val), done_mask, -1, 0, b_i)
                        )
                    # Also allow immediately starting another unsatisfied constraint
                    if done_mask != full_mask and rem_steps >= 2:
                        for c_j in range(n_c):
                            if (done_mask & (1 << c_j)) or not _in_force_window(
                                c_j, step
                            ):
                                continue
                            roots = constraints[c_j].root_children
                            scored_roots = sorted(
                                (
                                    (float(row_lp[rt]), rt, nxt)
                                    for rt, nxt in roots.items()
                                ),
                                key=lambda x: -x[0],
                            )[:3]
                            for r_lp, rt, nxt_n in scored_roots:
                                if _has_trigram_repeat(seq, rt):
                                    continue
                                next_inprog[done_bank].append(
                                    (
                                        [*seq, rt],
                                        score + r_lp,
                                        done_mask,
                                        c_j,
                                        nxt_n,
                                        b_i,
                                    )
                                )

                # 2. Continue deeper inside the current constraint trie
                child_map = ct.edges.get(act_node, {})
                if child_map:
                    bank_k = mask.bit_count()
                    scored_ch = sorted(
                        ((float(row_lp[t]), t, nxt) for t, nxt in child_map.items()),
                        key=lambda x: -x[0],
                    )[:4]
                    for c_lp, tid, nxt_n in scored_ch:
                        if _has_trigram_repeat(seq, tid):
                            continue
                        next_inprog[bank_k].append(
                            ([*seq, tid], score + c_lp, mask, act_c, nxt_n, b_i)
                        )
                continue

            # Free decoding state (act_c == -1)
            bank_k = mask.bit_count()
            # Precompute current open word tuple & completed-word penalty once
            # for this parent beam (e.g. unparseable UNK surface or homograph).
            cur_w = (
                _last_word_tuple(seq, word_starts)
                if len(seq) > 1
                and (word_penalty_fn is not None or prefix_penalty_fn is not None)
                else ()
            )
            closed_w_pen = (
                word_penalty_fn(cur_w) if word_penalty_fn is not None and cur_w else 0.0
            )
            # 1. Standard top-K unconstrained expansion
            for val, tid in zip(top_vals_cpu[b_i], top_idx_cpu[b_i], strict=True):
                itid = int(tid)
                if itid in banned_set:
                    continue
                if itid == eos_id:
                    if seq_len < min_new_tokens:
                        continue
                    end_mask = _apply_passive_match(
                        seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                    )
                    end_bank = _verified_bank(seq, end_mask, constraints, word_starts)
                    finished_by_bank[end_bank].append(
                        (
                            [*seq, eos_id],
                            _norm(score + closed_w_pen + float(val), seq_len),
                        )
                    )
                    continue
                if _has_trigram_repeat(seq, itid):
                    continue
                # Block immediate repetition of a non-word-start subword (e.g.
                # `▁φορ` + `τίον` + `τίον` -> `φορτίοντίον`).
                if not word_starts[itid] and len(seq) > 1 and seq[-1] == itid:
                    continue
                if word_starts[itid]:
                    w_pen = closed_w_pen + (
                        prefix_penalty_fn((itid,))
                        if prefix_penalty_fn is not None
                        else 0.0
                    )
                else:
                    w_pen = (
                        prefix_penalty_fn((*cur_w, itid))
                        if prefix_penalty_fn is not None
                        else 0.0
                    )
                new_mask = (
                    _apply_passive_match(
                        seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                    )
                    if word_starts[itid]
                    else mask
                )
                next_free[new_mask.bit_count()].append(
                    ([*seq, itid], score + w_pen + float(val), new_mask, -1, 0, b_i)
                )

            # 2. Forced constraint injection (entering unsatisfied constraint trie
            # via word-initial ▁ token cleanly closes the previous word!)
            if mask != full_mask and rem_steps >= 2:
                closed_mask = _apply_passive_match(
                    seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                )
                closed_bank = closed_mask.bit_count()
                for c_j in range(n_c):
                    if (closed_mask & (1 << c_j)) or not _in_force_window(c_j, step):
                        continue
                    roots = constraints[c_j].root_children
                    scored_roots = sorted(
                        ((float(row_lp[rt]), rt, nxt) for rt, nxt in roots.items()),
                        key=lambda x: -x[0],
                    )[:4]
                    for r_lp, rt, nxt_n in scored_roots:
                        if _has_trigram_repeat(seq, rt):
                            continue
                        next_inprog[closed_bank].append(
                            (
                                [*seq, rt],
                                score + closed_w_pen + r_lp,
                                closed_mask,
                                c_j,
                                nxt_n,
                                b_i,
                            )
                        )

        # Balanced per-bank pruning (Post & Vilar DBA): EVERY populated bank 0..n_c
        # keeps guaranteed beam slots so early free decoding in bank 0 is NEVER
        # evicted by premature constraint injection!
        new_active_p: list[tuple[list[int], float, int, int, int, int]] = []
        seen_states: set[tuple[tuple[int, ...], int, int, int]] = set()

        def _push(
            cands: list[tuple[list[int], float, int, int, int, int]],
            limit: int,
            dest: list[tuple[list[int], float, int, int, int, int]],
            seen: set[tuple[tuple[int, ...], int, int, int]],
            *,
            max_per_parent: int = 2,
        ) -> None:
            cands.sort(key=lambda item: _norm(item[1], len(item[0]) - 1), reverse=True)
            parent_counts: dict[tuple[int, ...], int] = defaultdict(int)
            added = 0
            overflow: list[tuple[list[int], float, int, int, int, int]] = []
            for item in cands:
                st_key = (tuple(item[0]), item[2], item[3], item[4])
                if st_key in seen:
                    continue
                p_key = tuple(item[0][:-1])
                if parent_counts[p_key] >= max_per_parent:
                    overflow.append(item)
                    continue
                parent_counts[p_key] += 1
                seen.add(st_key)
                dest.append(item)
                added += 1
                if added >= limit:
                    return
            for item in overflow:
                if added >= limit:
                    return
                st_key = (tuple(item[0]), item[2], item[3], item[4])
                if st_key in seen:
                    continue
                seen.add(st_key)
                dest.append(item)
                added += 1

        # Constant-budget balanced per-bank pruning (Post & Vilar DBA):
        # keep total active beams bounded regardless of n_c while ALWAYS
        # keeping inprog_quota >= 2 so multi-constraint chunks never starve.
        eff_max_beams = max(max_total_beams, beam_size * 4, 36)
        populated_bks = sorted(
            {bk for bk, v in next_free.items() if v}
            | {bk for bk, v in next_inprog.items() if v},
            reverse=True,
        )
        n_pop = max(len(populated_bks), 1)
        base_quota = max(3, max_total_beams // max(n_c + 2, 2))
        free_quota = max(2, min(base_quota, eff_max_beams // max(min(n_pop, 8) + 1, 2)))
        inprog_quota = 2
        for bk in populated_bks:
            if len(new_active_p) >= eff_max_beams and bk not in {0, n_c}:
                continue
            rem_budget = max(2, eff_max_beams - len(new_active_p))
            lim = min(
                rem_budget,
                max(free_quota, beam_size // 2) if bk in {0, n_c} else free_quota,
            )
            if next_free.get(bk):
                _push(next_free[bk], lim, new_active_p, seen_states, max_per_parent=2)
            if bk < n_c and next_inprog.get(bk):
                ip_lim = min(inprog_quota, max(2, eff_max_beams - len(new_active_p)))
                _push(
                    next_inprog[bk],
                    ip_lim,
                    new_active_p,
                    seen_states,
                    max_per_parent=2,
                )

        if new_active_p:
            parent_idx_t = torch.tensor(
                [item[5] for item in new_active_p], dtype=torch.long, device=device
            )
            past_kvs = [
                [
                    (k.index_select(0, parent_idx_t), v.index_select(0, parent_idx_t))
                    for k, v in pkv
                ]
                for pkv in step_kvs
            ]
        else:
            past_kvs = [None for _ in forward_models]
        active = [(s, sc, mk, ac, an) for s, sc, mk, ac, an, _ in new_active_p]
        # Early exit once full-constraint bank has ample high-scoring finished hyps
        full_fin = finished_by_bank.get(n_c, [])
        if len(full_fin) >= beam_size * 2:
            best_fin = max(sc for _, sc in full_fin)
            best_act = (
                max(_norm(sc, len(s) - 1) for s, sc, _, _, _ in active)
                if active
                else -1e9
            )
            if best_act < best_fin - 0.5:
                break
        # Fallback early-exit only well past expected length when a high-n_c
        # Pass-2 search cannot reach bank n_c.
        if n_c >= 8 and step >= max(min_new_tokens + 20, int(tgt_len_est * 1.65) + 20):
            top_fin_bk = max(
                (bk for bk, hyps_bk in finished_by_bank.items() if hyps_bk),
                default=-1,
            )
            if top_fin_bk >= 0 and len(finished_by_bank[top_fin_bk]) >= beam_size * 2:
                has_hl_ok = any(
                    satisfies_hard_loans(seq, constraints, word_starts, eos_id=eos_id)
                    for seq, _ in finished_by_bank[top_fin_bk]
                )
                if has_hl_ok:
                    best_fin = max(sc for _, sc in finished_by_bank[top_fin_bk])
                    best_act = (
                        max(_norm(sc, len(s) - 1) for s, sc, _, _, _ in active)
                        if active
                        else -1e9
                    )
                    if best_act < best_fin - 0.35:
                        break

    # Close any remaining active hypotheses
    for seq, sc, mask, act_c, act_node in active:
        if act_c >= 0 and act_node in constraints[act_c].terminals:
            end_mask = mask | (1 << act_c)
        elif act_c == -1:
            end_mask = _apply_passive_match(
                seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
            )
        else:
            continue
        fin_bk = _verified_bank(seq, end_mask, constraints, word_starts)
        finished_by_bank[fin_bk].append(([*seq, eos_id], _norm(sc, len(seq))))

    return select_constrained_hypotheses(
        finished_by_bank,
        constraints,
        word_starts,
        beam_size=beam_size,
        eos_id=eos_id,
        n_constraints=n_c,
    )


def _clean_repair_hits(
    hits: Sequence[object],
    coptic_pos: str,
) -> list[object]:
    """Filter proper-noun, UNK, and closed-class noise from lexical lookup hits."""
    cleaned: list[object] = []
    for lc in hits:
        g_lem = getattr(lc, "greek_lemma", "")
        g_pos = getattr(lc, "greek_pos", "")
        if not g_lem or g_pos == "UNK":
            continue
        # Never map a common noun/verb/numeral to a capitalized proper noun (e.g.
        # `ⲁⲥ` -> `Ἅννας`, `ⲥⲁ` -> `Σαμάρεια`, `ⲉϩⲉ` -> `Βόες`).
        if coptic_pos != "NPROP" and (g_pos == "NPROP" or g_lem[0].isupper()):
            continue
        if coptic_pos in {"N", "V", "VSTAT", "VIMP", "NUM"} and (
            g_pos in {"P-", "C-"} or g_pos.startswith("R")
        ):
            continue
        cleaned.append(lc)
    return cleaned


def _is_interjection_ptc(
    morphemes: Sequence[CopticMorpheme],
    idx: int,
    lexical_model: LexicalTranslationModel | None,
    ccl_lexicon: CclLexicon | None = None,
) -> bool:
    """Return True if ``PTC`` is a high-confidence lexical interjection (e.g. οὐαί)."""
    m = morphemes[idx]
    if m.pos != "PTC" or lexical_model is None:
        return False
    norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
    lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
    key_lem = lem_s or norm_s
    if not key_lem or key_lem in {"ⲛϭⲓ", "ⲇⲉ", "ⲅⲁⲣ", "ⲟⲩⲛ", "ⲙⲉⲛ", "ⲅⲉ"}:
        return False
    # `ⲉⲓⲥ ϩⲏⲏⲧⲉ` is a single compound presentative ("behold"); never emit a
    # second `ἰδού` constraint on `ϩⲏⲏⲧⲉ` after `ⲉⲓⲥ`.
    if key_lem == "ϩⲏⲏⲧⲉ":
        prev = _prev_non_punct(morphemes, idx)
        if prev is not None:
            p_lem = normalize_coptic(prev.lemma or prev.norm).replace("\u2cff", "")
            if p_lem == "ⲉⲓⲥ":
                return False
    hits = lexical_model.lookup(
        coptic_lemma=key_lem,
        coptic_pos=m.pos,
        coptic_norm=norm_s,
        lang=m.lang,
        ccl_lexicon=ccl_lexicon,
    )
    if not hits:
        return False
    top = hits[0]
    return (
        top.greek_pos == "X-"
        and top.prob_g_given_c >= 0.50
        and (top.count_nt + top.count_ot) >= 3.0
    )


def _is_sok_before_het(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Return True if ``morphemes[idx]`` is verb ``ⲥⲱⲕ`` directly preceding ``ϩⲏⲧ``."""
    m = morphemes[idx]
    if m.pos != "V":
        return False
    key = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
    if key != "ⲥⲱⲕ":
        return False
    for j in range(idx + 1, len(morphemes)):
        if morphemes[j].pos != "PUNCT":
            nxt = morphemes[j]
            n_lem = normalize_coptic(nxt.lemma or nxt.norm).replace("\u2cff", "")
            return nxt.pos == "N" and n_lem == "ϩⲏⲧ"
    return False


def build_coptic_content_candidate_sets(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    native_gloss_hints: Mapping[str, str] | None = None,
    top_k: int = 12,
    for_repair: bool = False,
) -> list[tuple[int, set[str]]]:
    """Build per-content-morpheme sets of valid bare Greek translation lemmas."""
    has_fall_ctx = _chunk_has_fall_context(morphemes)
    out: list[tuple[int, set[str]]] = []
    for m_idx, m in enumerate(morphemes):
        is_ptc_interj = _is_interjection_ptc(
            morphemes, m_idx, lexical_model, ccl_lexicon
        )
        if m.pos not in CONTENT_COPTIC_POS and not is_ptc_interj:
            continue
        if is_grammaticalized_prep_noun(morphemes, m_idx):
            continue
        # Do not reward or demand `καρδία` for `ϩⲏⲧ` inside the `ⲥⲱⲕ ϩⲏⲧ-` idiom.
        if _is_sok_het(morphemes, m_idx):
            continue
        norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
        lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
        key_lem = lem_s or norm_s
        if not key_lem:
            continue
        # When building Pass-2 repair candidate sets, skip generic directional/
        # discourse adverbs (`ⲉⲃⲟⲗ`, `ⲉϩⲟⲩⲛ`, `ⲉϩⲣⲁⲓ`, `ⲙⲙⲁⲩ`, `ⲧⲏⲣ`, `ⲟⲛ`, `ϭⲉ`)
        # so they cannot steal compound-verb matches (`εἰσέρχομαι`, `ἐξέρχομαι`)
        # away from the actual Coptic verb in bipartite matching.
        if for_repair and m.pos == "ADV" and key_lem in _GENERIC_REPAIR_ADVS:
            continue
        cands: set[str] = set()
        if ccl_lexicon is not None:
            gh = resolve_morpheme_loan_hint(m, ccl_lexicon, legacy=legacy_inference())
            if gh:
                cands.add(_strip_bare(gh))
        if native_gloss_hints:
            if legacy_inference():
                gloss_keys: tuple[str, ...] = (
                    f"{key_lem}|{m.pos}",
                    key_lem,
                    norm_s,
                )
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
                gloss_keys = (
                    f"{key_lem}|{c_pos_key}",
                    f"{key_lem}|{m.pos}",
                    key_lem,
                    norm_s,
                )
            for k_try in gloss_keys:
                gl = native_gloss_hints.get(k_try)
                if gl:
                    cands.add(_strip_bare(gl))
        if lexical_model is not None:
            raw_hits = lexical_model.lookup(
                coptic_lemma=key_lem,
                coptic_pos=m.pos,
                coptic_norm=norm_s,
                lang=m.lang,
                ccl_lexicon=ccl_lexicon,
            )
            eff_k = 2 if (for_repair and m.pos == "PTC") else top_k
            for lc in raw_hits[:eff_k]:
                if (
                    for_repair
                    and m.pos != "NPROP"
                    and (lc.greek_pos == "NPROP" or lc.greek_lemma[0].isupper())
                ):
                    continue
                cands.add(_strip_bare(lc.greek_lemma))
            if norm_s and norm_s != key_lem and not (for_repair and raw_hits):
                for lc in lexical_model.lookup(
                    coptic_lemma=norm_s,
                    coptic_pos=m.pos,
                    coptic_norm=norm_s,
                    lang=m.lang,
                )[:4]:
                    cands.add(_strip_bare(lc.greek_lemma))
        # Sahidic lemma `ⲉϩⲉ` ("ox/cow", pl. `ⲉϩⲟⲟⲩ`) is never `ἡμέρα` ("day",
        # lemma `ϩⲟⲟⲩ`); drop homograph leak from eflomal alignment.
        if m.pos == "N" and key_lem == "ⲉϩⲉ":
            cands.discard("ημερα")
        # Disambiguate homonymous `ϩⲉ` ("fall" vs "find") in pit/downward context:
        # drop `εὑρίσκω` from the reward set without hardcoding any replacement
        # lemma (remaining candidates come solely from LexicalTranslationModel).
        if m.pos == "V" and key_lem == "ϩⲉ" and has_fall_ctx:
            cands.discard("ευρισκω")
        if cands:
            out.append((m.seq, cands))
    return out


def bipartite_lexicon_coverage(
    coptic_cand_sets: Sequence[tuple[int, set[str]]],
    greek_lemmas: Sequence[str],
) -> float:
    """Exact maximum bipartite matching fraction of covered Coptic content lemmas.

    Multiset- and synonym-aware: if ``ⲣⲱⲙⲉ`` occurs 4 times, all 4 occurrences
    require 4 distinct matching Greek content tokens (e.g. ``ἄνθρωπος``/``ἀνήρ``).
    """
    n_left = len(coptic_cand_sets)
    if n_left == 0:
        return 1.0
    if not greek_lemmas:
        return 0.0

    n_right = len(greek_lemmas)
    bare_g = [_strip_bare(g) for g in greek_lemmas]
    # For longer chunks (>=8 content morphs), restrict edges to a generous
    # +/-0.42 relative position band so duplicating a word in one clause
    # (e.g. ἄνθρωπος ἄνθρωπος) cannot steal coverage credit for a dropped
    # occurrence in a distant clause.
    use_band = n_left >= 8
    adj: list[list[int]] = []
    for u, (_seq, cand_set) in enumerate(coptic_cand_sets):
        u_f = (u + 0.5) / n_left
        edges = [
            j
            for j, bg in enumerate(bare_g)
            if bg in cand_set
            and (not use_band or abs(u_f - (j + 0.5) / max(n_right, 1)) <= 0.42)
        ]
        adj.append(edges)

    match_right: list[int] = [-1] * len(bare_g)

    def _dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _dfs(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    matched = 0
    for u in range(n_left):
        if adj[u] and _dfs(u, [False] * len(bare_g)):
            matched += 1
    return matched / n_left


def find_unmatched_content_indices(
    coptic_cand_sets: Sequence[tuple[int, set[str]]],
    greek_lemmas: Sequence[str],
) -> list[int]:
    """Return left indices in ``coptic_cand_sets`` unmatched by position-aware match.

    Uses closest-position greedy matching first, then augments via Kuhn DFS so
    when a repeated Coptic lemma (e.g. 4x ``ⲙⲟⲩⲓ``) is dropped at one position
    (e.g. clause 1), the exact dropped occurrence is pinpointed cleanly.
    """
    n_left = len(coptic_cand_sets)
    if n_left == 0:
        return []
    if not greek_lemmas:
        return list(range(n_left))

    n_right = len(greek_lemmas)
    bare_g = [_strip_bare(g) for g in greek_lemmas]
    adj: list[list[int]] = [
        sorted(
            (j for j, bg in enumerate(bare_g) if bg in cand_set),
            key=lambda j, u_i=u: abs(
                (u_i + 0.5) / n_left - (j + 0.5) / max(n_right, 1)
            ),
        )
        for u, (_seq, cand_set) in enumerate(coptic_cand_sets)
    ]
    match_right: list[int] = [-1] * n_right
    match_left: list[int] = [-1] * n_left

    # Pass 1: assign closest-position pairs first so repeated lemmas align monotonically
    cand_edges: list[tuple[float, int, int]] = []
    for u, nbrs in enumerate(adj):
        u_f = (u + 0.5) / n_left
        for v in nbrs:
            cand_edges.append((abs(u_f - (v + 0.5) / n_right), u, v))
    cand_edges.sort(key=lambda item: item[0])
    for _dist, u, v in cand_edges:
        if match_left[u] == -1 and match_right[v] == -1:
            match_left[u] = v
            match_right[v] = u

    # Pass 2: maximize cardinality via augmenting paths without disturbing close matches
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
    return [u for u in range(n_left) if match_left[u] == -1]


def build_missing_content_constraints(
    morphemes: Sequence[CopticMorpheme],
    *,
    existing_constraints: Sequence[ConstraintTrie],
    predicted_greek_lemmas: Sequence[str],
    ccl_lexicon: CclLexicon,
    lexical_model: LexicalTranslationModel | None,
    inflector: GreekInflector,
    tokenizer: BilingualTokenizer,
    native_gloss_hints: Mapping[str, str] | None = None,
    unaccented: bool = False,
    min_prob: float = 0.50,
    max_added: int | None = None,
    est_tgt_len: int | None = None,
) -> list[ConstraintTrie]:
    """Build positional synonym tries for dropped content morphemes."""
    if lexical_model is None:
        return []
    has_fall_ctx = _chunk_has_fall_context(morphemes)
    cand_sets = build_coptic_content_candidate_sets(
        morphemes,
        ccl_lexicon=ccl_lexicon,
        lexical_model=lexical_model,
        native_gloss_hints=native_gloss_hints,
        top_k=12,
        for_repair=True,
    )
    unmatched_idxs = find_unmatched_content_indices(cand_sets, predicted_greek_lemmas)
    if not unmatched_idxs:
        return []

    unmatched_seqs = {cand_sets[i][0] for i in unmatched_idxs}
    cand_by_seq = {sq: cset for sq, cset in cand_sets}
    existing_seqs = {ct.source_seq for ct in existing_constraints}
    last_unmatched_verb_seq = max(
        (
            m.seq
            for m in morphemes
            if m.seq in unmatched_seqs and m.pos in {"V", "VSTAT", "VIMP"}
        ),
        default=None,
    )
    n_morphs = max(len(morphemes), 1)
    n_np = max(sum(1 for x in morphemes if x.pos != "PUNCT"), 1)
    if est_tgt_len is not None and not legacy_inference():
        est_tgt = max(int(est_tgt_len), 1)
    else:
        est_tgt = max(int(n_np * 0.85), 8)
    added: list[ConstraintTrie] = []
    per_lemma_added: dict[str, int] = defaultdict(int)

    prec_content = 0
    for m_idx, m in enumerate(morphemes):
        cur_prec_content = prec_content
        is_ptc_interj = _is_interjection_ptc(
            morphemes, m_idx, lexical_model, ccl_lexicon
        )
        if (
            m.pos in CONTENT_COPTIC_POS
            and not is_grammaticalized_prep_noun(morphemes, m_idx)
        ) or is_ptc_interj:
            prec_content += 1
        if m.seq not in unmatched_seqs or m.seq in existing_seqs:
            continue
        if m.pos not in {"N", "NPROP", "V", "VSTAT", "VIMP", "VBD", "NUM", "ADV"} and (
            not is_ptc_interj
        ):
            continue
        if is_grammaticalized_prep_noun(morphemes, m_idx) or _is_sok_het(
            morphemes, m_idx
        ):
            continue
        norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
        lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
        key_lem = lem_s or norm_s
        if not key_lem or len(key_lem) < 2:
            continue
        # Leave presentatives (`ⲉⲓⲥ`, `ϩⲏⲏⲧⲉ`) free in Pass-2 too so optional
        # `ἰδού` is never forced redundantly.
        if is_ptc_interj and key_lem in {"ⲉⲓⲥ", "ϩⲏⲏⲧⲉ"}:
            continue
        # Skip generic directional/locative adverbs (e.g. ⲉⲃⲟⲗ, ⲉϩⲟⲩⲛ, ⲙⲙⲁⲩ)
        # while allowing lexical adverbs like ⲛϩⲟⲩⲛ ("inside" -> ἔσωθεν).
        if m.pos == "ADV" and key_lem in _GENERIC_REPAIR_ADVS:
            continue
        rel_p_cur = (m_idx + 0.5) / n_morphs
        is_tail_last_verb = m.seq == last_unmatched_verb_seq and rel_p_cur >= 0.70
        is_sok_verb = _is_sok_before_het(morphemes, m_idx)
        # Skip ultra-generic light verbs/speech introducers, EXCEPT always keep
        # the tail last unmatched verb so closing clauses are never truncated.
        if (
            key_lem in {"ϣⲱⲡⲉ", "ⲉⲓⲣⲉ", "ϫⲱ", "ⲡⲉϫⲉ", "ⲉⲥⲏⲧ"}
            and m.pos != "VSTAT"
            and not is_tail_last_verb
        ):
            continue
        raw_hits = lexical_model.lookup(
            coptic_lemma=key_lem,
            coptic_pos=m.pos,
            coptic_norm=norm_s,
            lang=m.lang,
            ccl_lexicon=ccl_lexicon,
        )
        hits = _clean_repair_hits(raw_hits, m.pos)
        if m.pos == "V" and key_lem == "ϩⲉ" and has_fall_ctx:
            hits = [
                lc
                for lc in hits
                if _strip_bare(str(getattr(lc, "greek_lemma", ""))) != "ευρισκω"
            ]
        if not hits:
            # OOV native Sahidic fallback: if lexical_model had zero NT/OT hits,
            # check POS-matched CCL x Strong's native_gloss_hints.
            if native_gloss_hints:
                c_pos_key = "VS" if m.pos == "VSTAT" else m.pos
                gl_oov = native_gloss_hints.get(f"{key_lem}|{c_pos_key}")
                if gl_oov and not gl_oov[0].isupper():
                    g_pos_oov = (
                        "V-"
                        if m.pos in {"V", "VSTAT", "VIMP"}
                        else "N-"
                        if m.pos == "N"
                        else None
                    )
                    oov_forms = inflector.all_inflected_forms(
                        gl_oov,
                        pos=g_pos_oov,
                        max_forms=64 if g_pos_oov == "V-" else 32,
                    )
                    if oov_forms:
                        top_bare_oov = _strip_bare(gl_oov)
                        if per_lemma_added[top_bare_oov] < 2:
                            rel_p_oov = (m_idx + 0.5) / n_morphs
                            short_chunk = not legacy_inference() and n_np <= 10
                            min_st_oov = (
                                0
                                if cur_prec_content == 0 or short_chunk
                                else max(
                                    cur_prec_content,
                                    int((rel_p_oov - 0.16) * est_tgt),
                                )
                            )
                            max_st_oov = (
                                None
                                if rel_p_oov >= 0.70
                                else max(
                                    min_st_oov + 10,
                                    int((rel_p_oov + 0.18) * est_tgt) + 5,
                                )
                            )
                            p1_hits_oov = sum(
                                1 for gl in predicted_greek_lemmas if gl == top_bare_oov
                            )
                            oov_trie = ConstraintTrie.from_surfaces(
                                label=gl_oov,
                                lemma=gl_oov,
                                surfaces=oov_forms,
                                tokenizer=tokenizer,
                                source_seq=m.seq,
                                rel_pos=rel_p_oov,
                                unaccented=unaccented,
                                is_repair=True,
                                min_step=min_st_oov,
                                max_step=max_st_oov,
                                min_count=p1_hits_oov + 1,
                            )
                            if oov_trie is not None:
                                added.append(oov_trie)
                                per_lemma_added[top_bare_oov] += 1
                                if max_added is not None and len(added) >= max_added:
                                    break
            continue
        top = hits[0]
        tot_cnt = float(getattr(top, "count_nt", 0.0)) + float(
            getattr(top, "count_ot", 0.0)
        )
        top_prob = float(getattr(top, "prob_g_given_c", 0.0))
        top_prov = str(getattr(top, "provenance", ""))
        top_lem = str(getattr(top, "greek_lemma", ""))
        top3_prob = sum(float(getattr(h, "prob_g_given_c", 0.0)) for h in hits[:3])
        top3_cnt = sum(
            float(getattr(h, "count_nt", 0.0)) + float(getattr(h, "count_ot", 0.0))
            for h in hits[:3]
        )
        gloss_vstat = False
        if (
            not legacy_inference()
            and m.pos == "VSTAT"
            and native_gloss_hints
            and top_prob >= 0.25
        ):
            for gk in (f"{key_lem}|VS", f"{key_lem}|V", f"{norm_s}|VS"):
                gl = native_gloss_hints.get(gk)
                if gl and _strip_bare(gl) == _strip_bare(top_lem):
                    gloss_vstat = True
                    break
        if top_prov != "L":
            if m.pos in {"N", "NUM"}:
                # Require real alignment; for high-frequency polysemous nouns
                # (tot_cnt >= 8), require stronger confidence so noisy low-prob
                # mappings never force spurious nouns while keeping hapax nouns.
                if top_prob < 0.08 or tot_cnt < 1.0:
                    continue
                if (
                    not legacy_inference()
                    and tot_cnt >= 8.0
                    and top_prob < 0.20
                    and top3_prob < 0.45
                ):
                    continue
            elif is_ptc_interj:
                if top_prob < 0.50 or tot_cnt < 3.0:
                    continue
            elif m.pos == "ADV":
                if top_prob < 0.35 or tot_cnt < 3.0:
                    continue
            elif is_tail_last_verb or is_sok_verb:
                if top_prob < 0.12 or tot_cnt < 1.0:
                    continue
            else:
                # Allow high-frequency polysemous/synonymous verbs (e.g. ϣⲙϣⲉ,
                # ⲕⲱ, ⲥⲱⲕ, ⲧⲥⲁⲃⲟ) whose probability mass splits across top-3
                # valid Greek synonyms already unioned in the repair trie.
                passes_single = top_prob >= min_prob and tot_cnt >= 3.0
                passes_syn_mass = (
                    top_prob >= 0.16 and top3_prob >= 0.34 and top3_cnt >= 10.0
                )
                if not (passes_single or passes_syn_mass or gloss_vstat):
                    continue
        allowed_cands = cand_by_seq.get(m.seq, set())
        top_pos = str(getattr(top, "greek_pos", ""))
        if is_ptc_interj:
            chosen_hits = hits[:1]
        elif m.pos == "N" and allowed_cands:
            # Restrict noun repair tries to cleaned candidates in `allowed_cands`
            # (dropping homograph noise like `ἡμέρα` on `ⲉϩⲉ`), and when the top
            # hit is a noun (`N-`), prefer same-POS hits (`ⲧⲟⲉⲓⲥ` -> `ἐπίβλημα`).
            in_allowed = [
                lc
                for lc in hits[:3]
                if _strip_bare(str(getattr(lc, "greek_lemma", ""))) in allowed_cands
            ]
            if top_pos == "N-":
                same_pos = [
                    lc for lc in in_allowed if str(getattr(lc, "greek_pos", "")) == "N-"
                ]
                chosen_hits = same_pos or in_allowed or hits[:1]
            else:
                chosen_hits = in_allowed or hits[:1]
        else:
            chosen_hits = hits[:3]
        top_bare = _strip_bare(top_lem)
        if per_lemma_added[top_bare] >= 2:
            continue
        syn_surfaces = []
        for lc in chosen_hits:
            lc_prob = float(getattr(lc, "prob_g_given_c", 0.0))
            lc_cnt = float(getattr(lc, "count_nt", 0.0)) + float(
                getattr(lc, "count_ot", 0.0)
            )
            if (
                lc is not top
                and lc_prob < 0.08
                and not (
                    lc_prob >= 0.05 and lc_prob >= 0.35 * top_prob and lc_cnt >= 10.0
                )
            ):
                continue
            lc_lem = str(getattr(lc, "greek_lemma", ""))
            lc_pos = str(getattr(lc, "greek_pos", ""))
            g_pos = lc_pos if lc_pos in {"N-", "A-", "V-", "NPROP"} else None
            forms = inflector.all_inflected_forms(
                lc_lem, pos=g_pos, max_forms=64 if g_pos == "V-" else 32
            )
            if not forms and lc_lem:
                forms = [lc_lem]
            syn_surfaces.extend(forms)
        if not syn_surfaces:
            continue
        rel_p = (m_idx + 0.5) / n_morphs
        min_st = (
            0
            if cur_prec_content == 0 or (not legacy_inference() and n_np <= 10)
            else max(cur_prec_content, int((rel_p - 0.16) * est_tgt))
        )
        if rel_p >= 0.70:
            max_st: int | None = None
        else:
            base_max = max(min_st + 12, int((rel_p + 0.18) * est_tgt) + 5)
            # Lock early/mid-chunk repair tries before the next major clause
            # boundary (after at least one intervening predicate) so words like
            # `κύων` in `thomas.102` stay inside their own clause.
            seen_pred_after = m.pos in {"V", "VSTAT", "VBD", "VIMP", "EXIST", "COP"}
            cb_idx: int | None = None
            for j_cb in range(m_idx + 1, len(morphemes)):
                mj = morphemes[j_cb]
                if mj.pos == "PUNCT":
                    cb_idx = j_cb
                    break
                mj_lem = normalize_coptic(mj.lemma or mj.norm).replace("\u2cff", "")
                if (
                    seen_pred_after
                    and mj.pos == "CONJ"
                    and mj_lem
                    in {"ϫⲉ", "ⲁⲩⲱ", "ⲁⲗⲗⲁ", "ϩⲟⲧⲁⲛ", "ⲉϣⲱⲡⲉ", "ϩⲓⲛⲁ", "ϫⲉⲕⲁⲥ", "ⲉⲡⲉⲓ"}
                ):
                    cb_idx = j_cb
                    break
                if mj.pos in {"V", "VSTAT", "VBD", "VIMP", "EXIST", "COP"}:
                    seen_pred_after = True
            if cb_idx is not None:
                cb_cap = max(min_st + 6, int(((cb_idx + 0.5) / n_morphs) * est_tgt) + 2)
                max_st = min(base_max, cb_cap)
            else:
                max_st = base_max
        syn_bare = {
            _strip_bare(str(getattr(lc, "greek_lemma", ""))) for lc in chosen_hits
        }
        p1_hits = sum(1 for gl in predicted_greek_lemmas if gl in syn_bare)
        trie = ConstraintTrie.from_surfaces(
            label=top_lem,
            lemma=top_lem,
            surfaces=syn_surfaces,
            tokenizer=tokenizer,
            source_seq=m.seq,
            rel_pos=rel_p,
            unaccented=unaccented,
            is_repair=True,
            min_step=min_st,
            max_step=max_st,
            min_count=p1_hits + 1,
        )
        if trie is not None:
            added.append(trie)
            per_lemma_added[top_bare] += 1
            if max_added is not None and len(added) >= max_added:
                break
    return added


def wu_attention_coverage_penalty(
    attn: Sequence[Sequence[float]],
    tok_to_seq: Sequence[int | None],
    content_seqs: Sequence[int],
    *,
    tau: float = 0.5,
) -> float:
    """Google NMT (Wu et al. 2016) coverage penalty over content Coptic morphemes.

    Returns a non-positive value (``0.0`` when every content Coptic morpheme
    receives >= ``tau`` cumulative cross-attention mass, strongly negative when
    any content morpheme is ignored/dropped).
    """
    if not content_seqs or not attn or not tok_to_seq:
        return 0.0
    seq_mass: dict[int, float] = {s: 0.0 for s in content_seqs}
    content_set = set(content_seqs)
    n_cols = len(tok_to_seq)
    for row in attn:
        limit = min(len(row), n_cols)
        for s_pos in range(limit):
            sq = tok_to_seq[s_pos]
            if sq is not None and sq in content_set:
                seq_mass[sq] += float(row[s_pos])
    inv_tau = 1.0 / max(tau, 1e-6)
    total = 0.0
    for sq in content_seqs:
        ratio = min(max(seq_mass[sq] * inv_tau, 1e-3), 1.0)
        total += math.log(ratio)
    return total / len(content_seqs)


def assign_bound_group_coptic_seqs(
    primary_seqs: Sequence[int],
    morphemes: Sequence[CopticMorpheme],
) -> list[list[int]]:
    """Expand single-argmax ``coptic_seqs`` to include bound-group function morphs.

    Each Greek token keeps its primary attended Coptic morpheme plus any
    unclaimed non-content function morphemes (articles, TAM auxiliaries,
    pronouns, prepositions) belonging to the same Coptic bound group, while
    leaving genuinely dropped content morphemes unattached for audit visibility.
    """
    if not primary_seqs:
        return []
    m_by_seq = {m.seq: m for m in morphemes}
    group_to_func: dict[int, list[int]] = defaultdict(list)
    for m in morphemes:
        if m.pos not in CONTENT_COPTIC_POS and m.pos != "PUNCT":
            group_to_func[m.group_seq].append(m.seq)

    claimed: set[int] = set(primary_seqs)
    spans: list[list[int]] = []
    for p_seq in primary_seqs:
        bag = [p_seq]
        m = m_by_seq.get(p_seq)
        if m is not None:
            for f_seq in group_to_func.get(m.group_seq, ()):
                if f_seq not in claimed:
                    claimed.add(f_seq)
                    bag.append(f_seq)
        spans.append(sorted(set(bag)))
    return spans


def normalize_hint_for_lookup(text: str, *, unaccented: bool = False) -> str:
    """Normalize a Greek hint for BPE/lexicon lookup."""
    norm = normalize_greek_for_model(text, unaccented=unaccented)
    return strip_greek_to_bare(norm) if unaccented else norm
