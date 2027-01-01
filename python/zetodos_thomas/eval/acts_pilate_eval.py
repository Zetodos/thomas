# SPDX-License-Identifier: Apache-2.0
"""Zero-exposure non-biblical Greek-Coptic eval benchmark: Acts of Pilate Ch. 9-11.

Aligns the open-licensed CC-BY-4.0 Sahidic *Acts of Pilate* fragments
(``data/downloads/scriptorium-sahidic-lit/acts-pilate/``, Lacau 1904) against
Rick Brannan's CC-BY-SA-4.0 MorphGNT-format Greek *Acts of Pilate*
(``data/downloads/acts-pilate/acts_pilate.txt``, Tischendorf A).

Stores structural sentence/word-span indices ONLY (zero copied CC-BY-SA text),
explicitly excluding Coptic-only recension expansions (e.g. the cross prayer in
S51-S55) so every aligned item reflects genuine Greek-Coptic correspondence.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.eval.benchmark import DecoderProtocol
from zetodos_thomas.eval.challenge_suite import (
    BlindCorpusItem,
    BlindEvalMetrics,
    _score_blind_subset,
)
from zetodos_thomas.eval.semantic_audit import (
    CorpusSemanticAuditReport,
    audit_corpus_semantics,
)
from zetodos_thomas.greek.text import normalize_greek_target
from zetodos_thomas.ingest.scriptorium_lit import (
    ScriptoriumSentence,
    load_scriptorium_lit_sentences,
)
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit
from zetodos_thomas.schemas.source import UnitKind


@dataclass(frozen=True, slots=True)
class ActsPilateSpanSpec:
    """Structural alignment mapping Sahidic sentence indices to Greek ActP span."""

    item_id: str
    sahidic_indices: tuple[int, ...]
    greek_ref: str  # e.g. "ActP.9.1"
    greek_word_start: int
    greek_word_end: int


# 20 manually verified, high-correspondence Greek-Coptic spans in ActP ch. 9-11
# (excludes lacunae S00-S02, S27, S42-S43 and Coptic-only recension S51-S55).
ACTS_PILATE_EVAL_SPECS: tuple[ActsPilateSpanSpec, ...] = (
    ActsPilateSpanSpec("actp.9.1a", (3, 4), "ActP.9.1", 32, 55),
    ActsPilateSpanSpec("actp.9.1b", (5, 6), "ActP.9.1", 55, 84),
    ActsPilateSpanSpec("actp.9.1c", (7,), "ActP.9.1", 84, 88),
    ActsPilateSpanSpec("actp.9.1d", (8,), "ActP.9.1", 88, 98),
    ActsPilateSpanSpec("actp.9.1e", (9, 10), "ActP.9.1", 98, 122),
    ActsPilateSpanSpec("actp.9.2a", (12, 13), "ActP.9.2", 4, 18),
    ActsPilateSpanSpec("actp.9.2b", (14,), "ActP.9.2", 18, 23),
    ActsPilateSpanSpec("actp.9.2c", (15, 16), "ActP.9.2", 23, 47),
    ActsPilateSpanSpec("actp.9.2d", (17, 18, 19, 20), "ActP.9.2", 47, 68),
    ActsPilateSpanSpec("actp.9.2e", (21, 22), "ActP.9.2", 68, 80),
    ActsPilateSpanSpec("actp.9.2f", (23,), "ActP.9.2", 85, 97),
    ActsPilateSpanSpec("actp.9.2g", (24,), "ActP.9.2", 97, 104),
    ActsPilateSpanSpec("actp.9.3a", (25, 26), "ActP.9.3", 0, 7),
    ActsPilateSpanSpec("actp.10.1a", (28,), "ActP.10.1", 55, 62),
    ActsPilateSpanSpec("actp.10.1b", (29,), "ActP.10.1", 62, 68),
    ActsPilateSpanSpec("actp.10.1c", (30, 31, 32, 33), "ActP.10.1", 68, 115),
    ActsPilateSpanSpec("actp.10.1d", (34, 35, 36), "ActP.10.1", 115, 137),
    ActsPilateSpanSpec("actp.10.2a", (37, 38), "ActP.10.2", 0, 17),
    ActsPilateSpanSpec("actp.10.2b", (39, 40, 41), "ActP.10.2", 17, 48),
    ActsPilateSpanSpec("actp.10.2c", (44, 45, 46), "ActP.10.2", 48, 76),
    ActsPilateSpanSpec("actp.11.1a", (47, 48, 49), "ActP.11.1", 0, 24),
)


def _load_greek_acts_pilate_words(morph_path: Path) -> dict[str, list[str]]:
    by_ref: dict[str, list[str]] = defaultdict(list)
    for line in morph_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 7:
            by_ref[parts[0]].append(parts[3])
    return dict(by_ref)


def _merge_sahidic_sentences(
    item_id: str, sents: list[ScriptoriumSentence]
) -> CopticUnit:
    morphemes: list[CopticMorpheme] = []
    orig_groups: list[str] = []
    norm_toks: list[str] = []
    g_seq = 0
    m_seq = 0
    for sent in sents:
        for grp in sent.groups:
            orig_groups.append(grp.orig_group)
            for norm, lem, pos, lang in grp.morphemes:
                morphemes.append(
                    CopticMorpheme(
                        unit_id=item_id,
                        seq=m_seq,
                        group_seq=g_seq,
                        orig=norm,
                        norm=norm,
                        lemma=lem,
                        pos=pos,
                        lang=lang,
                    )
                )
                norm_toks.append(norm)
                m_seq += 1
            g_seq += 1
    return CopticUnit(
        unit_id=item_id,
        source_id="acts-pilate-sahidic",
        book="acts_pilate",
        chapter=9,
        verse=0,
        kind=UnitKind.VERSE,
        original_text=" ".join(orig_groups),
        normalized_text=" ".join(norm_toks),
        morphemes=morphemes,
    )


def load_acts_pilate_eval_items(
    *,
    repo_root: Path,
    specs: tuple[ActsPilateSpanSpec, ...] = ACTS_PILATE_EVAL_SPECS,
) -> list[BlindCorpusItem]:
    """Build the 21 aligned non-biblical Acts of Pilate Ch. 9-11 eval items."""
    dl = repo_root / "data" / "downloads"
    sah_dir = dl / "scriptorium-sahidic-lit" / "acts-pilate"
    grc_path = dl / "acts-pilate" / "acts_pilate.txt"
    if not sah_dir.is_dir() or not grc_path.is_file():
        return []

    sah_sents = load_scriptorium_lit_sentences(sah_dir)
    grc_by_ref = _load_greek_acts_pilate_words(grc_path)
    items: list[BlindCorpusItem] = []

    for idx, spec in enumerate(specs, start=1):
        if any(i >= len(sah_sents) for i in spec.sahidic_indices):
            continue
        g_words = grc_by_ref.get(spec.greek_ref)
        if not g_words or spec.greek_word_end > len(g_words):
            continue
        cu = _merge_sahidic_sentences(
            spec.item_id, [sah_sents[i] for i in spec.sahidic_indices]
        )
        grc_ref = normalize_greek_target(
            " ".join(g_words[spec.greek_word_start : spec.greek_word_end])
        )
        if not cu.morphemes or not grc_ref:
            continue
        ch_num = int(spec.greek_ref.split(".")[1])
        items.append(
            BlindCorpusItem(
                unit_id=spec.item_id,
                book="Acts_of_Pilate",
                chapter=ch_num,
                verse=idx,
                swete_ref=spec.greek_ref,
                genre="apocryphal_narrative",
                tier="non_biblical_acts_pilate",
                coptic_text=cu.normalized_text,
                greek_reference=grc_ref,
                coptic_unit=cu,
            )
        )
    return items


def evaluate_acts_pilate(
    *,
    repo_root: Path,
    decoder: DecoderProtocol,
    inflector: GreekInflector,
    critic: KoineAgreementCritic | None = None,
) -> tuple[BlindEvalMetrics, CorpusSemanticAuditReport] | None:
    """Evaluate a decoder on the zero-exposure non-biblical Acts of Pilate benchmark."""
    items = load_acts_pilate_eval_items(repo_root=repo_root)
    if not items:
        return None
    eff_critic = critic or KoineAgreementCritic(inflector, inflector)
    rows = [(it, decoder.decode_unit(it.coptic_unit)) for it in items]
    metrics = _score_blind_subset(rows, analyzer=inflector, critic=eff_critic)
    sem = audit_corpus_semantics(
        [it.coptic_unit for it in items],
        {it.unit_id: gen.greek_text for it, gen in rows},
        inflector=inflector,
        references={it.unit_id: it.greek_reference for it in items},
    )
    return metrics, sem
