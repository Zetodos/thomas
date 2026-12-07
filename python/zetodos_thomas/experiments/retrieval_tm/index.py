# SPDX-License-Identifier: Apache-2.0
"""Offline corpus builder for BilingualRetrievalIndex (extends sealed runtime index)."""

from __future__ import annotations

import json
import math
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path

from zetodos_thomas.align.lemma_aligner import coarse_greek_pos
from zetodos_thomas.experiments.pbsmt.phrase_extractor import extract_consistent_phrases
from zetodos_thomas.ingest.holdouts import (
    SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
    BlindExclusionPolicy,
    HoldoutValidationError,
    assert_clean_training_unit,
    clean_nt_train_ids,
    greek_bare_ngrams,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import load_all_patristic_koine_sentences
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs
from zetodos_thomas.integrations.aligners.eflomal_adapter import align_eflomal
from zetodos_thomas.integrations.aligners.types import AlignerConfig, BitextSentence
from zetodos_thomas.lexicon.bilingual_tm import (  # noqa: F401
    _COPTIC_CLAUSE_BREAK_POS,
    _CUE_POS,
    _GREEK_NEG_BARE,
    _GREEK_STOP_SENSE_BARE,
    _GREEK_STRUCT_BARE,
    _PHRASE_ANCHOR_POS,
    _PUNCT_STRIP_RE,
    COPTIC_CONTENT_POS,
    GREEK_CONTENT_POS,
    TRACKED_GREEK_PREPS,
    CopticRetrievalToken,
    CopticUdArc,
    DepPosTarget,
    DepTripleTarget,
    GreekRetrievalToken,
    MorphPatternTarget,
    PhraseTarget,
    RetrievalIndexMetadata,
    SenseEntry,
    _add_counts,
    _key_greek_lemmas,
    _resolve_head_indices,
    coptic_retrieval_cpos,
    coptic_retrieval_tokens,
    extract_coptic_context_features,
    extract_coptic_ud_arcs,
    greek_morph_template_token,
    hash_unit_ids,
    norm_greek_lemma,
    prepare_greek_retrieval_tokens,
    tag_greek_text_tokens,
)
from zetodos_thomas.lexicon.bilingual_tm import (
    BilingualRetrievalIndex as _RuntimeBilingualRetrievalIndex,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.gloss_bridge import build_ccl_strongs_bridge
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.corpus import (
    _ASCII_OCR_RE,
    _is_clean_greek_sentence,
    normalize_greek_sentence_casing,
    normalize_greek_target,
    normalize_greek_unit_target,
)
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticUnit,
    GreekUnit,
)

DEFAULT_BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")


def load_blind_corpus_exclusions(
    blind_corpus_path: Path,
) -> tuple[set[str], set[str]]:
    """Load Wave 1B blind corpus unit IDs and bare Greek targets for refusal."""
    if not blind_corpus_path.is_file():
        return set(), set()
    raw = json.loads(blind_corpus_path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    greek_bare: set[str] = set()
    for item in raw.get("items", []):
        uid = str(item.get("unit_id", "")).strip()
        if uid:
            ids.add(uid)
            ids.add(uid.lower())
        g_ref = str(item.get("greek_reference", "")).strip()
        if g_ref:
            b = strip_greek_to_bare(g_ref)
            if b:
                greek_bare.add(b)
    return ids, greek_bare


class BilingualRetrievalIndex(_RuntimeBilingualRetrievalIndex):
    """Builder-capable subclass of sealed ``BilingualRetrievalIndex``."""

    # Zero-leakage construction from bitext + clean Greek corpora
    # ------------------------------------------------------------------

    @classmethod
    def build_from_bitext(
        cls,
        *,
        nt_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        ot_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        extra_greek_sentences: Sequence[tuple[str, str, str]] = (),
        morph_tagger: KoineMorphTagger | None = None,
        analyzer_inflector: GreekInflector | None = None,
        ccl_lexicon: CclLexicon | None = None,
        ccl_xml_path: Path | None = None,
        strongs_xml_path: Path | None = None,
        excluded_ids: Collection[str] | None = None,
        excluded_greek_bare: Collection[str] | None = None,
        blind_policy: BlindExclusionPolicy | None = None,
        preserve_homographs: bool = False,
        synoptic_unit_ids: Collection[str] = SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
        exclude_synoptic_thomas: bool = False,
        nt_weight: float = 3.0,
        max_phrase_src_len: int = 6,
        max_phrase_trg_len: int = 7,
        repo_root: Path | None = None,
        seed: int = 42,
        eflomal_n_samplers: int = 3,
        precomputed_alignments: Sequence[Sequence[tuple[int, int]]] | None = None,
    ) -> BilingualRetrievalIndex:
        """Build a 4-layer zero-leakage index from validated NT + OT bitext.

        ``extra_greek_sentences`` accepts ``(unit_id, source_id, greek_text)``
        triples from clean patristic/Koine prose for Greek-side co-occurrence.
        Every unit passes ``assert_clean_training_unit`` and blind-corpus checks.
        """
        t0 = time.perf_counter()
        excl_ids: set[str] = set(excluded_ids or ())
        excl_ids_low: set[str] = {u.lower() for u in excl_ids}
        excl_gbare: set[str] = set(excluded_greek_bare or ())
        syn_set: set[str] = set(synoptic_unit_ids)

        def _validate_unit(unit_id: str, source_id: str, greek_text: str = "") -> None:
            assert_clean_training_unit(
                unit_id,
                source_id=source_id,
                excluded_ids=excl_ids,
                blind_policy=blind_policy,
            )
            if unit_id.lower() in excl_ids_low:
                msg = f"Refusing excluded unit_id={unit_id!r} in retrieval index"
                raise HoldoutValidationError(msg)
            if exclude_synoptic_thomas and unit_id in syn_set:
                msg = (
                    f"Refusing Synoptic-Thomas parallel unit_id={unit_id!r} "
                    "under exclude_synoptic_thomas=True"
                )
                raise HoldoutValidationError(msg)
            if excl_gbare and greek_text:
                gb = strip_greek_to_bare(greek_text)
                if gb and gb in excl_gbare:
                    msg = (
                        f"Refusing unit_id={unit_id!r}: Greek text overlaps "
                        "excluded/blind evaluation corpus"
                    )
                    raise HoldoutValidationError(msg)
            if (
                blind_policy is not None
                and greek_text
                and blind_policy.should_exclude_greek_text(greek_text, unit_id=unit_id)
            ):
                msg = (
                    f"Refusing unit_id={unit_id!r}: Greek text matches locked "
                    "blind evaluation exclusion policy"
                )
                raise HoldoutValidationError(msg)

        # Prepare bitext sentences for eflomal + parallel metadata
        sentences: list[BitextSentence] = []
        # (domain, is_synoptic, per_rep_w, orig_c_unit, c_toks, g_toks, arcs)
        sent_meta: list[
            tuple[
                str,
                bool,
                float,
                CopticUnit,
                list[CopticRetrievalToken],
                list[GreekRetrievalToken],
                list[CopticUdArc],
            ]
        ] = []

        nt_clean_ids: list[str] = []
        nt_syn_ids: list[str] = []
        ot_ids: list[str] = []

        # Track Greek token lists for Layer 4B co-occurrence (deduplicated per unit)
        greek_cooc_docs: list[tuple[bool, list[GreekRetrievalToken]]] = []

        nt_repeats = (
            1 if precomputed_alignments is not None else max(1, round(nt_weight))
        )

        def _append_pair(
            c_unit: CopticUnit,
            g_unit: GreekUnit,
            *,
            domain: str,
            repeats: int,
        ) -> bool:
            g_text = normalize_greek_unit_target(g_unit)
            _validate_unit(c_unit.unit_id, c_unit.source_id, g_text)
            _validate_unit(g_unit.unit_id, g_unit.source_id, g_text)
            if blind_policy is not None and blind_policy.should_exclude_coptic_unit(
                c_unit
            ):
                msg = (
                    f"Refusing Coptic unit_id={c_unit.unit_id!r}: matches locked "
                    "blind evaluation exclusion policy"
                )
                raise HoldoutValidationError(msg)
            is_syn = domain == "N" and (c_unit.unit_id in syn_set)
            c_toks = coptic_retrieval_tokens(c_unit.morphemes)
            g_toks = prepare_greek_retrieval_tokens(
                g_unit,
                morph_tagger=morph_tagger,
                analyzer_inflector=analyzer_inflector,
            )
            if not c_toks or not g_toks:
                return False
            arcs = extract_coptic_ud_arcs(c_unit.morphemes)
            src_align = tuple(t.key for t in c_toks)
            trg_align = tuple(t.align_key for t in g_toks)
            per_w = 1.0 / repeats
            for r in range(repeats):
                sentences.append(
                    BitextSentence(
                        unit_id=f"{c_unit.unit_id}#{domain}{r}",
                        source_tokens=src_align,
                        target_tokens=trg_align,
                    )
                )
                sent_meta.append((domain, is_syn, per_w, c_unit, c_toks, g_toks, arcs))
            greek_cooc_docs.append((is_syn, g_toks))
            if domain == "N":
                if is_syn:
                    nt_syn_ids.append(c_unit.unit_id)
                else:
                    nt_clean_ids.append(c_unit.unit_id)
            else:
                ot_ids.append(c_unit.unit_id)
            return True

        for c_u, g_u in nt_pairs:
            if exclude_synoptic_thomas and c_u.unit_id in syn_set:
                continue
            _append_pair(c_u, g_u, domain="N", repeats=nt_repeats)

        for c_u, g_u in ot_pairs:
            _append_pair(c_u, g_u, domain="P", repeats=1)

        # Extra clean Greek patristic / Koine prose for Layer 4B co-occurrence
        pat_count = 0
        for uid, src_id, g_sent in extra_greek_sentences:
            _validate_unit(uid, src_id, g_sent)
            g_toks = tag_greek_text_tokens(
                g_sent,
                morph_tagger=morph_tagger,
                analyzer_inflector=analyzer_inflector,
            )
            if len(g_toks) >= 2:
                greek_cooc_docs.append((False, g_toks))
                pat_count += 1

        # Collect CCL loanword & CCLxStrong's lexicon priors (never overrides data)
        # Map: (c_lemma, c_cpos) -> list[(g_bare, g_canon, g_pos, prior_w)]
        lexicon_senses: dict[tuple[str, str], list[tuple[str, str, str, float]]] = (
            defaultdict(list)
        )
        lexicon_seen: set[tuple[str, str, str]] = set()
        if ccl_lexicon is not None:
            seed_idx = 0
            for _surf, entries in sorted(ccl_lexicon._loanwords.items()):
                for e in entries[:2]:
                    c_lem = normalize_coptic(e.coptic_lemma).replace("\u2cff", "")
                    g_canon = normalize_greek_target(e.greek_lemma)
                    g_bare = norm_greek_lemma(g_canon)
                    if not c_lem or not g_bare or " " in g_canon:
                        continue
                    c_cpos = (
                        "V"
                        if e.greek_pos == "V-"
                        else "N"
                        if e.greek_pos in {"N-", "A-", "NPROP"}
                        else "ADV"
                        if e.greek_pos == "D-"
                        else "CONJ"
                    )
                    if (c_lem, c_cpos, g_bare) not in lexicon_seen:
                        lexicon_seen.add((c_lem, c_cpos, g_bare))
                        lexicon_senses[(c_lem, c_cpos)].append(
                            (g_bare, g_canon, e.greek_pos, 1.0)
                        )
                    if precomputed_alignments is None and len(entries) > 0:
                        g_cpos = coarse_greek_pos(e.greek_pos)
                        for r in range(2):
                            sentences.append(
                                BitextSentence(
                                    unit_id=f"cclseed.{seed_idx}.{r}",
                                    source_tokens=(f"{c_lem}|{c_cpos}",),
                                    target_tokens=(f"{g_bare}|{g_cpos}",),
                                )
                            )
                            sent_meta.append(
                                ("L", False, 0.0, nt_pairs[0][0], [], [], [])
                                if nt_pairs
                                else ("L", False, 0.0, ot_pairs[0][0], [], [], [])
                            )
                        seed_idx += 1

        if (
            ccl_xml_path is not None
            and strongs_xml_path is not None
            and ccl_xml_path.is_file()
            and strongs_xml_path.is_file()
        ):
            bridge = build_ccl_strongs_bridge(
                ccl_xml=ccl_xml_path,
                strongs_xml=strongs_xml_path,
                min_score=0.38,
                max_matches_per_coptic=3,
                preserve_homographs=preserve_homographs,
            )
            for match in bridge.native_pairs:
                c_lem = normalize_coptic(match.coptic_lemma).replace("\u2cff", "")
                g_canon = unicodedata.normalize("NFC", match.greek_lemma)
                g_bare = norm_greek_lemma(g_canon)
                c_cpos = "N" if match.coptic_pos == "A" else match.coptic_pos
                if not c_lem or not g_bare:
                    continue
                if (c_lem, c_cpos, g_bare) not in lexicon_seen:
                    lexicon_seen.add((c_lem, c_cpos, g_bare))
                    lexicon_senses[(c_lem, c_cpos)].append(
                        (g_bare, g_canon, match.greek_pos, round(0.5 * match.score, 3))
                    )

        if not sentences:
            msg = "BilingualRetrievalIndex requires at least one clean bitext pair"
            raise ValueError(msg)

        if precomputed_alignments is not None:
            if len(precomputed_alignments) != len(sentences):
                msg = (
                    f"precomputed_alignments len {len(precomputed_alignments)} "
                    f"!= sentences len {len(sentences)}"
                )
                raise ValueError(msg)
            sym_alignments: list[tuple[tuple[int, int], ...]] = [
                tuple((int(a), int(b)) for a, b in pairs)
                for pairs in precomputed_alignments
            ]
        else:
            cfg = AlignerConfig(
                seed=seed,
                eflomal_model=3,
                eflomal_n_samplers=eflomal_n_samplers,
            )
            links = align_eflomal(sentences, config=cfg, repo_root=repo_root)
            sym_alignments = [sym.pairs for sym in links.symmetrized]

        is_small_corpus = (len(nt_clean_ids) + len(nt_syn_ids) + len(ot_ids)) < 50

        # ------------------------------------------------------------------
        # Pass 1: Accumulate Layers 1, 2, 3, and unigram sense inventory
        # ------------------------------------------------------------------
        # Layer 1: phrase_key -> (trg_bare_tuple) -> [nt_clean, nt_syn, ot]
        phr_counts: dict[tuple[str, tuple[str, ...]], list[float]] = {}
        phr_key_lemmas: dict[tuple[str, ...], tuple[str, ...]] = {}
        phr_surf_freq: dict[tuple[str, tuple[str, ...]], Counter[str]] = defaultdict(
            Counter
        )
        phr_src_tot: dict[str, list[float]] = {}

        # Layer 2: skeleton -> greek_template -> [nt_clean, nt_syn, ot]
        morph_counts: dict[tuple[str, str], list[float]] = {}
        morph_src_tot: dict[str, list[float]] = {}

        # Layer 3A: lexicalized UD triples: triple_key -> (gh_b, gc_b) -> counts
        dep_counts: dict[tuple[str, tuple[str, str]], list[float]] = {}
        dep_canon: dict[tuple[str, str], tuple[str, str]] = {}
        dep_src_tot: dict[str, list[float]] = {}

        # Layer 3B: valency UD triples: val_key -> gh_bare -> counts
        dep_pos_counts: dict[tuple[str, str], list[float]] = {}
        dep_pos_src_tot: dict[str, list[float]] = {}

        # Unigram & lemma-level sense counts
        # (c_lem, c_cpos, g_bare) -> [nt_clean, nt_syn, ot]
        uni_counts: dict[tuple[str, str, str], list[float]] = {}
        # (c_lem, g_bare) -> [nt_clean, nt_syn, ot] (content Coptic lemmas)
        sense_counts: dict[tuple[str, str], list[float]] = {}
        greek_canon_freq: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)

        # Keep sentence-level word links for Pass 2 (Coptic context extraction)
        # Only compute Coptic contexts for lemmas that turn out to be polysemous!
        sent_word_links: list[
            tuple[
                str,
                bool,
                float,
                CopticUnit,
                list[CopticUdArc],
                list[tuple[int, str, str, str]],  # (orig_idx, c_lem, g_bare, g_pos)
            ]
        ] = []

        for idx, pairs in enumerate(sym_alignments):
            domain, is_syn, w, c_unit, c_toks, g_toks, arcs = sent_meta[idx]
            if domain == "L" or w <= 0.0:
                continue
            s_len = len(c_toks)
            t_len = len(g_toks)

            # Map dense Coptic idx -> aligned Greek indices & orig_idx -> dense idx
            src_to_trg: list[list[int]] = [[] for _ in range(s_len)]
            orig_to_dense: dict[int, int] = {}
            for si, ct in enumerate(c_toks):
                orig_to_dense[ct.orig_idx] = si
            for si, ti in pairs:
                if 0 <= si < s_len and 0 <= ti < t_len:
                    src_to_trg[si].append(ti)

            # Accumulate unigram / sense links and retain links for Pass 2
            unit_sense_links: list[tuple[int, str, str, str]] = []
            for si, t_idxs in enumerate(src_to_trg):
                if not t_idxs:
                    continue
                ct = c_toks[si]
                # Prefer content Greek token when a content Coptic word aligns to 2+
                chosen_tis = t_idxs
                if ct.pos in COPTIC_CONTENT_POS:
                    content_tis = [
                        ti for ti in t_idxs if g_toks[ti].pos in GREEK_CONTENT_POS
                    ]
                    if content_tis:
                        chosen_tis = content_tis
                frac_w = w / len(chosen_tis)
                for ti in chosen_tis:
                    gt = g_toks[ti]
                    greek_canon_freq[gt.lemma_bare][(gt.lemma_canon, gt.pos)] += 1
                    uk = (ct.lemma, ct.cpos, gt.lemma_bare)
                    row = uni_counts.get(uk)
                    if row is None:
                        row = [0.0, 0.0, 0.0]
                        uni_counts[uk] = row
                    _add_counts(row, domain=domain, is_synoptic=is_syn, w=frac_w)

                    if ct.pos in COPTIC_CONTENT_POS and (
                        gt.pos in GREEK_CONTENT_POS
                        or gt.lemma_bare not in _GREEK_STOP_SENSE_BARE
                    ):
                        sk = (ct.lemma, gt.lemma_bare)
                        srow = sense_counts.get(sk)
                        if srow is None:
                            srow = [0.0, 0.0, 0.0]
                            sense_counts[sk] = srow
                        _add_counts(srow, domain=domain, is_synoptic=is_syn, w=frac_w)
                        unit_sense_links.append(
                            (ct.orig_idx, ct.lemma, gt.lemma_bare, gt.pos)
                        )

            sent_word_links.append((domain, is_syn, w, c_unit, arcs, unit_sense_links))

            # Layer 3: UD Dependency Triples & Valency Patterns
            for arc in arcs:
                h_d = orig_to_dense.get(arc.head_idx)
                c_d = orig_to_dense.get(arc.child_idx)
                if h_d is None or c_d is None:
                    continue
                h_ct = c_toks[h_d]
                c_ct = c_toks[c_d]
                if h_ct.pos not in _PHRASE_ANCHOR_POS:
                    continue
                h_tis = [
                    ti
                    for ti in src_to_trg[h_d]
                    if g_toks[ti].pos in GREEK_CONTENT_POS
                    or g_toks[ti].lemma_bare in _GREEK_NEG_BARE
                ]
                if not h_tis:
                    continue
                gh = g_toks[h_tis[0]]

                rel_variants = (
                    (arc.rel_with_case, arc.dep_rel)
                    if arc.rel_with_case != arc.dep_rel
                    else (arc.dep_rel,)
                )

                # Layer 3B: Valency triple (head_key, rel, child_cpos) -> gh_bare
                if c_ct.pos in (
                    COPTIC_CONTENT_POS
                    | {"NEG", "ANEGPST", "ANEGAOR", "PPERO", "PPERS", "COP", "FUT"}
                ):
                    for r_tag in rel_variants:
                        vkey = f"{h_ct.key}|{r_tag}|{c_ct.cpos}"
                        vtot = dep_pos_src_tot.get(vkey)
                        if vtot is None:
                            vtot = [0.0, 0.0, 0.0]
                            dep_pos_src_tot[vkey] = vtot
                        _add_counts(vtot, domain=domain, is_synoptic=is_syn, w=w)
                        vpair = (vkey, gh.lemma_bare)
                        vrow = dep_pos_counts.get(vpair)
                        if vrow is None:
                            vrow = [0.0, 0.0, 0.0]
                            dep_pos_counts[vpair] = vrow
                        _add_counts(vrow, domain=domain, is_synoptic=is_syn, w=w)

                # Layer 3A: Lexicalized UD triple (head_key, rel, child_key) -> (gh, gc)
                if c_ct.pos not in _PHRASE_ANCHOR_POS:
                    continue
                c_tis = [
                    ti
                    for ti in src_to_trg[c_d]
                    if g_toks[ti].pos in GREEK_CONTENT_POS
                    or g_toks[ti].lemma_bare in _GREEK_NEG_BARE
                ]
                if not c_tis:
                    continue
                gc = g_toks[c_tis[0]]
                if gh.lemma_bare == gc.lemma_bare:
                    continue
                dep_canon[(gh.lemma_bare, gc.lemma_bare)] = (
                    gh.lemma_canon,
                    gc.lemma_canon,
                )
                for r_tag in rel_variants:
                    tkey = f"{h_ct.key}|{r_tag}|{c_ct.key}"
                    ttot = dep_src_tot.get(tkey)
                    if ttot is None:
                        ttot = [0.0, 0.0, 0.0]
                        dep_src_tot[tkey] = ttot
                    _add_counts(ttot, domain=domain, is_synoptic=is_syn, w=w)
                    dpair = (tkey, (gh.lemma_bare, gc.lemma_bare))
                    drow = dep_counts.get(dpair)
                    if drow is None:
                        drow = [0.0, 0.0, 0.0]
                        dep_counts[dpair] = drow
                    _add_counts(drow, domain=domain, is_synoptic=is_syn, w=w)

            # Layers 1 & 2: Alignment-consistent phrase spans (2..6 Coptic morphemes)
            occs = extract_consistent_phrases(
                s_len,
                t_len,
                pairs,
                max_src_len=max_phrase_src_len,
                max_trg_len=max_phrase_trg_len,
                max_unaligned_boundary=1,
            )
            for occ in occs:
                f_len = occ.f_end - occ.f_start + 1
                if f_len < 2:
                    continue
                f_slice = c_toks[occ.f_start : occ.f_end + 1]
                if not any(t.pos in _PHRASE_ANCHOR_POS for t in f_slice):
                    continue
                e_slice = g_toks[occ.e_start : occ.e_end + 1]
                k_lems = _key_greek_lemmas(e_slice)
                if not k_lems:
                    continue

                # Layer 1: Exact / lemmatized phrase memory
                src_str = " ".join(t.key for t in f_slice)
                trg_bares = tuple(t.lemma_bare for t in e_slice)
                phr_key_lemmas[trg_bares] = k_lems
                st = phr_src_tot.get(src_str)
                if st is None:
                    st = [0.0, 0.0, 0.0]
                    phr_src_tot[src_str] = st
                _add_counts(st, domain=domain, is_synoptic=is_syn, w=w)

                pk = (src_str, trg_bares)
                prow = phr_counts.get(pk)
                if prow is None:
                    prow = [0.0, 0.0, 0.0]
                    phr_counts[pk] = prow
                _add_counts(prow, domain=domain, is_synoptic=is_syn, w=w)
                if len(phr_surf_freq[pk]) < 6:
                    phr_surf_freq[pk][" ".join(t.surface for t in e_slice)] += 1

                # Layer 2: Morphological construction pattern (len 2..5, crisp spans)
                e_len = occ.e_end - occ.e_start + 1
                if f_len <= 5 and e_len <= 5:
                    skel = "+".join(t.cpos for t in f_slice)
                    g_tmpl = "+".join(greek_morph_template_token(t) for t in e_slice)
                    mt = morph_src_tot.get(skel)
                    if mt is None:
                        mt = [0.0, 0.0, 0.0]
                        morph_src_tot[skel] = mt
                    _add_counts(mt, domain=domain, is_synoptic=is_syn, w=w)
                    mk = (skel, g_tmpl)
                    mrow = morph_counts.get(mk)
                    if mrow is None:
                        mrow = [0.0, 0.0, 0.0]
                        morph_counts[mk] = mrow
                    _add_counts(mrow, domain=domain, is_synoptic=is_syn, w=w)

        def _best_greek_meta(g_bare: str) -> tuple[str, str]:
            cnt = greek_canon_freq.get(g_bare)
            if cnt:
                return cnt.most_common(1)[0][0]
            return (g_bare, "N-")

        # ------------------------------------------------------------------
        # Finalize Unigram Lexicon & Polysemous Lemma Sense Inventory
        # ------------------------------------------------------------------
        uni_grouped: dict[str, list[SenseEntry]] = defaultdict(list)
        uni_by_lem_acc: dict[str, dict[str, list[float]]] = defaultdict(dict)
        for (c_lem, c_cpos, g_bare), cnts in uni_counts.items():
            raw = cnts[0] + cnts[1] + cnts[2]
            if raw < (0.5 if is_small_corpus else 1.0):
                continue
            g_canon, g_pos = _best_greek_meta(g_bare)
            uni_grouped[f"{c_lem}|{c_cpos}"].append(
                SenseEntry(
                    greek_bare=g_bare,
                    greek_canon=g_canon,
                    greek_pos=g_pos,
                    nt_clean=round(cnts[0], 2),
                    nt_syn=round(cnts[1], 2),
                    ot=round(cnts[2], 2),
                )
            )
            acc_l = uni_by_lem_acc[c_lem].get(g_bare)
            if acc_l is None:
                acc_l = [0.0, 0.0, 0.0]
                uni_by_lem_acc[c_lem][g_bare] = acc_l
            acc_l[0] += cnts[0]
            acc_l[1] += cnts[1]
            acc_l[2] += cnts[2]

        # Add lexicon priors into unigram_lex if absent
        for (c_lem, c_cpos), rows in lexicon_senses.items():
            uk = f"{c_lem}|{c_cpos}"
            existing = {e.greek_bare for e in uni_grouped.get(uk, ())}
            for g_bare, g_canon, g_pos, pw in rows:
                if g_bare not in existing:
                    uni_grouped[uk].append(
                        SenseEntry(
                            greek_bare=g_bare,
                            greek_canon=g_canon,
                            greek_pos=g_pos,
                            nt_clean=0.0,
                            nt_syn=0.0,
                            ot=0.0,
                            lexicon_prior=pw,
                        )
                    )
                    existing.add(g_bare)

        unigram_lex: dict[str, list[SenseEntry]] = {}
        for uk, entries in uni_grouped.items():
            entries.sort(
                key=lambda e: (-e.weighted_count(nt_weight=nt_weight), e.greek_bare)
            )
            unigram_lex[uk] = entries[:4]
        for c_lem, gmap in uni_by_lem_acc.items():
            if c_lem not in unigram_lex:
                rows_l: list[SenseEntry] = []
                for g_bare, cnts in gmap.items():
                    g_canon, g_pos = _best_greek_meta(g_bare)
                    rows_l.append(
                        SenseEntry(
                            greek_bare=g_bare,
                            greek_canon=g_canon,
                            greek_pos=g_pos,
                            nt_clean=round(cnts[0], 2),
                            nt_syn=round(cnts[1], 2),
                            ot=round(cnts[2], 2),
                        )
                    )
                rows_l.sort(
                    key=lambda e: (-e.weighted_count(nt_weight=nt_weight), e.greek_bare)
                )
                unigram_lex[c_lem] = rows_l[:4]

        # Known Greek lemma vocabulary from MorphGNT / tagger / inflector / lexicons
        # Prevents unlemmatized Swete-only inflected OOVs from polluting sense tables
        known_greek_bares: set[str] = set()
        if morph_tagger is not None:
            for bk in morph_tagger._inflector._known_lemmas:
                known_greek_bares.add(norm_greek_lemma(bk))
        if analyzer_inflector is not None:
            for bk in analyzer_inflector._known_lemmas:
                known_greek_bares.add(norm_greek_lemma(bk))
        for _k, rows in lexicon_senses.items():
            for g_bare, _gc, _gp, _pw in rows:
                known_greek_bares.add(g_bare)

        # Build polysemous sense inventory (content Coptic lemma -> >=2 distinct senses)
        sense_by_c: dict[str, dict[str, SenseEntry]] = defaultdict(dict)
        sense_c_tot: dict[str, float] = defaultdict(float)
        for (c_lem, g_bare), cnts in sense_counts.items():
            if g_bare in _GREEK_STOP_SENSE_BARE:
                continue
            if (
                known_greek_bares
                and cnts[0] == 0.0
                and cnts[1] == 0.0
                and g_bare not in known_greek_bares
            ):
                continue
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            sense_c_tot[c_lem] += wc

        min_sense_raw = 0.5 if is_small_corpus else 1.5
        for (c_lem, g_bare), cnts in sense_counts.items():
            if g_bare in _GREEK_STOP_SENSE_BARE:
                continue
            if (
                known_greek_bares
                and cnts[0] == 0.0
                and cnts[1] == 0.0
                and g_bare not in known_greek_bares
            ):
                continue
            raw = cnts[0] + cnts[1] + cnts[2]
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            tot = max(sense_c_tot[c_lem], 1e-9)
            prob = wc / tot
            if raw < min_sense_raw and prob < 0.08:
                continue
            if prob < 0.015 and raw < 4.0:
                continue
            g_canon, g_pos = _best_greek_meta(g_bare)
            sense_by_c[c_lem][g_bare] = SenseEntry(
                greek_bare=g_bare,
                greek_canon=g_canon,
                greek_pos=g_pos,
                nt_clean=round(cnts[0], 2),
                nt_syn=round(cnts[1], 2),
                ot=round(cnts[2], 2),
            )

        # Merge CCL / Strong's lexicon senses into polysemy candidates (low prior)
        for (c_lem, _c_cpos), rows in lexicon_senses.items():
            if c_lem not in sense_by_c:
                continue
            for g_bare, g_canon, g_pos, pw in rows:
                if g_bare in _GREEK_STOP_SENSE_BARE:
                    continue
                prev = sense_by_c[c_lem].get(g_bare)
                if prev is not None:
                    sense_by_c[c_lem][g_bare] = SenseEntry(
                        greek_bare=prev.greek_bare,
                        greek_canon=prev.greek_canon,
                        greek_pos=prev.greek_pos,
                        nt_clean=prev.nt_clean,
                        nt_syn=prev.nt_syn,
                        ot=prev.ot,
                        lexicon_prior=max(prev.lexicon_prior, pw),
                    )
                elif pw >= 0.20:
                    sense_by_c[c_lem][g_bare] = SenseEntry(
                        greek_bare=g_bare,
                        greek_canon=g_canon,
                        greek_pos=g_pos,
                        nt_clean=0.0,
                        nt_syn=0.0,
                        ot=0.0,
                        lexicon_prior=pw,
                    )

        polysemous_senses: dict[str, list[SenseEntry]] = {}
        poly_allowed_pairs: set[tuple[str, str]] = set()
        poly_greek_senses: set[str] = set()
        for c_lem, smap in sense_by_c.items():
            if len(smap) < 2:
                continue
            ranked_s = sorted(
                smap.values(),
                key=lambda e: (-e.weighted_count(nt_weight=nt_weight), e.greek_bare),
            )[:10]
            if len(ranked_s) < 2:
                continue
            # Require at least a 2nd sense with non-trivial share (>= 2% or lexicon)
            tot_w = sum(e.weighted_count(nt_weight=nt_weight) for e in ranked_s)
            second_w = ranked_s[1].weighted_count(nt_weight=nt_weight)
            if tot_w <= 0.0 or (
                second_w / tot_w < 0.015 and ranked_s[1].lexicon_prior <= 0.0
            ):
                continue
            polysemous_senses[c_lem] = ranked_s
            for se in ranked_s:
                poly_allowed_pairs.add((c_lem, se.greek_bare))
                poly_greek_senses.add(se.greek_bare)

        # ------------------------------------------------------------------
        # Pass 2: Extract Coptic-side Contextual Naive Bayes counts (Layer 4A)
        # ------------------------------------------------------------------
        # c_lem -> g_bare -> feat -> [nt_clean, nt_syn, ot]
        ctx_acc: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for domain, is_syn, w, c_unit, arcs, links_u in sent_word_links:
            if not links_u:
                continue
            for orig_idx, c_lem, g_bare, _g_pos in links_u:
                if (c_lem, g_bare) not in poly_allowed_pairs:
                    continue
                feats_by_ch = extract_coptic_context_features(
                    c_unit.morphemes, orig_idx, arcs=arcs
                )
                g_bucket = ctx_acc[c_lem][g_bare]
                for ch_feats in feats_by_ch.values():
                    for feat in ch_feats:
                        frow = g_bucket.get(feat)
                        if frow is None:
                            frow = [0.0, 0.0, 0.0]
                            g_bucket[feat] = frow
                        _add_counts(frow, domain=domain, is_synoptic=is_syn, w=w)

        # Prune Coptic context features: preserve ALL structural cues unconditionally
        # and rank lexical cues by discriminative sense-lift rather than raw frequency.
        sense_ctx_counts: dict[
            str, dict[str, dict[str, tuple[float, float, float]]]
        ] = {}
        total_ctx_feats = 0
        struct_prefixes = ("pos:", "l1p:", "r1p:", "r1l:", "cr:")
        for c_lem, gmap in ctx_acc.items():
            sense_w_map: dict[str, float] = {
                e.greek_bare: nt_weight * (e.nt_clean + e.nt_syn) + e.ot
                for e in polysemous_senses.get(c_lem, ())
            }
            lem_tot_w = max(sum(sense_w_map.values()), 1e-9)
            lem_tot_raw = sum(
                e.nt_clean + e.nt_syn + e.ot for e in polysemous_senses.get(c_lem, ())
            )
            rare_lem = is_small_corpus or lem_tot_raw < 80.0

            # Total weighted feature count across all senses of c_lem for lift ranking
            feat_lem_tot: dict[str, float] = defaultdict(float)
            for fmap in gmap.values():
                for feat, cnts in fmap.items():
                    feat_lem_tot[feat] += nt_weight * (cnts[0] + cnts[1]) + cnts[2]

            cleaned_gmap: dict[str, dict[str, tuple[float, float, float]]] = {}
            for g_bare, fmap in gmap.items():
                s_w = sense_w_map.get(g_bare, 1.0)
                struct_kept: dict[str, tuple[float, float, float]] = {}
                lex_rows: list[tuple[str, tuple[float, float, float], float]] = []
                for feat, cnts in fmap.items():
                    raw = cnts[0] + cnts[1] + cnts[2]
                    t_cnts = (round(cnts[0], 2), round(cnts[1], 2), round(cnts[2], 2))
                    if feat.startswith(struct_prefixes):
                        if rare_lem or raw >= 1.0:
                            struct_kept[feat] = t_cnts
                        continue
                    fw = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
                    exp_f = s_w * feat_lem_tot[feat] / lem_tot_w
                    lift = math.log((fw + 1.0) / (exp_f + 1.0))
                    is_bow = feat.startswith("w:")
                    if is_bow and not rare_lem and raw < 1.5 and lift < 0.35:
                        continue
                    if not is_bow and not rare_lem and raw < 1.0 and lift < 0.25:
                        continue
                    disc_score = lift * math.log1p(fw) + 0.10 * math.log1p(fw)
                    lex_rows.append((feat, t_cnts, disc_score))
                if len(lex_rows) > 260:
                    lex_rows.sort(key=lambda r: (-r[2], r[0]))
                    lex_rows = lex_rows[:260]
                merged_fmap = dict(struct_kept)
                for f, c, _ in lex_rows:
                    merged_fmap[f] = c
                if merged_fmap:
                    cleaned_gmap[g_bare] = merged_fmap
                    total_ctx_feats += len(merged_fmap)
            if cleaned_gmap:
                sense_ctx_counts[c_lem] = cleaned_gmap

        # ------------------------------------------------------------------
        # Pass 3: Greek-side Co-occurrence PMI Index (Layer 4B)
        # ------------------------------------------------------------------
        total_sents_clean = 0
        total_sents_syn = 0
        total_poly_toks = [0, 0]
        prep_win_toks: dict[str, list[int]] = {}
        df_acc: dict[str, list[int]] = {}
        # sense_bare -> ctx_key -> [cnt_clean, cnt_syn]
        cooc_acc: dict[str, dict[str, list[int]]] = defaultdict(dict)

        for is_syn, g_toks in greek_cooc_docs:
            content_set: set[str] = set()
            prep_positions: list[tuple[int, str]] = []
            for gi, gt in enumerate(g_toks):
                if (
                    gt.pos in GREEK_CONTENT_POS
                    and gt.lemma_bare not in _GREEK_STOP_SENSE_BARE
                ):
                    content_set.add(gt.lemma_bare)
                elif gt.pos == "P-" and gt.lemma_bare in TRACKED_GREEK_PREPS:
                    prep_positions.append((gi, gt.lemma_bare))
            if len(content_set) < 2 and not (content_set and prep_positions):
                continue

            if is_syn:
                total_sents_syn += 1
            else:
                total_sents_clean += 1
            slot = 1 if is_syn else 0

            for lem in content_set:
                drow = df_acc.get(lem)
                if drow is None:
                    drow = [0, 0]
                    df_acc[lem] = drow
                drow[slot] += 1

            # Record content-content pairs where at least one side is a polysemous sense
            senses_in_doc = [lem for lem in content_set if lem in poly_greek_senses]
            if senses_in_doc:
                for s_lem in senses_in_doc:
                    s_map = cooc_acc[s_lem]
                    for ctx_lem in content_set:
                        if ctx_lem == s_lem:
                            continue
                        crow = s_map.get(ctx_lem)
                        if crow is None:
                            crow = [0, 0]
                            s_map[ctx_lem] = crow
                        crow[slot] += 1

                # Local ±4 verb/content + preposition co-occurrence & calibrated rate
                for gi, gt in enumerate(g_toks):
                    if gt.lemma_bare not in poly_greek_senses:
                        continue
                    total_poly_toks[slot] += 1
                    if not prep_positions:
                        continue
                    s_map = cooc_acc[gt.lemma_bare]
                    local_preps: set[str] = set()
                    for pi, p_bare in prep_positions:
                        if abs(pi - gi) <= 4:
                            local_preps.add(f"prep:{p_bare}")
                    for pk_s in local_preps:
                        pw_row = prep_win_toks.get(pk_s)
                        if pw_row is None:
                            pw_row = [0, 0]
                            prep_win_toks[pk_s] = pw_row
                        pw_row[slot] += 1
                        crow = s_map.get(pk_s)
                        if crow is None:
                            crow = [0, 0]
                            s_map[pk_s] = crow
                        crow[slot] += 1

        # Calibrate prep:* effective DF to the exact ±4 local-window token rate
        for pk_s, pw_cnts in prep_win_toks.items():
            eff_clean = (
                max(1, round(pw_cnts[0] * total_sents_clean / total_poly_toks[0]))
                if total_poly_toks[0] > 0 and pw_cnts[0] > 0
                else 0
            )
            eff_syn = (
                max(1, round(pw_cnts[1] * total_sents_syn / total_poly_toks[1]))
                if total_poly_toks[1] > 0 and pw_cnts[1] > 0
                else 0
            )
            df_acc[pk_s] = [eff_clean, eff_syn]

        # Prune greek_cooc: keep all prep:* unconditionally + top positive-PMI pairs
        n_tot_g = max(total_sents_clean + total_sents_syn, 1)
        greek_cooc: dict[str, dict[str, tuple[int, int]]] = {}
        greek_cooc_pairs = 0
        used_ctx_keys: set[str] = set(poly_greek_senses) | set(prep_win_toks)
        for s_lem, cmap in cooc_acc.items():
            df_s = sum(df_acc.get(s_lem, (0, 0)))
            prep_kept: dict[str, tuple[int, int]] = {}
            scored_c: list[tuple[str, tuple[int, int], float]] = []
            for ctx_k, cnts in cmap.items():
                if ctx_k.startswith("prep:"):
                    prep_kept[ctx_k] = (cnts[0], cnts[1])
                    continue
                c_tot = cnts[0] + cnts[1]
                df_c = sum(df_acc.get(ctx_k, (0, 0)))
                exp_c = (df_s * df_c) / float(n_tot_g)
                pmi_est = math.log((c_tot + 0.75) / (exp_c + 0.75))
                if not is_small_corpus:
                    if pmi_est < 0.15:
                        continue
                    if c_tot < 2 and pmi_est < 0.30:
                        continue
                rank_val = pmi_est * (0.6 + math.log1p(c_tot))
                scored_c.append((ctx_k, (cnts[0], cnts[1]), rank_val))
            if len(scored_c) > 700:
                scored_c.sort(key=lambda r: (-r[2], r[0]))
                scored_c = scored_c[:700]
            merged_cooc = dict(prep_kept)
            for k, v, _ in scored_c:
                merged_cooc[k] = v
            if merged_cooc:
                greek_cooc[s_lem] = merged_cooc
                greek_cooc_pairs += len(merged_cooc)
                used_ctx_keys.update(merged_cooc.keys())

        greek_lemma_df: dict[str, tuple[int, int]] = {
            k: (v[0], v[1])
            for k, v in df_acc.items()
            if k in used_ctx_keys or v[0] + v[1] >= (1 if is_small_corpus else 3)
        }

        # ------------------------------------------------------------------
        # Finalize & prune Layers 1, 2, and 3
        # ------------------------------------------------------------------
        min_phr_raw = 0.5 if is_small_corpus else 2.0
        phr_grouped: dict[str, list[PhraseTarget]] = defaultdict(list)
        for (src_str, trg_bares), cnts in phr_counts.items():
            raw = cnts[0] + cnts[1] + cnts[2]
            if raw < min_phr_raw:
                continue
            tot_c = phr_src_tot[src_str]
            denom = nt_weight * (tot_c[0] + tot_c[1]) + tot_c[2]
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            if denom <= 0.0 or (wc / denom) < 0.08:
                continue
            surf_cnt = phr_surf_freq.get((src_str, trg_bares))
            best_surf = (
                surf_cnt.most_common(1)[0][0] if surf_cnt else " ".join(trg_bares)
            )
            phr_grouped[src_str].append(
                PhraseTarget(
                    greek_lemmas=trg_bares,
                    key_lemmas=phr_key_lemmas[trg_bares],
                    best_surface=best_surf,
                    nt_clean=round(cnts[0], 2),
                    nt_syn=round(cnts[1], 2),
                    ot=round(cnts[2], 2),
                )
            )
        phrases: dict[str, list[PhraseTarget]] = {}
        phrase_src_totals: dict[str, tuple[float, float, float]] = {}
        for src_str, entries in phr_grouped.items():
            entries.sort(
                key=lambda e: (-e.weighted_count(nt_weight=nt_weight), e.best_surface)
            )
            phrases[src_str] = entries[:6]
            t = phr_src_tot[src_str]
            phrase_src_totals[src_str] = (
                round(t[0], 2),
                round(t[1], 2),
                round(t[2], 2),
            )

        min_morph_raw = 0.5 if is_small_corpus else 3.0
        morph_grouped: dict[str, list[MorphPatternTarget]] = defaultdict(list)
        for (skel, g_tmpl), cnts in morph_counts.items():
            raw = cnts[0] + cnts[1] + cnts[2]
            if raw < min_morph_raw:
                continue
            tot_c = morph_src_tot[skel]
            denom = nt_weight * (tot_c[0] + tot_c[1]) + tot_c[2]
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            if denom <= 0.0 or (wc / denom) < 0.04:
                continue
            morph_grouped[skel].append(
                MorphPatternTarget(
                    greek_template=g_tmpl,
                    nt_clean=round(cnts[0], 2),
                    nt_syn=round(cnts[1], 2),
                    ot=round(cnts[2], 2),
                )
            )
        morph_patterns: dict[str, list[MorphPatternTarget]] = {}
        morph_src_totals: dict[str, tuple[float, float, float]] = {}
        for skel, entries in morph_grouped.items():
            entries.sort(
                key=lambda e: (-e.weighted_count(nt_weight=nt_weight), e.greek_template)
            )
            morph_patterns[skel] = entries[:8]
            t = morph_src_tot[skel]
            morph_src_totals[skel] = (round(t[0], 2), round(t[1], 2), round(t[2], 2))

        min_dep_raw = 0.5 if is_small_corpus else 2.0
        dep_grouped: dict[str, list[DepTripleTarget]] = defaultdict(list)
        for (tkey, (gh_b, gc_b)), cnts in dep_counts.items():
            raw = cnts[0] + cnts[1] + cnts[2]
            if raw < min_dep_raw:
                continue
            tot_c = dep_src_tot[tkey]
            denom = nt_weight * (tot_c[0] + tot_c[1]) + tot_c[2]
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            if denom <= 0.0 or (wc / denom) < 0.06:
                continue
            gh_c, gc_c = dep_canon.get((gh_b, gc_b), (gh_b, gc_b))
            dep_grouped[tkey].append(
                DepTripleTarget(
                    head_greek_bare=gh_b,
                    child_greek_bare=gc_b,
                    head_greek_canon=gh_c,
                    child_greek_canon=gc_c,
                    nt_clean=round(cnts[0], 2),
                    nt_syn=round(cnts[1], 2),
                    ot=round(cnts[2], 2),
                )
            )
        dep_triples: dict[str, list[DepTripleTarget]] = {}
        dep_triple_totals: dict[str, tuple[float, float, float]] = {}
        for tkey, entries in dep_grouped.items():
            entries.sort(
                key=lambda e: (
                    -e.weighted_count(nt_weight=nt_weight),
                    e.head_greek_bare,
                    e.child_greek_bare,
                )
            )
            dep_triples[tkey] = entries[:6]
            t = dep_src_tot[tkey]
            dep_triple_totals[tkey] = (round(t[0], 2), round(t[1], 2), round(t[2], 2))

        dep_pos_grouped: dict[str, list[DepPosTarget]] = defaultdict(list)
        for (vkey, gh_b), cnts in dep_pos_counts.items():
            raw = cnts[0] + cnts[1] + cnts[2]
            if raw < min_dep_raw:
                continue
            tot_c = dep_pos_src_tot[vkey]
            denom = nt_weight * (tot_c[0] + tot_c[1]) + tot_c[2]
            wc = nt_weight * (cnts[0] + cnts[1]) + cnts[2]
            if denom <= 0.0 or (wc / denom) < 0.03:
                continue
            gh_c, gh_pos = _best_greek_meta(gh_b)
            dep_pos_grouped[vkey].append(
                DepPosTarget(
                    head_greek_bare=gh_b,
                    head_greek_canon=gh_c,
                    head_greek_pos=gh_pos,
                    nt_clean=round(cnts[0], 2),
                    nt_syn=round(cnts[1], 2),
                    ot=round(cnts[2], 2),
                )
            )
        dep_pos_triples: dict[str, list[DepPosTarget]] = {}
        dep_pos_totals: dict[str, tuple[float, float, float]] = {}
        for vkey, entries in dep_pos_grouped.items():
            entries.sort(
                key=lambda e: (
                    -e.weighted_count(nt_weight=nt_weight),
                    e.head_greek_bare,
                )
            )
            dep_pos_triples[vkey] = entries[:8]
            t = dep_pos_src_tot[vkey]
            dep_pos_totals[vkey] = (round(t[0], 2), round(t[1], 2), round(t[2], 2))

        all_nt_ids = nt_clean_ids + nt_syn_ids
        elapsed = round(time.perf_counter() - t0, 2)
        meta = RetrievalIndexMetadata(
            nt_unit_count=len(all_nt_ids),
            nt_clean_unit_count=len(nt_clean_ids),
            nt_synoptic_unit_count=len(nt_syn_ids),
            ot_unit_count=len(ot_ids),
            patristic_greek_sentences=pat_count,
            greek_cooc_total_sents_clean=total_sents_clean,
            greek_cooc_total_sents_syn=total_sents_syn,
            exclude_synoptic_at_build=exclude_synoptic_thomas,
            nt_weight=nt_weight,
            nt_train_unit_ids_sha256=hash_unit_ids(all_nt_ids),
            ot_train_unit_ids_sha256=hash_unit_ids(ot_ids),
            blind_excluded_count=len(excl_ids),
            verified_zero_overlap_blind=not (
                (set(all_nt_ids) | set(ot_ids)) & excl_ids
            ),
            phrase_source_count=len(phrases),
            phrase_pair_count=sum(len(v) for v in phrases.values()),
            morph_pattern_source_count=len(morph_patterns),
            morph_pattern_pair_count=sum(len(v) for v in morph_patterns.values()),
            dep_triple_source_count=len(dep_triples),
            dep_triple_pair_count=sum(len(v) for v in dep_triples.values()),
            dep_pos_source_count=len(dep_pos_triples),
            dep_pos_pair_count=sum(len(v) for v in dep_pos_triples.values()),
            polysemous_lemma_count=len(polysemous_senses),
            total_sense_entries=sum(len(v) for v in polysemous_senses.values()),
            coptic_ctx_feature_count=total_ctx_feats,
            greek_cooc_lemma_count=len(greek_lemma_df),
            greek_cooc_pair_count=greek_cooc_pairs,
            build_seconds=elapsed,
        )

        return cls(
            phrases=phrases,
            phrase_src_totals=phrase_src_totals,
            morph_patterns=morph_patterns,
            morph_src_totals=morph_src_totals,
            dep_triples=dep_triples,
            dep_triple_totals=dep_triple_totals,
            dep_pos_triples=dep_pos_triples,
            dep_pos_totals=dep_pos_totals,
            unigram_lex=unigram_lex,
            polysemous_senses=polysemous_senses,
            sense_ctx_counts=sense_ctx_counts,
            greek_lemma_df=greek_lemma_df,
            greek_cooc=greek_cooc,
            metadata=meta,
        )

    @classmethod
    def build_full(
        cls,
        *,
        repo_root: Path,
        coptic_analyzer: CopticAnalyzer,
        morph_tagger: KoineMorphTagger | None = None,
        analyzer_inflector: GreekInflector | None = None,
        ccl_lexicon: CclLexicon | None = None,
        model_v5_dir: Path | None = None,
        blind_corpus_path: Path | None = None,
        blind_policy: BlindExclusionPolicy | None = None,
        v6_hygiene: bool = False,
        screen_patristics_nt_ngrams: bool = True,
        include_patristics: bool = True,
        exclude_synoptic_thomas: bool = False,
        nt_weight: float = 3.0,
        seed: int = 42,
    ) -> BilingualRetrievalIndex:
        """Build the full clean NT (7,782) + clean OT (17,592) + Koine index."""
        downloads = repo_root / "data" / "downloads"
        split_path = repo_root / "data" / "training" / "splits" / "nt-split-v1.json"
        split = load_nt_split(split_path)
        nt_train_ids = clean_nt_train_ids(
            split, exclude_synoptic_thomas=exclude_synoptic_thomas
        )
        nt_dev_ids = {
            uid
            for p in split.passages
            if p.role is PassageRole.DEV
            for uid in p.unit_ids
        }
        nt_holdout_ids = {
            uid
            for p in split.passages
            if p.role is PassageRole.HOLDOUT
            for uid in p.unit_ids
        }

        blind_path = blind_corpus_path or (repo_root / DEFAULT_BLIND_CORPUS_REL)
        blind_ids, blind_greek_bare = load_blind_corpus_exclusions(blind_path)

        raw_nt = pair_horner_morphgnt(
            sword_root=downloads / "sword",
            morphgnt_dir=downloads / "morphgnt-sblgnt",
        )
        all_nt_ids = {g.unit_id for _c, g in raw_nt}
        excluded_ids = (
            (all_nt_ids - nt_train_ids) | nt_dev_ids | nt_holdout_ids | blind_ids
        )

        # Analyze clean NT Coptic units (attaches lemma, POS, and UD head_seq/dep_rel)
        train_raw_c = []
        greek_by_id: dict[str, GreekUnit] = {}
        for c_u, g_u in raw_nt:
            if g_u.unit_id not in nt_train_ids:
                continue
            if blind_policy is not None and (
                blind_policy.should_exclude_coptic_unit(c_u)
                or blind_policy.should_exclude_greek_text(
                    g_u.normalized_text, unit_id=g_u.unit_id
                )
            ):
                continue
            train_raw_c.append(c_u)
            greek_by_id[g_u.unit_id] = g_u
        analyzed_nt_c = coptic_analyzer.analyze_units(train_raw_c)
        nt_pairs = [
            (c_u, greek_by_id[c_u.unit_id])
            for c_u in analyzed_nt_c
            if c_u.unit_id in greek_by_id
            and (
                blind_policy is None or not blind_policy.should_exclude_coptic_unit(c_u)
            )
        ]

        # Reconstruct exact clean model-v5 OT train (17,592 verses, zero blind overlap)
        morphgnt_all = load_morphgnt_nt(downloads / "morphgnt-sblgnt")
        proper_bare_lemmas: set[str] = set()
        for uid, gu in morphgnt_all.items():
            if uid in nt_train_ids:
                for tok in gu.tokens:
                    if tok.morph.pos == "N-" and tok.lemma and tok.lemma[0].isupper():
                        proper_bare_lemmas.add(strip_greek_to_bare(tok.lemma))
                        if tok.normalized:
                            proper_bare_lemmas.add(strip_greek_to_bare(tok.normalized))
        if analyzer_inflector is not None:
            for bk, (kl_lem, kl_pos) in analyzer_inflector._known_lemmas.items():
                if kl_pos in {"N-", "NPROP"} and kl_lem and kl_lem[0].isupper():
                    proper_bare_lemmas.add(bk)
                    proper_bare_lemmas.add(strip_greek_to_bare(kl_lem))

        raw_ot_pairs = load_ot_swete_pairs(
            tt_zip=downloads / "sahidic-ot" / "sahidic.ot_TT.zip",
            swete_dir=downloads / "lxx-swete",
            recover_versification=True,
            v6_hygiene=v6_hygiene,
            blind_policy=blind_policy,
        )
        clean_ot_pairs: list[tuple[CopticUnit, GreekUnit]] = []
        for c_u, g_u in raw_ot_pairs:
            if c_u.unit_id in blind_ids or c_u.unit_id.lower() in blind_ids:
                continue
            g_txt = normalize_greek_sentence_casing(
                normalize_greek_unit_target(g_u),
                proper_bare_lemmas=proper_bare_lemmas,
            )
            if not c_u.morphemes or not g_txt:
                continue
            if any(
                "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
                for m in c_u.morphemes
                if m.pos != "PUNCT"
            ):
                continue
            if not _is_clean_greek_sentence(g_txt):
                continue
            if blind_greek_bare and strip_greek_to_bare(g_txt) in blind_greek_bare:
                continue
            if blind_policy is not None and (
                blind_policy.should_exclude_coptic_unit(c_u)
                or blind_policy.should_exclude_greek_text(g_txt, unit_id=g_u.unit_id)
            ):
                continue
            n_gw = len(g_txt.split())
            n_cm = sum(1 for m in c_u.morphemes if m.pos != "PUNCT")
            if n_gw >= 6 and (n_cm / max(n_gw, 1) < 0.45 or n_cm / max(n_gw, 1) > 4.5):
                continue
            clean_ot_pairs.append((c_u, g_u))

        nt_eval_blocked_5grams: set[str] = set()
        if screen_patristics_nt_ngrams:
            for uid in nt_dev_ids | nt_holdout_ids:
                gu_eval = morphgnt_all.get(uid)
                if gu_eval is not None:
                    nt_eval_blocked_5grams.update(
                        greek_bare_ngrams(gu_eval.normalized_text, 5)
                    )

        extra_greek: list[tuple[str, str, str]] = []
        if include_patristics:
            for uid, sent in load_all_patristic_koine_sentences(
                downloads, apostolic_fathers_only=False
            ):
                if blind_greek_bare and strip_greek_to_bare(sent) in blind_greek_bare:
                    continue
                if blind_policy is not None and blind_policy.should_exclude_greek_text(
                    sent, unit_id=uid
                ):
                    continue
                if nt_eval_blocked_5grams and (
                    greek_bare_ngrams(sent, 5) & nt_eval_blocked_5grams
                ):
                    continue
                src_id = (
                    "apostolic-fathers"
                    if uid.startswith("af.")
                    else "first1k-koine-prose"
                )
                extra_greek.append((uid, src_id, sent))

        ccl_xml = downloads / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
        strongs_xml = downloads / "strongs-greek" / "strongsgreek.xml"

        idx = cls.build_from_bitext(
            nt_pairs=nt_pairs,
            ot_pairs=clean_ot_pairs,
            extra_greek_sentences=extra_greek,
            morph_tagger=morph_tagger,
            analyzer_inflector=analyzer_inflector,
            ccl_lexicon=ccl_lexicon,
            ccl_xml_path=ccl_xml if ccl_xml.is_file() else None,
            strongs_xml_path=strongs_xml if strongs_xml.is_file() else None,
            excluded_ids=excluded_ids,
            excluded_greek_bare=blind_greek_bare,
            blind_policy=blind_policy,
            preserve_homographs=v6_hygiene,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
            nt_weight=nt_weight,
            repo_root=repo_root,
            seed=seed,
        )

        # Verify against frozen model-v5 training provenance when available
        v5_dir = model_v5_dir or (repo_root / "data" / "mappings" / "model-v5")
        prov_path = v5_dir / "training-provenance.json"
        if prov_path.is_file():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            v5_nt_match = (
                not exclude_synoptic_thomas
                and idx.metadata.nt_unit_count == int(prov["nt_train_unit_count"])
                and idx.metadata.nt_train_unit_ids_sha256
                == str(prov["nt_train_unit_ids_sha256"])
            )
            v5_ot_match = idx.metadata.ot_unit_count == int(
                prov["ot_train_unit_count"]
            ) and idx.metadata.ot_train_unit_ids_sha256 == str(
                prov["ot_train_unit_ids_sha256"]
            )
            idx.metadata = replace(
                idx.metadata,
                v5_nt_provenance_match=v5_nt_match,
                v5_ot_provenance_match=v5_ot_match,
                blind_excluded_count=len({u.lower() for u in blind_ids}),
            )
        return idx
