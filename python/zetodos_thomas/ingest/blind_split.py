# SPDX-License-Identifier: Apache-2.0
"""Builder and cryptographic resolver for the locked model-v6 blind eval split.

Stores ONLY structural IDs, whole books, chapter/Swete ranges, manifest pins,
and SHA-256 integrity digests in git (zero raw CC-BY-SA source text). Resolves
an immutable ``BlindExclusionPolicy`` against pinned local downloads and
verifies every count and SHA-256 digest before allowing ``model-v6`` training.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from zetodos_thomas.ingest.apophthegmata import (
    extract_apophthegmata_greek_parallel,
    parse_apophthegmata_tt,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    HoldoutValidationError,
    build_blind_exclusion_policy,
    coptic_bound_group_ngrams,
    greek_bare_ngrams,
    sha256_file,
    validate_blind_split_artifact,
)
from zetodos_thomas.ingest.ot_swete import (
    BOOK_TO_SWETE_V6,
    load_sahidic_ot_chapters,
    parse_swete_file,
    swete_raw_chapter_ranges_for_ot_chapters,
    swete_raw_refs_for_ot_chapters,
)
from zetodos_thomas.ingest.paths import BLIND_SPLIT_V6_REL
from zetodos_thomas.schemas.holdout import (
    ApopHoldoutSpec,
    BlindEvalSplit,
    BlindScreeningPolicy,
    BlindSplitIntegrity,
    OTChapterRange,
    OTHoldoutSpec,
    SweteChapterRange,
)
from zetodos_thomas.schemas.linguistic import CopticUnit

V6_BLIND_SPLIT_ID = "blind-eval-v6-v1"

# Tier A — Multi-genre Sahidic OT x Swete LXX zero-exposure blind evaluation set
# (~2.5% of OT across narrative, prophetic, liturgical/poetic, and wisdom genres).
V6_BLIND_WHOLE_BOOKS: tuple[str, ...] = (
    "Habakkuk",
    "Jonah",
    "Prayer_of_Manasses",
    "Ruth",
    "Song_of_Solomon",
)

V6_BLIND_CHAPTER_RANGES: tuple[tuple[str, int, int, str], ...] = (
    (
        "Baruch",
        4,
        5,
        "Prophetic/poetic consolation chapters (whole contiguous chapter block).",
    ),
    (
        "Proverbs",
        30,
        31,
        "Wisdom sayings transposed into Swete 29.Proverbia.txt ch. 24 & 29.",
    ),
    (
        "Sirach",
        24,
        24,
        "Wisdom personification hymn (whole chapter block).",
    ),
    (
        "Wisdom",
        7,
        9,
        "Wisdom of Solomon core philosophical chapters (whole contiguous block).",
    ),
)

V6_BLIND_GENRE_BY_BOOK: dict[str, str] = {
    "Baruch": "prophetic",
    "Habakkuk": "prophetic",
    "Jonah": "prophetic",
    "Prayer_of_Manasses": "liturgical",
    "Proverbs": "wisdom",
    "Ruth": "narrative",
    "Sirach": "wisdom",
    "Song_of_Solomon": "liturgical",
    "Wisdom": "wisdom",
}

_PINNED_MANIFEST_FILES: tuple[str, ...] = (
    "scriptorium-sahidic-ot.json",
    "swete-lxx.json",
    "scriptorium-apophthegmata.json",
)


def _hash_sorted_strings(values: Iterable[str]) -> str:
    payload = "\n".join(sorted(set(values))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _swete_files_for_book(book: str) -> tuple[str, ...]:
    spec = BOOK_TO_SWETE_V6.get(book)
    if spec is None:
        return ()
    return (spec,) if isinstance(spec, str) else tuple(spec)


def _resolve_held_out_swete_refs_for_split(
    split: BlindEvalSplit,
    *,
    swete_dir: Path,
) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Resolve exact raw Swete ``(file, raw_ch, raw_vs)`` refs and Greek texts.

    Uses ``swete_raw_refs_for_ot_chapters`` on every held-out OT book/chapter
    block so composite Swete files like ``28.Odae.txt`` contribute ONLY the
    held-out book's verses (e.g. ch. 8 for ``Prayer_of_Manasses``) to the
    blocked Greek 5-gram index, while ``28.Odae.txt`` itself remains excluded
    as a whole file from Swete monolingual Greek pools.
    """
    sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    refs: set[tuple[str, int, int]] = set()

    for book in split.ot_holdout.whole_books:
        if book == "Prayer_of_Manasses":
            refs.update(swete_raw_refs_for_ot_chapters(book, 1, 1, swete_dir=swete_dir))
            continue
        for fname in _swete_files_for_book(book):
            fpath = sw_data / fname
            if not fpath.is_file():
                msg = f"missing Swete LXX file required by blind split: {fpath}"
                raise FileNotFoundError(msg)
            raw_parsed = parse_swete_file(fpath, v6_hygiene=False)
            for raw_ch, raw_vs in raw_parsed:
                refs.add((fname, raw_ch, raw_vs))

    for cr in split.ot_holdout.chapter_ranges:
        refs.update(
            swete_raw_refs_for_ot_chapters(
                cr.book,
                cr.chapter_start,
                cr.chapter_end,
                swete_dir=swete_dir,
            )
        )

    for sr in split.ot_holdout.excluded_swete_chapter_ranges:
        for vs in range(sr.verse_start, sr.verse_end + 1):
            refs.add((sr.file, sr.chapter, vs))

    # Parse only referenced Swete files (both raw and v6-cleaned so no Greek
    # 5-gram slips past apparatus-digit stripping or casing normalization).
    needed_files = sorted({fname for fname, _ch, _vs in refs})
    raw_by_file: dict[str, dict[tuple[int, int], list[str]]] = {}
    v6_by_file: dict[str, dict[tuple[int, int], list[str]]] = {}
    for fname in needed_files:
        fpath = sw_data / fname
        if not fpath.is_file():
            msg = f"missing Swete LXX file required by blind split: {fpath}"
            raise FileNotFoundError(msg)
        raw_by_file[fname] = parse_swete_file(fpath, v6_hygiene=False)
        v6_by_file[fname] = parse_swete_file(fpath, v6_hygiene=True)

    # Filter refs to verses actually present in Swete files
    existing_refs: list[tuple[str, int, int]] = []
    greek_texts: list[str] = []
    for fname, raw_ch, raw_vs in sorted(refs):
        raw_w = raw_by_file.get(fname, {}).get((raw_ch, raw_vs))
        v6_w = v6_by_file.get(fname, {}).get((raw_ch, raw_vs))
        if raw_w is None and v6_w is None:
            continue
        existing_refs.append((fname, raw_ch, raw_vs))
        if raw_w:
            greek_texts.append(" ".join(raw_w))
        if v6_w:
            greek_texts.append(" ".join(v6_w))
    return existing_refs, greek_texts


def _resolve_held_out_ot_units(
    split: BlindEvalSplit,
    *,
    ot_zip: Path,
) -> list[CopticUnit]:
    """Load every Sahidic OT ``CopticUnit`` belonging to ``split.ot_holdout``."""
    ot_by_book = load_sahidic_ot_chapters(ot_zip, include_unmapped=True)
    whole_books = set(split.ot_holdout.whole_books)
    ch_ranges = [
        (r.book, r.chapter_start, r.chapter_end)
        for r in split.ot_holdout.chapter_ranges
    ]
    explicit_ids = set(split.ot_holdout.explicit_unit_ids)

    held_out: list[CopticUnit] = []
    for book, verses in sorted(ot_by_book.items()):
        in_whole = book in whole_books
        for (ch, _vs), unit in sorted(verses.items()):
            in_range = any(
                b == book and c_lo <= ch <= c_hi for b, c_lo, c_hi in ch_ranges
            )
            if in_whole or in_range or unit.unit_id in explicit_ids:
                held_out.append(unit)
    return held_out


def _resolve_held_out_apop_units(
    excluded_doc_ids: set[str],
    *,
    ap_root: Path,
) -> list[CopticUnit]:
    """Load every Apophthegmata ``CopticUnit`` belonging to ``excluded_doc_ids``."""
    tt_dir = ap_root / "AP" / "apophthegmata.patrum_TT"
    if not tt_dir.is_dir():
        tt_dir = ap_root
    if not tt_dir.is_dir():
        msg = f"missing Apophthegmata Patrum TT directory: {tt_dir}"
        raise FileNotFoundError(msg)

    units: list[CopticUnit] = []
    for tt_path in sorted(tt_dir.rglob("*.tt")):
        doc_id = tt_path.stem.replace(" ", "_")
        if doc_id not in excluded_doc_ids:
            continue
        text = tt_path.read_text(encoding="utf-8", errors="replace")
        for ap_u in parse_apophthegmata_tt(text, doc_id=doc_id):
            units.append(ap_u.coptic)
    return units


def build_blind_split_v6_v1(repo_root: Path) -> BlindEvalSplit:
    """Deterministically construct the locked ``blind-eval-v6-v1`` split artifact."""
    root = repo_root.resolve()
    downloads = root / "data" / "downloads"
    manifests_dir = root / "data" / "manifests"
    ot_zip = downloads / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_dir = downloads / "lxx-swete"
    ap_root = downloads / "apophthegmata-patrum"

    if not ot_zip.is_file():
        msg = f"missing Sahidic OT zip: {ot_zip}"
        raise FileNotFoundError(msg)
    if not swete_dir.is_dir():
        msg = f"missing Swete LXX directory: {swete_dir}"
        raise FileNotFoundError(msg)

    source_pins: dict[str, str] = {}
    for mf_name in _PINNED_MANIFEST_FILES:
        mf_path = manifests_dir / mf_name
        if mf_path.is_file():
            source_pins[mf_name.removesuffix(".json")] = sha256_file(mf_path)

    # Whole-book Swete files (all mapped recensions, incl. 28.Odae.txt for Manasses)
    excluded_swete_files = sorted(
        {
            fname
            for book in V6_BLIND_WHOLE_BOOKS
            for fname in _swete_files_for_book(book)
        }
    )

    chapter_ranges = [
        OTChapterRange(book=book, chapter_start=c0, chapter_end=c1, notes=note)
        for book, c0, c1, note in V6_BLIND_CHAPTER_RANGES
    ]

    swete_ch_ranges: list[SweteChapterRange] = []
    # Also record Prayer of Manasses exact Ode 8 range explicitly for clarity
    for fname, ch, v_lo, v_hi in swete_raw_chapter_ranges_for_ot_chapters(
        "Prayer_of_Manasses", 1, 1, swete_dir=swete_dir
    ):
        swete_ch_ranges.append(
            SweteChapterRange(
                file=fname,
                chapter=ch,
                verse_start=v_lo,
                verse_end=v_hi,
                notes="Prayer_of_Manasses (1:1-15 -> Swete 28.Odae.txt ch. 8).",
            )
        )
    for book, c0, c1, _note in V6_BLIND_CHAPTER_RANGES:
        for fname, ch, v_lo, v_hi in swete_raw_chapter_ranges_for_ot_chapters(
            book, c0, c1, swete_dir=swete_dir
        ):
            swete_ch_ranges.append(
                SweteChapterRange(
                    file=fname,
                    chapter=ch,
                    verse_start=v_lo,
                    verse_end=v_hi,
                    notes=f"{book} ch. {c0}-{c1} raw Swete range.",
                )
            )
    swete_ch_ranges.sort(key=lambda r: (r.file, r.chapter, r.verse_start, r.verse_end))

    # Tier B — Reserve ALL Apophthegmata .tt docs with Greek parallel metadata
    ap_tt_dir = ap_root / "AP" / "apophthegmata.patrum_TT"
    if not ap_tt_dir.is_dir():
        ap_tt_dir = ap_root
    apop_doc_ids: list[str] = []
    apop_units: list[CopticUnit] = []
    for tt_path in sorted(ap_tt_dir.rglob("*.tt")):
        text = tt_path.read_text(encoding="utf-8", errors="replace")
        if not extract_apophthegmata_greek_parallel(text):
            continue
        doc_id = tt_path.stem.replace(" ", "_")
        apop_doc_ids.append(doc_id)
        for ap_u in parse_apophthegmata_tt(text, doc_id=doc_id):
            apop_units.append(ap_u.coptic)
    apop_doc_ids.sort()
    apop_unit_ids = sorted({u.unit_id for u in apop_units})

    screening = BlindScreeningPolicy()
    placeholder_sha = "0" * 64
    draft = BlindEvalSplit(
        id=V6_BLIND_SPLIT_ID,
        title="Locked model-v6 End-to-End Zero-Exposure Blind Evaluation Split (v1)",
        target_model_series="model-v6",
        purpose=(
            "Pre-registered untouched end-to-end zero-exposure blind evaluation "
            "holdout for model-v6+ (zero Coptic and zero Greek exposure across "
            "analyzer, UD parser, inflector, aligner, tokenizer, LM, denoising, "
            "reverse BT, seq2seq, morph tagger, retrieval TM, idioms, and "
            "accent restorer)."
        ),
        source_manifest_pins=source_pins,
        ot_holdout=OTHoldoutSpec(
            whole_books=sorted(V6_BLIND_WHOLE_BOOKS),
            chapter_ranges=chapter_ranges,
            explicit_unit_ids=[],
            excluded_swete_files=excluded_swete_files,
            excluded_swete_chapter_ranges=swete_ch_ranges,
            genre_by_book=dict(sorted(V6_BLIND_GENRE_BY_BOOK.items())),
        ),
        apophthegmata_holdout=ApopHoldoutSpec(
            policy="all_greek_parallel_annotated",
            excluded_doc_ids=apop_doc_ids,
            excluded_unit_ids=apop_unit_ids,
        ),
        screening_policy=screening,
        integrity=BlindSplitIntegrity(
            resolved_ot_unit_count=0,
            resolved_apop_unit_count=0,
            resolved_swete_ref_count=0,
            ot_unit_ids_sha256=placeholder_sha,
            apop_unit_ids_sha256=placeholder_sha,
            swete_refs_sha256=placeholder_sha,
            blocked_greek_5grams_sha256=placeholder_sha,
            blocked_coptic_bound_5grams_sha256=placeholder_sha,
        ),
        notes=(
            "Structural IDs, chapter/Swete ranges, manifest pins, and SHA-256 "
            "digests only (zero raw CC-BY-SA text). Tier A reserves ~2.5% of "
            "Sahidic OT x Swete LXX across narrative, prophetic, liturgical, "
            "and wisdom genres (including transposed Proverbs 30-31 and "
            "Prayer of Manasses -> 28.Odae.txt ch. 8; 28.Odae.txt is excluded "
            "as a whole file from monolingual Swete pools so Ode 4 [Hab 3], "
            "Ode 6 [Jonah 2], and Ode 8 [Manasses] never leak). Tier B reserves "
            "all Greek-parallel-annotated Sahidic Apophthegmata Patrum sayings "
            "(Greek_source / Greek_edition / Greek metadata) for zero-Coptic-"
            "exposure monastic saying evaluation."
        ),
    )

    ot_units = _resolve_held_out_ot_units(draft, ot_zip=ot_zip)
    ot_unit_ids = sorted({u.unit_id for u in ot_units})
    swete_refs, greek_texts = _resolve_held_out_swete_refs_for_split(
        draft, swete_dir=swete_dir
    )
    swete_ref_strs = [f"{fname}:{ch}.{vs}" for fname, ch, vs in swete_refs]

    blocked_greek: set[str] = set()
    for g_txt in greek_texts:
        blocked_greek |= greek_bare_ngrams(g_txt, order=screening.greek_bare_ngram_n)

    blocked_coptic_bound: set[str] = set()
    for c_u in (*ot_units, *apop_units):
        bound_txt = c_u.original_text or c_u.normalized_text
        blocked_coptic_bound |= coptic_bound_group_ngrams(
            bound_txt, order=screening.coptic_bound_group_ngram_n
        )

    integrity = BlindSplitIntegrity(
        resolved_ot_unit_count=len(ot_unit_ids),
        resolved_apop_unit_count=len(apop_unit_ids),
        resolved_swete_ref_count=len(swete_ref_strs),
        ot_unit_ids_sha256=_hash_sorted_strings(ot_unit_ids),
        apop_unit_ids_sha256=_hash_sorted_strings(apop_unit_ids),
        swete_refs_sha256=_hash_sorted_strings(swete_ref_strs),
        blocked_greek_5grams_sha256=_hash_sorted_strings(blocked_greek),
        blocked_coptic_bound_5grams_sha256=_hash_sorted_strings(blocked_coptic_bound),
    )
    return draft.model_copy(update={"integrity": integrity})


def write_blind_split_v6_v1(
    repo_root: Path, *, out_path: Path | None = None
) -> tuple[Path, BlindEvalSplit]:
    """Build and write ``data/training/splits/blind-eval-v6-v1.json``."""
    root = repo_root.resolve()
    split = build_blind_split_v6_v1(root)
    target = out_path or (root / BLIND_SPLIT_V6_REL)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(split.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validate_blind_split_artifact(target, book_to_swete=BOOK_TO_SWETE_V6)
    return target, split


def resolve_blind_exclusion_policy(
    split_path: Path,
    *,
    downloads_dir: Path,
    verify_integrity: bool = True,
) -> BlindExclusionPolicy:
    """Resolve a locked ``BlindEvalSplit`` into an immutable ``BlindExclusionPolicy``.

    Reads pinned local Sahidic OT, Swete LXX, and Apophthegmata downloads to
    populate exact excluded unit IDs, Greek bare 5-grams, Coptic bound-group
    5-grams, Coptic morpheme 8-grams, and Coptic content-lemma 5-grams, then
    cryptographically checks all counts and SHA-256 digests against
    ``split.integrity``.
    """
    split = validate_blind_split_artifact(split_path, book_to_swete=BOOK_TO_SWETE_V6)
    ot_zip = downloads_dir / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_dir = downloads_dir / "lxx-swete"
    ap_root = downloads_dir / "apophthegmata-patrum"

    ot_units = _resolve_held_out_ot_units(split, ot_zip=ot_zip)
    apop_units = _resolve_held_out_apop_units(
        set(split.apophthegmata_holdout.excluded_doc_ids), ap_root=ap_root
    )
    swete_refs, greek_texts = _resolve_held_out_swete_refs_for_split(
        split, swete_dir=swete_dir
    )

    ot_unit_ids = sorted({u.unit_id for u in ot_units})
    apop_unit_ids = sorted({u.unit_id for u in apop_units})
    swete_ref_strs = [f"{fname}:{ch}.{vs}" for fname, ch, vs in swete_refs]

    coptic_bound_texts = [
        (u.original_text or u.normalized_text) for u in (*ot_units, *apop_units)
    ]
    coptic_morpheme_seqs: list[Sequence[object]] = [
        u.morphemes for u in (*ot_units, *apop_units) if u.morphemes
    ]

    policy = build_blind_exclusion_policy(
        split,
        split_path=split_path,
        greek_texts=greek_texts,
        coptic_bound_texts=coptic_bound_texts,
        coptic_morpheme_seqs=coptic_morpheme_seqs,
        resolved_unit_ids=(*ot_unit_ids, *apop_unit_ids),
    )

    if verify_integrity:
        integ = split.integrity
        checks: tuple[tuple[str, object, object], ...] = (
            ("resolved_ot_unit_count", len(ot_unit_ids), integ.resolved_ot_unit_count),
            (
                "resolved_apop_unit_count",
                len(apop_unit_ids),
                integ.resolved_apop_unit_count,
            ),
            (
                "resolved_swete_ref_count",
                len(swete_ref_strs),
                integ.resolved_swete_ref_count,
            ),
            (
                "ot_unit_ids_sha256",
                _hash_sorted_strings(ot_unit_ids),
                integ.ot_unit_ids_sha256,
            ),
            (
                "apop_unit_ids_sha256",
                _hash_sorted_strings(apop_unit_ids),
                integ.apop_unit_ids_sha256,
            ),
            (
                "swete_refs_sha256",
                _hash_sorted_strings(swete_ref_strs),
                integ.swete_refs_sha256,
            ),
            (
                "blocked_greek_5grams_sha256",
                _hash_sorted_strings(policy.blocked_greek_5grams),
                integ.blocked_greek_5grams_sha256,
            ),
            (
                "blocked_coptic_bound_5grams_sha256",
                _hash_sorted_strings(policy.blocked_coptic_bound_5grams),
                integ.blocked_coptic_bound_5grams_sha256,
            ),
        )
        mismatches = [
            f"{name}: got={got!r} expected={exp!r}"
            for name, got, exp in checks
            if got != exp
        ]
        if mismatches:
            msg = f"Blind split {split.id!r} integrity check failed: " + "; ".join(
                mismatches
            )
            raise HoldoutValidationError(msg)

    return policy
