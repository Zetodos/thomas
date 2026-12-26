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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.coptic.representation import (
    V2CopticFormatter,
    clean_coptic_token,
    pos_marker_for,
)
from zetodos_thomas.greek.text import (
    format_greek_natural_lower,
    format_greek_natural_text,
    greekify_coptic,
    is_clean_greek_sentence,
)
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
from zetodos_thomas.lexicon.ccl_multisense import (
    MultiSenseCclLexicon,
    build_strongs_multisense_bridge,
)
from zetodos_thomas.lexicon.koine_loan_gen import (
    KoineLoanInventory,
    build_koine_loan_training_pairs,
    corrupt_greek_sentence_for_stage1,
    extract_verb_bare_forms,
    is_greek_loan_token,
)
from zetodos_thomas.mt.tokenizer import (
    TASK_COP2EN,
    TASK_COP2GRC,
    TASK_EN2GRC,
    TASK_GRC2COP,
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
    clause_train: list[tuple[str, str, str]]  # (uid, cop_clause_v2, grc_clause_nat)
    lit_cop_en: list[tuple[str, str, str]]  # (uid, cop_v2, en_lower)
    en_grc_bridge: list[tuple[str, str]]  # (en_lower, grc_natural_lower)
    bt_train: list[tuple[str, str, str]]  # (uid, cop_v2, grc_natural_lower)
    ccl_mono_cop_grc: list[tuple[str, str]]  # (cop_v2, grc)
    ccl_multisense_cop_en: list[tuple[str, str]]  # (cop_v2, en_senses)
    ccl_native_lemmas: list[str]  # verified native Coptic lemmas (non-Greek)
    koine_loan_pairs: list[tuple[str, str]]  # (cop_loan_v2, grc)
    formatter: V2CopticFormatter
    koine_inventory: KoineLoanInventory


_VERSE_N_TAG_RE = re.compile(r"<verse_n\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z0-9_:\-]+)="([^"]*)"')
_WS_RE = re.compile(r"\s+")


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
    """Extract high-precision sub-verse clause pairs when `ⲁⲩⲱ` / `καὶ` align."""
    c_segs: list[list[CopticMorpheme]] = []
    cur_c: list[CopticMorpheme] = []
    for m in cu.morphemes:
        if m.pos == "PUNCT":
            continue
        if len(cur_c) >= 5 and clean_coptic_token(m.norm) == "ⲁⲩⲱ":
            c_segs.append(cur_c)
            cur_c = [m]
        else:
            cur_c.append(m)
    if cur_c:
        c_segs.append(cur_c)

    if len(c_segs) < 2:
        return []

    g_segs: list[list[str]] = []
    cur_g: list[str] = []
    for tok in gu.tokens:
        if tok.morph.pos == "X-":
            continue
        w = format_greek_natural_text(tok.surface or tok.normalized or "")
        if not w:
            continue
        if len(cur_g) >= 3 and w in {"καὶ", "καί"}:
            g_segs.append(cur_g)
            cur_g = [w]
        else:
            cur_g.append(w)
    if cur_g:
        g_segs.append(cur_g)

    if len(c_segs) != len(g_segs):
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


def build_stage1_koine_alignment_examples(
    *,
    repo_root: Path,
    blind_policy: BlindExclusionPolicy,
    koine_inventory: KoineLoanInventory,
    seed: int = 42,
    val_size: int = 500,
) -> tuple[list[Seq2SeqExample], list[Seq2SeqExample]]:
    """Build Stage-1 unaccented + ``ϩ`` + ``ρ <V>`` -> polytonic Koine dataset."""
    train_raw, val_raw, verb_bare = collect_stage1_koine_sentences(
        repo_root=repo_root,
        blind_policy=blind_policy,
        seed=seed,
        val_size=val_size,
    )
    train_ex = make_stage1_epoch_examples(
        raw_sentences=train_raw,
        verb_bare=verb_bare,
        koine_inventory=koine_inventory,
        epoch_seed=seed,
        include_loan_pairs=True,
    )
    val_ex = make_stage1_epoch_examples(
        raw_sentences=val_raw,
        verb_bare=verb_bare,
        koine_inventory=None,
        epoch_seed=seed + 999,
        include_loan_pairs=False,
    )
    return train_ex, val_ex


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

    # 1. Load neural-analyzed Horner NT & MorphGNT Greek
    horner_by_id = load_resegmented_horner_nt(horner_nt_jsonl)
    mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    nt_train_units: list[tuple[CopticUnit, GreekUnit]] = []
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    for uid in sorted(horner_by_id):
        cu = horner_by_id[uid]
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

    # 2. Load Sahidic OT x Swete LXX + Brenton Public Domain English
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
        g_txt = format_greek_natural_lower(gu)
        if not g_txt or not is_clean_greek_sentence(g_txt, strict_v6=True):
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

    # 3. Load open-licensed Scriptorium literary Sahidic (`cop <-> en` bridge)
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

    # 4. Fit clean V2CopticFormatter strictly on clean train units!
    formatter = V2CopticFormatter.fit(
        [c for c, _ in nt_train_units]
        + [c for c, _ in ot_train_units]
        + [c for c, _ in lit_coptic_units],
        greek_verb_stems=koine_inventory.coptic_verb_stems,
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

    # Extract high-precision aligned clause sub-pairs from NT & OT train
    clause_train: list[tuple[str, str, str]] = []
    for cu, gu in nt_train_units + ot_train_units:
        clause_train.extend(_extract_aligned_clause_subpairs(cu, gu, formatter))

    lit_cop_en = [
        (cu.unit_id, formatter.format_unit(cu), en.lower())
        for cu, en in lit_coptic_units
        if formatter.format_unit(cu)
    ]
    # Trilingual Brenton English -> Natural Swete Greek bridge (closes <COP2EN> loop!)
    en_grc_bridge: list[tuple[str, str]] = []
    for uid, c_str, g_str in ot_train:
        eng = ot_brenton.get(uid)
        if eng:
            en_grc_bridge.append((eng, g_str))
            lit_cop_en.append((f"ot_en.{uid}", c_str, eng))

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

    # 6. Multi-sense CCL + Strong's lexical grounding
    ccl_xml = dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    strongs_xml = dl / "strongs-greek" / "strongsgreek.xml"
    ccl_mono_cop_grc: list[tuple[str, str]] = []
    ccl_multisense_cop_en: list[tuple[str, str]] = []
    ccl_native_set: set[str] = set()
    if ccl_xml.is_file() and strongs_xml.is_file():
        ccl_ms = MultiSenseCclLexicon.from_tei_xml(ccl_xml)
        bridge = build_strongs_multisense_bridge(ccl_ms, strongs_xml)
        for rec in bridge:
            marker = pos_marker_for(rec.coarse_pos)
            g_orth = greekify_coptic(rec.coptic_orth).lower()
            if (
                g_orth
                and len(g_orth) >= 2
                and " " not in g_orth
                and not is_greek_loan_token(
                    g_orth, known_greek_bare_words=koine_inventory.bare_greek_words
                )
            ):
                ccl_native_set.add(g_orth)
            c_tok = f"{marker} {g_orth}" if marker else g_orth
            if rec.senses_en:
                ccl_multisense_cop_en.append((c_tok, " ; ".join(rec.senses_en[:5])))
            # Direct 1-to-1 `<COP2GRC>` anchor STRICTLY for monosemous `(orth, pos)`!
            if rec.is_monosemous and rec.greek_lemmas:
                ccl_mono_cop_grc.append((c_tok, rec.greek_lemmas[0]))
            if rec.senses_en and rec.greek_lemmas:
                en_grc_bridge.append(
                    (" ; ".join(rec.senses_en[:3]).lower(), rec.greek_lemmas[0])
                )

    koine_loan_pairs = build_koine_loan_training_pairs(
        koine_inventory, seed=seed, max_rough_pairs=6000
    )

    return V2DatasetBundle(
        nt_train=nt_train,
        nt_dev=nt_dev,
        ot_train=ot_train,
        ot_dev=ot_dev,
        clause_train=clause_train,
        lit_cop_en=lit_cop_en,
        en_grc_bridge=en_grc_bridge,
        bt_train=bt_train,
        ccl_mono_cop_grc=ccl_mono_cop_grc,
        ccl_multisense_cop_en=ccl_multisense_cop_en,
        ccl_native_lemmas=sorted(ccl_native_set),
        koine_loan_pairs=koine_loan_pairs,
        formatter=formatter,
        koine_inventory=koine_inventory,
    )


_DEMOTIC_CH = frozenset("ϣϥϧϩϫϭϯ")
_LOAN_V_SUF = ("ει", "αζε", "ιζε", "ευε", "υε")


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


def _augment_sahidic_light_verb_and_itacism(
    cop_v2: str,
    rng: random.Random,
    *,
    known_greek_bare: frozenset[str],
    aug_prob: float = 0.25,
    itacism_prob: float = 0.10,
) -> str:
    """General Nag Hammadi light-verb `ρ <V>` + mild Greek-loan itacism aug."""
    if rng.random() >= aug_prob:
        return cop_v2
    toks = cop_v2.split()
    out: list[str] = []
    changed = False
    n = len(toks)
    i = 0
    while i < n:
        tok = toks[i]
        # Pair `<V> <loan_verb>` without preceding `ρ` -> randomly insert `ρ`
        if tok == "<V>" and i + 1 < n:
            nxt = toks[i + 1]
            prev_is_rho = bool(out and out[-1] == "ρ")
            is_loan_v = (
                len(nxt) >= 5
                and not nxt.startswith("ρ")
                and not any(ch in _DEMOTIC_CH for ch in nxt)
                and (nxt in known_greek_bare or nxt.endswith(_LOAN_V_SUF))
            )
            if is_loan_v:
                if not prev_is_rho and rng.random() < 0.65:
                    out.append("ρ")
                    changed = True
                if rng.random() < itacism_prob:
                    if "ει" in nxt:
                        nxt = nxt.replace("ει", "ι", 1)
                        changed = True
                    elif "ι" in nxt:
                        nxt = nxt.replace("ι", "ει", 1)
                        changed = True
                out.append(tok)
                out.append(nxt)
                i += 2
                continue
        if (
            len(tok) >= 5
            and not tok.startswith("<")
            and not any(ch in _DEMOTIC_CH for ch in tok)
            and tok in known_greek_bare
            and rng.random() < itacism_prob
        ):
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
    n_unacc_per_epoch: int = 6000,
) -> list[Seq2SeqExample]:
    """Assemble ONE balanced training epoch with 100% rotating pool coverage."""
    rng = random.Random(epoch_seed)
    ep_i = epoch_idx if epoch_idx is not None else max(0, epoch_seed)
    known_grc = bundle.koine_inventory.bare_greek_words
    out: list[Seq2SeqExample] = []

    def _add_fwd_rows(
        rows: Sequence[tuple[str, str, str]],
        domain: str,
        *,
        allow_counterfactual: bool = False,
        allow_lv_aug: bool = True,
    ) -> None:
        for uid, cop, grc in rows:
            c_in = (
                _augment_sahidic_light_verb_and_itacism(
                    cop, rng, known_greek_bare=known_grc
                )
                if allow_lv_aug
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

    # 1. Forward <COP2GRC>: balanced 1.5x NT + 1x ALL OT + 8.5k rotating clauses
    if direction in {"fwd", "both"}:
        _add_fwd_rows(bundle.nt_train, "nt", allow_counterfactual=True)
        _add_fwd_rows(
            _rotating_slice(
                bundle.nt_train, len(bundle.nt_train) // 2, ep_i, shuffle_seed=101
            ),
            "nt",
            allow_counterfactual=False,
        )
        _add_fwd_rows(bundle.ot_train, "ot", allow_counterfactual=True)
        if bundle.clause_train:
            _add_fwd_rows(
                _rotating_slice(bundle.clause_train, 8500, ep_i, shuffle_seed=103),
                "clause",
                allow_counterfactual=False,
            )
        if bundle.bt_train:
            _add_fwd_rows(
                bundle.bt_train,
                "bt",
                allow_counterfactual=False,
                allow_lv_aug=False,
            )

    # 2. Reverse <GRC2COP>: deterministic rotating NT + OT + clauses + lexical anchors
    if direction in {"rev", "both"}:
        rev_nt = (
            bundle.nt_train
            if direction == "rev"
            else _rotating_slice(bundle.nt_train, 4500, ep_i, shuffle_seed=401)
        )
        rev_ot = (
            bundle.ot_train
            if direction == "rev"
            else _rotating_slice(bundle.ot_train, 4500, ep_i, shuffle_seed=402)
        )
        rev_cl = (
            _rotating_slice(bundle.clause_train, 6000, ep_i, shuffle_seed=403)
            if direction == "rev"
            else _rotating_slice(bundle.clause_train, 2000, ep_i, shuffle_seed=403)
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
            _rotating_slice(bundle.ccl_mono_cop_grc, 600, ep_i, shuffle_seed=404)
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
            _rotating_slice(bundle.koine_loan_pairs, 600, ep_i, shuffle_seed=405)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"loan_rev.{idx}",
                    domain="lex_rev",
                    src=f"{TASK_GRC2COP} {tgt_l}",
                    tgt=src_l,
                )
            )

    # 3. Trilingual Scriptorium/Brenton Coptic -> English + English -> Greek bridge
    if include_english_bridge and direction in {"fwd", "both"}:
        for uid, cop, en in _rotating_slice(
            bundle.lit_cop_en, 5500, ep_i, shuffle_seed=501
        ):
            out.append(
                Seq2SeqExample(
                    uid=uid, domain="lit_en", src=f"{TASK_COP2EN} {cop}", tgt=en
                )
            )
        for idx, (en, grc) in enumerate(
            _rotating_slice(bundle.en_grc_bridge, 4500, ep_i, shuffle_seed=502)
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
            _rotating_slice(bundle.ccl_multisense_cop_en, 3000, ep_i, shuffle_seed=503)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"ccl_en.{idx}",
                    domain="ccl_en",
                    src=f"{TASK_COP2EN} {c_tok}",
                    tgt=en_g,
                )
            )

    # 4. Rotating 100%-coverage lexical anchors + universal Koine loanword forms
    if direction in {"fwd", "both"}:
        for idx, (c_tok, g_lem) in enumerate(
            _rotating_slice(bundle.ccl_mono_cop_grc, 2500, ep_i, shuffle_seed=201)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"ccl_mono.{idx}",
                    domain="ccl_mono",
                    src=f"{TASK_COP2GRC} {c_tok}",
                    tgt=g_lem,
                )
            )
        for idx, (src_l, tgt_l) in enumerate(
            _rotating_slice(bundle.koine_loan_pairs, 3500, ep_i, shuffle_seed=202)
        ):
            out.append(
                Seq2SeqExample(
                    uid=f"loan.{idx}",
                    domain="koine_loan",
                    src=f"{TASK_COP2GRC} {src_l}",
                    tgt=tgt_l,
                )
            )
        # Continuous in-epoch <UNACC2GRC> Koine restoration (unacc + ϩ + ρ <V>)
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
