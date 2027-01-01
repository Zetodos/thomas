# SPDX-License-Identifier: Apache-2.0
"""``thomas analyzer`` subcommands: train, evaluate, and re-segment Horner NT."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict
from pathlib import Path

import torch
import typer

from zetodos_thomas.coptic.neural_analyzer import (
    NeuralCopticAnalyzer,
    train_neural_analyzer,
)
from zetodos_thomas.eval.analyzer_eval import (
    audit_horner_nt_units,
    evaluate_analyzer_detailed,
    evaluate_horner_diagnostic,
    load_thomas_eval_sentences,
)
from zetodos_thomas.greek.text import degreekify_coptic
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    BLIND_SPLIT_V6_REL,
    require_repo_root,
    resolve_thomas_path,
)
from zetodos_thomas.ingest.scriptorium_lit import (
    ScriptoriumSentence,
    deduplicate_parallel_sentences,
    load_apophthegmata_tt_sentences,
    load_blind_apophthegmata_tt_sentences,
    load_sahidic_ot_tt_sentences,
    load_scriptorium_lit_sentences,
)
from zetodos_thomas.lexicon.koine_loan_gen import (
    harvest_koine_loan_inventory,
    polytonic_to_coptic_loan_surface,
)
from zetodos_thomas.schemas.linguistic import CopticUnit

analyzer_app = typer.Typer(
    name="analyzer",
    help="Train and run the v2 scratch neural Sahidic Coptic bound-group analyzer.",
    no_args_is_help=True,
)


def _auto_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _split_human_val_works(
    lit: list[ScriptoriumSentence],
    ap: list[ScriptoriumSentence],
    *,
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[ScriptoriumSentence], list[ScriptoriumSentence]]:
    """Hold out whole human-verified works (``corpus``) with zero witness leakage."""
    dedup = deduplicate_parallel_sentences(lit + ap)
    corpus_bgs: dict[str, int] = {}
    corpus_has_gold: set[str] = set()
    for s in dedup:
        if s.is_human_verified:
            corpus_bgs[s.corpus] = corpus_bgs.get(s.corpus, 0) + len(s.groups)
            if s.is_strict_gold:
                corpus_has_gold.add(s.corpus)

    tot_human = sum(corpus_bgs.values())
    target_val = max(1000, round(tot_human * val_frac))
    rng = random.Random(seed)
    gold_corpora = sorted(corpus_has_gold)
    other_corpora = sorted(c for c in corpus_bgs if c not in corpus_has_gold)
    rng.shuffle(gold_corpora)
    rng.shuffle(other_corpora)

    # Pick diverse works (mix of strict gold and checked) up to ~val_frac
    val_corpora: set[str] = set()
    val_bg_acc = 0
    max_single = max(3500, round(tot_human * 0.08))
    for pool in (gold_corpora, other_corpora):
        for corp in pool:
            if val_bg_acc >= target_val:
                break
            c_bgs = corpus_bgs[corp]
            if c_bgs > max_single and val_corpora:
                continue
            val_corpora.add(corp)
            val_bg_acc += c_bgs
            if pool is gold_corpora and val_bg_acc >= target_val // 2:
                break

    train_s: list[ScriptoriumSentence] = []
    val_s: list[ScriptoriumSentence] = []
    for s in dedup:
        if s.corpus in val_corpora:
            if s.is_human_verified:
                val_s.append(s)
            # Automatic sentences from a held-out val corpus are dropped (no leakage)
        else:
            train_s.append(s)
    return train_s, val_s


@analyzer_app.command("train")
def train_cmd(
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    device: str = typer.Option("auto", "--device"),
    epochs: int = typer.Option(14, "--epochs"),
    stage2_polish_epochs: int = typer.Option(6, "--stage2-polish-epochs"),
    stage2_silver_frac: float = typer.Option(0.12, "--stage2-silver-frac"),
    val_frac: float = typer.Option(0.06, "--val-frac"),
    batch_size: int = typer.Option(256, "--batch-size"),
    lr: float = typer.Option(8e-4, "--lr"),
    stage2_lr: float = typer.Option(2e-4, "--stage2-lr"),
    d_model: int = typer.Option(384, "--d-model"),
    nhead: int = typer.Option(6, "--nhead"),
    enc_layers: int = typer.Option(6, "--enc-layers"),
    dec_layers: int = typer.Option(4, "--dec-layers"),
    d_ff: int = typer.Option(1536, "--d-ff"),
    ctx_radius: int = typer.Option(6, "--ctx-radius"),
    max_src_len: int = typer.Option(192, "--max-src-len"),
    gold_repeat: int = typer.Option(4, "--gold-repeat"),
    checked_repeat: int = typer.Option(2, "--checked-repeat"),
    horner_noise_prob: float = typer.Option(0.40, "--horner-noise-prob"),
    horner_fuse_prob: float = typer.Option(0.25, "--horner-fuse-prob"),
    init_from: Path | None = typer.Option(None, "--init-from"),
    save_greek_loan_vocab: bool = typer.Option(
        True, "--save-greek-loan-vocab/--no-greek-loan-vocab"
    ),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Train scratch PyTorch neural Sahidic analyzer (tier-aware two-stage v3)."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    target_dir = out_dir or (root / "data" / "experiments" / "v3_neural_analyzer")
    dev = _auto_device(device)

    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    lit = load_scriptorium_lit_sentences(
        dl / "scriptorium-sahidic-lit", blind_policy=policy
    )
    ap = load_apophthegmata_tt_sentences(
        dl / "apophthegmata-patrum", blind_policy=policy
    )
    ot = load_sahidic_ot_tt_sentences(
        dl / "sahidic-ot" / "sahidic.ot_TT.zip", blind_policy=policy
    )
    lit_ap_train, val_sents = _split_human_val_works(
        lit, ap, val_frac=val_frac, seed=seed
    )
    train_sents = lit_ap_train + ot
    n_tr_bg = sum(len(s.groups) for s in train_sents)
    n_tr_human = sum(len(s.groups) for s in train_sents if s.is_human_verified)
    n_va_bg = sum(len(s.groups) for s in val_sents)
    val_works = sorted({s.corpus for s in val_sents})
    typer.echo(
        f"Loaded clean zero-leakage Scriptorium corpora (parallel-deduplicated): "
        f"train={len(train_sents)} sents ({n_tr_bg} bgs, human={n_tr_human} bgs), "
        f"val_works={val_works} ({len(val_sents)} sents, {n_va_bg} bgs)"
    )

    known_greek: frozenset[str] | None = None
    greek_nouns: list[str] = []
    greek_verbs: list[str] = []
    greek_nprops: list[str] = []
    if save_greek_loan_vocab:
        inv = harvest_koine_loan_inventory(repo_root=root, blind_policy=policy)
        known_greek = inv.bare_greek_words
        seen_n: set[str] = set()
        seen_np: set[str] = set()
        cop_only_re = re.compile(r"^[\u2c80-\u2cff\u03e2-\u03ef]+$")
        for lem in sorted(inv.noun_adj_lemmas):
            c_form = degreekify_coptic(polytonic_to_coptic_loan_surface(lem))
            if len(c_form) < 4 or not cop_only_re.match(c_form):
                continue
            if lem[0].isupper():
                if c_form not in seen_np:
                    seen_np.add(c_form)
                    greek_nprops.append(c_form)
            else:
                if c_form not in seen_n:
                    seen_n.add(c_form)
                    greek_nouns.append(c_form)
                # Greek -os adjectives are also borrowed in neuter -on (e.g. apsychon)
                if c_form.endswith("ⲟⲥ") and len(c_form) >= 5:
                    neut = c_form[:-2] + "ⲟⲛ"
                    if neut not in seen_n:
                        seen_n.add(neut)
                        greek_nouns.append(neut)
        greek_verbs = sorted(
            st for st in inv.coptic_verb_stems if len(st) >= 4 and cop_only_re.match(st)
        )
        typer.echo(
            f"Harvested {len(known_greek)} clean Koine Greek bare words "
            f"(loan slot pools: {len(greek_nouns)} N, {len(greek_verbs)} V, "
            f"{len(greek_nprops)} NPROP)"
        )

    _analyzer, best_m = train_neural_analyzer(
        train_sentences=train_sents,
        val_sentences=val_sents,
        out_dir=target_dir,
        device=dev,
        epochs=epochs,
        stage2_polish_epochs=stage2_polish_epochs,
        stage2_silver_sample_frac=stage2_silver_frac,
        batch_size=batch_size,
        lr=lr,
        stage2_lr=stage2_lr,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        dim_feedforward=d_ff,
        ctx_radius=ctx_radius,
        max_src_len=max_src_len,
        gold_repeat=gold_repeat,
        gold_checked_repeat=max(2, gold_repeat - 1),
        checked_repeat=checked_repeat,
        silver_repeat=1,
        horner_noise_prob=horner_noise_prob,
        horner_fuse_prob=horner_fuse_prob,
        norm_group_prob=0.65,
        init_from=init_from,
        known_greek_bare_words=known_greek,
        greek_loan_nouns=greek_nouns,
        greek_loan_verbs=greek_verbs,
        greek_loan_nprops=greek_nprops,
        greek_loan_sub_prob=0.25,
        seed=seed,
    )
    (target_dir / "val_metrics.json").write_text(
        json.dumps(
            {
                "val_works": val_works,
                "best_val_orig": asdict(best_m),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    typer.echo(f"Saved best neural analyzer to {target_dir}: {best_m}")


@analyzer_app.command("eval-gate")
def eval_gate_cmd(
    model_dir: Path = typer.Option(..., "--model-dir"),
    ensemble_dir: list[Path] | None = typer.Option(None, "--ensemble-dir"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    beam_size: int = typer.Option(5, "--beam-size"),
    use_loan_rerank: bool = typer.Option(True, "--loan-rerank/--no-loan-rerank"),
    horner_jsonl: Path | None = typer.Option(None, "--horner-jsonl"),
    out_json: Path | None = typer.Option(None, "--out-json"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Run full high-impact analyzer evaluation gate (Blind AP + Thomas + Horner)."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    inv = harvest_koine_loan_inventory(repo_root=root, blind_policy=policy)
    known_greek = inv.bare_greek_words if use_loan_rerank else frozenset()
    all_dirs = [model_dir, *(ensemble_dir or [])]
    analyzer = NeuralCopticAnalyzer.load_ensemble(
        all_dirs, device=dev, known_greek_bare_words=known_greek or None
    )

    blind_ap = load_blind_apophthegmata_tt_sentences(
        dl / "apophthegmata-patrum", blind_policy=policy
    )
    blind_gold = [s for s in blind_ap if s.is_strict_gold]
    blind_checked = [s for s in blind_ap if s.quality_tier == "checked"]
    thomas_sents = load_thomas_eval_sentences(resolve_thomas_path(root))

    rep_gold = evaluate_analyzer_detailed(
        analyzer,
        blind_gold,
        beam_size=beam_size,
        known_greek_bare_words=known_greek or None,
    )
    rep_checked = evaluate_analyzer_detailed(
        analyzer,
        blind_checked,
        beam_size=beam_size,
        known_greek_bare_words=known_greek or None,
    )
    rep_thomas = evaluate_analyzer_detailed(
        analyzer,
        thomas_sents,
        beam_size=beam_size,
        known_greek_bare_words=known_greek or None,
    )
    rep_horner = evaluate_horner_diagnostic(
        analyzer, beam_size=beam_size, known_greek_bare_words=known_greek or None
    )

    def _fmt(name: str, r: object) -> str:
        from zetodos_thomas.eval.analyzer_eval import DetailedAnalyzerReport

        assert isinstance(r, DetailedAnalyzerReport)
        cm = r.class_metrics
        return (
            f"{name} ({r.bound_group_count} bgs): "
            f"seg={r.exact_seg_match:.4f} np={r.exact_norm_pos_match:.4f} "
            f"lem={r.exact_lem_match:.4f} pos={r.exact_pos_match:.4f} "
            f"full={r.exact_full_match:.4f} f1={r.morpheme_f1:.4f} "
            f"char={r.char_conservation_rate:.4f} gate={r.composite_gate_score:.4f} | "
            f"NEG={cm['NEG'].exact_norm_pos:.4f}({cm['NEG'].count}) "
            f"EXIST={cm['EXIST'].exact_norm_pos:.4f}({cm['EXIST'].count}) "
            f"PRON={cm['PRON'].exact_norm_pos:.4f}({cm['PRON'].count}) "
            f"VERB={cm['VERB'].exact_norm_pos:.4f}({cm['VERB'].count})"
        )

    typer.echo(_fmt("Blind AP GOLD/GOLD   ", rep_gold))
    typer.echo(_fmt("Blind AP CHECKED/CHK ", rep_checked))
    typer.echo(_fmt("Zero-shot Dilley Thom", rep_thomas))
    typer.echo(
        f"Horner NT Diagnostic : {rep_horner.passed}/{rep_horner.total} "
        f"({rep_horner.pass_rate:.4f})"
    )
    for fail in rep_horner.failures:
        typer.echo(f"  FAIL {fail['case_id']}: {fail}")

    payload: dict[str, object] = {
        "model_dir": str(model_dir),
        "beam_size": beam_size,
        "use_loan_rerank": use_loan_rerank,
        "blind_ap_gold": rep_gold.to_dict(),
        "blind_ap_checked": rep_checked.to_dict(),
        "dilley_thomas_zeroshot": rep_thomas.to_dict(),
        "horner_nt_diagnostic": rep_horner.to_dict(),
    }

    if horner_jsonl is not None and horner_jsonl.is_file():
        units = [
            CopticUnit.model_validate_json(line)
            for line in horner_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        census = audit_horner_nt_units(
            units, known_greek_bare_words=inv.bare_greek_words
        )
        payload["horner_nt_census"] = census.to_dict()
        typer.echo(
            f"Horner NT Census ({census.total_verses} vv): "
            f"ANEGOPT={census.misparsed_anegopt} EXIST={census.mistagged_exist} "
            f"Horner_ei={census.unnormalized_horner_ei} "
            f"BrokenLoans={census.broken_loanword_boundaries}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        typer.echo(f"Wrote analyzer gate report to {out_json}")


@analyzer_app.command("eval-thomas-zeroshot")
def eval_thomas_zeroshot_cmd(
    model_dir: Path = typer.Option(..., "--model-dir"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    beam_size: int = typer.Option(5, "--beam-size"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Zero-shot diagnostic of neural analyzer on gold Dilley Thomas bound groups."""
    root = require_repo_root(repo_root)
    dev = _auto_device(device)
    analyzer = NeuralCopticAnalyzer.load(model_dir, device=dev)
    sents = load_thomas_eval_sentences(resolve_thomas_path(root))
    m = evaluate_analyzer_detailed(analyzer, sents, batch_size=512, beam_size=beam_size)
    typer.echo(
        f"Zero-shot Dilley Thomas ({m.bound_group_count} bgs): "
        f"exact_seg={m.exact_seg_match:.4f} "
        f"exact_norm_pos={m.exact_norm_pos_match:.4f} "
        f"exact_full={m.exact_full_match:.4f} morpheme_F1={m.morpheme_f1:.4f} "
        f"NEG={m.class_metrics['NEG'].exact_norm_pos:.4f} "
        f"EXIST={m.class_metrics['EXIST'].exact_norm_pos:.4f} "
        f"VERB={m.class_metrics['VERB'].exact_norm_pos:.4f}"
    )


@analyzer_app.command("resegment-nt")
def resegment_nt_cmd(
    model_dir: Path = typer.Option(..., "--model-dir"),
    ensemble_dir: list[Path] | None = typer.Option(None, "--ensemble-dir"),
    out_path: Path | None = typer.Option(None, "--out-path"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    beam_size: int = typer.Option(5, "--beam-size"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Re-segment all 7,901 Horner NT verses with the neural analyzer and audit."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    inv = harvest_koine_loan_inventory(repo_root=root, blind_policy=policy)
    all_dirs = [model_dir, *(ensemble_dir or [])]
    analyzer = NeuralCopticAnalyzer.load_ensemble(
        all_dirs, device=dev, known_greek_bare_words=inv.bare_greek_words
    )

    pairs = pair_horner_morphgnt(
        sword_root=dl / "sword", morphgnt_dir=dl / "morphgnt-sblgnt"
    )
    raw_units = [c for c, _ in pairs]
    analyzed = analyzer.analyze_units(
        raw_units,
        batch_size=512,
        beam_size=beam_size,
        known_greek_bare_words=inv.bare_greek_words,
    )

    target_out = out_path or (model_dir / "horner_nt_v3.jsonl")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    with target_out.open("w", encoding="utf-8") as fh:
        for u in analyzed:
            fh.write(json.dumps(u.model_dump(mode="json"), ensure_ascii=False) + "\n")
    typer.echo(f"Wrote {len(analyzed)} re-segmented Horner NT verses to {target_out}")

    census = audit_horner_nt_units(
        analyzed, known_greek_bare_words=inv.bare_greek_words
    )
    typer.echo(
        f"Horner NT Census ({census.total_verses} vv): "
        f"ANEGOPT={census.misparsed_anegopt} EXIST={census.mistagged_exist} "
        f"Horner_ei={census.unnormalized_horner_ei} "
        f"BrokenLoans={census.broken_loanword_boundaries}"
    )

    # Spot-check all historically corrupted Horner NT verses
    by_id = {u.unit_id: u for u in analyzed}
    audit_ids = [
        "matthew.7.5",
        "matthew.9.17",
        "matthew.13.32",
        "matthew.13.46",
        "matthew.13.47",
        "mark.4.32",
        "luke.5.37",
        "luke.5.39",
        "luke.11.27",
        "luke.14.18",
        "luke.17.20",
        "luke.17.21",
        "luke.23.29",
    ]
    for uid in audit_ids:
        u = by_id.get(uid)
        if u is None:
            continue
        rendered = " ".join(
            f"{m.norm}/{m.pos}" + (f"={m.lemma}" if m.lemma != m.norm else "")
            for m in u.morphemes
        )
        typer.echo(f"  {uid:14s}: {rendered}")
