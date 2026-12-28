# SPDX-License-Identifier: Apache-2.0
"""``thomas analyzer`` subcommands: train, evaluate, and re-segment Horner NT."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
import typer

from zetodos_thomas.coptic.neural_analyzer import (
    NeuralCopticAnalyzer,
    evaluate_analyzer_on_sentences,
    train_neural_analyzer,
)
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    BLIND_SPLIT_V6_REL,
    require_repo_root,
    resolve_thomas_path,
)
from zetodos_thomas.ingest.scriptorium_lit import (
    BoundGroupRecord,
    ScriptoriumSentence,
    load_apophthegmata_tt_sentences,
    load_sahidic_ot_tt_sentences,
    load_scriptorium_lit_sentences,
)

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


def _split_gold_val_docs(
    lit: list[ScriptoriumSentence],
    ap: list[ScriptoriumSentence],
    *,
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[ScriptoriumSentence], list[ScriptoriumSentence]]:
    """Hold out whole gold/checked documents for leakage-free validation."""
    rng = random.Random(seed)
    gold_doc_ids = sorted(
        {s.doc_id for s in lit + ap if s.is_gold_seg and s.is_gold_tag}
    )
    rng.shuffle(gold_doc_ids)
    n_val = max(2, round(len(gold_doc_ids) * val_frac))
    val_ids = set(gold_doc_ids[:n_val])
    train_s: list[ScriptoriumSentence] = []
    val_s: list[ScriptoriumSentence] = []
    for s in lit + ap:
        if s.doc_id in val_ids:
            val_s.append(s)
        else:
            train_s.append(s)
    return train_s, val_s


@analyzer_app.command("train")
def train_cmd(
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    device: str = typer.Option("auto", "--device"),
    epochs: int = typer.Option(14, "--epochs"),
    batch_size: int = typer.Option(256, "--batch-size"),
    lr: float = typer.Option(8e-4, "--lr"),
    d_model: int = typer.Option(384, "--d-model"),
    nhead: int = typer.Option(6, "--nhead"),
    enc_layers: int = typer.Option(6, "--enc-layers"),
    dec_layers: int = typer.Option(4, "--dec-layers"),
    d_ff: int = typer.Option(1536, "--d-ff"),
    ctx_radius: int = typer.Option(5, "--ctx-radius"),
    horner_fuse_prob: float = typer.Option(0.25, "--horner-fuse-prob"),
    init_from: Path | None = typer.Option(None, "--init-from"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Train scratch PyTorch neural Sahidic analyzer on open Scriptorium data."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    target_dir = out_dir or (root / "data" / "experiments" / "v2_neural_analyzer")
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
    lit_ap_train, val_sents = _split_gold_val_docs(lit, ap, val_frac=0.10, seed=seed)
    train_sents = lit_ap_train + ot
    n_tr_bg = sum(len(s.groups) for s in train_sents)
    n_va_bg = sum(len(s.groups) for s in val_sents)
    typer.echo(
        f"Loaded clean zero-leakage Scriptorium corpora: "
        f"train={len(train_sents)} sents ({n_tr_bg} bgs), "
        f"val_gold={len(val_sents)} sents ({n_va_bg} bgs)"
    )

    _analyzer, best_m = train_neural_analyzer(
        train_sentences=train_sents,
        val_sentences=val_sents,
        out_dir=target_dir,
        device=dev,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        dim_feedforward=d_ff,
        ctx_radius=ctx_radius,
        gold_repeat=3,
        horner_noise_prob=0.35,
        horner_fuse_prob=horner_fuse_prob,
        norm_group_prob=0.65,
        init_from=init_from,
        seed=seed,
    )
    (target_dir / "val_metrics.json").write_text(
        json.dumps(asdict(best_m), indent=2) + "\n", encoding="utf-8"
    )
    typer.echo(f"Saved best neural analyzer to {target_dir}: {best_m}")


@analyzer_app.command("eval-thomas-zeroshot")
def eval_thomas_zeroshot_cmd(
    model_dir: Path = typer.Option(..., "--model-dir"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    beam_size: int = typer.Option(3, "--beam-size"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Zero-shot diagnostic of neural analyzer on gold Dilley Thomas bound groups."""
    root = require_repo_root(repo_root)
    dev = _auto_device(device)
    analyzer = NeuralCopticAnalyzer.load(model_dir, device=dev)
    thomas = load_thomas_corpus(resolve_thomas_path(root))

    # Build gold ScriptoriumSentence list from Dilley Thomas (strictly eval-only!)
    from zetodos_thomas.coptic.horner_norm import normalize_horner_bound_group

    sents: list[ScriptoriumSentence] = []
    for unit in thomas.units:
        by_g: dict[int, list[tuple[str, str, str, str | None]]] = {}
        for m in unit.morphemes:
            if m.pos == "PUNCT":
                continue
            by_g.setdefault(m.group_seq, []).append((m.norm, m.lemma, m.pos, m.lang))
        groups: list[BoundGroupRecord] = []
        for g_seq in sorted(by_g):
            ms = by_g[g_seq]
            joined = normalize_horner_bound_group("".join(x[0] for x in ms))
            if joined:
                groups.append(
                    BoundGroupRecord(
                        orig_group=joined,
                        norm_group=joined,
                        morphemes=tuple(ms),
                    )
                )
        if groups:
            sents.append(
                ScriptoriumSentence(
                    doc_id=unit.unit_id,
                    corpus="dilley-thomas",
                    source_id=unit.source_id,
                    is_gold_seg=True,
                    is_gold_tag=True,
                    groups=tuple(groups),
                )
            )
    m = evaluate_analyzer_on_sentences(
        analyzer, sents, batch_size=512, beam_size=beam_size
    )
    typer.echo(
        f"Zero-shot Dilley Thomas ({m.bound_group_count} bgs): "
        f"exact_seg={m.exact_seg_match:.4f} "
        f"exact_norm_pos={m.exact_norm_pos_match:.4f} "
        f"exact_full={m.exact_full_match:.4f} morpheme_F1={m.morpheme_f1:.4f}"
    )


@analyzer_app.command("resegment-nt")
def resegment_nt_cmd(
    model_dir: Path = typer.Option(..., "--model-dir"),
    out_path: Path | None = typer.Option(None, "--out-path"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    beam_size: int = typer.Option(3, "--beam-size"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Re-segment all 7,901 Horner NT verses with the neural analyzer and audit."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    analyzer = NeuralCopticAnalyzer.load(model_dir, device=dev)

    pairs = pair_horner_morphgnt(
        sword_root=dl / "sword", morphgnt_dir=dl / "morphgnt-sblgnt"
    )
    raw_units = [c for c, _ in pairs]
    analyzed = analyzer.analyze_units(raw_units, batch_size=512, beam_size=beam_size)

    target_out = out_path or (model_dir / "horner_nt_v2.jsonl")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    with target_out.open("w", encoding="utf-8") as fh:
        for u in analyzed:
            fh.write(json.dumps(u.model_dump(mode="json"), ensure_ascii=False) + "\n")
    typer.echo(f"Wrote {len(analyzed)} re-segmented Horner NT verses to {target_out}")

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
