# SPDX-License-Identifier: Apache-2.0
"""``thomas mt`` subcommands: Stage-1 Koine alignment, BT, Stage-2 MT, and v2 eval."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import torch
import typer

from zetodos_thomas.coptic.neural_analyzer import NeuralCopticAnalyzer
from zetodos_thomas.coptic.representation import V2CopticFormatter
from zetodos_thomas.eval.benchmark import evaluate_decoder
from zetodos_thomas.eval.challenge_suite import (
    _score_blind_subset,
    build_challenge_probes,
    evaluate_challenge_suite,
    load_locked_blind_v6_corpus,
)
from zetodos_thomas.eval.loanword_audit import audit_loanwords_per_occurrence
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.holdouts import clean_nt_train_ids, load_nt_split
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.paths import (
    BLIND_SPLIT_V6_REL,
    require_repo_root,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.ccl_multisense import MultiSenseCclLexicon
from zetodos_thomas.lexicon.koine_loan_gen import harvest_koine_loan_inventory
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.mt.backtranslate import (
    collect_nonbiblical_koine_pool,
    generate_patristic_backtranslations,
)
from zetodos_thomas.mt.dataset import (
    Seq2SeqExample,
    build_v2_dataset_bundle,
    collect_stage1_koine_sentences,
    make_stage1_epoch_examples,
    sample_epoch_examples,
)
from zetodos_thomas.mt.decode import V2ClauseDecoder
from zetodos_thomas.mt.model import PhilTaT5Model
from zetodos_thomas.mt.tokenizer import (
    TASK_COP2GRC,
    TASK_GRC2COP,
    V2UnigramTokenizer,
    build_semantic_embedding_inits,
)
from zetodos_thomas.mt.train import (
    V2TrainConfig,
    evaluate_validation_loss,
    snapshot_pretrained_anchors,
    train_v2_seq2seq,
)

mt_app = typer.Typer(
    name="mt",
    help="Clean v2 Koine alignment, back-translation, MT training, and evaluation.",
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


@mt_app.command("stage1-pretrain")
def stage1_pretrain_cmd(
    backbone: str = typer.Option("philta", "--backbone", help="philta or greta"),
    horner_nt_jsonl: Path = typer.Option(..., "--horner-nt-jsonl"),
    out_dir: Path = typer.Option(..., "--out-dir"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    device: str = typer.Option("auto", "--device"),
    epochs: int = typer.Option(3, "--epochs"),
    batch_size: int = typer.Option(16, "--batch-size"),
    grad_accum: int = typer.Option(2, "--grad-accum"),
    lr: float = typer.Option(1.0e-3, "--lr", help="Scale-invariant base_rel_lr"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Stage-1: align unaccented + rough-breathing + light-verb forms into Koine."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    inv = harvest_koine_loan_inventory(repo_root=root, blind_policy=policy)
    bundle = build_v2_dataset_bundle(
        repo_root=root,
        horner_nt_jsonl=horner_nt_jsonl,
        blind_policy=policy,
        koine_inventory=inv,
        seed=seed,
    )
    base_dir = dl / backbone.lower()
    model = PhilTaT5Model.from_pretrained_safetensors(base_dir)
    reb_scale = model.rebalance_output_head()
    old_vocab_size = model.config.vocab_size
    typer.echo(f"Rebalanced {backbone} output head cleanly (scale={reb_scale:.1f}x)")
    tok = V2UnigramTokenizer.from_pretrained_json(
        base_dir / "tokenizer.json", config_vocab_size=old_vocab_size
    )
    native_texts = [c for _, c, _ in bundle.nt_train + bundle.ot_train] + [
        c for _, c, _ in bundle.lit_cop_en
    ]
    added = tok.extend_with_v2_coptic(
        native_coptic_texts=native_texts,
        known_greek_bare_words=inv.bare_greek_words,
        max_native_tokens=2600,
        min_freq=5,
        extra_native_lemmas=(),
        known_ccl_loan_forms=bundle.ccl_loan_forms,
    )

    # Cross-lingual semantic initialization grounded in empirical NT+OT alignments
    # + CCL English glosses (for PhilTa), zero noisy Strong's keyword-bridging!
    ccl_xml = dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    cop_en_map: dict[str, list[str]] = {}
    if ccl_xml.is_file() and backbone.lower() == "philta":
        ccl_ms = MultiSenseCclLexicon.from_tei_xml(ccl_xml)
        for (orth_k, _cp), s_recs in ccl_ms.senses_by_key.items():
            en_gl = [g for sr in s_recs for g in sr.english_glosses[:2]][:3]
            if en_gl:
                cop_en_map.setdefault(orth_k, []).extend(en_gl)
    sem_raw = build_semantic_embedding_inits(
        tokenizer=tok,
        base_embeddings=model.shared.weight,
        old_vocab_size=old_vocab_size,
        empirical_cop_grc=bundle.empirical_init_map,
        coptic_to_english_glosses=cop_en_map or None,
    )
    sem_inits = {k: v for k, v in sem_raw.items() if isinstance(v, torch.Tensor)}
    typer.echo(
        f"Extended {backbone} vocab: base={tok.base_vocab_size} "
        f"(model={old_vocab_size}) -> new={len(tok)} "
        f"(+{len(added)} verified native Coptic/tag tokens, "
        f"{len(sem_inits)} semantically initialized)"
    )

    model.resize_token_embeddings(len(tok), semantic_inits=sem_inits)
    bundle.formatter.save_json(out_dir / "v2-formatter.json")
    bundle.formatter.save_json(out_dir / "best" / "v2-formatter.json")

    train_raw, val_raw, verb_bare = collect_stage1_koine_sentences(
        repo_root=root,
        blind_policy=policy,
        seed=seed,
    )
    val_ex = make_stage1_epoch_examples(
        raw_sentences=val_raw,
        verb_bare=verb_bare,
        koine_inventory=None,
        epoch_seed=seed + 999,
        include_loan_pairs=False,
    )
    typer.echo(
        f"Stage-1 Koine alignment pool: train_sents={len(train_raw)}, "
        f"val={len(val_ex)} (fresh stochastic corruption every epoch)"
    )
    cfg = V2TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        base_rel_lr=lr,
        enc_mult=1.0,
        cross_mult=1.0,
        dec_mult=0.25,
        new_embed_mult=1.5,
        base_embed_mult=0.10,
        anchor_strength=0.02,
        decoder_word_dropout_p=0.0,
        taper_word_dropout=False,
        use_bf16=False,
        save_bf16=False,
        seed=seed,
    )
    metrics = train_v2_seq2seq(
        model=model,
        tokenizer=tok,
        epoch_example_fn=lambda ep_s: make_stage1_epoch_examples(
            raw_sentences=train_raw,
            verb_bare=verb_bare,
            koine_inventory=inv,
            epoch_seed=ep_s,
            include_loan_pairs=True,
        ),
        val_examples=val_ex,
        out_dir=out_dir,
        cfg=cfg,
        device=dev,
        tag=f"{backbone}_s1",
    )
    typer.echo(f"Stage-1 complete ({backbone}): {metrics}")


@mt_app.command("train")
def train_cmd(
    init_dir: Path | None = typer.Option(
        None, "--init-dir", help="Optional checkpoint dir to resume from"
    ),
    backbone: str = typer.Option(
        "philta", "--backbone", help="Base backbone (philta or greta) if no --init-dir"
    ),
    horner_nt_jsonl: Path = typer.Option(..., "--horner-nt-jsonl"),
    out_dir: Path = typer.Option(..., "--out-dir"),
    bt_jsonl: Path | None = typer.Option(None, "--bt-jsonl"),
    direction: str = typer.Option("both", "--direction", help="fwd, rev, or both"),
    include_english: bool = typer.Option(True, "--include-english/--no-english"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    device: str = typer.Option("auto", "--device"),
    align_epochs: int = typer.Option(2, "--align-epochs"),
    epochs: int = typer.Option(6, "--epochs"),
    batch_size: int = typer.Option(24, "--batch-size"),
    max_tokens: int = typer.Option(3072, "--max-tokens"),
    grad_accum: int = typer.Option(2, "--grad-accum"),
    lr: float = typer.Option(1.0e-3, "--lr", help="Scale-invariant base_rel_lr"),
    dropout: float = typer.Option(0.12, "--dropout"),
    decoder_word_dropout: float = typer.Option(0.12, "--decoder-word-dropout"),
    seed: int = typer.Option(42, "--seed"),
    split_seed: int | None = typer.Option(
        None,
        "--split-seed",
        help="Fixed split seed to keep ot_dev and tokenizer identical across seeds",
    ),
) -> None:
    """Clean v2 two-stage training: decoder-protected align -> full adaptation."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    data_seed = split_seed if split_seed is not None else seed
    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    inv = harvest_koine_loan_inventory(repo_root=root, blind_policy=policy)
    bundle = build_v2_dataset_bundle(
        repo_root=root,
        horner_nt_jsonl=horner_nt_jsonl,
        blind_policy=policy,
        koine_inventory=inv,
        bt_jsonl=bt_jsonl,
        seed=data_seed,
    )
    train_raw_s1, _val_raw_s1, verb_bare_s1 = collect_stage1_koine_sentences(
        repo_root=root,
        blind_policy=policy,
        seed=data_seed,
    )
    s1_pool = (train_raw_s1, verb_bare_s1)

    if init_dir is not None:
        tok = V2UnigramTokenizer.load_json(init_dir / "v2-tokenizer.json")
        model = PhilTaT5Model.from_pretrained_safetensors(init_dir)
    else:
        base_dir = dl / backbone.lower()
        model = PhilTaT5Model.from_pretrained_safetensors(base_dir)
        reb_scale = model.rebalance_output_head()
        old_vocab_size = model.config.vocab_size
        tok = V2UnigramTokenizer.from_pretrained_json(
            base_dir / "tokenizer.json", config_vocab_size=old_vocab_size
        )
        native_texts = [c for _, c, _ in bundle.nt_train + bundle.ot_train] + [
            c for _, c, _ in bundle.lit_cop_en
        ]
        added = tok.extend_with_v2_coptic(
            native_coptic_texts=native_texts,
            known_greek_bare_words=inv.bare_greek_words,
            max_native_tokens=2600,
            min_freq=5,
            extra_native_lemmas=(),
            known_ccl_loan_forms=bundle.ccl_loan_forms,
        )
        ccl_xml = dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
        cop_en_map: dict[str, list[str]] = {}
        if ccl_xml.is_file() and backbone.lower() == "philta":
            ccl_ms = MultiSenseCclLexicon.from_tei_xml(ccl_xml)
            for (orth_k, _cp), s_recs in ccl_ms.senses_by_key.items():
                en_gl = [g for sr in s_recs for g in sr.english_glosses[:2]][:3]
                if en_gl:
                    cop_en_map.setdefault(orth_k, []).extend(en_gl)
        sem_raw = build_semantic_embedding_inits(
            tokenizer=tok,
            base_embeddings=model.shared.weight,
            old_vocab_size=old_vocab_size,
            empirical_cop_grc=bundle.empirical_init_map,
            coptic_to_english_glosses=cop_en_map or None,
        )
        sem_inits = {k: v for k, v in sem_raw.items() if isinstance(v, torch.Tensor)}
        model.resize_token_embeddings(len(tok), semantic_inits=sem_inits)
        typer.echo(
            f"Initialized {backbone} (rebalance_output_head={reb_scale:.1f}x): "
            f"vocab {old_vocab_size} -> {len(tok)} "
            f"(+{len(added)} native Coptic/tag tokens, {len(sem_inits)} semantic inits)"
        )

    bundle.formatter.save_json(out_dir / "v2-formatter.json")
    bundle.formatter.save_json(out_dir / "best" / "v2-formatter.json")

    val_ex: list[Seq2SeqExample] = []
    for uid, cop, grc in bundle.nt_dev + bundle.ot_dev:
        if direction == "rev":
            val_ex.append(
                Seq2SeqExample(
                    uid=uid, domain="dev", src=f"{TASK_GRC2COP} {grc}", tgt=cop
                )
            )
        else:
            val_ex.append(
                Seq2SeqExample(
                    uid=uid, domain="dev", src=f"{TASK_COP2GRC} {cop}", tgt=grc
                )
            )

    def _make_epoch_fn(
        epoch_offset: int, stage_seed: int
    ) -> Callable[[int], list[Seq2SeqExample]]:
        def _epoch_fn(s: int) -> list[Seq2SeqExample]:
            ep_i = epoch_offset + max(0, s - stage_seed - 1)
            return sample_epoch_examples(
                bundle,
                direction=direction,
                epoch_seed=s,
                epoch_idx=ep_i,
                include_english_bridge=include_english,
                stage1_koine_pool=s1_pool if direction != "rev" else None,
                n_unacc_per_epoch=4000,
            )

        return _epoch_fn

    # Fast batched multi-domain dev evaluator: decoded NT_DEV (51) + OT_DEV (150)
    # ordered content-lemma & surface F1 + per-domain NLL (NT, OT, Rev)!
    dev_eval_fn = None
    if direction != "rev":
        from zetodos_thomas.greek.text import (
            format_greek_natural_text,
            strip_greek_to_bare,
        )

        split = load_nt_split(resolve_nt_split_path(root))
        nt_train_ids = clean_nt_train_ids(split)
        mg_all = load_morphgnt_nt(dl / "morphgnt-sblgnt")
        dev_inf = GreekInflector.build(
            morphgnt_dir=dl / "morphgnt-sblgnt",
            exclude_unit_ids=set(mg_all) - nt_train_ids,
        )
        nt_val_ex = [
            Seq2SeqExample(uid=u, domain="nt_dev", src=f"{TASK_COP2GRC} {c}", tgt=g)
            for u, c, g in bundle.nt_dev
        ]
        ot_val_ex = [
            Seq2SeqExample(uid=u, domain="ot_dev", src=f"{TASK_COP2GRC} {c}", tgt=g)
            for u, c, g in bundle.ot_dev
        ]
        rev_val_ex = [
            Seq2SeqExample(uid=u, domain="rev_dev", src=f"{TASK_GRC2COP} {g}", tgt=c)
            for u, c, g in bundle.nt_dev
        ]
        content_pos = {"N-", "V-", "A-", "D-"}

        def _lcs(a: list[str], b: list[str]) -> int:
            if not a or not b:
                return 0
            prev = [0] * (len(b) + 1)
            for x in a:
                cur = [0] * (len(b) + 1)
                for j, y in enumerate(b, 1):
                    cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
                prev = cur
            return prev[-1]

        def _lem_and_surf(txt: str) -> tuple[list[str], list[str]]:
            lems: list[str] = []
            surfs: list[str] = []
            for w in format_greek_natural_text(txt).split():
                b = strip_greek_to_bare(w)
                if b:
                    surfs.append(b)
                ana = dev_inf.analyze_surface(w)
                if ana and ana[0][1].pos in content_pos:
                    lb = strip_greek_to_bare(ana[0][0])
                    if lb:
                        lems.append(lb)
            return lems, surfs

        nt_gold = [_lem_and_surf(g) for _, _, g in bundle.nt_dev]
        ot_gold = [_lem_and_surf(g) for _, _, g in bundle.ot_dev]

        @torch.inference_mode()
        def _score_slice(
            m: PhilTaT5Model,
            t: V2UnigramTokenizer,
            d: torch.device,
            exs: list[Seq2SeqExample],
            golds: list[tuple[list[str], list[str]]],
        ) -> tuple[float, float, float]:
            m.eval()
            lm_m = lm_p = lm_g = sf_m = sf_p = sf_g = 0
            bsz = 16
            for st in range(0, len(exs), bsz):
                chunk = exs[st : st + bsz]
                enc = [t.encode(e.src, add_eos=True, max_length=192) for e in chunk]
                ms = max(len(x) for x in enc)
                src_t = torch.full(
                    (len(chunk), ms), t.pad_id, dtype=torch.long, device=d
                )
                mask_t = torch.zeros_like(src_t)
                for i, ids in enumerate(enc):
                    src_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=d)
                    mask_t[i, : len(ids)] = 1
                beams = m.beam_search(
                    input_ids=src_t,
                    attention_mask=mask_t,
                    beam_size=2,
                    max_new_tokens=96,
                    length_penalty=0.7,
                    no_repeat_ngram_size=7,
                    allowed_vocab_limit=t.base_vocab_size,
                )
                for idx_in, hyps in enumerate(beams):
                    pred_txt = (
                        t.decode(hyps[0][0], skip_special_tokens=True) if hyps else ""
                    )
                    p_lem, p_srf = _lem_and_surf(pred_txt)
                    g_lem, g_srf = golds[st + idx_in]
                    lm_m += _lcs(p_lem, g_lem)
                    lm_p += len(p_lem)
                    lm_g += len(g_lem)
                    sf_m += _lcs(p_srf, g_srf)
                    sf_p += len(p_srf)
                    sf_g += len(g_srf)
            lf1 = 2.0 * lm_m / max(lm_p + lm_g, 1)
            sf1 = 2.0 * sf_m / max(sf_p + sf_g, 1)
            return 0.60 * lf1 + 0.40 * sf1, lf1, sf1

        def _dev_eval(
            m: PhilTaT5Model, t: V2UnigramTokenizer, d: torch.device
        ) -> tuple[float, str]:
            nt_sc, nt_lf1, nt_sf1 = _score_slice(m, t, d, nt_val_ex, nt_gold)
            ot_sc, ot_lf1, ot_sf1 = _score_slice(m, t, d, ot_val_ex, ot_gold)
            nt_nll = evaluate_validation_loss(m, t, nt_val_ex, device=d)
            ot_nll = evaluate_validation_loss(m, t, ot_val_ex, device=d)
            rev_nll = evaluate_validation_loss(m, t, rev_val_ex, device=d)
            multi = 0.50 * nt_sc + 0.50 * ot_sc
            msg = (
                f"NLL(nt={nt_nll:.2f},ot={ot_nll:.2f},rev={rev_nll:.2f}) "
                f"NT={nt_lf1:.4f}/{nt_sf1:.4f} OT={ot_lf1:.4f}/{ot_sf1:.4f} "
                f"MULTI={multi:.4f}"
            )
            return multi, msg

        dev_eval_fn = _dev_eval

    base_v = min(tok.pretrained_vocab_size, model.config.vocab_size)
    raw_anchors = snapshot_pretrained_anchors(model, base_vocab_size=base_v)

    # Phase A: Decoder-protected alignment (align encoder + cross-attn + new Coptic)
    if align_epochs > 0 and direction != "rev":
        align_dir = out_dir / "align"
        bundle.formatter.save_json(align_dir / "v2-formatter.json")
        bundle.formatter.save_json(align_dir / "best" / "v2-formatter.json")
        align_cfg = V2TrainConfig(
            epochs=align_epochs,
            batch_size=batch_size,
            max_tokens=max_tokens,
            grad_accum=grad_accum,
            base_rel_lr=lr * 1.5,
            enc_mult=1.0,
            cross_mult=1.0,
            dec_mult=0.10,
            new_embed_mult=1.5,
            base_embed_mult=0.05,
            anchor_strength=0.03,
            dropout=dropout,
            decoder_word_dropout_p=min(0.08, decoder_word_dropout),
            taper_word_dropout=False,
            use_bf16=False,
            save_bf16=False,
            grad_checkpointing=False,
            seed=seed,
        )
        align_m = train_v2_seq2seq(
            model=model,
            tokenizer=tok,
            epoch_example_fn=_make_epoch_fn(0, seed),
            val_examples=val_ex,
            out_dir=align_dir,
            cfg=align_cfg,
            device=dev,
            tag=f"{backbone}_v2_align",
            pretrained_anchors=raw_anchors,
            dev_eval_fn=dev_eval_fn,
        )
        typer.echo(f"Phase A (align) complete: {align_m}")
        if (align_dir / "best" / "model.safetensors").is_file():
            model = PhilTaT5Model.from_pretrained_safetensors(align_dir / "best")

    # Phase B: Full-model gentle adaptation with tapered anti-memorization dropout
    if direction == "rev":
        cfg = V2TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            max_tokens=max_tokens,
            grad_accum=grad_accum,
            base_rel_lr=lr,
            enc_mult=0.50,
            cross_mult=1.0,
            dec_mult=0.60,
            new_embed_mult=1.5,
            base_embed_mult=1.0,
            anchor_strength=0.0,
            dropout=dropout,
            decoder_word_dropout_p=decoder_word_dropout,
            use_bf16=False,
            save_bf16=False,
            grad_checkpointing=False,
            seed=seed + 100,
        )
    else:
        cfg = V2TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            max_tokens=max_tokens,
            grad_accum=grad_accum,
            base_rel_lr=lr,
            enc_mult=1.0,
            cross_mult=1.0,
            dec_mult=0.40,
            new_embed_mult=1.0,
            base_embed_mult=0.25,
            anchor_strength=0.03,
            dropout=dropout,
            decoder_word_dropout_p=decoder_word_dropout,
            taper_word_dropout=True,
            use_bf16=False,
            save_bf16=False,
            grad_checkpointing=False,
            seed=seed + 100,
        )
    metrics = train_v2_seq2seq(
        model=model,
        tokenizer=tok,
        epoch_example_fn=_make_epoch_fn(align_epochs, seed + 100),
        val_examples=val_ex,
        out_dir=out_dir,
        cfg=cfg,
        device=dev,
        tag=f"{backbone}_v2_{direction}",
        pretrained_anchors=(raw_anchors if direction != "rev" else None),
        dev_eval_fn=dev_eval_fn,
    )
    typer.echo(f"Phase B ({direction}) complete: {metrics}")


@mt_app.command("backtranslate")
def backtranslate_cmd(
    rev_model_dir: Path = typer.Option(..., "--rev-model-dir"),
    out_jsonl: Path = typer.Option(..., "--out-jsonl"),
    fwd_verify_dir: Path | None = typer.Option(None, "--fwd-verify-dir"),
    min_roundtrip_chrf: float = typer.Option(0.45, "--min-roundtrip-chrf"),
    max_swete: int = typer.Option(15000, "--max-swete"),
    batch_size: int = typer.Option(32, "--batch-size"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Back-translate non-biblical Koine prose (AF + First1K + Swete) into Sahidic."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    policy = resolve_blind_exclusion_policy(
        root / BLIND_SPLIT_V6_REL, downloads_dir=dl, verify_integrity=True
    )
    pool = collect_nonbiblical_koine_pool(
        repo_root=root, blind_policy=policy, max_unaligned_swete=max_swete
    )
    typer.echo(f"Collected {len(pool)} clean non-biblical Koine sentences for BT")
    tok = V2UnigramTokenizer.load_json(rev_model_dir / "v2-tokenizer.json")
    rev_model = PhilTaT5Model.from_pretrained_safetensors(rev_model_dir)
    fwd_model = (
        PhilTaT5Model.from_pretrained_safetensors(fwd_verify_dir)
        if fwd_verify_dir is not None
        else None
    )
    fwd_tok = (
        V2UnigramTokenizer.load_json(fwd_verify_dir / "v2-tokenizer.json")
        if fwd_verify_dir is not None
        else None
    )
    kept = generate_patristic_backtranslations(
        rev_model=rev_model,
        tokenizer=tok,
        koine_pool=pool,
        out_jsonl=out_jsonl,
        device=dev,
        batch_size=batch_size,
        fwd_model=fwd_model,
        fwd_tokenizer=fwd_tok,
        min_roundtrip_chrf=min_roundtrip_chrf,
    )
    typer.echo(f"Wrote {kept}/{len(pool)} clean BT pairs to {out_jsonl}")


@mt_app.command("eval")
def eval_cmd(
    fwd_model_dir: Path = typer.Option(..., "--fwd-model-dir"),
    analyzer_dir: Path = typer.Option(..., "--analyzer-dir"),
    rev_model_dir: Path | None = typer.Option(None, "--rev-model-dir"),
    extra_fwd_model_dir: list[Path] | None = typer.Option(
        None, "--extra-fwd-model-dir"
    ),
    extra_rev_model_dir: list[Path] | None = typer.Option(
        None, "--extra-rev-model-dir"
    ),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    rev_weight: float = typer.Option(0.40, "--rev-weight"),
    beam_size: int = typer.Option(6, "--beam-size"),
    length_penalty: float = typer.Option(0.85, "--length-penalty"),
    max_clause_morphs: int = typer.Option(28, "--max-clause-morphs"),
    max_whole_morphs: int = typer.Option(48, "--max-whole-morphs"),
    no_repeat_ngram: int = typer.Option(7, "--no-repeat-ngram"),
    token_ensemble: bool = typer.Option(True, "--token-ensemble/--no-token-ensemble"),
    hybrid_pool: bool = typer.Option(False, "--hybrid-pool/--no-hybrid-pool"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Run full locked v2 benchmark: NT41, Blind OT 120, P.Oxy., Challenge 46 & LW."""
    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    target_out = out_dir or (fwd_model_dir.parent / "eval_v2")
    target_out.mkdir(parents=True, exist_ok=True)

    coptic_an = NeuralCopticAnalyzer.load(analyzer_dir, device=dev)
    tok = V2UnigramTokenizer.load_json(fwd_model_dir / "v2-tokenizer.json")
    fmt_path = fwd_model_dir / "v2-formatter.json"
    if not fmt_path.is_file():
        fmt_path = fwd_model_dir.parent / "v2-formatter.json"
    formatter = V2CopticFormatter.load_json(fmt_path)

    split = load_nt_split(resolve_nt_split_path(root))
    nt_train_ids = clean_nt_train_ids(split)
    mg_all = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    inf = GreekInflector.build(
        morphgnt_dir=dl / "morphgnt-sblgnt",
        exclude_unit_ids=set(mg_all) - nt_train_ids,
    )
    fwd_model = PhilTaT5Model.from_pretrained_safetensors(fwd_model_dir)
    rev_model = (
        PhilTaT5Model.from_pretrained_safetensors(rev_model_dir)
        if rev_model_dir is not None
        else None
    )
    rev_tok = (
        V2UnigramTokenizer.load_json(rev_model_dir / "v2-tokenizer.json")
        if rev_model_dir is not None
        else None
    )
    extra_fwds: list[tuple[PhilTaT5Model, V2UnigramTokenizer]] = []
    loaded_models: dict[Path, tuple[PhilTaT5Model, V2UnigramTokenizer]] = {
        fwd_model_dir.resolve(): (fwd_model, tok)
    }
    if rev_model_dir is not None and rev_model is not None and rev_tok is not None:
        loaded_models[rev_model_dir.resolve()] = (rev_model, rev_tok)
    for extra_dir in extra_fwd_model_dir or ():
        key = extra_dir.resolve()
        if key not in loaded_models:
            loaded_models[key] = (
                PhilTaT5Model.from_pretrained_safetensors(extra_dir),
                V2UnigramTokenizer.load_json(extra_dir / "v2-tokenizer.json"),
            )
        extra_fwds.append(loaded_models[key])
    extra_revs: list[tuple[PhilTaT5Model, V2UnigramTokenizer]] = []
    for extra_rdir in extra_rev_model_dir or ():
        key = extra_rdir.resolve()
        if key not in loaded_models:
            loaded_models[key] = (
                PhilTaT5Model.from_pretrained_safetensors(extra_rdir),
                V2UnigramTokenizer.load_json(extra_rdir / "v2-tokenizer.json"),
            )
        extra_revs.append(loaded_models[key])
    decoder = V2ClauseDecoder(
        fwd_model=fwd_model,
        rev_model=rev_model,
        rev_tokenizer=rev_tok,
        extra_fwd_models=extra_fwds,
        extra_rev_models=extra_revs,
        tokenizer=tok,
        formatter=formatter,
        inflector=inf,
        rev_weight=rev_weight,
        beam_size=beam_size,
        length_penalty=length_penalty,
        target_max_morphs=max_clause_morphs,
        max_whole_morphs=max_whole_morphs,
        no_repeat_ngram_size=no_repeat_ngram,
        use_token_ensemble=token_ensemble,
        hybrid_pool=hybrid_pool,
        device=dev,
    )

    # 1. NT41 + P.Oxy. 1/654/655
    rep = evaluate_decoder(
        repo_root=root,
        coptic_analyzer=coptic_an,
        decoder=decoder,
        model_id=fwd_model_dir.parent.name,
        model_dir=fwd_model_dir,
    )
    nt = rep.nt_holdout
    cv = rep.poxy_convergent
    ns = rep.poxy_convergent_non_synoptic
    typer.echo(
        f"NT41: OrdLemF1={nt.ordered_content_lemma_f1:.4f} "
        f"SurfF1={nt.ordered_inflected_surface_f1:.4f} "
        f"chrF++={nt.chrf_pp:.4f} BLEU={nt.bleu_4:.4f} "
        f"LenRatio={nt.content_length_ratio:.4f}"
    )
    typer.echo(
        f"P.Oxy. Conv: ContentLemF1={cv.content_lemma_f1:.4f} "
        f"OrdLemF1={cv.ordered_content_lemma_f1:.4f} "
        f"SurvOrdLemF1={cv.surviving_only_ordered_content_lemma_f1:.4f} "
        f"ClearChar={cv.clear_surviving_char_f1_itacism:.4f} "
        f"CharAll={cv.surviving_char_f1_itacism:.4f} "
        f"LW={cv.loanword_exact_match_rate}"
    )
    if ns is not None:
        typer.echo(
            f"P.Oxy. Non-Synoptic: ContentLemF1={ns.content_lemma_f1:.4f} "
            f"OrdLemF1={ns.ordered_content_lemma_f1:.4f} "
            f"SurvOrdLemF1={ns.surviving_only_ordered_content_lemma_f1:.4f} "
            f"ClearChar={ns.clear_surviving_char_f1_itacism:.4f} "
            f"LW={ns.loanword_exact_match_rate}"
        )

    # 2. Challenge 46 + Locked Blind OT
    critic = KoineAgreementCritic(inf, inf)
    c_res, c_pass, c_sc, _ = evaluate_challenge_suite(
        decoder, analyzer=inf, critic=critic, probes=build_challenge_probes()
    )
    blind_items = load_locked_blind_v6_corpus(root)
    decoded_blind = [(it, decoder.decode_unit(it.coptic_unit)) for it in blind_items]
    b_ov = _score_blind_subset(decoded_blind, analyzer=inf, critic=critic)
    step_120 = max(1, len(decoded_blind) // 120)
    b_120 = _score_blind_subset(
        decoded_blind[::step_120][:120], analyzer=inf, critic=critic
    )
    b_tiers = {"locked_blind_v6_ot": b_ov}
    typer.echo(
        f"Challenge: {sum(1 for r in c_res if r.passed)}/{len(c_res)} "
        f"({c_pass:.1%}, mean={c_sc:.4f}) | "
        f"Blind OT ({b_ov.unit_count}): OrdLemF1={b_ov.ordered_content_lemma_f1:.4f} "
        f"SurfF1={b_ov.ordered_inflected_surface_f1:.4f} chrF++={b_ov.chrf_pp:.4f} "
        f"BLEU={b_ov.bleu_4:.4f} | "
        f"Blind OT 120: OrdLemF1={b_120.ordered_content_lemma_f1:.4f} "
        f"SurfF1={b_120.ordered_inflected_surface_f1:.4f} chrF++={b_120.chrf_pp:.4f} "
        f"BLEU={b_120.bleu_4:.4f}"
    )

    # 3. All 115 Thomas sayings + per-occurrence loanword audit
    thomas = load_thomas_corpus(resolve_thomas_path(root))
    thomas_preds: dict[str, str] = {}
    for u in thomas.units:
        thomas_preds[u.unit_id] = decoder.decode_unit(u).greek_text
    ccl = CclLexicon.from_tei_xml(
        dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    )
    lw = audit_loanwords_per_occurrence(
        thomas.units, thomas_preds, ccl=ccl, inflector=inf
    )
    typer.echo(
        f"Loanwords (per-occurrence): CCL={lw.ccl_content_hits}/{lw.ccl_content_total} "
        f"({lw.ccl_content_recall:.4f}) | "
        f"Dilley ALL={lw.dilley_all_hits}/{lw.dilley_all_total} "
        f"({lw.dilley_all_recall:.4f})"
    )
    (target_out / "thomas_115_v2.json").write_text(
        json.dumps(thomas_preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_payload = {
        "nt_holdout": nt.model_dump(mode="json"),
        "poxy_convergent": cv.model_dump(mode="json"),
        "poxy_convergent_non_synoptic": (
            ns.model_dump(mode="json") if ns is not None else None
        ),
        "challenge_passed": sum(1 for r in c_res if r.passed),
        "challenge_total": len(c_res),
        "challenge_mean": round(c_sc, 4),
        "challenge_failures": [
            {
                "id": r.probe_id,
                "score": round(r.score, 4),
                "pred": r.predicted_greek,
                "failures": list(r.failures),
            }
            for r in c_res
            if not r.passed
        ],
        "blind_overall": b_ov.model_dump(mode="json"),
        "blind_120": b_120.model_dump(mode="json"),
        "blind_tiers": {k: v.model_dump(mode="json") for k, v in b_tiers.items()},
        "loanwords": {
            "ccl_hits": lw.ccl_content_hits,
            "ccl_total": lw.ccl_content_total,
            "ccl_recall": round(lw.ccl_content_recall, 4),
            "dilley_hits": lw.dilley_all_hits,
            "dilley_total": lw.dilley_all_total,
            "dilley_recall": round(lw.dilley_all_recall, 4),
            "ccl_misses": [
                {
                    "unit_id": m.unit_id,
                    "coptic": m.coptic_form,
                    "pos": m.coptic_pos,
                    "expected": m.expected_greek,
                }
                for m in lw.misses
                if m.category == "ccl_content"
            ],
        },
    }
    (target_out / "eval_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


@mt_app.command("train-madlad")
def train_madlad_cmd(
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    horner_jsonl: Path | None = typer.Option(None, "--horner-jsonl"),
    init_from: str = typer.Option("google/madlad400-3b-mt", "--init-from"),
    mode: str = typer.Option("r2", "--mode"),
    epochs: float = typer.Option(3.0, "--epochs"),
    batch_size: int = typer.Option(8, "--batch-size"),
    grad_accum: int = typer.Option(4, "--grad-accum"),
    lr: float = typer.Option(2.0e-4, "--lr"),
    min_lr: float = typer.Option(2.0e-5, "--min-lr"),
    warmup_updates: int = typer.Option(200, "--warmup-updates"),
    max_src_len: int = typer.Option(256, "--max-src-len"),
    max_tgt_len: int = typer.Option(160, "--max-tgt-len"),
    morph_dropout_prob: float = typer.Option(0.15, "--morph-dropout-prob"),
    eval_every: int = typer.Option(450, "--eval-every"),
    max_updates: int = typer.Option(0, "--max-updates"),
    run_eval: bool = typer.Option(True, "--eval/--no-eval"),
    beam_size: int = typer.Option(4, "--beam-size"),
    device: str = typer.Option("auto", "--device"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Train clean authentic-parallel MADLAD-400-3B-MT baseline (Step 4A/4B)."""
    from zetodos_thomas.eval.benchmark import compute_bleu_4, compute_chrf_pp
    from zetodos_thomas.eval.madlad_eval import evaluate_madlad_full
    from zetodos_thomas.mt.madlad import (
        MadladDecoder,
        MadladTrainConfig,
        build_madlad_authentic_dataset,
        train_madlad_seq2seq,
    )

    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    target_out = out_dir or (root / "data" / "experiments" / f"madlad_step4_{mode}")
    h_path = horner_jsonl or (
        root / "data" / "experiments" / "v31_neural_analyzer" / "horner_nt_v3_ens.jsonl"
    )
    n_ep_int = max(1, int(epochs) + (1 if epochs > int(epochs) else 0))
    bundle = build_madlad_authentic_dataset(
        repo_root=root,
        horner_jsonl=h_path,
        mode=mode,
        num_epochs=n_ep_int,
        morph_dropout_prob=morph_dropout_prob,
        seed=seed,
    )
    cfg = MadladTrainConfig(
        init_from=init_from,
        mode=mode,
        horner_jsonl=str(h_path),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        min_lr=min_lr,
        warmup_updates=warmup_updates,
        max_src_len=max_src_len,
        max_tgt_len=max_tgt_len,
        morph_dropout_prob=morph_dropout_prob,
        eval_every=eval_every,
        max_updates=max_updates,
        seed=seed,
    )

    def _dev_scorer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
        return float(compute_chrf_pp(refs, hyps)), float(compute_bleu_4(refs, hyps))

    train_summary = train_madlad_seq2seq(
        bundle=bundle,
        cfg=cfg,
        out_dir=target_out,
        device_str=dev,
        dev_scorer=_dev_scorer,
    )
    typer.echo(f"MADLAD training complete: {train_summary}")

    if run_eval:
        split = load_nt_split(resolve_nt_split_path(root))
        nt_train_ids = clean_nt_train_ids(split)
        mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")
        inf = GreekInflector.build(
            morphgnt_dir=dl / "morphgnt-sblgnt",
            exclude_unit_ids=set(mg) - nt_train_ids,
        )
        for ckpt_name in ("best", "best_chrf"):
            ckpt_dir = target_out / ckpt_name
            if not ckpt_dir.is_dir():
                continue
            dec = MadladDecoder.from_checkpoint(
                checkpoint_dir=ckpt_dir,
                formatter_path=target_out / "coptic_formatter.json",
                inflector=inf,
                mode=mode,
                raw_horner_by_id=bundle.raw_horner_by_id,
                device=dev,
                beam_size=beam_size,
                max_src_len=max_src_len,
            )
            lbl = f"{mode}_{ckpt_name}"
            res = evaluate_madlad_full(
                decoder=dec,
                repo_root=root,
                horner_by_id=bundle.horner_units_by_id,
                checkpoint_dir=ckpt_dir,
                out_dir=target_out,
                label=lbl,
            )
            typer.echo(f"\n=== RESULT [{lbl}] ===")
            typer.echo(json.dumps(res, ensure_ascii=False, indent=2))


@mt_app.command("eval-madlad")
def eval_madlad_cmd(
    checkpoint_dir: Path = typer.Option(..., "--checkpoint-dir"),
    formatter_path: Path | None = typer.Option(None, "--formatter-path"),
    horner_jsonl: Path | None = typer.Option(None, "--horner-jsonl"),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    repo_root: Path | None = typer.Option(None, "--repo-root"),
    mode: str = typer.Option("r2", "--mode"),
    label: str = typer.Option("madlad_eval", "--label"),
    drop_morph: bool = typer.Option(False, "--drop-morph"),
    beam_size: int = typer.Option(4, "--beam-size"),
    max_src_len: int = typer.Option(256, "--max-src-len"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Evaluate a trained MADLAD-400-3B-MT checkpoint on all 10 benchmarks."""
    from zetodos_thomas.eval.madlad_eval import evaluate_madlad_full
    from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
    from zetodos_thomas.mt.dataset import load_resegmented_horner_nt
    from zetodos_thomas.mt.madlad import MadladDecoder

    root = require_repo_root(repo_root)
    dl = root / "data" / "downloads"
    dev = _auto_device(device)
    fmt_p = formatter_path or (checkpoint_dir.parent / "coptic_formatter.json")
    h_path = horner_jsonl or (
        root / "data" / "experiments" / "v31_neural_analyzer" / "horner_nt_v3_ens.jsonl"
    )
    target_out = out_dir or checkpoint_dir.parent

    split = load_nt_split(resolve_nt_split_path(root))
    nt_train_ids = clean_nt_train_ids(split)
    mg = load_morphgnt_nt(dl / "morphgnt-sblgnt")
    inf = GreekInflector.build(
        morphgnt_dir=dl / "morphgnt-sblgnt",
        exclude_unit_ids=set(mg) - nt_train_ids,
    )
    raw_pairs = pair_horner_morphgnt(
        sword_root=dl / "sword", morphgnt_dir=dl / "morphgnt-sblgnt"
    )
    raw_horner = {c.unit_id: c.original_text for c, _ in raw_pairs}
    horner_by_id = load_resegmented_horner_nt(h_path)
    dec = MadladDecoder.from_checkpoint(
        checkpoint_dir=checkpoint_dir,
        formatter_path=fmt_p,
        inflector=inf,
        mode=mode,
        raw_horner_by_id=raw_horner,
        drop_morph_at_infer=drop_morph,
        device=dev,
        beam_size=beam_size,
        max_src_len=max_src_len,
    )
    res = evaluate_madlad_full(
        decoder=dec,
        repo_root=root,
        horner_by_id=horner_by_id,
        checkpoint_dir=checkpoint_dir,
        out_dir=target_out,
        label=label,
    )
    typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
