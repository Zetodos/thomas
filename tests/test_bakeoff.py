# SPDX-License-Identifier: Apache-2.0
"""Unit, determinism, zero-leakage, and reproducibility tests for Wave 3 bake-off."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zetodos_thomas.experiments.bakeoff.run_bakeoff import (
    ALL_GENERATOR_NAMES,
    FULL_BT_FEATURES,
    S3_COMPACT_FEATURES,
    BakeoffCandidate,
    FittedBlendSelector,
    FittedLinearSelector,
    FittedMbrSelector,
    UnifiedChunkPool,
    WinningSelectorConfig,
    assert_strict_nt_dev_only,
    compute_mbr_utility_from_matrix,
    merge_unified_chunk_candidates,
    pick_best_text_from_scores,
    render_bakeoff_markdown,
    score_blend_selector,
    score_linear_selector,
    score_mbr_selector,
    score_zero_tune_s1,
    select_support_and_shortlist,
    verify_zero_leakage_provenance,
)
from zetodos_thomas.experiments.rerank.calibrate import (
    DOCUMENTED_RESIDUAL_THOMAS_UNITS,
    build_passage_grouped_folds,
)
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.holdout import PassageRole

REPO_ROOT = Path(__file__).resolve().parents[1]
BAKEOFF_DIR = REPO_ROOT / "data" / "experiments" / "bakeoff"


def _make_synthetic_pool() -> UnifiedChunkPool:
    """Build a compact deterministic unified chunk pool for scoring tests."""
    c0 = BakeoffCandidate(
        text="καί εἶπεν ὁ Ἰησοῦς μακάριοι οἱ πτωχοί",
        generators=["v5_beam8", "v5_wide_beam", "v4_beam"],
        stages=["wide_arith", "v4_pass1"],
        in_shortlist=True,
        in_support=True,
        features={
            "v5_fwd_geom_n": -0.45,
            "v5_fwd_arith_n": -0.44,
            "v5_seed_std": 0.04,
            "v5_rev_n": -1.10,
            "v5_lm_n": -4.10,
            "v4_fwd_n": -0.50,
            "v4_lm_n": -4.20,
            "n_generators_agree": 3.0,
            "hard_loan_ok": 1.0,
            "bidir_lex_f1": 0.96,
            "tgt_lex_precision": 1.0,
            "min_clause_recall": 0.95,
            "neg_error_rate": 0.0,
            "neg_mood_error_rate": 0.0,
            "morph_person_num_match": 1.0,
            "quantifier_parity": 1.0,
            "nprop_subject_nom_ok": 1.0,
            "role_match_rate": 1.0,
            "tagged_agree_error_rate": 0.0,
            "content_len_ratio_err": 0.0,
            "repetition_error_rate": 0.0,
            "tm_phrase_hit_rate": 0.90,
            "tm_dep_hit_rate": 0.85,
            "ctx_sense_log_odds": 1.25,
            "ctx_sense_clash_pen": 0.0,
            "rt_coptic_chrf": 0.82,
            "rt_coptic_content_prec": 0.85,
            "rt_neg_diff": 0.0,
        },
        nosyn_features={
            "ctx_sense_log_odds": 0.95,
            "ctx_sense_clash_pen": 0.0,
            "tm_phrase_hit_rate": 0.80,
            "tm_dep_hit_rate": 0.70,
        },
    )
    c1 = BakeoffCandidate(
        text="καί εἶπεν ὁ Ἰησοῦς μακαρία τοῖς πτωχοῖς",
        generators=["v5_beam8"],
        stages=["pass1"],
        in_shortlist=True,
        in_support=True,
        features={
            "v5_fwd_geom_n": -0.42,
            "v5_fwd_arith_n": -0.41,
            "v5_seed_std": 0.08,
            "v5_rev_n": -1.25,
            "v5_lm_n": -4.40,
            "v4_fwd_n": -0.78,
            "v4_lm_n": -4.60,
            "n_generators_agree": 1.0,
            "hard_loan_ok": 1.0,
            "bidir_lex_f1": 0.88,
            "tgt_lex_precision": 0.90,
            "min_clause_recall": 0.85,
            "neg_error_rate": 0.0,
            "neg_mood_error_rate": 0.0,
            "morph_person_num_match": 0.9,
            "quantifier_parity": 1.0,
            "nprop_subject_nom_ok": 1.0,
            "role_match_rate": 0.85,
            "tagged_agree_error_rate": 0.14,
            "content_len_ratio_err": 0.05,
            "repetition_error_rate": 0.0,
            "tm_phrase_hit_rate": 0.75,
            "tm_dep_hit_rate": 0.70,
            "ctx_sense_log_odds": 0.40,
            "ctx_sense_clash_pen": 0.2,
            "rt_coptic_chrf": 0.72,
            "rt_coptic_content_prec": 0.75,
            "rt_neg_diff": 0.0,
        },
        nosyn_features={
            "ctx_sense_log_odds": 0.30,
            "ctx_sense_clash_pen": 0.2,
            "tm_phrase_hit_rate": 0.70,
            "tm_dep_hit_rate": 0.65,
        },
    )
    c2 = BakeoffCandidate(
        text="καί εἶπεν μακάριοι οἱ πτωχοί",
        generators=["v5_eps_sample"],
        stages=["eps_sample"],
        in_shortlist=True,
        in_support=True,
        features={
            "v5_fwd_geom_n": -0.35,
            "v5_fwd_arith_n": -0.34,
            "v5_seed_std": 0.12,
            "v5_rev_n": -1.40,
            "v5_lm_n": -4.05,
            "v4_fwd_n": -0.40,
            "v4_lm_n": -4.10,
            "n_generators_agree": 1.0,
            "hard_loan_ok": 0.0,  # Drops hard loan Ἰησοῦς!
            "bidir_lex_f1": 0.80,
            "tgt_lex_precision": 1.0,
            "min_clause_recall": 0.75,
            "neg_error_rate": 0.0,
            "neg_mood_error_rate": 0.0,
            "morph_person_num_match": 1.0,
            "quantifier_parity": 1.0,
            "nprop_subject_nom_ok": 1.0,
            "role_match_rate": 0.90,
            "tagged_agree_error_rate": 0.0,
            "content_len_ratio_err": 0.10,
            "repetition_error_rate": 0.0,
            "tm_phrase_hit_rate": 0.70,
            "tm_dep_hit_rate": 0.60,
            "ctx_sense_log_odds": 1.10,
            "ctx_sense_clash_pen": 0.0,
            "rt_coptic_chrf": 0.65,
            "rt_coptic_content_prec": 0.70,
            "rt_neg_diff": 0.0,
        },
        nosyn_features={
            "ctx_sense_log_odds": 0.85,
            "ctx_sense_clash_pen": 0.0,
            "tm_phrase_hit_rate": 0.65,
            "tm_dep_hit_rate": 0.55,
        },
    )
    return UnifiedChunkPool(
        unit_id="thomas.54",
        chunk_idx=0,
        coptic_seqs=[0, 1, 2],
        coptic_text="ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲉⲛ ⲙⲁⲕⲁⲣⲓⲟⲥ ⲛⲉ ⲛ ϩⲏⲕⲉ",
        v5_selected_text=c1.text,
        hard_loan_labels=["Ἰησοῦς"],
        coptic_neg_count_fixed=0,
        total_pool_size=3,
        shortlist_indices=[0, 1, 2],
        support_indices=[0, 1, 2],
        mbr_utility_matrix=[
            [1.0, 0.72, 0.86],
            [0.72, 1.0, 0.62],
            [0.86, 0.62, 1.0],
        ],
        candidates=[c0, c1, c2],
    )


def test_unified_pool_merging_and_deduplication() -> None:
    """Verify multi-generator deduplication, provenance flags, and shortlist."""
    div_trace = ChunkTrace(
        unit_id="test.1.1",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡ ϣⲁϫⲉ",
        selected_text="ὁ λόγος",
        selected_stage="v5_v4_consensus_wlm",
        candidates=[
            ScoredCandidate(
                text="ὁ λόγος",
                source_generator="v5_wide_beam",
                stage="wide_arith",
                features={
                    "gen_v5_wide_beam": 1.0,
                    "gen_v4_beam": 1.0,
                    "v5_fwd_geom_n": -0.4,
                    "v4_fwd_n": -0.5,
                    "v5_lm_n": -4.0,
                },
            ),
            ScoredCandidate(
                text="τὸ ῥῆμα",
                source_generator="v5_sense_branch",
                stage="sense_alt",
                features={
                    "gen_v5_sense_branch": 1.0,
                    "gen_sense_alt": 1.0,
                    "v5_fwd_geom_n": -1.2,
                    "v4_fwd_n": -1.3,
                    "v5_lm_n": -4.5,
                },
            ),
        ],
    )
    v5_trace = ChunkTrace(
        unit_id="test.1.1",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡ ϣⲁϫⲉ",
        selected_text="ὁ λόγος",
        selected_stage="pass1",
        candidates=[
            ScoredCandidate(
                text="ὁ λόγος",
                source_generator="v5_beam",
                stage="pass1",
                features={"fwd_raw": -1.0, "fwd_n": -0.4, "lm_n": -4.0},
            )
        ],
    )
    knn_trace = ChunkTrace(
        unit_id="test.1.1",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡ ϣⲁϫⲉ",
        selected_text="ὁ λόγος τοῦ θεοῦ",
        selected_stage="pass1",
        candidates=[
            ScoredCandidate(
                text="ὁ λόγος τοῦ θεοῦ",
                source_generator="knn_mt",
                stage="pass1",
                total_score=-0.3,
            )
        ],
    )
    pbsmt_trace = ChunkTrace(
        unit_id="test.1.1",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡ ϣⲁϫⲉ",
        selected_text="λόγος",
        selected_stage="pbsmt",
        candidates=[
            ScoredCandidate(
                text="λόγος",
                source_generator="pbsmt",
                stage="pbsmt",
                total_score=-0.8,
            )
        ],
    )
    spliced = [
        ScoredCandidate(
            text="ὁ λόγος",  # Duplicate of existing candidate
            source_generator="spliced",
            stage="spliced",
            total_score=-0.2,
        ),
        ScoredCandidate(
            text="ὁ λόγος ἐστίν",
            source_generator="spliced",
            stage="spliced",
            total_score=-0.5,
        ),
    ]

    merged, need_neural = merge_unified_chunk_candidates(
        diverse_trace=div_trace,
        v5_beam8_trace=v5_trace,
        knn_trace=knn_trace,
        pbsmt_trace=pbsmt_trace,
        spliced_candidates=spliced,
        top_k_aux=5,
    )

    texts = [c.text for c in merged]
    assert len(texts) == len(set(texts)) == 5
    by_t = {c.text: c for c in merged}

    # "ὁ λόγος" came from v5_wide_beam + v4_beam + v5_beam8 + spliced
    hl = by_t["ὁ λόγος"]
    assert set(hl.generators) == {"v5_wide_beam", "v4_beam", "v5_beam8", "spliced"}
    assert hl.features["n_generators_agree"] == 4.0
    assert hl.raw_v5_features["fwd_raw"] == -1.0
    for g in ALL_GENERATOR_NAMES:
        assert f"gen_{g}" in hl.features

    # Only the 3 newly added aux candidates lack v5_fwd_geom_n / v4_fwd_n
    assert len(need_neural) == 3
    for idx in need_neural:
        merged[idx].features["v5_fwd_geom_n"] = -0.9
        merged[idx].features["v4_fwd_n"] = -0.9
        merged[idx].features["v5_lm_n"] = -4.3
        merged[idx].features["hard_loan_ok"] = 1.0
    for c in merged:
        c.features.setdefault("hard_loan_ok", 1.0)

    short, supp = select_support_and_shortlist(
        merged, v5_selected_text="ὁ λόγος", shortlist_k=4, support_k=5
    )
    assert set(short).issubset(set(supp))
    # Guarantee v5_selected and sense_alt candidate survive into shortlist
    short_texts = {merged[i].text for i in short}
    assert "ὁ λόγος" in short_texts
    assert any("sense_alt" in merged[i].stages for i in short)


def test_strict_nt_dev_only_cv_discipline() -> None:
    """Ensure NT-Dev-only guard rejects Holdout, Thomas, Challenge, and Blind IDs."""
    split = load_nt_split(resolve_nt_split_path(REPO_ROOT))
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    assert len(dev_ids) == 51
    assert len(holdout_ids) == 41
    assert not (dev_ids & holdout_ids)

    # Pure NT Dev passes cleanly
    assert_strict_nt_dev_only(sorted(dev_ids), dev_ids, context="unit_test")

    # Every held-out suite ID must be refused immediately
    for forbidden_id in (
        next(iter(sorted(holdout_ids))),
        "thomas.77",
        "poxy-654-dclp.0",
        "chal_sense_noeik_loaves",
        "ot.Proverbs.30.24",
    ):
        with pytest.raises(ValueError, match="Strict NT-Dev-only leakage guard"):
            assert_strict_nt_dev_only(
                [*sorted(dev_ids)[:5], forbidden_id], dev_ids, context="unit_test"
            )

    # Verify 5-fold passage-grouped CV partitions NT Dev with zero overlap
    folds = build_passage_grouped_folds(sorted(dev_ids), n_folds=5)
    assert len(folds) == 5
    seen_val: set[str] = set()
    for f in folds:
        tr = set(f.train_unit_ids)
        va = set(f.val_unit_ids)
        assert not (tr & va)
        assert (tr | va) == dev_ids
        seen_val |= va
    assert seen_val == dev_ids


def test_deterministic_scoring_s1_through_s5() -> None:
    """Verify deterministic scoring, MBR masking, nosyn toggle, and hard-loan guard."""
    pool = _make_synthetic_pool()

    # Unified MBR utility: v5+v4 vs v5-only vs masked generator drop
    u_both = compute_mbr_utility_from_matrix(pool, tau=0.20)
    u_both_repeat = compute_mbr_utility_from_matrix(pool, tau=0.20)
    assert u_both == u_both_repeat
    u_v5_only = compute_mbr_utility_from_matrix(
        pool, tau=0.20, use_v5_only_posterior=True
    )
    assert set(u_both.keys()) == {0, 1, 2}
    assert u_both[0] != u_v5_only[0]

    # S1 zero-tuning deterministic
    s1_scores = {i: score_zero_tune_s1(c) for i, c in enumerate(pool.candidates)}
    assert s1_scores[0] > s1_scores[1]

    # S2 guarded MBR must prefer faithful c0 over hard-loan-dropping c2
    s2_cfg = FittedMbrSelector(tau=0.20)
    s2_scores = score_mbr_selector(pool, s2_cfg)
    assert s2_scores == score_mbr_selector(pool, s2_cfg)
    s2_txt, s2_idx = pick_best_text_from_scores(
        pool, s2_scores, enforce_hard_loan_guard=True
    )
    assert s2_idx == 0
    assert s2_txt == pool.candidates[0].text

    # S3 compact linear BT
    s3_weights = {fn: 0.1 for fn in S3_COMPACT_FEATURES}
    s3_weights["tagged_agree_error_rate"] = -0.5
    s3_weights["neg_error_rate"] = -0.3
    s3_cfg = FittedLinearSelector(
        name="S3_compact_interpretable_8feat",
        reg_c=0.03,
        mbr_tau=0.20,
        feature_names=list(S3_COMPACT_FEATURES),
        feature_means={fn: 0.0 for fn in S3_COMPACT_FEATURES},
        feature_stds={fn: 1.0 for fn in S3_COMPACT_FEATURES},
        std_weights=s3_weights,
        raw_weights=s3_weights,
        cv_objective=0.63,
    )
    s3_def = score_linear_selector(pool, s3_cfg, use_nosyn=False)
    s3_ns = score_linear_selector(pool, s3_cfg, use_nosyn=True)
    # nosyn_features has different ctx_sense_log_odds -> score changes deterministically
    assert s3_def[0] != s3_ns[0]
    assert s3_def == score_linear_selector(pool, s3_cfg, use_nosyn=False)
    s3_txt, s3_idx = pick_best_text_from_scores(
        pool, s3_def, enforce_hard_loan_guard=True
    )
    assert s3_idx == 0
    assert "Ἰησοῦς" in s3_txt

    # S4 full linear BT (verify all 29 features score cleanly)
    s4_weights = {fn: 0.05 for fn in FULL_BT_FEATURES}
    s4_cfg = FittedLinearSelector(
        name="S4_full_unified_bt",
        reg_c=0.01,
        mbr_tau=0.20,
        feature_names=list(FULL_BT_FEATURES),
        feature_means={fn: 0.0 for fn in FULL_BT_FEATURES},
        feature_stds={fn: 1.0 for fn in FULL_BT_FEATURES},
        std_weights=s4_weights,
        raw_weights=s4_weights,
        cv_objective=0.631,
    )
    s4_scores = score_linear_selector(pool, s4_cfg)
    assert s4_scores == score_linear_selector(pool, s4_cfg)
    _, s4_idx = pick_best_text_from_scores(
        pool, s4_scores, enforce_hard_loan_guard=True
    )
    assert s4_idx == 0

    # S5 z-scored blend of S2 and S3
    s5_cfg = FittedBlendSelector(alpha_s3=0.5, s2_config=s2_cfg, s3_config=s3_cfg)
    s5_scores = score_blend_selector(pool, s5_cfg)
    assert s5_scores == score_blend_selector(pool, s5_cfg)
    _, s5_idx = pick_best_text_from_scores(
        pool, s5_scores, enforce_hard_loan_guard=True
    )
    assert s5_idx == 0


def test_zero_leakage_provenance_and_saved_bakeoff_reproducibility() -> None:
    """Verify cryptographic zero-leakage and byte-exact report reproducibility."""
    summary_path = BAKEOFF_DIR / "bakeoff_summary.json"
    if not summary_path.is_file():
        pytest.skip("data/experiments/bakeoff/bakeoff_summary.json not generated")

    # 1. Cryptographic provenance across v5, v4, Wave 2E TM, Wave 1D kNN, Blind Tier 1
    prov = verify_zero_leakage_provenance(REPO_ROOT)
    assert prov["tm_index_zero_overlap_blind"] is True
    assert prov["knn_datastore_zero_overlap_all_eval"] is True
    assert prov["blind_tier1_count"] == 46
    assert prov["blind_tier1_v5_v4_zero_overlap"] is True

    # 2. Validate winning_selector_config.json strict NT-Dev-only fitting
    cfg_path = BAKEOFF_DIR / "winning_selector_config.json"
    win_cfg = WinningSelectorConfig.model_validate_json(
        cfg_path.read_text(encoding="utf-8")
    )
    split = load_nt_split(resolve_nt_split_path(REPO_ROOT))
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    assert set(win_cfg.nt_dev_unit_ids) == dev_ids
    assert len(win_cfg.cv_folds) == 5
    for fold in win_cfg.cv_folds:
        assert_strict_nt_dev_only(fold.train_unit_ids, dev_ids)
        assert_strict_nt_dev_only(fold.val_unit_ids, dev_ids)
        assert not (set(fold.train_unit_ids) & set(fold.val_unit_ids))

    # 3. Validate bakeoff_summary.json completeness & CV winner integrity
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_systems = {
        "B0_model_v5_wave0",
        "B1_wave2d_bt_on_v5",
        "S1_zero_tune_cross_gen",
        "S2_unified_mbr_guarded",
        "S3_compact_interpretable_8feat",
        "S4_full_unified_bt",
        "S5_unified_mbr_plus_s3_blend",
    }
    assert set(summary["systems"].keys()) == expected_systems
    win_id = summary["winning_system_id"]
    assert win_id == win_cfg.winning_system_id
    # Confirm winning_system_id is genuinely the NT Dev 5-fold OOF CV winner on S1..S5
    best_s_obj = max(
        summary["systems"][sid]["nt_dev_oof"]["objective"]
        for sid in expected_systems
        if sid.startswith("S")
    )
    assert (
        abs(summary["systems"][win_id]["nt_dev_oof"]["objective"] - best_s_obj) < 1e-6
    )

    # 4. Validate all 4 held-out prediction exports
    expected_pred_counts = {
        "winning_predictions_nt_holdout.json": ("predictions", 41),
        "winning_predictions_poxy.json": ("predictions", 20),
        "winning_predictions_challenge.json": ("probes", 46),
        "winning_predictions_blind_tier1.json": ("predictions", 46),
    }
    for fname, (list_key, expected_n) in expected_pred_counts.items():
        fpath = BAKEOFF_DIR / fname
        assert fpath.is_file(), f"Missing export {fname}"
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        assert payload["winning_system_id"] == win_id
        assert len(payload[list_key]) == expected_n

    # 5. Residual Thomas sayings & proper-name spotlights integrity
    res_ids = {r["unit_id"] for r in summary["residual_thomas_diffs"]}
    assert res_ids == set(DOCUMENTED_RESIDUAL_THOMAS_UNITS)
    assert all(r["win_hard_loan_ok"] for r in summary["residual_thomas_diffs"])
    assert all(r["check_ok"] for r in summary["proper_name_spotlights"])

    # 6. Byte-for-byte markdown report reproducibility from bakeoff_summary.json
    report_path = BAKEOFF_DIR / "bakeoff_report.md"
    assert report_path.is_file()
    reproduced_md = render_bakeoff_markdown(summary)
    assert report_path.read_text(encoding="utf-8") == reproduced_md
