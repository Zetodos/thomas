# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 2D reranker ablation and CV-regularized calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from zetodos_thomas.experiments.rerank.calibrate import (
    CalibratedWeightsBundle,
    ChunkCandidatePool,
    PairwiseModelBundle,
    PooledCandidate,
    UnitPrecomp,
    build_passage_grouped_folds,
    compute_selection_objective,
    derive_candidate_features,
    extract_coptic_negation_events_fixed,
    fit_model1_cv,
    fit_model2_cv,
    fit_model3_cv,
    fit_pairwise_bradley_terry,
    is_false_horner_anegopt,
    merge_chunk_pools,
    score_frozen_v5,
    score_linear_model,
    score_pairwise_model,
)
from zetodos_thomas.neural.decoder_v2 import RerankWeights
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit


def _sample_raw_features(**overrides: float) -> dict[str, float]:
    base: dict[str, float] = {
        "fwd_raw": -12.0,
        "fwd_n": -12.0 / (20.0**0.95),
        "rev_n": -1.25,
        "lm_n": -4.40,
        "loan_bonus": 0.5,
        "cov_bonus": 0.0,
        "bip_bonus": 0.8,
        "attn_cov": -0.05,
        "under_pen": 0.0,
        "agree_pen": 0.6,
        "bare_copy_pen": 2.95,
        "adj_rep_pen": 0.8,
        "phrase_rep_pen": 0.0,
        "neg_pen": 1.35,
        "unaccented_copy_pen": 0.0,
        "single_glyph_pen": 0.0,
        "adj_same_lem_pen": 0.0,
        "homograph_pen": 0.0,
        "unk_pen": 0.8,
        "bpe_len": 20.0,
        "word_count": 10.0,
        "content_count": 10.0,
        "coptic_content_count": 8.0,
        "coptic_neg_count": 1.0,
        "greek_neg_count": 0.0,
        "strict_polarity": 0.0,
    }
    base.update(overrides)
    return base


def _make_synthetic_precomp(n_units: int = 10) -> list[UnitPrecomp]:
    """Build deterministic synthetic NT-like candidate pools with clean ground truth."""
    rng = np.random.default_rng(42)
    # 2 books x 5 verses each
    uids = [f"luke.6.{20 + i}" for i in range(n_units // 2)] + [
        f"john.3.{1 + i}" for i in range(n_units - n_units // 2)
    ]
    precomp: list[UnitPrecomp] = []
    for u_i, uid in enumerate(uids):
        cands: list[PooledCandidate] = []
        n_c = 6
        cl_ord_m = np.zeros(n_c, dtype=np.int64)
        cl_bag_m = np.zeros(n_c, dtype=np.int64)
        cl_pred = np.zeros(n_c, dtype=np.int64)
        surf_ord_m = np.zeros(n_c, dtype=np.int64)
        surf_pred = np.zeros(n_c, dtype=np.int64)
        chrf_cnt = np.zeros((n_c, 8, 3), dtype=np.int64)
        u_qual = np.zeros(n_c, dtype=np.float64)
        u_lem = np.zeros(n_c, dtype=np.float64)
        u_surf = np.zeros(n_c, dtype=np.float64)
        u_chrf = np.zeros(n_c, dtype=np.float64)

        for ci in range(n_c):
            # Quality rises smoothly with fwd_n and lm_n, falls with over_len & agree
            quality_latent = (ci + 1) / n_c
            bpe_len = 22.0 - 2.0 * quality_latent
            fwd_n = -0.9 + 0.4 * quality_latent + float(rng.normal(0.0, 0.03))
            fwd_raw = fwd_n * (bpe_len**0.95)
            lm_n = -4.9 + 0.7 * quality_latent + float(rng.normal(0.0, 0.04))
            rev_n = -1.6 + 0.25 * quality_latent + float(rng.normal(0.0, 0.05))
            agree_pen = 0.0 if ci >= 3 else 0.8
            content_cnt = 8.0 + (3.0 if ci < 2 else 0.0)
            raw = _sample_raw_features(
                fwd_raw=fwd_raw,
                fwd_n=fwd_n,
                lm_n=lm_n,
                rev_n=rev_n,
                bpe_len=bpe_len,
                word_count=12.0,
                content_count=content_cnt,
                coptic_content_count=8.0,
                agree_pen=agree_pen,
                bare_copy_pen=0.0,
                adj_rep_pen=0.0,
                neg_pen=0.0,
                unk_pen=0.0,
                coptic_neg_count=0.0,
                greek_neg_count=0.0,
            )
            der = derive_candidate_features(raw, coptic_neg_count_fixed=0)
            cands.append(
                PooledCandidate(
                    text=f"cand_{u_i}_{ci}",
                    source_generators=["v5_beam"],
                    stage="pass1",
                    raw_total_score=fwd_n,
                    raw_features=raw,
                    derived_features=der,
                )
            )
            m_lem = 3 + ci
            cl_ord_m[ci] = m_lem
            cl_bag_m[ci] = m_lem
            cl_pred[ci] = 10
            surf_ord_m[ci] = 4 + ci
            surf_pred[ci] = 12
            chrf_cnt[ci, :, 0] = 20 + 5 * ci
            chrf_cnt[ci, :, 1] = 60
            chrf_cnt[ci, :, 2] = 60
            lf1 = 2.0 * m_lem / (10 + 10)
            sf1 = 2.0 * (4 + ci) / (12 + 12)
            ch = (20 + 5 * ci) / 60.0
            u_lem[ci] = lf1
            u_surf[ci] = sf1
            u_chrf[ci] = ch
            u_qual[ci] = compute_selection_objective(lf1, sf1, ch)

        pool = ChunkCandidatePool(
            unit_id=uid,
            chunk_idx=0,
            coptic_seqs=[0, 1, 2],
            coptic_text="test",
            selected_text=cands[0].text,
            candidates=cands,
        )
        precomp.append(
            UnitPrecomp(
                unit_id=uid,
                pool=pool,
                cl_ord_matched=cl_ord_m,
                cl_bag_matched=cl_bag_m,
                cl_pred=cl_pred,
                cl_gold=10,
                surf_ord_matched=surf_ord_m,
                surf_pred=surf_pred,
                surf_gold=12,
                chrf_counts=chrf_cnt,
                unit_quality=u_qual,
                unit_ord_lem_f1=u_lem,
                unit_ord_surf_f1=u_surf,
                unit_chrf=u_chrf,
            )
        )
    return precomp


# ---------------------------------------------------------------------------
# 1. Passage-Grouped 5-Fold CV Disjointness & Contiguity
# ---------------------------------------------------------------------------


def test_passage_grouped_folds_nt_dev_disjoint_and_contiguous() -> None:
    nt_dev_ids = [f"luke.6.{v}" for v in range(20, 50)] + [
        f"john.3.{v}" for v in range(1, 22)
    ]
    assert len(nt_dev_ids) == 51
    folds = build_passage_grouped_folds(nt_dev_ids, n_folds=5)
    assert len(folds) == 5

    # Exact disjoint partition covering all 51 verses
    all_val: list[str] = []
    for fold in folds:
        tr = set(fold.train_unit_ids)
        va = set(fold.val_unit_ids)
        assert tr.isdisjoint(va)
        assert tr | va == set(nt_dev_ids)
        all_val.extend(fold.val_unit_ids)

        # Single Gospel book/chapter per fold (never mixes Luke 6 and John 3)
        bcs = {tuple(u.split(".")[:2]) for u in fold.val_unit_ids}
        assert len(bcs) == 1

        # Strictly contiguous verse range inside each fold
        verses = [int(u.split(".")[2]) for u in fold.val_unit_ids]
        assert verses == list(range(min(verses), max(verses) + 1))

    assert len(all_val) == len(set(all_val)) == 51
    assert set(all_val) == set(nt_dev_ids)
    # Balanced 3 Luke folds (10, 10, 10) + 2 John folds (10, 11)
    assert [len(f.val_unit_ids) for f in folds] == [10, 10, 10, 10, 11]


def test_passage_grouped_folds_many_chapters_keeps_passages_intact() -> None:
    uids = (
        [f"matthew.5.{v}" for v in range(1, 5)]
        + [f"matthew.10.{v}" for v in range(26, 32)]
        + [f"matthew.13.{v}" for v in range(1, 7)]
        + [f"mark.4.{v}" for v in range(1, 5)]
        + [f"luke.8.{v}" for v in range(4, 10)]
        + [f"luke.12.{v}" for v in range(2, 5)]
    )
    folds = build_passage_grouped_folds(uids, n_folds=5)
    assert len(folds) == 5

    # Each book.chapter appears in strictly ONE validation fold
    bc_to_folds: dict[str, set[int]] = {}
    for f in folds:
        for u in f.val_unit_ids:
            bc = ".".join(u.split(".")[:2])
            bc_to_folds.setdefault(bc, set()).add(f.fold_idx)
    assert all(len(fs) == 1 for fs in bc_to_folds.values())


# ---------------------------------------------------------------------------
# 2. Feature Scale Normalization, Length Calibration, and Length-Alpha
# ---------------------------------------------------------------------------


def test_derive_candidate_features_scale_normalization_and_length() -> None:
    raw = _sample_raw_features(
        fwd_raw=-15.0,
        fwd_n=-15.0 / (25.0**0.95),
        lm_n=-4.2,
        bpe_len=25.0,
        word_count=10.0,
        content_count=14.0,
        coptic_content_count=10.0,
        agree_pen=1.2,
        adj_rep_pen=0.8,
        phrase_rep_pen=0.9,
        unk_pen=0.8,
        neg_pen=1.35,
        unaccented_copy_pen=1.5,
        single_glyph_pen=1.5,
        homograph_pen=2.0,
        bare_copy_pen=0.8 + 0.9 + 0.8 + 1.35 + 1.5 + 1.5 + 2.0,
        coptic_neg_count=1.0,
        greek_neg_count=0.0,
    )
    d10 = derive_candidate_features(raw, coptic_neg_count_fixed=1)

    # All count penalties normalized by max(word_count, 1)
    assert math.isclose(d10["agree_rate"], 0.12, rel_tol=1e-6)
    assert math.isclose(d10["adj_rep_rate"], 0.08, rel_tol=1e-6)
    assert math.isclose(d10["phrase_rep_rate"], 0.09, rel_tol=1e-6)
    assert math.isclose(d10["unk_rate"], 0.08, rel_tol=1e-6)
    assert math.isclose(d10["neg_rate"], 0.135, rel_tol=1e-6)
    assert math.isclose(d10["unaccented_copy_rate"], 0.15, rel_tol=1e-6)
    assert math.isclose(d10["single_glyph_rate"], 0.15, rel_tol=1e-6)
    assert math.isclose(d10["homograph_rate"], 0.20, rel_tol=1e-6)

    # Doubling word_count halves every per-word rate
    d20 = derive_candidate_features(
        {**raw, "word_count": 20.0}, coptic_neg_count_fixed=1
    )
    assert math.isclose(d20["agree_rate"], d10["agree_rate"] / 2.0, rel_tol=1e-6)
    assert math.isclose(
        d20["fixed_pen_rate"], d10["fixed_pen_rate"] / 2.0, rel_tol=1e-6
    )

    # Zero word_count safely clamps denominator to 1
    d0 = derive_candidate_features({**raw, "word_count": 0.0}, coptic_neg_count_fixed=1)
    assert math.isclose(d0["agree_rate"], 1.2, rel_tol=1e-6)

    # Length-calibration features (over-long: 14 / 10 = 1.40)
    assert math.isclose(d10["len_ratio"], 1.40, rel_tol=1e-6)
    assert math.isclose(d10["abs_len_dev"], 0.40, rel_tol=1e-6)
    assert math.isclose(d10["over_len_pen"], 0.25, rel_tol=1e-6)
    assert math.isclose(d10["under_len_pen"], 0.0, abs_tol=1e-9)
    assert math.isclose(d10["bpe_per_coptic"], 2.50, rel_tol=1e-6)

    # Under-long candidate (5 / 10 = 0.50)
    d_short = derive_candidate_features({**raw, "content_count": 5.0})
    assert math.isclose(d_short["over_len_pen"], 0.0, abs_tol=1e-9)
    assert math.isclose(d_short["under_len_pen"], 0.38, rel_tol=1e-6)

    # Re-normalized length-alpha variants
    assert math.isclose(d10["fwd_alpha_095"], d10["fwd_n"], rel_tol=1e-6)
    assert math.isclose(d10["fwd_alpha_060"], -15.0 / (25.0**0.60), rel_tol=1e-6)
    assert math.isclose(d10["fwd_alpha_100"], -15.0 / 25.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. Horner ⲛⲛⲉ+noun False ANEGOPT Negation Fix
# ---------------------------------------------------------------------------


def test_horner_nne_noun_false_anegopt_fix() -> None:
    # False ANEGOPT: `ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ` (Matt 10:32-33: "before the men")
    false_ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲉⲃⲟⲗ", lemma="ⲉⲃⲟⲗ", pos="ADV"),
        CopticMorpheme(seq=1, group_seq=1, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
        CopticMorpheme(seq=2, group_seq=1, norm="ⲣⲱⲙⲉ", lemma="ⲣⲱⲙⲉ", pos="N"),
    ]
    assert is_false_horner_anegopt(false_ms, 1) is True
    assert len(extract_coptic_negation_events_fixed(false_ms)) == 0

    # True ANEGOPT + PPERS + V: `ⲛⲛⲉ ⲩ ⲕⲣⲓⲛⲉ` (Luke 6:37)
    true_ppers_ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
        CopticMorpheme(seq=1, group_seq=0, norm="ⲩ", lemma="ⲛⲧⲟⲟⲩ", pos="PPERS"),
        CopticMorpheme(seq=2, group_seq=0, norm="ⲕⲣⲓⲛⲉ", lemma="ⲕⲣⲓⲛⲉ", pos="V"),
    ]
    assert is_false_horner_anegopt(true_ppers_ms, 0) is False
    assert len(extract_coptic_negation_events_fixed(true_ppers_ms)) == 1

    # True ANEGOPT + ART + N + V: `ⲛⲛⲉ ⲡ ϩⲟⲟⲩⲧ ⲣϩⲟⲟⲩⲧ` (Thomas 22)
    true_art_ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
        CopticMorpheme(seq=1, group_seq=0, norm="ⲡ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(seq=2, group_seq=0, norm="ϩⲟⲟⲩⲧ", lemma="ϩⲟⲟⲩⲧ", pos="N"),
        CopticMorpheme(seq=3, group_seq=1, norm="ⲣϩⲟⲟⲩⲧ", lemma="ⲣϩⲟⲟⲩⲧ", pos="V"),
    ]
    assert is_false_horner_anegopt(true_art_ms, 0) is False
    assert len(extract_coptic_negation_events_fixed(true_art_ms)) == 1

    # True ANEGOPT + determinerless indefinite `ⲗⲁⲁⲩ` + V: `ⲛⲛⲉ ⲗⲁⲁⲩ ϩⲉ` (Rev 3:11)
    true_indef_ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
        CopticMorpheme(seq=1, group_seq=1, norm="ⲗⲁⲁⲩ", lemma="ⲗⲁⲁⲩ", pos="N"),
        CopticMorpheme(seq=2, group_seq=2, norm="ϩⲉ", lemma="ϩⲉ", pos="V"),
    ]
    assert is_false_horner_anegopt(true_indef_ms, 0) is False
    assert len(extract_coptic_negation_events_fixed(true_indef_ms)) == 1

    # Score delta check when removing false 1.35 penalty on 0-Greek-negation candidate
    raw = _sample_raw_features(
        coptic_neg_count=1.0,
        greek_neg_count=0.0,
        neg_pen=1.35,
        bare_copy_pen=2.15,  # 1.35 neg + 0.80 adj_rep
        adj_rep_pen=0.80,
        unk_pen=0.0,
    )
    der = derive_candidate_features(raw, coptic_neg_count_fixed=0)
    assert math.isclose(der["neg_pen_fixed"], 0.0, abs_tol=1e-9)
    assert math.isclose(der["bare_copy_pen_fixed"], 0.80, rel_tol=1e-6)
    w = RerankWeights()
    s_raw = score_frozen_v5(der, w, use_fixed_neg=False)
    s_fix = score_frozen_v5(der, w, use_fixed_neg=True)
    assert math.isclose(s_fix - s_raw, 1.35, rel_tol=1e-6)


def test_score_frozen_v5_lofo_zeroing_isolated() -> None:
    der = derive_candidate_features(_sample_raw_features(), coptic_neg_count_fixed=1)
    w = RerankWeights(
        w_fwd=1.0,
        w_rev=0.65,
        w_lm=0.08,
        w_loan=1.2,
        w_bipartite_cov=1.2,
        w_attn_cov=0.15,
        w_under_len=1.2,
        w_agree=0.55,
    )
    base = score_frozen_v5(der, w)
    # Zeroing neg_pen removes ONLY neg_pen (1.35), keeping bare_copy_other_pen (1.60)
    s_no_neg = score_frozen_v5(der, w, zero_feature="neg_pen")
    assert math.isclose(s_no_neg - base, 1.35, rel_tol=1e-6)
    # Zeroing bare_copy_pen removes all 2.95
    s_no_bc = score_frozen_v5(der, w, zero_feature="bare_copy_pen")
    assert math.isclose(s_no_bc - base, 2.95, rel_tol=1e-6)
    # Zeroing w_rev removes 0.65 * (-1.25) = -0.8125
    s_no_rev = score_frozen_v5(der, w, zero_feature="w_rev")
    assert math.isclose(s_no_rev - base, 0.65 * 1.25, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. Pairwise Bradley-Terry Ranker Convergence & Regularization Monotonicity
# ---------------------------------------------------------------------------


def test_pairwise_bradley_terry_convergence_and_gradient_zero() -> None:
    rng = np.random.default_rng(123)
    n_pairs, d = 300, 5
    true_w = np.array([1.2, 0.8, -0.5, 0.3, -1.0], dtype=np.float64)
    diffs = rng.normal(0.0, 1.0, size=(n_pairs, d))
    logits = diffs @ true_w
    # Flip sign of pairs so diffs always point toward the higher-quality item
    y_pos = logits + rng.normal(0.0, 0.6, size=n_pairs) > 0
    signed_diffs = np.where(y_pos[:, None], diffs, -diffs)
    weights = rng.uniform(0.5, 1.5, size=n_pairs)
    weights /= weights.sum()

    norms: list[float] = []
    for reg_c in (0.01, 0.1, 1.0):
        theta, converged, grad_inf, iters = fit_pairwise_bradley_terry(
            signed_diffs, weights, reg_c=reg_c
        )
        assert converged is True
        assert grad_inf < 1e-9
        assert 1 <= iters <= 40
        norms.append(float(np.linalg.norm(theta)))

        # Verify analytical optimality against numerical finite-difference gradient
        def _obj(th: np.ndarray, c_val: float = reg_c) -> float:
            z = signed_diffs @ th
            return float(
                np.dot(weights, np.logaddexp(0.0, -z)) + (0.5 / c_val) * np.dot(th, th)
            )

        eps = 1e-6
        for j in range(d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = eps
            fd = (_obj(theta + ej) - _obj(theta - ej)) / (2.0 * eps)
            assert abs(fd) < 1e-7

    # Larger C (weaker L2 penalty) strictly increases L2 norm
    assert norms[0] < norms[1] < norms[2]

    # Strongest C recovers exact sign pattern of true_w
    theta_1, _, _, _ = fit_pairwise_bradley_terry(signed_diffs, weights, reg_c=1.0)
    assert np.all(np.sign(theta_1) == np.sign(true_w))


# ---------------------------------------------------------------------------
# 5. End-to-End CV Models, Pool Merging, & Deterministic Serialization
# ---------------------------------------------------------------------------


def test_cv_models_deterministic_serialization_and_roundtrip() -> None:
    pre = _make_synthetic_precomp(n_units=10)
    folds = build_passage_grouped_folds([u.unit_id for u in pre], n_folds=5)

    m1_a = fit_model1_cv(pre, folds, reg_grid=(0.0, 0.01))
    m1_b = fit_model1_cv(pre, folds, reg_grid=(0.0, 0.01))
    m2_a = fit_model2_cv(pre, folds, alpha_grid=(0.85, 0.95), reg_grid=(0.0, 0.01))
    m3_a = fit_model3_cv(pre, folds, c_grid=(0.05, 0.3), alpha_grid=(0.85, 0.95))
    m3_b = fit_model3_cv(pre, folds, c_grid=(0.05, 0.3), alpha_grid=(0.85, 0.95))

    assert m3_a.converged is True
    assert m3_a.grad_inf_norm < 1e-9
    assert m1_a.cv_metrics["ord_lem_f1"] > 0.70
    assert m3_a.cv_metrics["ord_lem_f1"] > 0.70

    # Byte-for-byte deterministic serialization
    cal_a = CalibratedWeightsBundle(cv_folds=folds, model1_v5=m1_a, model2_v5=m2_a)
    cal_b = CalibratedWeightsBundle(cv_folds=folds, model1_v5=m1_b, model2_v5=m2_a)
    json_a = cal_a.model_dump_json(indent=2)
    json_b = cal_b.model_dump_json(indent=2)
    assert json_a == json_b

    pw_a = PairwiseModelBundle(cv_folds=folds, model3_v5=m3_a)
    pw_b = PairwiseModelBundle(cv_folds=folds, model3_v5=m3_b)
    assert pw_a.model_dump_json(indent=2) == pw_b.model_dump_json(indent=2)

    # Round-trip deserialization yields identical candidate scores
    cal_rt = CalibratedWeightsBundle.model_validate_json(json_a)
    pw_rt = PairwiseModelBundle.model_validate_json(pw_a.model_dump_json(indent=2))
    sample_der = pre[0].pool.candidates[-1].derived_features
    assert math.isclose(
        score_linear_model(sample_der, m1_a.weights, len_alpha=m1_a.len_alpha),
        score_linear_model(
            sample_der,
            cal_rt.model1_v5.weights,
            len_alpha=cal_rt.model1_v5.len_alpha,
        ),
        rel_tol=1e-12,
    )
    assert math.isclose(
        score_pairwise_model(sample_der, m3_a),
        score_pairwise_model(sample_der, pw_rt.model3_v5),
        rel_tol=1e-12,
    )


def test_merge_chunk_pools_deduplicates_and_prefers_non_strict() -> None:
    u = CopticUnit(
        unit_id="matthew.10.32",
        source_id="horner",
        book="matthew",
        chapter=10,
        verse=32,
        original_text="ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ",
        normalized_text="ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ",
        morphemes=[
            CopticMorpheme(seq=0, group_seq=0, norm="ⲉⲃⲟⲗ", lemma="ⲉⲃⲟⲗ", pos="ADV"),
            CopticMorpheme(seq=1, group_seq=1, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
            CopticMorpheme(seq=2, group_seq=1, norm="ⲣⲱⲙⲉ", lemma="ⲣⲱⲙⲉ", pos="N"),
        ],
    )
    tr_v5 = ChunkTrace(
        unit_id="matthew.10.32",
        chunk_idx=0,
        coptic_seqs=[0, 1, 2],
        coptic_text="ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ",
        selected_text="ἔμπροσθεν τῶν ἀνθρώπων",
        candidates=[
            ScoredCandidate(
                text="ἔμπροσθεν τῶν ἀνθρώπων",
                source_generator="v5_beam",
                stage="pass3_pol",
                total_score=-2.0,
                features=_sample_raw_features(strict_polarity=1.0, neg_pen=1.35),
            ),
            ScoredCandidate(
                text="ἔμπροσθεν τῶν ἀνθρώπων",
                source_generator="v5_beam",
                stage="pass1",
                total_score=-1.5,
                features=_sample_raw_features(strict_polarity=0.0, neg_pen=1.35),
            ),
        ],
    )
    tr_knn = ChunkTrace(
        unit_id="matthew.10.32",
        chunk_idx=0,
        coptic_seqs=[0, 1, 2],
        coptic_text="ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ",
        selected_text="ἔμπροσθεν τῶν ἀνθρώπων",
        candidates=[
            ScoredCandidate(
                text="ἔμπροσθεν τῶν ἀνθρώπων",
                source_generator="knn_mt",
                stage="pass1",
                total_score=-1.5,
                features=_sample_raw_features(strict_polarity=0.0, neg_pen=1.35),
            ),
            ScoredCandidate(
                text="ἐνώπιον τῶν ἀνθρώπων",
                source_generator="knn_mt",
                stage="pass1",
                total_score=-1.4,
                features=_sample_raw_features(strict_polarity=0.0, neg_pen=1.35),
            ),
        ],
    )
    pools = merge_chunk_pools([[tr_v5], [tr_knn]], {"matthew.10.32": u})
    assert len(pools) == 1
    p = pools[0]
    assert p.had_false_anegopt is True
    assert p.coptic_neg_count_raw == 1
    assert p.coptic_neg_count_fixed == 0
    assert len(p.candidates) == 2
    first = p.candidates[0]
    assert first.source_generators == ["v5_beam", "knn_mt"]
    assert first.derived_features["strict_polarity"] == 0.0
    assert first.derived_features["neg_pen_fixed"] == 0.0
    assert pytest.approx(first.derived_features["neg_pen"], abs=1e-9) == 1.35
