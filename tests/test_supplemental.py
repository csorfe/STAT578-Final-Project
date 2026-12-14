"""Focused numerical checks on the supplemental evaluation paths."""

import numpy as np
import pandas as pd
import unittest

from evaluate_supplemental import (
    MASK_WEIGHTS, fit_views_ridge, garch_next_variances, scores,
)
from risk_ssl.evaluation import risk_metrics, select_ridge


def _check_vectorized_metrics_equal_primary_evaluator():
    rng = np.random.default_rng(578)
    industries = [f"Industry_{i:02d}" for i in range(30)]
    rows = pd.DataFrame({"date": np.repeat(pd.date_range("2000-01-01", periods=4), 30),
                         "industry": industries * 4, "target_log_vol": rng.normal(size=120)})
    # Include ties and a constant cross-sectional forecast on one date.
    pred = np.round(rng.normal(size=120), decimals=0)
    pred[:30] = 0
    primary, primary_dates = risk_metrics(rows, pred)
    supplemental, supplemental_dates = scores(rows, pred)
    for key in ["absolute_log_mse", "common_log_mse", "relative_log_mse", "rank_ic", "mean_log_bias"]:
        np.testing.assert_allclose(supplemental[key], primary[key], atol=1e-13, rtol=1e-13)
        if key in supplemental_dates:
            np.testing.assert_allclose(supplemental_dates[key], primary_dates[key], atol=1e-13, rtol=1e-13)


def _check_weighted_view_ridge_matches_explicit_duplicate_design():
    rng = np.random.default_rng(578)
    x = rng.normal(size=(73, 3))
    y = rng.normal(size=73)
    v = rng.normal(size=(25, 3))
    vy = rng.normal(size=25)
    def make_views(a):
        views = []
        for group in range(3):
            augmented = np.column_stack([a, np.zeros((len(a), 2))])
            if group:
                augmented[:, group-1] = 0
                augmented[:, 2+group] = 1
            views.append(augmented)
        return views
    views, val_views = make_views(x), make_views(v)
    predictor, choice = fit_views_ridge(views, y, val_views, vy)
    train = np.concatenate([views[0], views[1], views[1], views[2], views[2]])
    validation = np.concatenate([val_views[0], val_views[1], val_views[1], val_views[2], val_views[2]])
    # Five replicas per row multiply the full gram matrix and penalty by five.
    explicit, explicit_choice = select_ridge(train, np.tile(y, 5), validation, np.tile(vy, 5),
                                             [0.05, 5.0, 500.0])
    assert choice["training_mask_weights"] == list(MASK_WEIGHTS)
    np.testing.assert_allclose(choice["selected_alpha"] * 5.0, explicit_choice["selected_alpha"])
    for a in val_views:
        np.testing.assert_allclose(predictor(a), explicit.predict(a), atol=1e-12, rtol=1e-12)


def _check_garch_filter_matches_manual_causal_recurrence():
    eps = np.array([0.1, -0.2, 2.0, 1.2, 0.0])
    omega, alpha, beta, initial = 0.04, 0.1, 0.85, 0.8
    manual = []
    h = initial
    for e in eps:
        h = omega + alpha * e**2 + beta * h
        manual.append(h)
    computed = garch_next_variances(eps, omega, alpha, beta, initial)
    np.testing.assert_allclose(computed, manual)
    changed = eps.copy()
    changed[3:] += 100
    recomputed = garch_next_variances(changed, omega, alpha, beta, initial)
    np.testing.assert_allclose(recomputed[:3], computed[:3])


class SupplementalTests(unittest.TestCase):
    def test_vectorized_metrics_equal_primary_evaluator(self):
        _check_vectorized_metrics_equal_primary_evaluator()

    def test_weighted_view_ridge_matches_explicit_duplicate_design(self):
        _check_weighted_view_ridge_matches_explicit_duplicate_design()

    def test_garch_filter_matches_manual_causal_recurrence(self):
        _check_garch_filter_matches_manual_causal_recurrence()
