"""Smoke tests for the case studies: each pipeline runs and beats chance."""

import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "case_studies"))

import knn_diabetes            # noqa: E402
import naive_bayes_titanic     # noqa: E402
import sales_forecasting       # noqa: E402
import cardiac_diagnostics     # noqa: E402


def test_knn_beats_chance():
    _, _, acc = knn_diabetes.train_and_eval()
    assert acc > 0.6


def test_naive_bayes_beats_chance():
    _, _, acc = naive_bayes_titanic.train_and_eval()
    assert acc > 0.6


def test_sales_forecast_fits_reasonably():
    rmse, mae, r2 = sales_forecasting.train_and_eval()
    assert r2 > 0.3        # the linear trend + calendar features explain a lot
    assert rmse > 0


def test_cardiac_models_beat_chance():
    results = cardiac_diagnostics.train_and_eval()
    assert results["LogisticRegression"]["accuracy"] > 0.6
    assert results["RandomForest"]["accuracy"] > 0.6
