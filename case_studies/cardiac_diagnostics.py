"""
Cardiac diagnostics case study  (Data Science assignment 7, Module 27)
======================================================================

Pipeline: load -> standardize numeric features -> train/test split ->
Logistic Regression and Random Forest -> compare with accuracy, confusion
matrix, precision, recall, F1.

Runs on a synthetic Heart-Disease-UCI-style dataset. To use the real Kaggle
"Heart Disease UCI" CSV, replace `heart()` with `pd.read_csv("heart.csv")`.

Run:  python data-science/case_studies/cardiac_diagnostics.py
"""

from __future__ import annotations

import os
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _synthetic import heart  # noqa: E402


def train_and_eval(seed: int = 42):
    df = heart(seed=seed)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_scaled = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=seed, stratify=y
    )

    results = {}
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed),
    }
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        results[name] = {
            "accuracy": accuracy_score(y_te, preds),
            "f1": f1_score(y_te, preds),
            "y_true": y_te,
            "preds": preds,
        }
    return results


def main() -> None:
    results = train_and_eval()
    for name, r in results.items():
        print(f"\n=== {name} ===")
        print(f"accuracy: {r['accuracy']:.3f}   f1: {r['f1']:.3f}")
        print("confusion matrix:\n", confusion_matrix(r["y_true"], r["preds"]))
        print(classification_report(r["y_true"], r["preds"]))
    print("Analysis: both models beat a coin-flip on this data. Logistic "
          "Regression is easier to explain to a clinician (each coefficient is "
          "a risk direction); Random Forest usually squeezes out a little more "
          "accuracy at the cost of interpretability.")


if __name__ == "__main__":
    main()
