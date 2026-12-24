"""
KNN case study -- Diabetes prediction  (Data Science assignment 4, Module 21)
=============================================================================

Pipeline: load data -> scale features -> train/test split -> K-Nearest
Neighbors -> evaluate (accuracy, confusion matrix, classification report).

Runs on a synthetic Pima-style dataset (see _synthetic.py). To use the real
Kaggle "Pima Indians Diabetes" CSV, replace `diabetes()` with
`pd.read_csv("diabetes.csv")`.

Run:  python data-science/case_studies/knn_diabetes.py
"""

from __future__ import annotations

import os
import sys

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _synthetic import diabetes  # noqa: E402


def train_and_eval(k: int = 5, seed: int = 42):
    df = diabetes(seed=seed)
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    # KNN uses distances, so features must be on the same scale.
    X_scaled = StandardScaler().fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return y_te, preds, accuracy_score(y_te, preds)


def main() -> None:
    y_te, preds, acc = train_and_eval()
    print(f"KNN (k=5) accuracy: {acc:.3f}")
    print("\nConfusion matrix:\n", confusion_matrix(y_te, preds))
    print("\nClassification report:\n", classification_report(y_te, preds))
    print("Analysis: KNN classifies a patient by the majority label of the 5 "
          "most similar patients. Scaling matters because Glucose and Insulin "
          "have much larger ranges than BMI or Pedigree.")


if __name__ == "__main__":
    main()
