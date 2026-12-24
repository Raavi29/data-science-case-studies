"""
Naive Bayes case study -- Titanic survival  (Data Science assignment 5, Module 22)
==================================================================================

Pipeline: load -> handle missing Age (median) -> encode Sex/Embarked ->
train/test split -> Gaussian Naive Bayes -> evaluate.

Runs on a synthetic Titanic-style dataset. To use the real Kaggle "Titanic"
train.csv, replace `titanic()` with `pd.read_csv("train.csv")` and keep the same
feature columns.

Run:  python data-science/case_studies/naive_bayes_titanic.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _synthetic import titanic  # noqa: E402


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Age"] = df["Age"].fillna(df["Age"].median())        # impute missing ages
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})      # encode
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)  # one-hot
    return df


def train_and_eval(seed: int = 42):
    df = preprocess(titanic(seed=seed))
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = GaussianNB()
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return y_te, preds, accuracy_score(y_te, preds)


def main() -> None:
    y_te, preds, acc = train_and_eval()
    print(f"Naive Bayes accuracy: {acc:.3f}")
    print("\nConfusion matrix:\n", confusion_matrix(y_te, preds))
    print("\nClassification report:\n", classification_report(y_te, preds))
    print("Analysis: Naive Bayes assumes features are independent given the "
          "class. Even though that is not strictly true, it works well here "
          "because Sex and Pclass are strong, fairly independent survival signals.")


if __name__ == "__main__":
    main()
