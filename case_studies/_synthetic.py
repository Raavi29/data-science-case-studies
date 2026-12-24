"""
Synthetic dataset generators for the case studies.

The Tutedude briefs point to Kaggle datasets (Pima diabetes, Titanic, a sales
dataset, Heart Disease UCI). So the repo runs end-to-end without a download,
each case study builds a *synthetic* dataset with the same shape and column
names, using a fixed seed so results are reproducible.

To use the REAL data instead: download the Kaggle CSV, then replace the
`load_*` call in the case study with `pandas.read_csv("your_file.csv")`. The
rest of the pipeline (preprocess -> split -> train -> evaluate) is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def diabetes(n: int = 768, seed: int = 42) -> pd.DataFrame:
    """Pima-style diabetes data: 8 numeric features + Outcome (0/1)."""
    rng = np.random.default_rng(seed)
    pregnancies = rng.integers(0, 15, n)
    glucose = rng.normal(120, 30, n).clip(40, 200)
    blood_pressure = rng.normal(70, 12, n).clip(40, 120)
    skin = rng.normal(20, 10, n).clip(0, 60)
    insulin = rng.normal(80, 50, n).clip(0, 400)
    bmi = rng.normal(32, 7, n).clip(15, 60)
    pedigree = rng.normal(0.5, 0.3, n).clip(0.05, 2.5)
    age = rng.integers(21, 70, n)
    # Outcome is driven mostly by glucose, BMI and age (plus a little noise).
    # The noise is kept small so the signal is learnable (real Pima KNN ~0.75).
    score = 0.04 * glucose + 0.06 * bmi + 0.05 * age + rng.normal(0, 1.0, n)
    outcome = (score > np.median(score)).astype(int)
    return pd.DataFrame({
        "Pregnancies": pregnancies, "Glucose": glucose,
        "BloodPressure": blood_pressure, "SkinThickness": skin,
        "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree, "Age": age, "Outcome": outcome,
    })


def titanic(n: int = 891, seed: int = 42) -> pd.DataFrame:
    """Titanic-style data: Pclass, Sex, Age, Fare, Embarked -> Survived."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    age = rng.normal(29, 14, n).clip(0.5, 80)
    fare = (90 / pclass) + rng.normal(0, 10, n)
    fare = fare.clip(5, 300)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])
    # Women and higher classes survive more often.
    p_survive = (
        0.15
        + 0.45 * (sex == "female")
        + 0.15 * (pclass == 1)
        + 0.05 * (pclass == 2)
    ).clip(0.02, 0.95)
    survived = (rng.random(n) < p_survive).astype(int)
    df = pd.DataFrame({
        "Pclass": pclass, "Sex": sex, "Age": age,
        "Fare": fare, "Embarked": embarked, "Survived": survived,
    })
    # Add some missing ages, like the real dataset, to practise imputation.
    miss = rng.random(n) < 0.15
    df.loc[miss, "Age"] = np.nan
    return df


def heart(n: int = 303, seed: int = 42) -> pd.DataFrame:
    """Heart-disease-style data: a few numeric + categorical features -> target."""
    rng = np.random.default_rng(seed)
    age = rng.integers(29, 78, n)
    sex = rng.integers(0, 2, n)
    cp = rng.integers(0, 4, n)                 # chest pain type
    trestbps = rng.normal(131, 17, n).clip(90, 200)   # resting BP
    chol = rng.normal(246, 52, n).clip(120, 560)      # cholesterol
    thalach = rng.normal(149, 23, n).clip(70, 210)    # max heart rate
    exang = rng.integers(0, 2, n)              # exercise-induced angina
    score = (0.03 * age + 0.4 * cp + 0.02 * chol - 0.03 * thalach
             + 0.6 * exang + rng.normal(0, 1.5, n))
    target = (score > np.median(score)).astype(int)
    return pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "thalach": thalach, "exang": exang, "target": target,
    })


def sales(days: int = 730, seed: int = 42) -> pd.DataFrame:
    """Daily sales with an upward trend + weekly and yearly seasonality."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    t = np.arange(days)
    trend = 100 + 0.2 * t
    weekly = 20 * np.sin(2 * np.pi * t / 7)
    yearly = 40 * np.sin(2 * np.pi * t / 365)
    noise = rng.normal(0, 10, days)
    sales_values = (trend + weekly + yearly + noise).clip(0, None)
    return pd.DataFrame({"date": dates, "sales": sales_values})
