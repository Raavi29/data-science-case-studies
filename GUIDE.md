# Data Science — study guide

Seven assignments. The first three teach the core Python data tools; the next
builds probability intuition through simulation; the last four are end-to-end
machine-learning case studies.

## Setup
```
pip install -r data-science/requirements.txt
```
Everything runs offline. The case studies use **synthetic datasets** (in
`case_studies/_synthetic.py`) that match the shape of the real Kaggle datasets,
so the pipelines run without a download. Each file says how to swap in the real
CSV — the pipeline around it doesn't change.

## Run / test
```
python data-science/numpy_basics.py
python data-science/pandas_basics.py
python data-science/matplotlib_basics.py      # writes PNGs to outputs/
python data-science/probability_simulations.py
python data-science/case_studies/knn_diabetes.py
# ... and the other case studies
pytest data-science/tests                      # 12 tests, all pass
```

## The assignments

| # | File | What it teaches | Checked |
|---|------|-----------------|---------|
| 1 | `ems.py` | Dictionaries, menu loop, validation (Employee Management System) | tested + smoke-run |
| 2a | `numpy_basics.py` | Arrays, stats, boolean indexing, transpose, dot product, reshape/slice | run |
| 2b | `pandas_basics.py` | DataFrames, describe, filter, groupby, sort, save CSV | run |
| 2c | `matplotlib_basics.py` | Line, bar, pie, histogram (saved as PNGs) | run |
| 3 | `probability_simulations.py` | Monte-Carlo: coins, dice, Bayes, discrete RV, exponential, CLT | tested + run |
| 4 | `case_studies/knn_diabetes.py` | KNN classification, feature scaling | tested (acc ≈ 0.77) |
| 5 | `case_studies/naive_bayes_titanic.py` | Imputation, encoding, Gaussian NB | tested (acc ≈ 0.75) |
| 6 | `case_studies/sales_forecasting.py` | Time features, Fourier seasonality, linear regression | tested (R² ≈ 0.81) |
| 7 | `case_studies/cardiac_diagnostics.py` | Logistic Regression vs Random Forest | tested (acc ≈ 0.70) |

## Two ideas worth really understanding

**Scaling for distance-based models.** KNN measures distance between points. If
one feature ranges 0–200 (Glucose) and another 15–60 (BMI), the big one
dominates the distance. `StandardScaler` puts every feature on the same footing.

**Cyclical features for seasonality.** For the sales model, the month number
1–12 is misleading to a linear model because December (12) and January (1) look
far apart but are one day apart in time. Encoding the cycle as sine/cosine
(Fourier terms) fixes that and is why the R² jumps from negative to ~0.81. This
is the single most useful trick in the whole course — compare the two feature
sets in `sales_forecasting.py` to see it.

## On the submission format
Tutedude asks for `.ipynb` notebooks / Colab links. These are `.py` scripts so
they can be tested and version-controlled, but each maps 1:1 to a notebook:
paste a script's blocks into cells, add a markdown cell explaining each step in
your own words, and run. I did **not** submit anything or create Colab links in
your name.
