# Data science case studies

Four small prediction problems from start to finish, plus the NumPy, pandas, Matplotlib and probability basics they rest on.

| Case study | Method | Result on the synthetic data |
|---|---|---|
| Diabetes (`knn_diabetes.py`) | K-nearest neighbours with feature scaling | accuracy about 0.77 |
| Titanic survival (`naive_bayes_titanic.py`) | Filling gaps, encoding, Naive Bayes | accuracy about 0.75 |
| Sales forecast (`sales_forecasting.py`) | Sine and cosine features for the seasons, linear regression | R² about 0.81 |
| Heart disease (`cardiac_diagnostics.py`) | Logistic Regression against Random Forest | accuracy about 0.70 |

**The data is synthetic.** `case_studies/_synthetic.py` makes tables shaped like the public Kaggle ones, so everything runs without a download. The numbers show that the code works. They say nothing about real patients or passengers.

## Run it

```
pip install -r requirements.txt
python case_studies/sales_forecasting.py
python probability_simulations.py
python matplotlib_basics.py      # saves charts to outputs/
pytest tests                     # 12 tests
```

The top folder also has `ems.py`, a small employee records app for the terminal. The [study notes](docs/GUIDE.md) explain why scaling matters for KNN and why month numbers need the sine and cosine trick.

## About this repo

This is a worked project based on a Tutedude course, and I am still studying it. It is coursework, not original research, and nothing here was submitted to the course.
