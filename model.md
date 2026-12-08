---
title: Data and Model
---

# Data and Model — Random Forest Regression

## 1. Dataset

Combined Cycle Power Plant (CCPP).

Source: UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5002N

Licence: CC BY 4.0.

The dataset contains 9,568 observations.

| Feature | Description | Unit |
|---|---|---|
| AT | Ambient temperature | °C |
| V | Exhaust vacuum | cm Hg |
| AP | Ambient pressure | mbar |
| RH | Relative humidity | % |
| PE | Electrical power output (target) | MW |

[Dataset documentation](data/README.md)

[Dataset file](ccpp.csv)

## 2. Data Split

- Training set: first 7,654 rows.
- Test set: last 1,914 rows.
- Original row order and duplicate rows are retained.
- No feature scaling is applied.

## 3. Machine Learning Method

Method No. 8: Random Forest Regression.

Week 10 uses five-fold cross-validation on the
training set only, with random_state = 42.

Selected hyperparameters:

- n_estimators = 200
- max_features = 2
- max_depth = None

## 4. Week 10 Results

| Evaluation | MAE (MW) |
|---|---:|
| Baseline test | 14.7232 |
| Training | 0.8446 |
| Cross-validation | 2.3719 |
| Cross-validation standard deviation | 0.0417 |
| Test | 2.2777 |

## 5. Interpretation

Random Forest Regression improves prediction
accuracy compared with the constant baseline.
The training error is lower than the test error,
indicating some overfitting.

## 6. Reproducibility

[Week 10 Python script](lab/w10_random_forest.py)

[Week 10 console output](lab/w10_output.txt)

Run from the repository root:

    python lab/w10_random_forest.py

[Previous detailed model page](data-model.html)

[Back to Home](index.html)
