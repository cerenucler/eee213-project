---
layout: default
permalink: /model.html
title: Machine Learning
---

# Electric Vehicle Energy Efficiency Prediction

[Follow-up study on 22,522 vehicle records — fuel consumption prediction](fuel-consumption.html)

## 1. Research question

How accurately can the energy efficiency of
previously unseen electric vehicle make-model
groups be predicted from their published
technical specifications?

This is a supervised regression problem with
energy efficiency in km/kWh as the target.

## 2. Dataset and data card

The EV Energy Efficiency Dataset was obtained
from Kaggle and originates from published
Natural Resources Canada vehicle data.

| Dataset property | Value |
|---|---:|
| Records | 1197 |
| Columns | 7 |
| Model years | 2012-2026 |
| Cleaned manufacturer labels | 35 |
| Vehicle classes | 12 |
| Make-model groups | 582 |
| Missing values | 0 |
| Duplicate rows after cleaning | 0 |

The Kaggle version is labelled CC BY 4.0.
The government source is credited under its
own open government licence.

[Full data card, source and licence](data/README.html)

## 3. Exploratory data analysis

Categorical whitespace corrections affected
14 Make values and 11 Model values.

No observations were deleted.

Target distributions and correlations were
examined using the training partition.

| Training variable | Mean | Standard deviation | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Motor power (kW) | 337.2069 | 151.7822 | 35 | 930 |
| Recharge time (h) | 10.5020 | 2.7026 | 3 | 18.6 |
| Energy efficiency (km/kWh) | 4.4959 | 0.8596 | 2.2422 | 6.9444 |

![Energy efficiency distribution](figures/ev_efficiency_distribution.png)

**Figure 1.** Distribution of the 952 training
records. Mean energy efficiency is 4.4959 km/kWh
with a standard deviation of 0.8596 km/kWh.
Extreme efficiency values are less represented.
Source: code/data_audit.py.

![Motor power and efficiency](figures/ev_motor_efficiency.png)

**Figure 2.** Motor power and energy efficiency
show a negative Pearson correlation of -0.464565.
Substantial variability exists at similar
motor powers. Source: code/data_audit.py.

### EDA decisions

| Finding | Decision |
|---|---|
| No missing values | No imputation required |
| Categorical whitespace | Strip surrounding spaces |
| No duplicate rows | Retain all records |
| Different numerical scales | Scale Linear Regression and KNN inputs |
| Categorical predictors | Apply One-Hot Encoding |
| Repeated make-model groups | Use group-aware splitting |
| Target variability | Compare linear and nonlinear models |

### Training Pearson correlations

| Feature | Correlation with target |
|---|---:|
| Recharge time | -0.497896 |
| Motor power | -0.464565 |
| Model year | -0.304485 |

These associations do not establish causality.

## 4. Features and evaluation protocol

Predictive features:

- Model year
- Motor power (kW)
- Recharge time (h)
- Make
- Vehicle class

Target: Energy Efficiency (km/kWh).

Model names are used for grouping and are
excluded from predictive features.

### Data splitting

| Partition | Records | Vehicle groups |
|---|---:|---:|
| Training | 952 | 465 |
| Held-out test | 245 | 117 |
| Shared groups | - | 0 |

GroupShuffleSplit uses random seed 42.
Normalized Make and Model labels define groups.

All model comparisons use the same five
GroupKFold validation folds within training.

Preprocessing is fitted inside each pipeline
and within each validation fold.

MAE is the primary model selection metric.
R-squared is a complementary metric.

    MAE = mean(abs(actual - predicted))

    R2 = 1 - SSE/SST

The held-out test data are not used for
hyperparameter selection.

## 5. Models and hyperparameter selection

### Dummy Regressor

The baseline predicts the mean training target.
It does not learn relationships between features.

### Linear Regression

Linear Regression estimates a linear relationship
between transformed inputs and the target.

Numerical features are standardized and
categorical features are One-Hot Encoded.

Fixed model settings are evaluated using
cross-validation.

### Random Forest Regression - Assigned Method 8

Random Forest combines predictions from
decision trees using bootstrap sampling
and random feature selection.

Categorical inputs are One-Hot Encoded.
Numerical scaling is not required.

Initial hyperparameter grid:

| Parameter | Values |
|---|---|
| n_estimators | 100, 200, 400 |
| max_depth | 8, 16, None |
| max_features | 0.5, 1.0 |
| min_samples_leaf | 1, 3 |

The extended search additionally evaluates
400 and 800 trees, depths of 16 and None,
feature fractions of 0.25, 0.5 and 0.75,
and min_samples_leaf = 1.

The extended search evaluates 48 grid entries,
including overlapping configurations.

Selected settings:

| Parameter | Value |
|---|---:|
| n_estimators | 400 |
| max_depth | 16 |
| max_features | 0.5 |
| min_samples_leaf | 1 |
| random_state | 42 |

A minimum leaf size of 1 is the natural
lower bound of this parameter.

### K-Nearest Neighbors Regression

KNN predicts the target from neighbouring
training observations.

Numerical features are standardized.
Categorical inputs are One-Hot Encoded.

The combined search evaluates neighbour counts
of 1, 2, 3, 4, 5, 9, 15 and 25, uniform or
distance weights, and Manhattan or Euclidean
distance.

The extended grid contains 32 candidates.

Selected settings: k=3, uniform weighting,
Manhattan distance (p=1).

### Search refinement

Extended searches did not improve the best
validation MAE of either tuned model.

All model settings were locked before
the final test evaluation.

## 6. Model results

All MAE and standard deviation values
are reported in km/kWh.

| Model | Training MAE | CV MAE | CV SD | CV R2 | Test MAE | Test R2 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.1115 | 0.2603 | 0.0163 | 0.8378 | 0.2736 | 0.7819 |
| KNN | 0.1390 | 0.2768 | 0.0118 | 0.7990 | 0.3084 | 0.7040 |
| Linear Regression | 0.2806 | 0.3159 | 0.0262 | 0.7710 | 0.3421 | 0.7058 |
| Dummy | 0.7115 | 0.7125 | 0.0631 | -0.0073 | 0.6892 | -0.0622 |

Training MAE is measured after refitting
on the full training partition.

CV SD is the sample standard deviation
across the validation folds.

Random Forest was selected by its lowest
mean validation MAE before test evaluation.

Its test MAE is 60.3026% lower than the
Dummy baseline.

The small validation difference between
Random Forest and KNN does not establish
definitive statistical superiority.

![Model comparison](figures/ev_model_comparison.png)

**Figure 3.** Random Forest achieves the
lowest validation MAE of 0.2603 km/kWh
and test MAE of 0.2736 km/kWh.

Validation error bars show the sample
standard deviation across the five folds.
Source: code/final_evaluation.py.

## 7. Learning curve

Training subsets are constructed using
complete vehicle groups within each
training fold.

| Mean training records | Training MAE | Validation MAE |
|---:|---:|---:|
| 155.2 | 0.0832 | 0.3831 |
| 303.2 | 0.0896 | 0.3305 |
| 462.8 | 0.0933 | 0.3009 |
| 613.6 | 0.1004 | 0.2804 |
| 761.6 | 0.1046 | 0.2603 |

![Learning curve](figures/ev_learning_curve.png)

**Figure 4.** Validation MAE decreases by
32.07% as training size increases.
The remaining train-validation gap is
0.1556 km/kWh. Shaded areas represent
one sample standard deviation across folds.
Source: code/diagnostics.py.

The decreasing validation error suggests
that additional diverse training data may help.

The persistent gap indicates a high-variance
component and possible overfitting.

## 8. Residual analysis

Residual = actual efficiency - predicted efficiency.

Negative residuals indicate overprediction.

| Statistic | Result |
|---|---:|
| Mean residual (km/kWh) | -0.0596 |
| Residual SD (km/kWh) | 0.3815 |
| Residual MAE (km/kWh) | 0.2736 |
| Maximum absolute residual (km/kWh) | 1.4454 |
| Residual-power correlation | 0.1284 |
| Underpredictions | 112 |
| Overpredictions | 133 |

Power bands are defined using training
quartiles of 225 and 418 kW.

| Power band | Test records | Mean residual (km/kWh) | MAE (km/kWh) |
|---|---:|---:|---:|
| Low | 53 | -0.0709 | 0.3056 |
| Medium | 110 | -0.0664 | 0.2376 |
| High | 82 | -0.0433 | 0.3012 |

Low: power at or below 225 kW.
Medium: above 225 and at or below 418 kW.
High: above 418 kW.

![Test residuals](figures/ev_residuals.png)

**Figure 5.** Test residuals show slight
overall overprediction. Medium-power vehicles
have the lowest MAE of 0.2376 km/kWh,
compared with 0.3056 and 0.3012 km/kWh
for the low- and high-power groups.
Source: code/diagnostics.py.

## 9. Permutation importance

Feature importance is measured by the increase
in validation MAE after shuffling each
original predictor.

Locked model settings are used in each
validation fold with 20 permutation repeats.

| Feature | MAE increase (km/kWh) | Fold SD (km/kWh) |
|---|---:|---:|
| Motor power | 0.2814 | 0.0293 |
| Make | 0.2162 | 0.0194 |
| Vehicle class | 0.1472 | 0.0124 |
| Recharge time | 0.0512 | 0.0187 |
| Model year | 0.0210 | 0.0057 |

![Permutation importance](figures/ev_permutation_importance.png)

**Figure 6.** Motor power is the most important
predictive feature. Shuffling it increases
validation MAE by 0.2814 km/kWh.

Error bars represent the sample standard
deviation across validation folds.
Source: code/diagnostics.py.

Feature importance measures predictive
dependence, not physical causality.

Correlated predictors can influence
importance estimates.

## 10. Numerical verification

Linear Regression predictions were independently
recomputed using fitted coefficients,
transformed features and the intercept.

The maximum validation prediction difference
was 8.882e-16 km/kWh in each fold.

All validation predictions were finite.
The independent calculations agreed with
the model predictions.

The test prediction check also passed.

Runtime warnings occurred during matrix
multiplication in the local software environment.
Their exact cause was not established, but
the independent prediction checks passed.

## 11. Claim, evidence and limitations

**Claim:** Random Forest improves electric
vehicle efficiency prediction relative to
the mean-target baseline.

**Evidence:** Its held-out test MAE is
0.2736 km/kWh compared with 0.6892 km/kWh
for Dummy, with test R-squared of 0.7819.

**Limitations:** The dataset contains published
ratings rather than real-world driving measurements.

Related vehicle variants may share information
despite exact make-model grouping.

The learning curve indicates remaining variance.

The model should not be interpreted as a
real-world range guarantee or a causal model.

## 12. Reproduction

Run from the repository root:

    python code/data_audit.py
    python code/model.py
    python code/verify_linear.py
    python code/final_evaluation.py
    python code/diagnostics.py

Final evaluation uses the selected parameters.
Diagnostics reuse the saved test predictions.

- [Dataset documentation](data/README.html)
- [Model source](code/model.py)
- [Final model results](results/final_results.csv)
- [Diagnostic output](results/diagnostics_output.txt)
- [Code and references](code.html)
- [Home](index.html)
