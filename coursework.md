---
layout: default
title: Coursework
permalink: /coursework.html
---

# Coursework and Project Development

This page documents the development of scientific
programming skills throughout EEE213 and provides
access to earlier assignments.

The previous coursework is kept separate from the
final project so that results from different
datasets and evaluation protocols are not confused.

## Course foundations

| Course stage | Topic | Application in the final project |
|---|---|---|
| Weeks 1-3 | Python, functions and files | Reproducible scripts and CSV processing |
| Weeks 4-5 | NumPy and Matplotlib | Numerical arrays and scientific figures |
| Weeks 6-7 | Numerical methods | Euler and Runge-Kutta circuit analysis |
| Week 9 | Learning from real data | Initial Random Forest regression |
| Week 10 | Validation and evaluation | Cross-validation and hyperparameter selection |
| Week 11 | Numerical project | RC circuit verification |
| Weeks 12-13 | Model development | EV regression and diagnostics |
| Weeks 14-15 | Scientific communication | Project website and defence preparation |

This table describes how the course topics are
integrated into the project. It is not a claim
that every week has a separately archived assignment.

## Week 9 — Introduction to Machine Learning

### Power-plant regression

The earlier machine learning assignment investigated
combined-cycle power plant output prediction using
Random Forest Regression.

The original dataset and implementation are preserved
for reference.

- [Week 9 Python script](lab/w09.py)
- [Random Forest implementation](lab/random_forest.py)
- [Original power-plant dataset](ccpp.csv)
- [Random Forest presentation](random-forest-presentation.pptx)

## Week 10 — Generalisation, Validation and Evaluation

### Random Forest hyperparameter optimization

The Week 10 assignment extended the earlier
power-plant experiment through cross-validation
and hyperparameter selection.

- [Week 10 Python script](lab/w10_random_forest.py)
- [Recorded Week 10 output](lab/w10_output.txt)
- [Week 10 presentation](w10-random-forest-presentation.pptx)
- [Archived data and model page](archive/week11/data-model.html)

## Week 11 — Numerical Engineering Problem

The numerical assignment investigated capacitor
charging using Euler and Runge-Kutta methods.

- [Original RC implementation](lab/rc_charging.py)
- [Archived numerical study](archive/week11/numerical-problem.html)
- [Original numerical output](archive/week11/numerical_output.txt)
- [Updated final numerical study](numerical.html)

## Weeks 12-15 — Final Term Project

The final machine learning project uses a new
electric vehicle dataset rather than the earlier
power-plant dataset.

The project integrates model comparison,
group-aware validation, numerical verification,
diagnostic analysis and scientific reporting.

- [Final numerical project](numerical.html)
- [Final machine learning project](model.html)
- [Dataset documentation](data/README.html)
- [Code and reproducibility](code.html)
- [Presentations](presentation.html)

## Previous project website

A snapshot of the earlier project website and
repository files is preserved in the archive.

[Open the archived project website](archive/week11/index.html).

[Browse the archived repository files on GitHub](https://github.com/cerenucler/eee213-project/tree/main/archive/week11).

[Return to the current homepage](index.html).
