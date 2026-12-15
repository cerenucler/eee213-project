---
layout: default
title: Dataset Documentation
permalink: /data/README.html
---

# EV Energy Efficiency Dataset

## Source and provenance

- Dataset: EV Energy Efficiency Dataset
- Distributor: Kaggle user ahmeduzaki
- Original source: Natural Resources Canada,
  Government of Canada
- Access date: 15 December 2026
- Local filename: ev_energy_efficiency.csv

Kaggle source:
https://www.kaggle.com/datasets/ahmeduzaki/ev-energy-efficiency-dataset

Original government resource:
https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64/resource/026e45b4-eb63-451f-b34f-d9308ea3a3d9

## Licence

The Kaggle dataset is labelled Creative Commons
Attribution 4.0 International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

The original government resource is subject to
the Open Government Licence - Canada.

https://open.canada.ca/en/open-government-licence-canada/

Both sources are credited. The downloaded CSV
was renamed for reproducibility. Surrounding
categorical whitespace is removed in Python.
The downloaded CSV contents are retained.

## Download

Download the CSV from the Kaggle source above.
Rename it to ev_energy_efficiency.csv and place
it in the data directory.

A copy is included in the project repository
for reproducibility.

## Data card

The dataset contains 1197 battery-electric
vehicle records covering model years 2012-2026.

Each row represents a published vehicle
specification and energy-efficiency rating,
not an individual real-world trip.

There are 7 columns, 35 cleaned manufacturer
labels, 12 vehicle classes and 582 normalized
make-model groups.

No missing values or duplicate rows were found.

## Variables

| Variable | Unit | Role |
|---|---|---|
| Model year | year | Numerical feature |
| Make | category | Categorical feature |
| Model | category | Group identifier |
| Vehicle class | category | Categorical feature |
| Motor (kW) | kW | Numerical feature |
| Recharge time (h) | h | Numerical feature |
| Energy Efficiency (km/kWh) | km/kWh | Target |

## Data preparation

Surrounding whitespace is removed from
categorical values. No records are deleted.

Normalized make-model groups are used to
prevent identical vehicle groups from
appearing in both training and test sets.

Model is excluded from predictive features.

Training records: 952.
Held-out test records: 245.
Random seed: 42.

## Limitations

The data represent published vehicle ratings
rather than individual driving measurements.

Weather, driving behaviour, battery degradation,
vehicle mass and road conditions are not
explicitly represented among the predictors.

Some vehicle classes are underrepresented.

Exact make-model grouping does not guarantee
that all closely related vehicle variants
are separated.

The original rating procedures do not represent
every real-world driving condition. Detailed
Kaggle transformation procedures are not provided.

The model is intended for comparative efficiency
estimation, not individual range guarantees
or safety-critical applications.

All descriptive statistics are calculated
directly from the downloaded CSV.

## Reproduction

Run from the repository root:

    python code/data_audit.py

Recorded output:
results/data_audit_output.txt
