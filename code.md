---
layout: default
title: Code and Sources
permalink: /code.html
---

# Code, Reproducibility and Sources

## Public repository

[EEE213 Scientific Programming repository](https://github.com/cerenucler/eee213-project)

The repository contains the final project scripts,
datasets, figures, recorded results and archived
coursework.

## Fuel consumption follow-up

[Read the study](fuel-consumption.html) · [Data card, software versions and commands](https://github.com/cerenucler/eee213-project/tree/main/fuel)

The fuel study uses a separate Python 3.12 environment and the original
[Kaggle CSV](https://www.kaggle.com/datasets/ahmettyilmazz/fuel-consumption).
Its runner is `bash fuel/run.sh /absolute/path/to/Fuel_Consumption_2000-2022.csv`.
The instructions below apply to the original RC and EV studies.

## Software environment

| Software | Version |
|---|---|
| Python | 3.9.6 |
| NumPy | 2.0.2 |
| pandas | 2.3.3 |
| Matplotlib | 3.9.4 |
| scikit-learn | 1.6.1 |
| SciPy | 1.13.1 |

All installed dependency versions are recorded in
[requirements.txt](requirements.txt).

## Installation

Run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Reproduction commands

To reproduce all final project calculations with one command,
activate the Python environment and run:

    bash run_all.sh

[Complete reproduction script](run_all.sh).


Run the scripts in the following order:

```bash
python code/numerical.py
python code/data_audit.py
python code/model.py
python code/verify_linear.py
python code/final_evaluation.py
python code/diagnostics.py
```

The model selection stage must precede final test
evaluation. Final evaluation must precede diagnostics
because the residual analysis reuses saved predictions.

## Python scripts and recorded outputs

| Script | Purpose | Recorded output |
|---|---|---|
| [numerical.py](code/numerical.py) | RC solution and convergence | [Output](results/numerical_output.txt) |
| [data_audit.py](code/data_audit.py) | Data quality, EDA and baseline | [Output](results/data_audit_output.txt) |
| [model.py](code/model.py) | Model training and grid search | [Output](results/model_cv_output.txt) |
| [verify_linear.py](code/verify_linear.py) | Independent prediction verification | [Output](results/linear_verification.txt) |
| [final_evaluation.py](code/final_evaluation.py) | Locked model test evaluation | [Output](results/final_test_output.txt) |
| [diagnostics.py](code/diagnostics.py) | Learning curve, residuals and importance | [Output](results/diagnostics_output.txt) |

## Reproduction checkpoints

| Script | Expected result |
|---|---|
| numerical.py | Exact at 5 s: 9.932620530009 V |
| data_audit.py | Dummy CV MAE: 0.7125 +/- 0.0631 km/kWh |
| model.py | Random Forest CV MAE: 0.2603 +/- 0.0163 km/kWh |
| verify_linear.py | PASS: Independent predictions agree |
| final_evaluation.py | Random Forest test MAE: 0.2736 km/kWh |
| diagnostics.py | Validation MAE reduction: 32.07% |

## Randomness and evaluation

Random seed 42 is used for GroupShuffleSplit
and Random Forest Regression.

GroupKFold is used without shuffling.
Learning curve group sampling and permutation
importance use fold-dependent seeds derived
from 42.

All model selection decisions are based on
training-partition cross-validation.

The held-out test set is evaluated after model
settings are locked.

## Result files

- [Cross-validation results](results/cv_results.csv)
- [Grid search results](results/grid_search_results.csv)
- [Selected hyperparameters](results/selected_parameters.json)
- [Search refinement comparison](results/search_comparison.csv)
- [Final test results](results/final_results.csv)
- [Test predictions](results/test_predictions.csv)
- [Learning curve](results/learning_curve.csv)
- [Residual statistics](results/residual_bands.csv)
- [Permutation importance](results/permutation_importance.csv)

## Dataset documentation

- [Final EV dataset documentation](data/README.html)
- [Final EV dataset CSV](data/ev_energy_efficiency.csv)
- [Earlier power-plant dataset](ccpp.csv)
- [Archived power-plant documentation](https://github.com/cerenucler/eee213-project/blob/main/archive/week11/data/README.md)

The earlier CCPP dataset is preserved for coursework.
It is not used to train the final EV models.

## Fresh-clone verification

A fresh-clone verification was successfully completed on
24 December 2026 using Python 3.9.6 and the pinned dependencies.

All final project scripts completed successfully. The numerical
output, cross-validation results, selected parameters and final
results matched the committed files.

## References

[1] ahmeduzaki, "EV Energy Efficiency Dataset,"
Kaggle. [Online]. Available:
https://www.kaggle.com/datasets/ahmeduzaki/ev-energy-efficiency-dataset.
Accessed: Dec. 15, 2026.

[2] Natural Resources Canada, "Fuel consumption
ratings," Government of Canada, Open Government
Portal. [Online]. Available:
https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64/resource/026e45b4-eb63-451f-b34f-d9308ea3a3d9.

[3] Creative Commons, "Attribution 4.0 International."
[Online]. Available:
https://creativecommons.org/licenses/by/4.0/.

[4] Government of Canada, "Open Government
Licence - Canada." [Online]. Available:
https://open.canada.ca/en/open-government-licence-canada/.

[5] I. Akdağ, "EEE213 Scientific Programming:
Week 11 - The Project Site and the Numerical Problem,"
İzmir Kâtip Çelebi University, course handout, 2026.
[Online]. Available:
https://ders.akdag.dev/handouts/EEE213/w11.html.

[6] I. Akdağ, "EEE213 Scientific Programming:
Week 10 - Generalisation, Validation and Evaluation,"
course handout, 2026.
[Online]. Available:
https://ders.akdag.dev/handouts/EEE213/w10.html.

[7] I. Akdağ, "EEE213 Scientific Programming:
Week 14 - Writing the Results and Preparing the Defence,"
course handout, 2026.
[Online]. Available:
https://ders.akdag.dev/handouts/EEE213/w14.html.

## Additional technical documentation

- [NumPy documentation](https://numpy.org/doc/)
- [pandas documentation](https://pandas.pydata.org/docs/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [scikit-learn documentation](https://scikit-learn.org/1.6/)
- [GitHub Pages documentation](https://docs.github.com/en/pages)

## AI-use statement

ChatGPT by OpenAI was used during project development,
including dataset exploration, Python code generation,
debugging, interpretation of numerical and machine
learning results, English scientific writing and
website design. The final development session included
15 December 2026. I executed the scripts locally,
inspected the console outputs and figures, checked
data separation, and verified numerical predictions
against analytical or independently computed results.
Reported experimental values were taken from the
recorded program outputs. AI assistance is disclosed
rather than presented as unaided work. Model settings
were selected using training cross-validation before
the final test evaluation.

For the fuel consumption extension, OpenAI ChatGPT helped design the analysis,
wrote and ran the Python scripts, and prepared the figures, interpretation and
website update. A second run in the same environment reproduced all eight
CSV tables within an absolute numerical tolerance of 1e-10.
