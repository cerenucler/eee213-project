# Fuel consumption study

[1] ahmettyilmazz, [Fuel Consumption 2000–2022](https://www.kaggle.com/datasets/ahmettyilmazz/fuel-consumption), Kaggle, accessed Dec. 25, 2026. The Kaggle card labels the database Open Database and the contents Database Contents. This package references the original CSV and does not bundle it.

[2] Natural Resources Canada, [Fuel consumption ratings](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64), Open Government Licence – Canada. Contains information licensed under the Open Government Licence – Canada. Historical ratings can involve adjustments. These are published ratings for Canadian models, not measurements from personal trips.

Download and extract Fuel_Consumption_2000-2022.csv from [1]. Expected SHA-256 is 5b5a083707db9ce31809ec3c7fa4648cdf0afd11ea2fdc31b4f3bb4391fa889c. Keep it outside the repository. The scripts check the original bytes, so do not resave it in Excel.

## Separate environment

Run from the repository root in a disposable clone. The extension has its own environment, independent of the original EV study. Reference run used Python 3.12.16 on Linux. Adjust the CSV path if needed.

```bash
python3.12 -m venv "$HOME/eee213-fuel-env"
source "$HOME/eee213-fuel-env/bin/activate"
python -m pip install -r fuel/requirements.txt
bash fuel/run.sh "$HOME/Downloads/Fuel_Consumption_2000-2022.csv"
python fuel/check.py
```

The runner regenerates results and figures in place. The English report is static. Compare scores.csv, curve.csv and importance.csv with the report before publishing any new run. Numerical rounding and neighbor tie handling may vary by environment. The original run_all.sh still covers the original study.

## Reproducing the validation folds

The original Linux run used GroupKFold(5) on training groups. NumPy sorting can order groups with equal sample counts differently across CPUs. The original Mac run selected the same winner and settings but produced different fold scores. The scripts now replay the original group assignments from cv_groups.csv using PredefinedSplit. The mapping contains training groups only. The script checks its digest and training group coverage before fitting. Seed 42 still controls the independent holdout.

Run check.py inside a Git clone after run.sh finishes successfully. It checks eight CSV tables against HEAD with an absolute tolerance of 1e-10 and zero relative tolerance, and compares locked.json exactly. A mismatch is reported even when it leaves the model ranking unchanged. Other platform differences, including tree splits and neighbor ties, may still affect predictions. Keep the reference results intact when inspecting differences.

### Repeatability on one computer

Two independent runs on the same Mac using Python 3.12.16 in separate clones (d8acb65 and bbe3bfc) reproduced all eight CSV tables within an absolute tolerance of 1e-10 and zero relative tolerance. The selected model and hyperparameters matched exactly. Both runs gave Random Forest a test MAE of 0.537309 L/100 km and a test R² of 0.925788.

The macOS check of d8acb65 matched split.csv and locked.json. The other seven tables differed from the Linux reference at the strict tolerance. To test repeatability separately, keep the first run and complete a second run in another clean clone using the same software, CSV and training code. From the second clone run the following command with the first run's actual path.

```bash
python fuel/check.py --against /absolute/path/to/first/repo/fuel/results
```

This compares the two local runs using the same tolerance. A pass here does not imply agreement with the Linux reference. Without --against the checker still uses Git HEAD.

## Data card and workflow

One row represents a model-year configuration. Uppercase and collapse whitespace, harmonize vehicle class separators and keep the first exact normalized row. Restrict to X, Z, D and E to avoid mixing N-coded gaseous fuel with liquid fuels. One repeated row and 33 N records are removed. Of 22,556 original rows with 13 columns, 22,522 remain across 52 makes and 17 classes. The target is COMB (L/100 km). Inputs are YEAR, ENGINE SIZE (L), CYLINDERS, MAKE, VEHICLE CLASS, TRANSMISSION and FUEL. MODEL only defines groups with MAKE. Exclude city, highway, mpg and emissions to avoid target proxies.

common.py audits the CSV, defines folds and builds pipelines. study.py selects by grouped CV before testing. diagnostics.py reuses saved predictions and computes training-only grouped curves and permutation importance. The source_line field counts the header as line 1. Seed 42 controls group splitting and forests. Group subsampling and permutations use 42 plus the zero-based fold number. The outputs and figures are derived from [1].

OpenAI ChatGPT assisted in designing, implementing, executing and documenting this extension. See code.md for the project disclosure.
