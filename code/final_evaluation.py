from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    r2_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_audit import (
    load_data, make_split,
    NUM, CAT, TARGET, SEED
)

from model import build_models

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main():

    df, groups = load_data()
    train, test = make_split(df, groups)

    assert len(train) == 952
    assert len(test) == 245

    assert not (
        set(groups.iloc[train])
        & set(groups.iloc[test])
    )

    X_train = df.iloc[train][NUM + CAT]
    y_train = df.iloc[train][TARGET]

    with open(
        RESULTS / "selected_parameters.json"
    ) as f:
        parameters = json.load(f)

    cv_results = pd.read_csv(
        RESULTS / "cv_results.csv"
    )

    cv_results = cv_results.sort_values("CV_MAE")

    winner = cv_results.iloc[0]["Model"]

    print("\n=== LOCKED MODEL SELECTION ===")
    print("Selected model:", winner)
    print("Selection criterion: lowest CV MAE")
    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Seed:", SEED)

    models = build_models()

    assert set(parameters) == set(models)

    fitted_models = {}

    for name, (estimator, _) in models.items():

        estimator.set_params(**parameters[name])

        print("\nFitting:", name)
        print("Locked parameters:", parameters[name])

        estimator.fit(X_train, y_train)

        fitted_models[name] = estimator

    # The hold-out test set is accessed
    # only after all models have been fitted.

    X_test = df.iloc[test][NUM + CAT]
    y_test = df.iloc[test][TARGET]

    predictions = df.iloc[test][NUM + CAT].copy()

    predictions.insert(0, "Original_row", test)
    predictions["Vehicle_group"] = groups.iloc[test]
    predictions["Actual_efficiency"] = y_test

    rows = []

    print("\n=== FINAL TEST RESULTS ===")

    for name, estimator in fitted_models.items():

        pred = estimator.predict(X_test)

        assert np.isfinite(pred).all()

        if name == "Linear Regression":

            z = estimator.named_steps[
                "preprocess"
            ].transform(X_test)

            reg = estimator.named_steps["model"]

            manual = np.array([
                math.fsum(
                    float(x) * float(c)
                    for x, c in zip(row, reg.coef_)
                ) + float(reg.intercept_)
                for row in z
            ])

            assert np.allclose(
                pred, manual,
                rtol=1e-9, atol=1e-9
            )

            print(
                "Linear test prediction check: PASS"
            )

        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        predictions[name + "_prediction"] = pred

        rows.append({
            "Model": name,
            "Test_MAE": mae,
            "Test_R2": r2
        })

        print("\nModel:", name)
        print(f"Test MAE: {mae:.4f} km/kWh")
        print(f"Test R2: {r2:.4f}")

    test_results = pd.DataFrame(rows)

    summary = cv_results.merge(
        test_results,
        on="Model"
    )

    baseline_test = summary.loc[
        summary["Model"] == "Dummy",
        "Test_MAE"
    ].iloc[0]

    summary["Test_MAE_reduction_pct"] = (
        100 * (
            1 - summary["Test_MAE"]
            / baseline_test
        )
    )

    summary = summary.sort_values("CV_MAE")

    print("\n=== COMPLETE MODEL COMPARISON ===")

    columns = [
        "Model",
        "CV_MAE",
        "CV_SD",
        "CV_R2",
        "Test_MAE",
        "Test_R2",
        "Test_MAE_reduction_pct"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSelected model remains:", winner)

    summary.to_csv(
        RESULTS / "final_results.csv",
        index=False
    )

    predictions.to_csv(
        RESULTS / "test_predictions.csv",
        index=False
    )

    FIGURES.mkdir(exist_ok=True)

    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        summary["CV_MAE"],
        width,
        yerr=summary["CV_SD"],
        capsize=4,
        label="Validation MAE",
        color="#315C8A"
    )

    ax.bar(
        x + width / 2,
        summary["Test_MAE"],
        width,
        label="Test MAE",
        color="#269B8E",
        hatch="//"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(summary["Model"])
    ax.set_ylabel("MAE (km/kWh)")
    ax.set_ylim(bottom=0)

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "ev_model_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nSaved:")
    print("results/final_results.csv")
    print("results/test_predictions.csv")
    print("figures/ev_model_comparison.png")

    print("\nFinal test evaluation completed.")
    print("No model was selected using test scores.")


if __name__ == "__main__":
    main()
