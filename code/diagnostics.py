from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from sklearn.inspection import permutation_importance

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

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(
        FIGURES / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)


def learning_curve_analysis(
    estimator, X, y, groups, folds
):

    print("\n=== LEARNING CURVE ===")

    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    rows = []

    for fraction in fractions:

        train_errors = []
        val_errors = []
        sample_counts = []

        for i, (a, b) in enumerate(folds):

            rng = np.random.default_rng(SEED + i)

            available_groups = np.unique(
                groups.iloc[a]
            )

            rng.shuffle(available_groups)

            n = max(
                1,
                int(np.ceil(
                    fraction * len(available_groups)
                ))
            )

            selected_groups = available_groups[:n]

            selected_rows = a[
                groups.iloc[a].isin(
                    selected_groups
                ).to_numpy()
            ]

            assert not (
                set(groups.iloc[selected_rows])
                & set(groups.iloc[b])
            )

            model = clone(estimator)

            model.fit(
                X.iloc[selected_rows],
                y.iloc[selected_rows]
            )

            train_mae = mean_absolute_error(
                y.iloc[selected_rows],
                model.predict(X.iloc[selected_rows])
            )

            val_mae = mean_absolute_error(
                y.iloc[b],
                model.predict(X.iloc[b])
            )

            sample_counts.append(len(selected_rows))
            train_errors.append(train_mae)
            val_errors.append(val_mae)

        rows.append({
            "Group_fraction": fraction,
            "Mean_training_rows": np.mean(sample_counts),
            "Training_MAE": np.mean(train_errors),
            "Training_SD": np.std(train_errors, ddof=1),
            "Validation_MAE": np.mean(val_errors),
            "Validation_SD": np.std(val_errors, ddof=1)
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        RESULTS / "learning_curve.csv",
        index=False
    )

    print(result.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    first = result.iloc[0]
    last = result.iloc[-1]

    improvement = (
        100 * (
            1 - last["Validation_MAE"]
            / first["Validation_MAE"]
        )
    )

    gap = (
        last["Validation_MAE"]
        - last["Training_MAE"]
    )

    print(f"Validation MAE reduction: "
          f"{improvement:.2f}%")

    print(f"Final train-validation gap: "
          f"{gap:.4f} km/kWh")

    x = result["Mean_training_rows"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, sd, label, color, marker in [
        (
            "Training_MAE", "Training_SD",
            "Training MAE", "#315C8A", "o"
        ),
        (
            "Validation_MAE", "Validation_SD",
            "Validation MAE", "#C87932", "s"
        )
    ]:

        mean = result[name].to_numpy()
        spread = result[sd].to_numpy()

        ax.plot(
            x, mean,
            marker=marker,
            label=label,
            color=color
        )

        ax.fill_between(
            x,
            mean - spread,
            mean + spread,
            color=color,
            alpha=0.15
        )

    ax.set_xlabel(
        "Mean number of training records per fold"
    )
    ax.set_ylabel("MAE (km/kWh)")
    ax.set_title("Random Forest Learning Curve")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "ev_learning_curve.png")


def residual_analysis(X, expected_test):

    print("\n=== TEST RESIDUAL ANALYSIS ===")

    data = pd.read_csv(
        RESULTS / "test_predictions.csv"
    )

    assert len(data) == 245
    assert np.array_equal(
        data["Original_row"].to_numpy(),
        expected_test
    )

    actual = data["Actual_efficiency"]
    predicted = data["Random Forest_prediction"]

    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()

    residual = actual - predicted

    data["Residual"] = residual
    data["Absolute_error"] = residual.abs()

    power = data["Motor (kW)"]

    q1 = X["Motor (kW)"].quantile(0.25)
    q3 = X["Motor (kW)"].quantile(0.75)

    data["Power_band"] = pd.cut(
        power,
        bins=[-np.inf, q1, q3, np.inf],
        labels=["Low", "Medium", "High"]
    )

    print(f"Test residual mean: "
          f"{residual.mean():.4f} km/kWh")

    print(f"Test residual SD: "
          f"{residual.std(ddof=1):.4f} km/kWh")

    print(f"Test residual MAE: "
          f"{residual.abs().mean():.4f} km/kWh")

    print(f"Maximum absolute residual: "
          f"{residual.abs().max():.4f} km/kWh")

    print(f"Residual-power correlation: "
          f"{residual.corr(power):.4f}")

    print("Underpredictions:",
          int((residual > 0).sum()))

    print("Overpredictions:",
          int((residual < 0).sum()))

    print("Training power Q1:", q1, "kW")
    print("Training power Q3:", q3, "kW")

    bands = data.groupby(
        "Power_band",
        observed=True
    ).agg(
        Count=("Residual", "size"),
        Mean_residual=("Residual", "mean"),
        MAE=("Absolute_error", "mean")
    )

    print("\nMotor power band statistics:")

    print(bands.to_string(
        float_format=lambda x: f"{x:.4f}"
    ))

    bands.to_csv(
        RESULTS / "residual_bands.csv"
    )

    data.to_csv(
        RESULTS / "residuals.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        power,
        residual,
        color="#315C8A",
        alpha=0.65,
        s=24
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        label="Zero residual"
    )

    ax.axvline(
        q1,
        color="#C87932",
        linestyle=":",
        label="Training power quartiles"
    )

    ax.axvline(
        q3,
        color="#C87932",
        linestyle=":"
    )

    ax.set_xlabel("Motor power (kW)")
    ax.set_ylabel("Actual - predicted (km/kWh)")
    ax.set_title("Random Forest Test Residuals")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "ev_residuals.png")


def importance_analysis(estimator, X, y, folds):

    print("\n=== PERMUTATION IMPORTANCE ===")

    fold_importances = []

    for i, (a, b) in enumerate(folds):

        model = clone(estimator)
        model.fit(X.iloc[a], y.iloc[a])

        importance = permutation_importance(
            model,
            X.iloc[b],
            y.iloc[b],
            scoring="neg_mean_absolute_error",
            n_repeats=20,
            random_state=SEED + i,
            n_jobs=1
        )

        fold_importances.append(
            importance.importances_mean
        )

        print("Completed validation fold:", i + 1)

    values = np.array(fold_importances)

    result = pd.DataFrame({
        "Feature": X.columns,
        "Importance_MAE": values.mean(axis=0),
        "Fold_SD": values.std(axis=0, ddof=1)
    })

    result = result.sort_values(
        "Importance_MAE",
        ascending=False
    )

    print(result.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    print("Most important feature:",
          result.iloc[0]["Feature"])

    result.to_csv(
        RESULTS / "permutation_importance.csv",
        index=False
    )

    plot_data = result.sort_values("Importance_MAE")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(
        plot_data["Feature"],
        plot_data["Importance_MAE"],
        xerr=plot_data["Fold_SD"],
        capsize=4,
        color="#269B8E"
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Increase in validation MAE (km/kWh)"
    )

    ax.set_title(
        "Random Forest Permutation Importance"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(fig, "ev_permutation_importance.png")


def main():

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    df, groups = load_data()
    train, test = make_split(df, groups)

    assert len(train) == 952
    assert len(test) == 245

    X = df.iloc[train][NUM + CAT]
    y = df.iloc[train][TARGET]
    g = groups.iloc[train]

    folds = list(
        GroupKFold(n_splits=5).split(
            X, y, groups=g
        )
    )

    with open(
        RESULTS / "selected_parameters.json"
    ) as f:
        parameters = json.load(f)

    estimator = build_models()["Random Forest"][0]

    estimator.set_params(
        **parameters["Random Forest"]
    )

    print("\n=== DIAGNOSTIC SETTINGS ===")
    print("Selected model: Random Forest")
    print("Locked parameters:",
          parameters["Random Forest"])
    print("Seed:", SEED)
    print("Validation folds:", len(folds))
    print("Permutation repeats per fold:", 20)

    learning_curve_analysis(
        estimator, X, y, g, folds
    )

    residual_analysis(X, test)

    importance_analysis(
        estimator, X, y, folds
    )

    print("\n=== DIAGNOSTICS COMPLETE ===")
    print("Three diagnostic figures saved.")
    print("No hyperparameters were changed.")
    print("Saved test predictions were reused.")


if __name__ == "__main__":
    main()
