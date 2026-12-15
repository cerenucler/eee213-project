from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import (
    GroupKFold,
    GridSearchCV
)
from sklearn.metrics import mean_absolute_error

from data_audit import (
    load_data,
    make_split,
    NUM,
    CAT,
    TARGET,
    SEED
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def make_preprocessor(scale=False, drop=None):
    return ColumnTransformer([
        (
            "numeric",
            StandardScaler() if scale else "passthrough",
            NUM
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                drop=drop
            ),
            CAT
        )
    ])


def build_models():

    linear = Pipeline([
        ("preprocess", make_preprocessor(
            scale=True, drop="first"
        )),
        ("model", LinearRegression())
    ])

    forest = Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", RandomForestRegressor(
            random_state=SEED,
            n_jobs=1
        ))
    ])

    knn = Pipeline([
        ("preprocess", make_preprocessor(
            scale=True
        )),
        ("model", KNeighborsRegressor())
    ])

    return {
        "Dummy": (
            DummyRegressor(strategy="mean"),
            {}
        ),

        "Linear Regression": (
            linear,
            {}
        ),

        "Random Forest": (
            forest,
            {
                "model__n_estimators": [100, 200, 400],
                "model__max_depth": [8, 16, None],
                "model__max_features": [0.5, 1.0],
                "model__min_samples_leaf": [1, 3]
            }
        ),

        "KNN": (
            knn,
            {
                "model__n_neighbors": [3, 5, 9, 15, 25],
                "model__weights": [
                    "uniform", "distance"
                ],
                "model__p": [1, 2]
            }
        )
    }


def main():

    RESULTS.mkdir(exist_ok=True)

    df, groups = load_data()
    train, test = make_split(df, groups)

    X = df.iloc[train][NUM + CAT]
    y = df.iloc[train][TARGET]
    train_groups = groups.iloc[train]

    cv = GroupKFold(n_splits=5)

    folds = list(
        cv.split(X, y, groups=train_groups)
    )

    for a, b in folds:
        assert not (
            set(train_groups.iloc[a])
            & set(train_groups.iloc[b])
        )

    print("\n=== EXPERIMENT SETTINGS ===")
    print("Training rows:", len(train))
    print("Held-out test rows:", len(test))
    print("CV: GroupKFold, 5 folds")
    print("Random seed:", SEED)
    print("Numerical features:", NUM)
    print("Categorical features:", CAT)
    print("Target:", TARGET)
    print("Model selection metric: MAE")
    print("Test set remains untouched.")

    rows = []
    all_grids = []
    selected = {}

    for name, (estimator, grid) in build_models().items():

        if name == "Random Forest":
            grid = [
                grid,
                {
                    "model__n_estimators": [400, 800],
                    "model__max_depth": [16, None],
                    "model__max_features": [0.25, 0.5, 0.75],
                    "model__min_samples_leaf": [1]
                }
            ]

        elif name == "KNN":
            grid = [
                grid,
                {
                    "model__n_neighbors": [1, 2, 4],
                    "model__weights": ["uniform", "distance"],
                    "model__p": [1, 2]
                }
            ]

        print("\n" + "=" * 55)
        print("MODEL:", name)
        print("Search grid:", grid)

        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring={
                "mae": "neg_mean_absolute_error",
                "r2": "r2"
            },
            refit="mae",
            cv=folds,
            n_jobs=2,
            error_score="raise",
            return_train_score=True,
            verbose=1
        )

        search.fit(X, y)

        i = search.best_index_
        cv_results = search.cv_results_

        mae_scores = np.array([
            -cv_results[f"split{k}_test_mae"][i]
            for k in range(5)
        ])

        r2_scores = np.array([
            cv_results[f"split{k}_test_r2"][i]
            for k in range(5)
        ])

        cv_mae = mae_scores.mean()
        cv_sd = mae_scores.std(ddof=1)
        cv_r2 = r2_scores.mean()

        training_mae = mean_absolute_error(
            y,
            search.predict(X)
        )

        selected[name] = search.best_params_

        print("\nBest parameters:")
        print(search.best_params_)

        for k, score in enumerate(mae_scores, 1):
            print(
                f"Fold {k} MAE: "
                f"{score:.4f} km/kWh"
            )

        print(
            f"CV MAE: {cv_mae:.4f} "
            f"+/- {cv_sd:.4f} km/kWh"
        )

        print(f"Mean CV R2: {cv_r2:.4f}")

        print(
            f"Training MAE: "
            f"{training_mae:.4f} km/kWh"
        )

        rows.append({
            "Model": name,
            "CV_MAE": cv_mae,
            "CV_SD": cv_sd,
            "CV_R2": cv_r2,
            "Training_MAE": training_mae,
            "Hyperparameters": str(
                search.best_params_
            )
        })

        grid_df = pd.DataFrame(cv_results)
        grid_df.insert(0, "Model", name)

        grid_df["MAE_mean"] = (
            -grid_df["mean_test_mae"]
        )

        fold_cols = [
            f"split{k}_test_mae"
            for k in range(5)
        ]

        grid_df["MAE_sample_SD"] = (
            grid_df[fold_cols].std(
                axis=1, ddof=1
            )
        )

        all_grids.append(grid_df)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("CV_MAE")

    baseline_mae = summary.loc[
        summary["Model"] == "Dummy",
        "CV_MAE"
    ].iloc[0]

    summary["CV_MAE_reduction_pct"] = (
        100 * (
            1 - summary["CV_MAE"]
            / baseline_mae
        )
    )

    print("\n=== FINAL CV COMPARISON ===")

    print(
        summary.drop(
            columns="Hyperparameters"
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nBest model by CV MAE:")
    print(summary.iloc[0]["Model"])

    summary.to_csv(
        RESULTS / "cv_results.csv",
        index=False
    )

    pd.concat(
        all_grids, ignore_index=True
    ).to_csv(
        RESULTS / "grid_search_results.csv",
        index=False
    )

    with open(
        RESULTS / "selected_parameters.json",
        "w"
    ) as f:
        json.dump(selected, f, indent=4)

    print("\nSaved:")
    print("results/cv_results.csv")
    print("results/grid_search_results.csv")
    print("results/selected_parameters.json")

    print("\nFinal test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
