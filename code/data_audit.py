from pathlib import Path
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    cross_val_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ev_energy_efficiency.csv"

TARGET = "Energy Efficiency (km/kWh)"

NUM = [
    "Model year",
    "Motor (kW)",
    "Recharge time (h)"
]

CAT = ["Make", "Vehicle class"]
SEED = 42


def load_data():
    df = pd.read_csv(DATA)

    expected = NUM + CAT + ["Model", TARGET]
    if set(df.columns) != set(expected):
        raise ValueError("Unexpected CSV columns")

    print("=== DATA QUALITY ===")
    print("Rows:", len(df))
    print("Columns:", df.shape[1])
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicates before cleaning:",
          df.duplicated().sum())

    for col in ["Make", "Model", "Vehicle class"]:
        cleaned = df[col].str.strip()
        print(col, "whitespace corrections:",
              (df[col] != cleaned).sum())
        df[col] = cleaned

    print("Duplicates after cleaning:",
          df.duplicated().sum())

    assert not df.isna().any().any()
    assert not df.duplicated().any()
    assert np.isfinite(
        df[NUM + [TARGET]].to_numpy()
    ).all()

    assert (
        df[["Motor (kW)",
            "Recharge time (h)", TARGET]] > 0
    ).all().all()

    groups = (
        df["Make"].str.casefold()
        + "|" +
        df["Model"].str.casefold()
    )

    return df, groups


def make_split(df, groups):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=SEED
    )

    train, test = next(
        splitter.split(df, groups=groups)
    )

    assert not (
        set(groups.iloc[train])
        & set(groups.iloc[test])
    )

    return train, test


def main():
    df, groups = load_data()
    train, test = make_split(df, groups)

    train_df = df.iloc[train]
    train_groups = groups.iloc[train]

    print("\n=== DATA CARD ===")
    print("Model years:",
          df["Model year"].min(), "-",
          df["Model year"].max())

    print("Unique makes:", df["Make"].nunique())
    print("Vehicle classes:",
          df["Vehicle class"].nunique())
    print("Total vehicle groups:", groups.nunique())

    print("\n=== TRAINING AND TEST SPLIT ===")
    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Training groups:", train_groups.nunique())
    print("Test groups:", groups.iloc[test].nunique())

    print("Shared groups:",
          len(set(train_groups)
              & set(groups.iloc[test])))

    print("Random seed:", SEED)

    print("\n=== TRAINING DATA EDA ===")
    print(train_df[NUM + [TARGET]]
          .describe().round(4))

    print("\nPearson correlations:")
    print(train_df[NUM + [TARGET]]
          .corr()[TARGET].drop(TARGET))

    print("\nVehicle class counts:")
    print(train_df["Vehicle class"].value_counts())

    X = train_df[NUM + CAT]
    y = train_df[TARGET]

    cv = GroupKFold(n_splits=5)
    folds = list(
        cv.split(X, y, groups=train_groups)
    )

    print("\n=== CROSS-VALIDATION ===")

    for i, (a, b) in enumerate(folds, 1):
        overlap = len(
            set(train_groups.iloc[a])
            & set(train_groups.iloc[b])
        )

        assert overlap == 0

        print(f"Fold {i}: train={len(a)}, "
              f"validation={len(b)}, "
              f"shared groups={overlap}")

    dummy = DummyRegressor(strategy="mean")

    scores = -cross_val_score(
        dummy,
        X,
        y,
        cv=folds,
        scoring="neg_mean_absolute_error"
    )

    print("\n=== DUMMY BASELINE ===")

    for i, score in enumerate(scores, 1):
        print(f"Fold {i} MAE: "
              f"{score:.4f} km/kWh")

    print(f"Dummy baseline CV MAE: "
          f"{scores.mean():.4f} +/- "
          f"{scores.std(ddof=1):.4f} km/kWh")

    print("Final test set has NOT been evaluated.")

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y, bins=20, edgecolor="black")
    ax.set_xlabel("Energy efficiency (km/kWh)")
    ax.set_ylabel("Training record count")
    fig.tight_layout()

    fig.savefig(
        figures / "ev_efficiency_distribution.png",
        dpi=160
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(
        train_df["Motor (kW)"],
        y,
        alpha=0.5,
        s=12
    )

    ax.set_xlabel("Motor power (kW)")
    ax.set_ylabel("Energy efficiency (km/kWh)")
    fig.tight_layout()

    fig.savefig(
        figures / "ev_motor_efficiency.png",
        dpi=160
    )
    plt.close(fig)

    print("\nSaved 2 training-only EDA figures.")

    print("\n=== SOFTWARE VERSIONS ===")
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("pandas:", pd.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("Matplotlib:", matplotlib.__version__)


if __name__ == "__main__":
    main()
