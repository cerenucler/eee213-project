import math
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error

from data_audit import (
    load_data, make_split, NUM, CAT, TARGET
)
from model import build_models


def main():
    df, groups = load_data()
    train, test = make_split(df, groups)

    X = df.iloc[train][NUM + CAT]
    y = df.iloc[train][TARGET]
    g = groups.iloc[train]

    estimator = build_models()["Linear Regression"][0]

    cv = GroupKFold(n_splits=5)
    scores = []

    print("\n=== LINEAR REGRESSION VERIFICATION ===")

    for i, (a, b) in enumerate(
        cv.split(X, y, groups=g), 1
    ):
        pipe = clone(estimator)
        pipe.fit(X.iloc[a], y.iloc[a])

        predictions = pipe.predict(X.iloc[b])

        z = pipe.named_steps[
            "preprocess"
        ].transform(X.iloc[b])

        reg = pipe.named_steps["model"]

        manual = np.array([
            math.fsum(
                float(x) * float(c)
                for x, c in zip(row, reg.coef_)
            ) + float(reg.intercept_)
            for row in z
        ])

        assert np.isfinite(reg.coef_).all()
        assert np.isfinite(predictions).all()
        assert np.isfinite(manual).all()

        difference = np.max(
            np.abs(predictions - manual)
        )

        assert np.allclose(
            predictions, manual,
            rtol=1e-9, atol=1e-9
        ), "Independent prediction check failed"

        mae = mean_absolute_error(
            y.iloc[b], predictions
        )

        scores.append(mae)

        print(
            f"Fold {i}: "
            f"MAE={mae:.4f} km/kWh | "
            f"Max difference={difference:.3e} km/kWh"
        )

    print(
        f"\nVerified CV MAE: "
        f"{np.mean(scores):.4f} +/- "
        f"{np.std(scores, ddof=1):.4f} km/kWh"
    )

    print("PASS: All predictions are finite.")
    print("PASS: Independent predictions agree.")
    print("Final test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
