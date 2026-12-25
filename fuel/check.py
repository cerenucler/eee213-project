"""Compare the completed run with the committed reference in a Git clone."""
import io
import json
from pathlib import Path
import subprocess

import pandas as pd

root = Path(__file__).resolve().parent.parent
tol = 1e-10


def reference(name):
    return subprocess.check_output(
        ["git", "show", "HEAD:fuel/results/" + name], cwd=root
    )


def compare(name):
    ref = pd.read_csv(io.BytesIO(reference(name)))
    run = pd.read_csv(root / "fuel/results" / name)
    try:
        pd.testing.assert_frame_equal(ref, run, check_exact=False, rtol=0, atol=tol)
    except AssertionError as err:
        print("DIFF", name, str(err).splitlines()[0])
        if ref.shape == run.shape and ref.columns.equals(run.columns):
            for key in ref.select_dtypes(include="number"):
                diff = (ref[key] - run[key]).abs()
                changed = (diff > tol) | (ref[key].isna() != run[key].isna())
                if changed.any():
                    print(f"  {key}: {changed.sum()} differences, max abs {diff.max():.6g}")
        return False
    print("PASS", name)
    return True


if __name__ == "__main__":
    files = ("split", "scores", "search", "predictions", "curve", "curve_folds",
             "importance", "importance_folds")
    checks = [compare(key + ".csv") for key in files]
    locked = json.loads((root / "fuel/results/locked.json").read_bytes())
    same = locked == json.loads(reference("locked.json"))
    print("PASS" if same else "DIFF", "locked.json")
    print("Selected model", locked["winner"])
    print(pd.read_csv(root / "fuel/results/scores.csv")[
        ["model", "cv_mae", "test_mae", "test_r2"]
    ].round(6).to_string(index=False))
    if not (all(checks) and same):
        raise SystemExit("Review differences. The strict reproduction check did not pass.")
    print("PASS: All eight CSV tables and selected settings match (atol=1e-10, rtol=0).")
