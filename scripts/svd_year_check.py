"""Is the SVD recording year a shortcut? Metadata-only models on the cleaned SVD set (P1 folds).

    python scripts/svd_year_check.py [--all]       (--all: the uncleaned 2041 recordings instead)

Logistic regression (class-balanced) on year only, age+sex, and age+sex+year, with the same
speaker folds as P1 (3 seeds). Readings are fixed in docs/svd_cleaning.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vpd import config  # noqa: E402
from vpd.data.splits import speaker_folds  # noqa: E402
from vpd.data.svd import build_index, clean_positions  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402


def design(index, cols):
    age = np.array([r["age"] for r in index], float)
    w = np.array([r["sex"] == "w" for r in index], float)
    year = np.array([int(r["date"][:4]) + int(r["date"][5:7]) / 12 for r in index], float)
    parts = {"year": [year], "age+sex": [age, w, age * w], "age+sex+year": [age, w, age * w, year]}
    return np.column_stack(parts[cols])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    index = build_index(str(ROOT / "data"))
    if not args.all:
        index = [index[i] for i in clean_positions(index)]
    y = np.array([r["label"] for r in index])
    spk = np.array([r["speaker_id"] for r in index])
    print(f"{'all' if args.all else 'cleaned'} SVD: {len(y)} recordings ({(y == 0).sum()} healthy)")
    for cols in ("year", "age+sex", "age+sex+year"):
        X = design(index, cols)
        uars, aucs = [], []
        for seed in range(3):
            score = np.zeros(len(y))
            for tr, te in speaker_folds(y, spk, config.N_FOLDS, seed):
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
                lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
                score[te] = lr.decision_function((X[te] - mu) / sd)
            uars.append(E.uar(y, (score > 0).astype(int)))
            aucs.append(E.roc_auc(y, score))
        u, a = 100 * np.array(uars), 100 * np.array(aucs)
        print(f"  {cols:13s} UAR {u.mean():5.1f} ± {u.std(ddof=1):.1f}   AUC {a.mean():5.1f} ± {a.std(ddof=1):.1f}")


if __name__ == "__main__":
    main()
