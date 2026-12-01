"""P1 results inside the six age x sex groups of Estevez et al. (J. Voice 2025, Table 1-2).

    python scripts/estevez_groups.py

Post hoc. Groups as in Estevez et al.: young 14-30, adult 31-55, older 56+, by sex
(YF AF OF YM AM OM); recordings of speakers under 14 are left out, as there. Uses the saved P1
scores (runs/baseline_seedN.npz, runs/fusion_seedN.npz) and the age+sex logistic regression
recomputed on the same folds (scripts/analyze.py). Reports, per seed and as mean over seeds:
UAR and AUC per group, their unweighted average over the six groups, and the pooled value
on the same recordings. Our material is sustained /a/ and our models differ from theirs
(HuBERT on phrases), so the numbers are not directly comparable.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from analyze import agesex_scores, load, threshold  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402

GROUPS = [(s, a, lo, hi) for s in ("w", "m") for a, lo, hi in (("Y", 14, 30), ("A", 31, 55), ("O", 56, 200))]
MODELS = ["age+sex", "gmm", "cnn", "envelope", "source", "full"]


def group_name(s, a):
    return a + ("F" if s == "w" else "M")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}   # (seed, model) -> {group: (uar, auc)}
    counts = None
    for seed in (0, 1, 2):
        b, f = load(ROOT / "runs" / f"baseline_seed{seed}.npz"), load(ROOT / "runs" / f"fusion_seed{seed}.npz")
        assert np.array_equal(b["ids"], f["ids"]) and np.array_equal(b["P1_fold"], f["P1_fold"])
        y, age, sex = f["y"], f["age"], f["sex"]
        scores = {"age+sex": agesex_scores(f, f["P1_fold"]), "gmm": b["P1_score"]}
        for v in ("cnn", "envelope", "source", "full"):
            scores[v] = f[f"P1_{v}_score"]
        keep = age >= 14
        if counts is None:
            counts = {group_name(s, a): (int(((sex == s) & (age >= lo) & (age <= hi) & (y == 0)).sum()),
                                         int(((sex == s) & (age >= lo) & (age <= hi) & (y == 1)).sum()))
                      for s, a, lo, hi in GROUPS}
            print(f"recordings under 14 left out: {int((~keep).sum())}")
            print("group  healthy  pathological")
            for g, (n0, n1) in counts.items():
                print(f"  {g}   {n0:5d}   {n1:5d}")
        for m in MODELS:
            s, thr = scores[m], threshold(m)
            pred = (s >= thr).astype(int) if thr == 0.5 else (s > thr).astype(int)
            out = {}
            for sx, a, lo, hi in GROUPS:
                k = (sex == sx) & (age >= lo) & (age <= hi)
                out[group_name(sx, a)] = (E.uar(y[k], pred[k]), E.roc_auc(y[k], s[k]))
            out["avg"] = tuple(np.mean([out[group_name(sx, a)][i] for sx, a, _, _ in GROUPS]) for i in (0, 1))
            out["pooled"] = (E.uar(y[keep], pred[keep]), E.roc_auc(y[keep], s[keep]))
            res[(seed, m)] = out

    cols = [group_name(s, a) for s, a, _, _ in GROUPS] + ["avg", "pooled"]
    for i, metric in ((0, "UAR"), (1, "AUC")):
        print(f"\n{metric} (%), mean over 3 seeds [min-max over seeds]")
        print("  model     " + "".join(f"{c:>15s}" for c in cols))
        for m in MODELS:
            cells = []
            for c in cols:
                v = np.array([res[(sd, m)][c][i] for sd in (0, 1, 2)]) * 100
                cells.append(f"{v.mean():6.1f} [{v.min():.0f}-{v.max():.0f}]")
            print(f"  {m:9s} " + "".join(f"{x:>15s}" for x in cells))


if __name__ == "__main__":
    main()
