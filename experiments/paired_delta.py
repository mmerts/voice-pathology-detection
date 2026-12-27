"""Paired bootstrap: AUC(voice model) - AUC(age+sex only), cleaned-SVD runs, external test sets.

    python -P experiments/paired_delta.py

P2 = VOICED (cross_clean runs), P7 = AVFAD-HSA (avfad_clean runs). AUC is the mean over the seeds.
Each of the 5000 class-stratified draws resamples the test recordings once and is shared by both
models and all seeds (paired). Two-sided p = 2 * min share of draws on either side of 0.
Five voice models per test set -> Bonferroni threshold 0.05 / 5 = 0.01.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vpd.eval import metrics as E  # noqa: E402

B = 5000
MODELS = ["gmm", "cnn", "envelope", "source", "full"]


def paired(title, y, scores, base):
    """scores: {model: [score array per seed]} on the same rows as y; base = baseline key."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B)]
    auc = lambda k, i: np.mean([E.roc_auc(y[i], s[i]) for s in scores[k]])  # noqa: E731
    full = np.arange(len(y))
    print(f"--- {title}: n={len(y)} ({len(neg)} healthy / {len(pos)} pathological), "
          f"seeds={len(scores[base])}, B={B}")
    print(f"age+sex   AUC {100 * auc(base, full):5.1f}")
    b_boot = np.array([auc(base, i) for i in draws])
    for k in MODELS:
        d = 100 * (np.array([auc(k, i) for i in draws]) - b_boot)
        point = 100 * (auc(k, full) - auc(base, full))
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        tag = "Bonferroni OK" if p < 0.05 / len(MODELS) else ("p<0.05 uncorrected" if p < 0.05 else "n.s.")
        print(f"{k:9s} AUC {100 * auc(k, full):5.1f}  model - age+sex {point:+5.1f} "
              f"[{lo:+5.1f}, {hi:+5.1f}]  p={p:.4f}  {tag}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    runs = [np.load(p, allow_pickle=True) for p in sorted((ROOT / "runs").glob("cross_clean_seed*.npz"))]
    y = runs[0]["y"]
    assert all(np.array_equal(r["ids"], runs[0]["ids"]) and np.array_equal(r["y"], y) for r in runs)
    sc = {k: [r[f"{k}_score"].astype(float) for r in runs] for k in MODELS + ["agesex"]}
    paired("P2 VOICED", y, sc, "agesex")

    runs = [np.load(p, allow_pickle=True) for p in sorted((ROOT / "runs").glob("avfad_clean_seed*.npz"))]
    m = (runs[0]["db"] == "AVFAD") & (runs[0]["site"] == "HSA")
    assert all(np.array_equal(r["y"], runs[0]["y"]) and np.array_equal(r["age"], runs[0]["age"]) for r in runs)
    sc = {k: [r[k][m].astype(float) for r in runs] for k in MODELS + ["age+sex"]}
    paired("P7 AVFAD-HSA", runs[0]["y"][m], sc, "age+sex")


if __name__ == "__main__":
    main()
