"""Results from the saved scores in runs/*.npz, without retraining.

    python scripts/analyze.py

Prints, for every saved run:
  1. UAR, sensitivity, specificity and ROC AUC of every model (must match the run logs)
  2. the age+sex reference on the same folds (logistic regression, as in run_cross.py)
  3. results by sex (P3), for all recordings and for the age/sex-matched subset P6
  4. mean ± sd over seeds, paired differences within a seed (folds are shared), and the
     speaker-leakage gap P5 − P1

Decision rules: GMM log-likelihood ratio and logistic-regression scores use > 0,
fusion probabilities use >= 0.5, as in the training scripts.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vpd.eval import metrics as E  # noqa: E402

RUNS = ROOT / "runs"


def load(path):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k].copy() for k in z.files}


def threshold(model):
    return 0.5 if model in ("cnn", "envelope", "source", "full") else 0.0


def summary(y, score, thr):
    pred = (score >= thr).astype(int) if thr == 0.5 else (score > thr).astype(int)
    return dict(n0=int((y == 0).sum()), n1=int((y == 1).sum()), uar=E.uar(y, pred),
                sens=E.sensitivity(y, pred), spec=E.specificity(y, pred), f1=E.f1(y, pred),
                auc=E.roc_auc(y, score))


def row(label, s):
    return (f"  {label:28s} n {s['n0']:4d}/{s['n1']:4d}  UAR {100 * s['uar']:5.2f}  "
            f"sens {100 * s['sens']:5.1f}  spec {100 * s['spec']:5.1f}  F1 {100 * s['f1']:5.1f}  "
            f"AUC {100 * s['auc']:5.1f}")


def meta(age, sex):
    w = (sex == "w").astype(float)
    return np.column_stack([age, w, age * w])


def agesex_scores(d, fold):
    """Out-of-fold scores of the age+sex logistic regression on the given folds."""
    X, y, score = meta(d["age"], d["sex"]), d["y"], np.zeros(len(d["y"]))
    for f in np.unique(fold):
        te = fold == f
        lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[~te], y[~te])
        score[te] = lr.decision_function(X[te])
    return score


def models_of(name, d):
    """{(protocol, model): score} for one saved run."""
    out = {}
    for k, v in d.items():
        if not k.endswith("_score"):
            continue
        if name.startswith("cross"):
            out[("P2", k[:-6].replace("agesex", "age+sex"))] = v
        elif name.startswith("baseline"):
            out[(k[:2], "gmm")] = v
        else:
            out[(k[:2], k[3:-6])] = v
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    runs = {p.stem: load(p) for p in sorted(RUNS.glob("*.npz"))}
    if not runs:
        sys.exit("no runs/*.npz yet")
    pattern = re.compile(r"(baseline|fusion|fusion_sexbal|fusion_sizectrl|cross)(_matched)?_seed(\d+)")
    by_seed = defaultdict(dict)   # (subset, protocol, model) -> {seed: summary}

    # files of the same subset and seed must describe the same recordings and folds
    for name, d in runs.items():
        m = pattern.fullmatch(name)
        if m and m[1] in ("fusion_sexbal", "fusion_sizectrl") and f"fusion_seed{m[3]}" in runs:
            f = runs[f"fusion_seed{m[3]}"]
            assert np.array_equal(d["ids"], f["ids"]), f"{name}: ids differ from fusion"
            assert np.array_equal(d["P1_fold"], f["P1_fold"]), f"{name}: P1 folds differ from fusion"
        if m and m[1] == "baseline" and f"fusion{m[2] or ''}_seed{m[3]}" in runs:
            f = runs[f"fusion{m[2] or ''}_seed{m[3]}"]
            assert np.array_equal(d["ids"], f["ids"]), f"{name}: ids differ from fusion"
            for p in ("P1", "P5"):
                if f"{p}_fold" in d and f"{p}_fold" in f:
                    assert np.array_equal(d[f"{p}_fold"], f[f"{p}_fold"]), f"{name}: {p} folds differ"

    print("1-2. Overall results (age+sex reference recomputed on the same folds)")
    for name, d in runs.items():
        m = pattern.fullmatch(name)
        subset = ("P6 matched" if m[2] else {"fusion_sexbal": "sex-bal", "fusion_sizectrl": "size-ctrl"}
                  .get(m[1], "all")) if m else "all"
        if np.isnan(d["age"]).any():
            print(f"  warning: {name} has {np.isnan(d['age']).sum()} recordings without age")
        print(f"{name}  ({subset})")
        scores = models_of(name, d)
        if not name.startswith("cross"):
            for p in ("P1", "P5"):
                if f"{p}_fold" in d and any(k[0] == p for k in scores):
                    scores[(p, "age+sex")] = agesex_scores(d, d[f"{p}_fold"])
        for (p, model), s in sorted(scores.items()):
            res = summary(d["y"], s, threshold(model))
            print(row(f"{p} {model}", res))
            if m:
                by_seed[(subset, p, model)][int(m[3])] = (res, d["y"], s)

    print("\n3. By sex (P3); in 'all' the age confound is still present, P6 is the clean one")
    by_sex = defaultdict(dict)   # (subset, model, sex) -> {seed: UAR}
    for name, d in runs.items():
        if name.startswith("cross"):
            continue
        m = pattern.fullmatch(name)
        print(name)
        scores = models_of(name, d)
        if "P1_fold" in d:
            scores[("P1", "age+sex")] = agesex_scores(d, d["P1_fold"])
        for (p, model), s in sorted(scores.items()):
            if p != "P1":
                continue
            for sex, label in (("m", "men"), ("w", "women")):
                k = d["sex"] == sex
                res = summary(d["y"][k], s[k], threshold(model))
                print(row(f"P1 {model} {label}", res))
                if m:
                    subset = ("P6 matched" if m[2] else {"fusion_sexbal": "sex-bal",
                              "fusion_sizectrl": "size-ctrl"}.get(m[1], "all"))
                    by_sex[(subset, model, label)][int(m[3])] = res["uar"]
    print("  per sex over seeds, and paired differences (noise about ±1.5 UAR points per sex):")
    for (subset, model, label), seeds in sorted(by_sex.items()):
        u = 100 * np.array(list(seeds.values()))
        sd = f" ± {u.std(ddof=1):4.2f}" if len(u) > 1 else " (one seed)"
        print(f"  {subset:10s} {model:9s} {label:5s} seeds {sorted(seeds)}  UAR {u.mean():5.2f}{sd}")
    for a, b in (("sex-bal", "size-ctrl"), ("size-ctrl", "all")):
        for (subset, model, label), A in sorted(by_sex.items()):
            B = by_sex.get((b, model, label), {}) if subset == a else {}
            common = sorted(set(A) & set(B))
            if common:
                print(f"  {a} − {b} {model:9s} {label:5s} " +
                      ", ".join(f"{100 * (A[s] - B[s]):+.2f}" for s in common) + f"  (seeds {common})")

    print("\n4. Over seeds (mean ± sd of UAR / AUC); expected noise: about ±2 UAR points for P6"
          " (321 per class), ±4 for P2 (57 healthy)")
    for (subset, p, model), seeds in sorted(by_seed.items()):
        u = np.array([r[0]["uar"] for r in seeds.values()])
        a = np.array([r[0]["auc"] for r in seeds.values()])
        if len(u) > 1:   # sample standard deviation over seeds
            print(f"  {subset:10s} {p} {model:9s} seeds {sorted(seeds)}  UAR {100 * u.mean():5.2f} ± "
                  f"{100 * u.std(ddof=1):4.2f}  AUC {100 * a.mean():5.1f} ± {100 * a.std(ddof=1):3.1f}")
        else:
            print(f"  {subset:10s} {p} {model:9s} seeds {sorted(seeds)}  UAR {100 * u[0]:5.2f}  "
                  f"AUC {100 * a[0]:5.1f}  (one seed)")
    print("  paired UAR differences within a seed:")
    for subset in ("all", "P6 matched", "sex-bal", "size-ctrl"):
        for a, b in (("full", "cnn"), ("full", "gmm"), ("full", "age+sex"), ("gmm", "age+sex")):
            A, B = by_seed.get((subset, "P1", a), {}), by_seed.get((subset, "P1", b), {})
            common = sorted(set(A) & set(B))
            if common:
                diff = [100 * (A[s][0]["uar"] - B[s][0]["uar"]) for s in common]
                print(f"  {subset:10s} P1 {a} − {b}: " + ", ".join(f"{x:+.2f}" for x in diff)
                      + f"  (seeds {common})")
    print("  speaker leakage, P5 − P1 UAR within a seed:")
    for (subset, p, model), A in sorted(by_seed.items()):
        B = by_seed.get((subset, "P5", model), {}) if p == "P1" else {}
        common = sorted(set(A) & set(B))
        if common:
            diff = [100 * (B[s][0]["uar"] - A[s][0]["uar"]) for s in common]
            print(f"  {subset:10s} {model:9s} " + ", ".join(f"{x:+.2f}" for x in diff)
                  + f"  (seeds {common})")
    for name, d in runs.items():
        if "P5_fold" in d:
            spk, fold = d["speaker"], d["P5_fold"]
            folds_of = defaultdict(set)
            for s_, f_ in zip(spk, fold):
                folds_of[s_].add(f_)
            exposed = np.array([len(folds_of[s_]) > 1 for s_ in spk])
            print(f"  {name}: {100 * exposed.mean():.1f} % of recordings have their speaker in another "
                  f"P5 fold ({(d['y'][exposed] == 0).sum()} healthy, {(d['y'][exposed] == 1).sum()} "
                  f"pathological); scored on those recordings only:")
            for (p, model), s in sorted(models_of(name, d).items()):
                res = summary(d["y"][exposed], s[exposed], threshold(model))
                print(f"    {p} {model:9s} UAR {100 * res['uar']:5.2f}  sens {100 * res['sens']:5.1f}  "
                      f"spec {100 * res['spec']:5.1f}")

    singing_only(runs, pattern)


def singing_only(runs, pattern):
    """5. Scoring without the 15 sessions whose only diagnosis is 'Gesangsstimme' (singing voice).

    The models were trained with them; they are only left out of the scoring. The age+sex
    reference is treated the same way (fitted on everything, scored without them).
    """
    from vpd.data.svd import build_index
    diag = {str(r["session_id"]): r["diagnosis"].strip() for r in build_index(str(ROOT / "data"))}
    print("\n5. Scoring-only exclusion of the 'Gesangsstimme'-only sessions (models not retrained)")
    for name, d in runs.items():
        if name.startswith("cross"):
            continue
        ids = [str(i) for i in d["ids"]]
        assert all(i in diag for i in ids), f"{name}: ids missing from the SVD index"
        drop = np.array([diag[i] == "Gesangsstimme" for i in ids])
        print(f"{name}: {drop.sum()} such sessions, ages {sorted(d['age'][drop].astype(int).tolist())}")
        scores = models_of(name, d)
        if "P1_fold" in d:
            scores[("P1", "age+sex")] = agesex_scores(d, d["P1_fold"])
        for (p, model), s in sorted(scores.items()):
            thr = threshold(model)
            full = summary(d["y"], s, thr)["uar"]
            kept = summary(d["y"][~drop], s[~drop], thr)["uar"]
            called = int(((s[drop] >= thr) if thr == 0.5 else (s[drop] > thr)).sum())
            print(f"  {p} {model:9s} UAR {100 * full:5.2f} → {100 * kept:5.2f} "
                  f"({100 * (kept - full):+.2f}); called pathological {called}/{drop.sum()}")


if __name__ == "__main__":
    main()
