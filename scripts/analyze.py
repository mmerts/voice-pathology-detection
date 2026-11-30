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
    pattern = re.compile(r"(baseline|fusion|fusion_sexbal|fusion_sizectrl|cross|crossnorm)(_matched)?_seed(\d+)")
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
        subset = ("P6 matched" if m[2] else {"fusion_sexbal": "sex-bal", "fusion_sizectrl": "size-ctrl",
                                     "crossnorm": "level-norm"}.get(m[1], "all")) if m else "all"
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
    post_hoc(runs)
    level_norm(runs)
    fusion_vs_gmm(runs)


def fusion_vs_gmm(runs, n_boot=1000):
    """8. Proposed (full fusion) minus baseline (GMM) UAR, same recordings and folds, with a
    95 % interval from resampling speakers."""
    print("\n8. Full fusion − GMM baseline, UAR points [95 % speaker bootstrap]")
    rng = np.random.default_rng(0)
    for name, b in runs.items():
        m = re.fullmatch(r"baseline(_matched)?_seed(\d+)", name)
        f = runs.get(f"fusion{m[1] or ''}_seed{m[2]}") if m else None
        if f is None:
            continue
        for p in ("P1", "P5"):
            kf, kb = f"{p}_full_score", f"{p}_score"
            if kf not in f or kb not in b:
                continue
            y, spk = b["y"], b["speaker"]
            pf, pb = (f[kf] >= 0.5).astype(int), (b[kb] > 0).astype(int)
            uniq = np.unique(spk)
            pos = {s: np.where(spk == s)[0] for s in uniq}
            diffs = []
            for _ in range(n_boot):
                idx = np.concatenate([pos[s] for s in rng.choice(uniq, len(uniq))])
                diffs.append(E.uar(y[idx], pf[idx]) - E.uar(y[idx], pb[idx]))
            d = E.uar(y, pf) - E.uar(y, pb)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"  {name:24s} {p}: {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")


def level_norm(runs):
    """7. P2 with level normalization minus P2 without, paired on the same VOICED recordings (post hoc)."""
    seeds = sorted(int(n[len("crossnorm_seed"):]) for n in runs if n.startswith("crossnorm_seed"))
    if not seeds:
        return
    print("\n7. POST HOC: P2 level-normalized minus unnormalized, per seed (AUC / UAR points)")
    for s in seeds:
        a, b = runs[f"crossnorm_seed{s}"], runs.get(f"cross_seed{s}")
        if b is None:
            continue
        assert np.array_equal(a["ids"], b["ids"])
        cells = []
        for k in sorted(a):
            if k.endswith("_score") and k in b:
                m = k[:-6]
                ra, rb = summary(a["y"], a[k], threshold(m)), summary(b["y"], b[k], threshold(m))
                cells.append(f"{m} {100 * (ra['auc'] - rb['auc']):+.1f}/{100 * (ra['uar'] - rb['uar']):+.1f}")
        print(f"  seed {s}: " + "  ".join(cells))


GROUPS = ("Rekurrensparese", "Hyperfunktionelle Dysphonie", "Laryngitis",
          "Funktionelle Dysphonie", "Dysphonie")   # five most frequent diagnoses (as sole diagnosis
                                                    # 197, 143, 82, 75, 70 of the 1354 recordings)
BANDS = ((0, 30), (30, 45), (45, 60), (60, 120))


def diag_group(diagnosis):
    parts = [d.strip() for d in diagnosis.split(";")]
    if len(parts) > 1:
        return "multiple"
    return parts[0] if parts[0] in GROUPS else "other"


def boot_ci(values, clusters, rng, n=2000):
    """95 % interval of the mean, resampling whole clusters (speakers)."""
    uniq = np.unique(clusters)
    pos = {c: np.where(clusters == c)[0] for c in uniq}
    means = [np.mean(np.concatenate([values[pos[c]] for c in rng.choice(uniq, len(uniq))]))
             for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def post_hoc(runs):
    """6. Post-hoc analyses, added after seeing results; not part of the main table."""
    from vpd.data.svd import build_index
    index = {str(r["session_id"]): r for r in build_index(str(ROOT / "data"))}
    rng = np.random.default_rng(0)
    print("\n6. POST HOC (added after seeing results)")

    # 6a. leakage: P5 - P1 score change on exposed vs non-exposed recordings, per class
    for name, d in runs.items():
        if "P5_fold" not in d or not name.startswith("fusion_seed"):
            continue
        spk, y = d["speaker"], d["y"]
        folds_of, labels_of = defaultdict(set), defaultdict(set)
        for s_, f_, y_ in zip(spk, d["P5_fold"], y):
            folds_of[s_].add(f_)
            labels_of[s_].add(y_)
        exposed = np.array([len(folds_of[s_]) > 1 for s_ in spk])
        mixed = np.array([len(labels_of[s_]) > 1 for s_ in spk])
        print(f"6a. {name}: P5 − P1 change of the score (probability), mean [95 % speaker bootstrap]")
        print(f"    exposed healthy recordings whose speaker also has a pathological recording: "
              f"{(exposed & mixed & (y == 0)).sum()} of {(exposed & (y == 0)).sum()}")
        for model in ("cnn", "envelope", "source", "full"):
            k1, k5 = f"P1_{model}_score", f"P5_{model}_score"
            if k1 not in d or k5 not in d:
                continue
            delta = d[k5] - d[k1]
            parts = []
            for c, cname in ((1, "path"), (0, "healthy")):
                for e, ename in ((True, "exposed"), (False, "not exp.")):
                    k = (y == c) & (exposed == e)
                    lo, hi = boot_ci(delta[k], spk[k], rng, 500)
                    parts.append(f"{cname} {ename} {delta[k].mean():+.3f} [{lo:+.3f}, {hi:+.3f}] n={k.sum()}")
            print(f"    {model:9s} " + " | ".join(parts))
            # leakage = extra change on exposed pathological recordings (the two groups share no
            # speaker, so their bootstrap draws are independent)
            ke, kn = (y == 1) & exposed, (y == 1) & ~exposed
            ex = [np.mean(delta[ke][rng.integers(0, ke.sum(), ke.sum())])
                  - np.mean(delta[kn][rng.integers(0, kn.sum(), kn.sum())]) for _ in range(2000)]
            print(f"    {'':9s} excess on exposed pathological: {delta[ke].mean() - delta[kn].mean():+.3f} "
                  f"[{np.percentile(ex, 2.5):+.3f}, {np.percentile(ex, 97.5):+.3f}] (recording bootstrap)")

    # 6b-c. sensitivity/specificity by age band (P1), and the Gesangsstimme-only sessions
    for name, d in runs.items():
        if not name.startswith("fusion_seed"):
            continue
        y, age = d["y"], d["age"]
        scores = {m: s for (p, m), s in models_of(name, d).items() if p == "P1"}
        scores["age+sex"] = agesex_scores(d, d["P1_fold"])
        print(f"6b. {name} P1 by age band: sens / spec (n path / n healthy)")
        for lo, hi in BANDS:
            k = (age >= lo) & (age < hi)
            cells = []
            for model, s in sorted(scores.items()):
                r = summary(y[k], s[k], threshold(model))
                cells.append(f"{model} {100 * r['sens']:4.0f}/{100 * r['spec']:4.0f}")
            print(f"    {lo:2d}–{hi - 1:3d} ({(y[k] == 1).sum():4d}/{(y[k] == 0).sum():3d}): " + "  ".join(cells))
        sing = np.array([index[str(i)]["diagnosis"].strip() == "Gesangsstimme" for i in d["ids"]])
        same_age = (y == 1) & ~sing & (age >= 20) & (age <= 43)
        cells = []
        for model, s in sorted(scores.items()):
            hit = (s >= 0.5) if threshold(model) == 0.5 else (s > 0)
            cells.append(f"{model} {hit[sing].sum()}/{sing.sum()} vs {100 * hit[same_age].mean():.0f} %")
        print(f"6c. Gesangsstimme-only called pathological vs sensitivity on other patients aged 20–43 "
              f"(n={same_age.sum()}): " + "  ".join(cells))

    # 6d-e. P6: diagnosis mix, standardized sensitivity, P1 models on the same recordings
    for name, d in runs.items():
        m = re.fullmatch(r"fusion_matched_seed(\d+)", name)
        if not m or f"fusion_seed{m[1]}" not in runs:
            continue
        full = runs[f"fusion_seed{m[1]}"]
        groups_all = np.array([diag_group(index[str(i)]["diagnosis"]) for i in full["ids"]])
        groups_p6 = np.array([diag_group(index[str(i)]["diagnosis"]) for i in d["ids"]])
        pos = {str(i): j for j, i in enumerate(full["ids"])}
        rows = np.array([pos[str(i)] for i in d["ids"]])
        names = list(GROUPS) + ["multiple", "other"]
        w_all = np.array([(groups_all[full["y"] == 1] == g).mean() for g in names])
        w_p6 = np.array([(groups_p6[d["y"] == 1] == g).mean() for g in names])
        print(f"6d. {name}: pathological mix all vs P6 (%): " + ", ".join(
            f"{g} {100 * a:.0f}/{100 * b:.0f}" for g, a, b in zip(names, w_all, w_p6)))
        for (p, model), s in sorted(models_of(name, d).items()):
            if p != "P1":
                continue
            hit6 = s >= 0.5
            sens_g = np.array([hit6[(d["y"] == 1) & (groups_p6 == g)].mean()
                               if ((d["y"] == 1) & (groups_p6 == g)).any() else np.nan for g in names])
            ok = ~np.isnan(sens_g)
            std = np.sum(sens_g[ok] * w_all[ok]) / w_all[ok].sum()
            s1 = full.get(f"P1_{model}_score")
            same = summary(d["y"], s1[rows], 0.5) if s1 is not None else None
            own = summary(d["y"], s, 0.5)
            print(f"    {model:9s} P6 sens {100 * own['sens']:.1f}, reweighted to all-data mix "
                  f"{100 * std:.1f} | same {len(rows)} recordings: P6-trained UAR {100 * own['uar']:.2f}"
                  + (f", P1-trained UAR {100 * same['uar']:.2f}" if same else ""))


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
