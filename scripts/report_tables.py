"""Numbers quoted in the final report (docs/report/report.tex), from the saved scores of the cleaned-SVD runs.

    python -P scripts/report_tables.py            prints every table of the report
    python -P scripts/report_tables.py --figure   also writes docs/report/fig_auc.pdf

Reads runs/*_clean*_seed{0,1,2}.npz only; nothing is trained except the age+sex logistic regression.
UAR and AUC in %, mean over three seeds. Thresholds: GMM and age+sex score > 0, neural models >= 0.5.
Intervals: class-stratified bootstrap of the test recordings (one per speaker), the same draw for
all models and, where the seeds share a test set, for all seeds; matched subsets differ by seed,
so there the bounds of the three seeds are averaged.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vpd.eval import metrics as E  # noqa: E402

SEEDS = (0, 1, 2)
MODELS = ["age+sex", "gmm", "cnn", "envelope", "source", "full"]
B = 2000


def fast_auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return 100 * (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fast_uar(y, p):
    return 50 * (p[y == 1].mean() + 1 - p[y == 0].mean())


def agesex_cv(d):
    """Logistic regression on age, sex and their product, on the folds of the audio models."""
    from sklearn.linear_model import LogisticRegression
    w = (d["sex"] == "w").astype(float)
    X = np.c_[d["age"] / 50, w, d["age"] / 50 * w]
    s = np.zeros(len(w))
    for f in np.unique(d["P1_fold"]):
        te = d["P1_fold"] == f
        s[te] = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[~te], d["y"][~te]).decision_function(X[te])
    return s


def load(name):
    return dict(np.load(ROOT / "runs" / name, allow_pickle=True))


def sets():
    """{test set: [per seed (y, sex, {model: score})]}"""
    out = {}
    for title, tag in (("SVD", ""), ("SVD matched", "_matched"), ("SVD matched+period", "_matchedyear")):
        rows = []
        for s in SEEDS:
            f, g = load(f"fusion_clean{tag}_seed{s}.npz"), load(f"baseline_clean{tag}_seed{s}.npz")
            assert np.array_equal(f["ids"], g["ids"]) and np.array_equal(f["P1_fold"], g["P1_fold"])
            sc = {"age+sex": agesex_cv(f), "gmm": g["P1_score"]}
            sc.update({m: f[f"P1_{m}_score"] for m in MODELS[2:]})
            rows.append((f["y"], f["sex"], sc))
        out[title] = rows
    rows = []
    for s in SEEDS:
        d = load(f"cross_clean_seed{s}.npz")
        rows.append((d["y"], d["sex"], {m: d[("agesex" if m == "age+sex" else m) + "_score"] for m in MODELS}))
    out["VOICED"] = rows
    if not (ROOT / "runs" / "avfad_clean_seed0.npz").exists():
        print("AVFAD runs not found (data on request): skipped")
        return out
    rows = []
    for s in SEEDS:
        d = load(f"avfad_clean_seed{s}.npz")
        m = (d["db"] == "AVFAD") & (d["site"] == "HSA")
        rows.append((d["y"][m], d["sex"][m], {k: d[k][m] for k in MODELS}))
    out["AVFAD-HSA"] = rows
    return out


def pred(model, s):
    return (s > 0 if model in ("age+sex", "gmm") else s >= 0.5).astype(float)


def boot(rows, shared):
    """Bootstrap draws of (UAR, AUC) per model, shape (n_models, 2, B, n_seeds)."""
    rng = np.random.default_rng(0)
    res = np.zeros((len(MODELS), 2, B, len(rows)))
    P = [{m: pred(m, sc[m]) for m in MODELS} for _, _, sc in rows]
    for b in range(B):
        for j, (y, _, sc) in enumerate(rows):
            if j == 0 or not shared:
                pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            yi = y[i]
            for k, m in enumerate(MODELS):
                res[k, 0, b, j] = fast_uar(yi, P[j][m][i])
                res[k, 1, b, j] = fast_auc(yi, sc[m][i])
    return res


def interval(x, shared):
    return np.percentile(x.mean(1), [2.5, 97.5]) if shared else np.percentile(x, [2.5, 97.5], axis=0).mean(1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    auc_ci = {}
    for title, rows in sets().items():
        shared = "matched" not in title
        y = rows[0][0]
        print(f"\n=== {title}: n={len(y)} ({int((y == 0).sum())} healthy / {int(y.sum())} pathological)")
        R = boot(rows, shared)
        point = np.array([[[fast_uar(y, pred(m, sc[m])), fast_auc(y, sc[m])] for y, _, sc in rows] for m in MODELS])
        for k, m in enumerate(MODELS):
            u, a = point[k, :, 0], point[k, :, 1]
            cu, ca = interval(R[k, 0], shared), interval(R[k, 1], shared)
            auc_ci[title, m] = (a.mean(), *ca)
            x = np.mean([[100 * E.sensitivity(y, pred(m, s[m])), 100 * E.specificity(y, pred(m, s[m])),
                          100 * E.f1(y, pred(m, s[m]))] for y, _, s in rows], axis=0)
            print(f"  {m:9s} UAR {u.mean():5.1f} ± {u.std(ddof=1):3.1f} [{cu[0]:.1f}, {cu[1]:.1f}]  "
                  f"AUC {a.mean():5.1f} ± {a.std(ddof=1):3.1f} [{ca[0]:.1f}, {ca[1]:.1f}]  "
                  f"sens {x[0]:.1f} spec {x[1]:.1f} F1 {x[2]:.1f}")
        ix = MODELS.index
        for a, b in (("full", "gmm"), ("full", "cnn"), ("cnn", "gmm"), ("gmm", "age+sex"), ("cnn", "age+sex"),
                     ("envelope", "age+sex"), ("source", "age+sex"), ("full", "age+sex")):
            for q, name in enumerate(("UAR", "AUC")):
                d = R[ix(a), q] - R[ix(b), q]
                lo, hi = interval(d, shared)
                est = (point[ix(a), :, q] - point[ix(b), :, q]).mean()
                p = f"  p={min(1, 2 * min((d.mean(1) <= 0).mean(), (d.mean(1) >= 0).mean())):.3f}" if shared else ""
                print(f"    {a} - {b:8s} {name} {est:+5.1f} [{lo:+.1f}, {hi:+.1f}]{p}")
        if title == "SVD":
            for sx, nm in (("m", "men"), ("w", "women")):
                for m in MODELS:
                    v = [(fast_uar(y[x == sx], pred(m, s[m])[x == sx]), fast_auc(y[x == sx], s[m][x == sx])) for y, x, s in rows]
                    print(f"    {nm:5s} {m:9s} UAR {np.mean(v, 0)[0]:.1f}  AUC {np.mean(v, 0)[1]:.1f}")
                y, x, _ = rows[0]
                print(f"    {nm}: {int((y[x == sx] == 0).sum())} healthy / {int(y[x == sx].sum())} pathological")
    checks()
    if args.figure:
        figure(auc_ci)


def checks():
    """Smaller numbers quoted in the text of the report."""
    from scipy.stats import norm
    print("\n=== Trained on all cleaned SVD, scored on the matched subsets (AUC); age-only AUC of the subsets")
    for tag in ("_matched", "_matchedyear"):
        v = {m: [] for m in MODELS[1:]}
        ages = []
        for s in SEEDS:
            ids = load(f"fusion_clean{tag}_seed{s}.npz")
            ages.append(fast_auc(ids["y"], ids["age"]))
            for m in v:
                d = load(f"{'baseline' if m == 'gmm' else 'fusion'}_clean_seed{s}.npz")
                k = np.isin(d["ids"], ids["ids"])
                v[m].append(fast_auc(d["y"][k], d["P1_score" if m == "gmm" else f"P1_{m}_score"][k]))
        print(f"  {tag[1:]:12s} age only {np.mean(ages):.1f} | " + "  ".join(f"{m} {np.mean(x):.1f}" for m, x in v.items()))
    if (ROOT / "runs" / "avfad_clean_seed0.npz").exists():
        print("=== AVFAD-HSA against chance: DeLong 99 % interval of the seed-mean AUC (0.05 / 5 models)")
        runs = [load(f"avfad_clean_seed{s}.npz") for s in SEEDS]
        k = (runs[0]["db"] == "AVFAD") & (runs[0]["site"] == "HSA")
        y = runs[0]["y"][k]
        for m in MODELS[1:]:
            d1, d0 = [], []
            for d in runs:
                p, n = d[m][k][y == 1], d[m][k][y == 0]
                M = (p[:, None] > n) + 0.5 * (p[:, None] == n)
                d1.append(M.mean(1))
                d0.append(M.mean(0))
            d1, d0 = np.mean(d1, 0), np.mean(d0, 0)
            se = np.sqrt(d1.var(ddof=1) / len(d1) + d0.var(ddof=1) / len(d0))
            z = norm.ppf(0.995)
            print(f"  {m:9s} {100 * d1.mean():.1f} [{100 * (d1.mean() - z * se):.1f}, {100 * (d1.mean() + z * se):.1f}]")
    import re
    from vpd.data import svd
    hint = re.compile(r"post|\bnach\b|Z\.? ?n\.|operiert|\bOP\b|Botox|Therapie|[2-9]\. ?Aufn|zweite Aufn", re.I)
    index = svd.build_index(str(ROOT / "data"))
    ids = [index[i]["session_id"] for i in svd.clean_positions(index) if hint.search(index[i]["note"])]
    if ids:
        print(f"=== {len(ids)} cleaned-SVD speakers whose note hints at treatment, surgery or a cause: AUC without them")
        for tag in ("", "_matched", "_matchedyear"):
            for m in MODELS[1:]:
                a, b = [], []
                for s in SEEDS:
                    d = load(f"{'baseline' if m == 'gmm' else 'fusion'}_clean{tag}_seed{s}.npz")
                    x, k = d["P1_score" if m == "gmm" else f"P1_{m}_score"], ~np.isin(d["ids"], ids)
                    a.append(fast_auc(d["y"], x))
                    b.append(fast_auc(d["y"][k], x[k]))
                print(f"  {(tag or '_all')[1:]:12s} {m:9s} {np.mean(a):.1f} -> {np.mean(b):.1f}")


def figure(ci):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42})
    panels = [("SVD", "SVD"), ("SVD matched", "SVD\nmatched"), ("VOICED", "VOICED"),
              ("AVFAD-HSA", "AVFAD\nHSA")]
    names = {"age+sex": "age + sex", "gmm": "GMM (baseline)", "cnn": "CNN", "envelope": "envelope MLP",
             "source": "source MLP", "full": "full fusion"}
    panels = [q for q in panels if (q[0], "gmm") in ci]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.5, 1.75), sharey=True, sharex=True)
    for a, (key, title) in zip(ax, panels):
        a.axvline(50, color="#8a8a86", lw=0.7, ls=(0, (3, 2)), zorder=0)
        for k, m in enumerate(MODELS):
            v, lo, hi = ci[key, m]
            c, mk = ("#eb6834", "D") if m == "age+sex" else ("#2a78d6", "o")
            a.plot([lo, hi], [k, k], color=c, lw=1.3, solid_capstyle="round")
            a.plot(v, k, mk, color=c, ms=4, mec="white", mew=0.5)
        a.set_title(title, fontsize=7, color="#0b0b0b")
        a.set_yticks(range(len(MODELS)), [names[m] for m in MODELS])
        a.set_xlim(33, 95)
        a.set_xticks([50, 70, 90])
        a.tick_params(length=0, colors="#3b3b39")
        a.grid(axis="x", color="#e4e4e0", lw=0.5)
        a.set_axisbelow(True)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].invert_yaxis()
    fig.supxlabel("AUC (%)", fontsize=7, y=0.01)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.05, 1, 1))
    out = ROOT / "docs" / "report" / "fig_auc.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
