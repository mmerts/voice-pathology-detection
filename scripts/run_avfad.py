"""Protocol P7: train on all of SVD at 8 kHz (exactly as P2), test on VOICED and AVFAD.

    python scripts/run_avfad.py [--seed 0]       one seed, scores to runs/avfad_seed<seed>.npz
    python scripts/run_avfad.py --summary         mean over the seeds found in runs/

AVFAD is appended to the test indices only, so training (and therefore the VOICED rows) must
match run_cross.py exactly; the VOICED rows are printed as a check.
Primary AVFAD test set, declared before running: the HSA hospital only (age and site both
uninformative there). Threshold fixed at 0.5 (GMM: 0); nothing is tuned on AVFAD.
Per-speaker scores stay in runs/ (gitignored, AVFAD licence); print aggregates only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_cross import features, svd_8k  # noqa: E402
from run_fusion import train_one  # noqa: E402
from vpd import config  # noqa: E402
from vpd.data import avfad, svd, voiced  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.models.gmm_baseline import GMMBaseline  # noqa: E402

GMM_COMPONENTS = 4      # the P2 rule (most frequent P1 choice)
MODELS = ["age+sex", "gmm", "cnn", "envelope", "source", "full"]


def subsets(site, y):
    return {"VOICED": None, "AVFAD-HSA": site == "HSA", "AVFAD-all": site != ""}


def line(name, y, score, thr):
    pred = (score > thr).astype(int)
    return (f"{name:10s} UAR {100 * E.uar(y, pred):5.1f}  AUC {100 * E.roc_auc(y, score):5.1f}  "
            f"sens {100 * E.sensitivity(y, pred):5.1f}  spec {100 * E.specificity(y, pred):5.1f}")


def run(seed, clean=False):
    S = svd.build_index(str(ROOT / "data"))
    V = voiced.build_index(str(ROOT / "data"))
    A = avfad.build_index(str(ROOT / "data"))
    print(f"train SVD {len(S)}, test VOICED {len(V)}, AVFAD {len(A)} "
          f"(HSA {sum(r['site'] == 'HSA' for r in A)})", flush=True)
    ms, fs_, es, ss = features([lambda p=r["path"]: svd_8k(p) for r in S], "svd")
    mv, fv, ev, sv = features([lambda p=r["path"]: voiced.load(p) for r in V], "voiced")
    ma, fa, ea, sa = features([lambda p=r["path"]: avfad.load(p) for r in A], "avfad")
    if clean:                                # features stay cached on the full index
        keep = svd.clean_positions(S)
        S = [S[i] for i in keep]
        ms, fs_, es, ss = [ms[i] for i in keep], [fs_[i] for i in keep], es[keep], ss[keep]
        print(f"cleaned SVD: {len(S)} recordings", flush=True)

    T = V + A
    y = np.array([r["label"] for r in S] + [r["label"] for r in T])
    spk = np.array([r["speaker_id"] for r in S] + [-1 - i for i in range(len(T))])
    tr, te = np.arange(len(S)), np.arange(len(S), len(S) + len(T))
    nv = len(V)
    out = {"y": y[te], "db": np.array(["VOICED"] * nv + ["AVFAD"] * len(A)),
           "site": np.array([""] * nv + [r["site"] for r in A]),
           "sex": np.array([r["sex"] for r in T]), "age": np.array([r["age"] for r in T], float)}

    from sklearn.linear_model import LogisticRegression
    meta = lambda R: np.array([[r["age"], r["sex"] == "w", r["age"] * (r["sex"] == "w")] for r in R], float)  # noqa: E731
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(meta(S), y[tr])
    out["age+sex"] = lr.decision_function(meta(T))

    mu = np.vstack(fs_).mean(0)
    sd = np.vstack(fs_).std(0) + 1e-8
    g = GMMBaseline(GMM_COMPONENTS, seed).fit([(f - mu) / sd for f in fs_], y[tr])
    out["gmm"] = np.array([g.score((f - mu) / sd) for f in fv + fa])

    mels = ms + mv + ma
    env, src = np.vstack([es, ev, ea]), np.vstack([ss, sv, sa])
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src, "full": np.hstack([env, src])}
    for v, F in feats_of.items():
        out[v] = train_one(v, mels, F, y, spk, tr, te, seed=seed * 100)
        print(f"  trained {v}", flush=True)
    np.savez(ROOT / "runs" / f"avfad{'_clean' if clean else ''}_seed{seed}.npz", **out)
    report([out])


def report(runs):
    o = runs[0]
    y, db, site = o["y"], o["db"], o["site"]
    for name, m in (("VOICED", db == "VOICED"), ("AVFAD-HSA", (db == "AVFAD") & (site == "HSA")),
                    ("AVFAD-all", db == "AVFAD")):
        print(f"--- {name}: n={m.sum()} ({(y[m] == 0).sum()} healthy)  [{len(runs)} seed(s)]")
        for k in MODELS:
            vals = []
            for r in runs:
                s, thr = r[k][m], (0.0 if k in ("gmm", "age+sex") else 0.5)
                p = (s > thr).astype(int)
                vals.append([E.uar(y[m], p), E.roc_auc(y[m], s), E.sensitivity(y[m], p), E.specificity(y[m], p)])
            v = 100 * np.array(vals)
            mean, sdv = v.mean(0), (v.std(0, ddof=1) if len(v) > 1 else 0 * v[0])  # sample sd, as docs/results.md
            print(f"  {k:9s} UAR {mean[0]:5.1f} ± {sdv[0]:3.1f}  AUC {mean[1]:5.1f} ± {sdv[1]:3.1f}  "
                  f"sens {mean[2]:5.1f}  spec {mean[3]:5.1f}")
    # room check: two healthy groups, different sites
    print("--- healthy speakers called healthy (specificity), ESSUA vs HSA")
    for k in MODELS[1:]:
        cells = []
        for st in ("ESSUA", "HSA"):
            m = (db == "AVFAD") & (site == st) & (y == 0)
            thr = 0.0 if k == "gmm" else 0.5
            cells.append(np.mean([100 * (r[k][m] <= thr).mean() for r in runs]))
        print(f"  {k:9s} ESSUA {cells[0]:5.1f}   HSA {cells[1]:5.1f}")


def bootstrap_hsa(runs, B=2000):
    """95 % interval of UAR and AUC on AVFAD-HSA, seed-averaged scores, stratified bootstrap."""
    o = runs[0]
    m = (o["db"] == "AVFAD") & (o["site"] == "HSA")
    y = o["y"][m]
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    rng = np.random.default_rng(0)
    print(f"--- AVFAD-HSA, ensemble (scores averaged over seeds), bootstrap 95 % CI (B={B})")
    for k in MODELS:
        s = np.mean([r[k][m] for r in runs], axis=0)
        thr = 0.0 if k in ("gmm", "age+sex") else 0.5
        p = (s > thr).astype(int)
        U, A = [], []
        for _ in range(B):
            idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
            U.append(E.uar(y[idx], p[idx]))
            A.append(E.roc_auc(y[idx], s[idx]))
        lo = lambda a: 100 * np.percentile(a, [2.5, 97.5])  # noqa: E731
        print(f"  {k:9s} UAR {100 * E.uar(y, p):5.1f} [{lo(U)[0]:.1f}-{lo(U)[1]:.1f}]  "
              f"AUC {100 * E.roc_auc(y, s):5.1f} [{lo(A)[0]:.1f}-{lo(A)[1]:.1f}]")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--svd-clean", action="store_true", help="train on the cleaned SVD set")
    args = ap.parse_args()
    if args.summary:
        pat = "avfad_clean_seed*.npz" if args.svd_clean else "avfad_seed*.npz"
        runs = [dict(np.load(p)) for p in sorted((ROOT / "runs").glob(pat))]
        report(runs)
        bootstrap_hsa(runs)
    else:
        run(args.seed, args.svd_clean)


if __name__ == "__main__":
    main()
