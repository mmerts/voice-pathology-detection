"""Protocol P8: train on the cleaned SVD at 8 kHz exactly as P7, test on VOICED and PVQD.

    python -P scripts/run_pvqd.py --seed 0        scores to $VPD_RUNS_DIR or runs/pvqd_clean_seed0.npz
    python -P scripts/run_pvqd.py --summary       primary result over the seeds found in runs/

Frozen rules: docs/pvqd_protocol.md. Primary set: site LA, adults (the only PVQD site with both
classes). All labelled adults are scored too, but there site and equipment are confounded with
the label, so that row is descriptive only. VOICED rows are a reproducibility check against
runs/cross_clean_seed*.npz.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_cross import features, svd_8k  # noqa: E402
from run_fusion import train_one  # noqa: E402
from vpd.data import pvqd, svd, voiced  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.models.gmm_baseline import GMMBaseline  # noqa: E402

GMM_COMPONENTS = 4
MODELS = ["age+sex", "gmm", "cnn", "envelope", "source", "full"]
B = 20000


def pvqd_index():
    """Labelled adults whose /a/ segment is found (rule in docs/pvqd_protocol.md)."""
    keep, dropped = [], []
    for r in pvqd.build_index(str(ROOT / "data")):
        seg, _ = pvqd.segment(pvqd.resampled(r["path"]), 8000)
        (keep if seg is not None else dropped).append(r)
    return keep, dropped


def run(seed):
    S = svd.build_index(str(ROOT / "data"))
    V = voiced.build_index(str(ROOT / "data"))
    P, dropped = pvqd_index()
    la = [r for r in dropped if r["site"] == "LA"]
    print(f"PVQD: {len(P)} adults with an /a/ segment, {len(dropped)} without "
          f"(LA: {sum(r['label'] == 0 for r in la)} healthy, {sum(r['label'] == 1 for r in la)} pathological)",
          flush=True)
    ms, fs_, es, ss = features([lambda p=r["path"]: svd_8k(p) for r in S], "svd")
    mv, fv, ev, sv = features([lambda p=r["path"]: voiced.load(p) for r in V], "voiced")
    mp, fp, ep, sp = features([lambda p=r["path"]: pvqd.load(p) for r in P], "pvqd")
    keep = svd.clean_positions(S)
    S = [S[i] for i in keep]
    ms, fs_, es, ss = [ms[i] for i in keep], [fs_[i] for i in keep], es[keep], ss[keep]
    print(f"cleaned SVD: {len(S)} recordings", flush=True)

    T = V + P
    y = np.array([r["label"] for r in S] + [r["label"] for r in T])
    spk = np.array([r["speaker_id"] for r in S] + [-1 - i for i in range(len(T))])
    tr, te = np.arange(len(S)), np.arange(len(S), len(S) + len(T))
    nv = len(V)
    out = {"ids": np.array([r["record"] for r in V] + [r["record"] for r in P]), "y": y[te],
           "db": np.array(["VOICED"] * nv + ["PVQD"] * len(P)),
           "site": np.array([""] * nv + [r["site"] for r in P]),
           "sex": np.array([r["sex"] for r in T]), "age": np.array([r["age"] for r in T], float)}

    from sklearn.linear_model import LogisticRegression
    meta = lambda R: np.array([[r["age"], r["sex"] == "w", r["age"] * (r["sex"] == "w")] for r in R], float)  # noqa: E731
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(meta(S), y[tr])
    out["age+sex"] = lr.decision_function(meta(T))

    mu = np.vstack(fs_).mean(0)
    sd = np.vstack(fs_).std(0) + 1e-8
    g = GMMBaseline(GMM_COMPONENTS, seed).fit([(f - mu) / sd for f in fs_], y[tr])
    out["gmm"] = np.array([g.score((f - mu) / sd) for f in fv + fp])

    mels = ms + mv + mp
    env, src = np.vstack([es, ev, ep]), np.vstack([ss, sv, sp])
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src, "full": np.hstack([env, src])}
    for v, F in feats_of.items():
        out[v] = train_one(v, mels, F, y, spk, tr, te, seed=seed * 100)
        print(f"  trained {v}", flush=True)
    d = Path(os.environ.get("VPD_RUNS_DIR") or ROOT / "runs")
    np.savez(d / f"pvqd_clean_seed{seed}.npz", **out)
    for name, m in (("VOICED", out["db"] == "VOICED"), ("PVQD-LA", out["site"] == "LA"),
                    ("PVQD-all (confounded)", out["db"] == "PVQD")):
        yy = out["y"][m]
        print(f"--- {name}: n={m.sum()} ({(yy == 0).sum()} healthy)")
        for k in MODELS:
            print(f"  {k:9s} AUC {100 * E.roc_auc(yy, out[k][m]):5.1f}")


def summary():
    runs = [np.load(p, allow_pickle=True) for p in sorted((ROOT / "runs").glob("pvqd_clean_seed*.npz"))]
    o = runs[0]
    for r in runs:
        assert np.array_equal(r["ids"], o["ids"]) and np.array_equal(r["y"], o["y"])
    for title, m in (("PVQD-LA (primary)", o["site"] == "LA"),
                     ("PVQD-LA without 'Y' cases (sensitivity)",
                      (o["site"] == "LA") & ~np.isin(o["ids"], SENS_DROP())),
                     ("PVQD-all (descriptive, site-confounded)", o["db"] == "PVQD")):
        y = o["y"][m]
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if not len(pos) or not len(neg):
            print(f"--- {title}: only one class left ({len(neg)} healthy / {len(pos)} pathological), not computable")
            continue
        rng = np.random.default_rng(0)
        draws = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B)]
        auc = lambda k, i: np.mean([E.roc_auc(y[i], r[k][m][i]) for r in runs])  # noqa: E731
        full = np.arange(len(y))
        base = np.array([auc("age+sex", i) for i in draws])
        lo, hi = 100 * np.percentile(base, [2.5, 97.5])
        print(f"--- {title}: n={len(y)} ({len(neg)} healthy / {len(pos)} pathological), seeds={len(runs)}, B={B}")
        print(f"  age+sex   AUC {100 * auc('age+sex', full):5.1f} [{lo:5.1f}, {hi:5.1f}]")
        for k in MODELS[1:]:
            a = np.array([auc(k, i) for i in draws])
            d = 100 * (a - base)
            alo, ahi = 100 * np.percentile(a, [2.5, 97.5])
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            tag = "Bonferroni" if p < 0.01 else ("p<0.05 uncorrected" if p < 0.05 else "n.s.")
            print(f"  {k:9s} AUC {100 * auc(k, full):5.1f} [{alo:5.1f}, {ahi:5.1f}]  "
                  f"model - age+sex {100 * (auc(k, full) - auc('age+sex', full)):+5.1f} "
                  f"[{dlo:+5.1f}, {dhi:+5.1f}]  p={p:.4f} {tag}")
    vo = o["db"] == "VOICED"
    for k in ("gmm", "envelope", "source", "cnn", "full"):
        same = []
        for seed, r in enumerate(runs):      # file names sort as seed 0, 1, 2
            c = np.load(ROOT / "runs" / f"cross_clean_seed{seed}.npz")
            same.append(bool(np.allclose(r[k][vo], c[f"{k}_score"], atol=1e-5)))
        print(f"  VOICED reproduces cross_clean, {k}: {same}")


def SENS_DROP():
    return np.array([r["record"] for r in pvqd.build_index(str(ROOT / "data")) if r["diagnosis"].lower() == "y"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    summary() if args.summary else run(args.seed)


if __name__ == "__main__":
    main()
