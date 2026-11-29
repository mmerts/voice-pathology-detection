"""P2 with every recording normalized to the same RMS level (post-hoc sensitivity analysis).

    python scripts/run_cross_levelnorm.py --seed 0

Huckvale & Buciuleac (2021) normalized each recording to -20 dB RMS re full scale; our main
pipeline does not normalize the level, and the VOICED log-mel level sits 0.89 SVD standard
deviations above SVD. This script repeats protocol P2 exactly as run_cross.py does, except that
each 8 kHz signal is scaled to RMS 0.1 (-20 dB) before feature extraction. Added after the
unnormalized P2 results were seen; the unnormalized run stays the main result.

Features are cached in data/features/{svd,voiced}_levelnorm_8k.npz; scores go to
runs/crossnorm_seedN.npz. Pitch, jitter, shimmer and the LPC-residual statistics do not depend
on the level, so the source features must equal those of the unnormalized cache (checked).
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
from vpd.data import svd, voiced  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.models.gmm_baseline import GMMBaseline  # noqa: E402

TARGET_RMS = 0.1   # -20 dB re full scale


def normalized(load):
    def f():
        x = load()
        return x * (TARGET_RMS / max(np.sqrt(np.mean(x ** 2)), 1e-12))
    return f


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--components", type=int, default=16)
    args = ap.parse_args()

    S = svd.build_index(str(ROOT / "data"))
    V = voiced.build_index(str(ROOT / "data"))
    ms, fs_, es, ss = features([normalized(lambda p=r["path"]: svd_8k(p)) for r in S], "svd_levelnorm")
    mv, fv, ev, sv = features([normalized(lambda p=r["path"]: voiced.load(p)) for r in V], "voiced_levelnorm")

    # check: level-independent source features equal those of the unnormalized caches
    for name, src in (("svd", ss), ("voiced", sv)):
        with np.load(ROOT / "data" / "features" / f"{name}_8k.npz", allow_pickle=True) as z:
            ref = z["src"]
        diff = np.abs(src - ref).max(axis=0)
        print(f"{name}: max |source feature difference| per feature {np.round(diff, 6).tolist()}")

    lv_s = np.array([m.mean() for m in ms])
    lv_v = np.array([m.mean() for m in mv])
    print(f"mean log-mel level: SVD {lv_s.mean():.2f} (sd {lv_s.std():.2f}), VOICED {lv_v.mean():.2f}; "
          f"offset {(lv_v.mean() - lv_s.mean()) / lv_s.std():.2f} SVD sd")

    y = np.array([r["label"] for r in S] + [r["label"] for r in V])
    spk = np.array([r["speaker_id"] for r in S] + [-1 - i for i in range(len(V))])
    tr, te = np.arange(len(S)), np.arange(len(S), len(S) + len(V))
    yv = y[te]
    out = {"ids": np.array([r["record"] for r in V]), "y": yv,
           "sex": np.array([r["sex"] for r in V]), "age": np.array([r["age"] for r in V], float)}

    mu = np.vstack(fs_).mean(0)
    sd = np.vstack(fs_).std(0) + 1e-8
    g = GMMBaseline(args.components, args.seed).fit([(f - mu) / sd for f in fs_], y[tr])
    score = np.array([g.score((f - mu) / sd) for f in fv])
    out["gmm_score"] = score
    pred = (score > 0).astype(int)
    print(f"P2-norm GMM      UAR {100 * E.uar(yv, pred):.2f} %  sens {100 * E.sensitivity(yv, pred):.1f} "
          f"spec {100 * E.specificity(yv, pred):.1f}  AUC {100 * E.roc_auc(yv, score):.1f} %", flush=True)

    mels = ms + mv
    env, src = np.vstack([es, ev]), np.vstack([ss, sv])
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src, "full": np.hstack([env, src])}
    for v, F in feats_of.items():
        prob = train_one(v, mels, F, y, spk, tr, te, seed=args.seed * 100)
        pred, out[f"{v}_score"] = (prob >= 0.5).astype(int), prob
        print(f"P2-norm {v:9s} UAR {100 * E.uar(yv, pred):.2f} %  sens {100 * E.sensitivity(yv, pred):.1f} "
              f"spec {100 * E.specificity(yv, pred):.1f}  AUC {100 * E.roc_auc(yv, prob):.1f} %", flush=True)
        np.savez(ROOT / "runs" / f"crossnorm_seed{args.seed}.npz", **out)


if __name__ == "__main__":
    main()
