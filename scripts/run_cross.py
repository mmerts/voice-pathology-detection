"""Protocol P2: train on all of SVD resampled to 8 kHz, test once on VOICED (8 kHz).

    python scripts/run_cross.py [--seed 0]

No VOICED recording is used for training, tuning or early stopping: early stopping uses
held-out SVD speakers, the GMM size is fixed to the value chosen most often under P1.
Reference rows: a logistic regression on age and sex, trained on SVD and applied to VOICED.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_fusion import FEATURE_VERSION, train_one  # noqa: E402
from vpd import config  # noqa: E402
from vpd.data import svd, voiced  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.features.mfcc import deltas, mfcc  # noqa: E402
from vpd.features.recording import ENVELOPE, SOURCE, handcrafted, log_mel  # noqa: E402
from vpd.models.gmm_baseline import GMMBaseline  # noqa: E402

FS = config.FS_CROSS
LPC_ORDER = 10


def svd_8k(path):
    import wave
    with wave.open(path) as w:
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32768.0
    g = np.gcd(FS, fs)
    return resample_poly(x, FS // g, fs // g)


def features(signals, name):
    cache = ROOT / "data" / "features" / f"{name}_8k.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if int(z["version"]) == FEATURE_VERSION and len(z["env"]) == len(signals):
            return list(z["mels"]), list(z["frames"]), z["env"], z["src"]
    mels, frames, env, src = [], [], [], []
    for k, load in enumerate(signals, 1):
        x = load()
        mels.append(log_mel(x, FS).astype(np.float32))
        C = mfcc(x, FS, n_mfcc=config.N_MFCC, n_mels=config.N_MELS)
        frames.append(np.hstack([C, deltas(C, config.DELTA_N)]))
        h = handcrafted(x, FS, LPC_ORDER)
        env.append(h[ENVELOPE])
        src.append(h[SOURCE])
        if k % 200 == 0:
            print(f"  {name} features {k}/{len(signals)}", flush=True)
    obj = lambda L: np.array(L + [None], dtype=object)[:-1]  # noqa: E731  (ragged arrays)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, version=FEATURE_VERSION, mels=obj(mels), frames=obj(frames),
             env=np.array(env), src=np.array(src))
    return mels, frames, np.array(env), np.array(src)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--components", type=int, default=16)
    ap.add_argument("--svd-clean", action="store_true",
                    help="train on the cleaned SVD set (docs/svd_cleaning.md); writes cross_clean_seed*.npz")
    args = ap.parse_args()

    S = svd.build_index(str(ROOT / "data"))
    V = voiced.build_index(str(ROOT / "data"))
    print(f"train SVD {len(S)} recordings, test VOICED {len(V)} "
          f"({sum(r['label'] == 0 for r in V)} healthy)")
    ms, fs_, es, ss = features([lambda p=r["path"]: svd_8k(p) for r in S], "svd")
    mv, fv, ev, sv = features([lambda p=r["path"]: voiced.load(p) for r in V], "voiced")
    if args.svd_clean:                       # features stay cached on the full index
        keep = svd.clean_positions(S)
        S = [S[i] for i in keep]
        ms, fs_, es, ss = [ms[i] for i in keep], [fs_[i] for i in keep], es[keep], ss[keep]
        print(f"cleaned SVD: {len(S)} recordings")

    y = np.array([r["label"] for r in S] + [r["label"] for r in V])
    spk = np.array([r["speaker_id"] for r in S] + [-1 - i for i in range(len(V))])
    tr, te = np.arange(len(S)), np.arange(len(S), len(S) + len(V))
    yv = y[te]

    # reference: age and sex only
    from sklearn.linear_model import LogisticRegression
    meta = lambda R: np.array([[r["age"], r["sex"] == "w", r["age"] * (r["sex"] == "w")] for r in R], float)  # noqa: E731
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(meta(S), y[tr])
    pred, score = lr.predict(meta(V)), lr.decision_function(meta(V))
    out = {"ids": np.array([r["record"] for r in V]), "y": yv,
           "sex": np.array([r["sex"] for r in V]), "age": np.array([r["age"] for r in V], float),
           "agesex_score": score}
    print(f"P2 age+sex  UAR {100 * E.uar(yv, pred):.2f} %  AUC {100 * E.roc_auc(yv, score):.1f} %")

    # baseline GMM
    mu = np.vstack(fs_).mean(0)
    sd = np.vstack(fs_).std(0) + 1e-8
    g = GMMBaseline(args.components, args.seed).fit([(f - mu) / sd for f in fs_], y[tr])
    score = np.array([g.score((f - mu) / sd) for f in fv])
    pred, out["gmm_score"] = (score > 0).astype(int), score
    print(f"P2 GMM      UAR {100 * E.uar(yv, pred):.2f} %  sens {100 * E.sensitivity(yv, pred):.1f} "
          f"spec {100 * E.specificity(yv, pred):.1f}  AUC {100 * E.roc_auc(yv, score):.1f} %")

    mels = ms + mv
    env, src = np.vstack([es, ev]), np.vstack([ss, sv])
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src, "full": np.hstack([env, src])}
    for v, F in feats_of.items():
        prob = train_one(v, mels, F, y, spk, tr, te, seed=args.seed * 100)
        pred, out[f"{v}_score"] = (prob >= 0.5).astype(int), prob
        print(f"P2 {v:9s} UAR {100 * E.uar(yv, pred):.2f} %  sens {100 * E.sensitivity(yv, pred):.1f} "
              f"spec {100 * E.specificity(yv, pred):.1f}  AUC {100 * E.roc_auc(yv, prob):.1f} %", flush=True)
        np.savez(ROOT / "runs" / f"cross{'_clean' if args.svd_clean else ''}_seed{args.seed}.npz", **out)


if __name__ == "__main__":
    main()
