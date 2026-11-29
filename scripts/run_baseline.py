"""MFCC-GMM baseline under protocol P1 (speaker folds) and P5 (record folds).

    python scripts/run_baseline.py [--components 16]

Features: 13 MFCC + 13 deltas per 25 ms frame, at 16 kHz. Each fold standardizes the features
with training-fold statistics. A recording is called pathological when its mean frame
log-likelihood ratio exceeds a threshold; the threshold is the one that maximizes UAR on the
training recordings of the same fold, so the test fold is never used to tune it.
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpd import config  # noqa: E402
from vpd.data.splits import record_folds, speaker_folds  # noqa: E402
from vpd.data.svd import build_index  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.features.mfcc import deltas, mfcc  # noqa: E402
from vpd.models.gmm_baseline import GMMBaseline  # noqa: E402


def load_16k(path: str) -> np.ndarray:
    with wave.open(path) as w:
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32768.0
    g = np.gcd(config.FS, fs)
    return resample_poly(x, config.FS // g, fs // g)


def features(path: str) -> np.ndarray:
    C = mfcc(load_16k(path), config.FS, n_mfcc=config.N_MFCC, n_mels=config.N_MELS)
    return np.hstack([C, deltas(C, config.DELTA_N)])


def best_threshold(scores, y):
    cands = np.unique(scores)
    return max(cands, key=lambda t: E.uar(y, (scores >= t).astype(int)))


def run(feats, y, folds, k):
    preds = np.zeros(len(y), dtype=int)
    per_fold = []
    for tr, te in folds:
        mu = np.vstack([feats[i] for i in tr]).mean(0)
        sd = np.vstack([feats[i] for i in tr]).std(0) + 1e-8
        z = [(f - mu) / sd for f in feats]
        m = GMMBaseline(k).fit([z[i] for i in tr], y[tr])
        s_tr = np.array([m.score(z[i]) for i in tr])
        t = best_threshold(s_tr, y[tr])
        p = (np.array([m.score(z[i]) for i in te]) >= t).astype(int)
        preds[te] = p
        per_fold.append(E.uar(y[te], p))
    return preds, per_fold


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", type=int, default=16)
    args = ap.parse_args()

    index = build_index("data")
    y = np.array([r["label"] for r in index])
    spk = np.array([r["speaker_id"] for r in index])
    print(f"{len(index)} recordings ({(y == 0).sum()} healthy, {(y == 1).sum()} pathological), "
          f"{len(set(spk))} speakers")
    feats = [features(r["path"]) for r in index]

    for name, folds in [("P1 speaker folds", speaker_folds(y, spk, config.N_FOLDS, config.SEED)),
                        ("P5 record folds ", record_folds(y, config.N_FOLDS, config.SEED))]:
        preds, per_fold = run(feats, y, folds, args.components)
        print(f"{name}: UAR {100 * E.uar(y, preds):.2f} % (folds {100 * np.mean(per_fold):.2f} "
              f"± {100 * np.std(per_fold):.2f}), sens {100 * E.sensitivity(y, preds):.1f} %, "
              f"spec {100 * E.specificity(y, preds):.1f} %, F1 {100 * E.f1(y, preds):.1f} %")


if __name__ == "__main__":
    main()
