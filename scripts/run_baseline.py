"""MFCC-GMM baseline under protocol P1 (speaker folds) and P5 (record folds).

    python scripts/run_baseline.py [--components 16]

Features: 13 MFCC + 13 deltas per 25 ms frame, at 16 kHz. Each fold standardizes the features
with training-fold statistics. As in the proposal, a recording goes to the class with the larger
log-likelihood over its frames (log-likelihood ratio > 0), and the number of mixture components
is chosen by an inner speaker-independent cross-validation on the training fold.
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpd import config  # noqa: E402
from vpd.data.splits import age_sex_matched, record_folds, speaker_folds  # noqa: E402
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


COMPONENTS = (4, 8, 16, 32)


def save_meta(index):
    """Per-recording columns stored next to the scores, for later analyses (P3, AUC)."""
    return {"ids": np.array([r["session_id"] for r in index]),
            "y": np.array([r["label"] for r in index]),
            "speaker": np.array([r["speaker_id"] for r in index]),
            "sex": np.array([r["sex"] for r in index]),
            "age": np.array([r["age"] for r in index], dtype=float)}


def score_path(model, args):
    d = Path(__file__).resolve().parents[1] / "runs"
    d.mkdir(exist_ok=True)
    return d / f"{model}{'_matched' if args.matched else ''}_seed{args.seed}.npz"


def fit_predict(feats, y, tr, te, k):
    mu = np.vstack([feats[i] for i in tr]).mean(0)
    sd = np.vstack([feats[i] for i in tr]).std(0) + 1e-8
    m = GMMBaseline(k).fit([(feats[i] - mu) / sd for i in tr], y[tr])
    return np.array([m.score((feats[i] - mu) / sd) for i in te])   # LLR; decision is LLR > 0


def choose_components(feats, y, spk, tr):
    inner = speaker_folds(y[tr], spk[tr], 3, config.SEED)
    def inner_uar(k):
        pred = np.zeros(len(tr), dtype=int)
        for itr, ite in inner:
            pred[ite] = fit_predict(feats, y, tr[itr], tr[ite], k) > 0
        return E.uar(y[tr], pred)
    return max(COMPONENTS, key=inner_uar)


def run(feats, y, spk, folds, fixed_k=None):
    scores, fold_of = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    per_fold, chosen = [], []
    for f, (tr, te) in enumerate(folds):
        k = fixed_k or choose_components(feats, y, spk, tr)
        chosen.append(k)
        scores[te], fold_of[te] = fit_predict(feats, y, tr, te, k), f
        per_fold.append(E.uar(y[te], (scores[te] > 0).astype(int)))
    return scores, fold_of, per_fold, chosen


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", type=int, default=None,
                    help="fix the number of components instead of choosing it per fold")
    ap.add_argument("--seed", type=int, default=config.SEED,
                    help="seed for the folds, the matched subset and the models")
    ap.add_argument("--matched", action="store_true",
                    help="use the age- and sex-matched subset (P6) instead of all recordings")
    args = ap.parse_args()

    index = build_index("data")
    if args.matched:
        keep = age_sex_matched(np.array([r["age"] for r in index]), np.array([r["sex"] for r in index]),
                               np.array([r["label"] for r in index]), seed=args.seed)
        index = [index[i] for i in keep]
    y = np.array([r["label"] for r in index])
    spk = np.array([r["speaker_id"] for r in index])
    print(f"{len(index)} recordings ({(y == 0).sum()} healthy, {(y == 1).sum()} pathological), "
          f"{len(set(spk))} speakers")
    feats = [features(r["path"]) for r in index]

    out = save_meta(index)
    for name, folds in [("P1", speaker_folds(y, spk, config.N_FOLDS, args.seed)),
                        ("P5", record_folds(y, config.N_FOLDS, args.seed))]:
        scores, fold_of, per_fold, chosen = run(feats, y, spk, folds, args.components)
        preds = (scores > 0).astype(int)
        out[f"{name}_score"], out[f"{name}_fold"] = scores, fold_of
        print(f"{name}: components {chosen}, UAR {100 * E.uar(y, preds):.2f} % (folds {100 * np.mean(per_fold):.2f} "
              f"± {100 * np.std(per_fold):.2f}), sens {100 * E.sensitivity(y, preds):.1f} %, "
              f"spec {100 * E.specificity(y, preds):.1f} %, F1 {100 * E.f1(y, preds):.1f} %, "
              f"AUC {100 * E.roc_auc(y, scores):.1f} %", flush=True)
        np.savez(score_path("baseline", args), **out)


if __name__ == "__main__":
    main()
