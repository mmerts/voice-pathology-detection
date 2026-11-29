"""P3, second part: P1 repeated with a sex-balanced training set (proposal, experiment E3).

    python scripts/run_sexbal.py --mode balanced --seed 0
    python scripts/run_sexbal.py --mode random   --seed 0   # size-matched control
    python scripts/run_sexbal.py --mode none --variants envelope   # must reproduce run_fusion P1

Within each training fold and each class, the larger sex group is subsampled to the size of the
smaller one ("balanced"). Balancing removes training data, so "random" draws a training set of
the same size per class without regard to sex; the difference between the two is the effect of
balancing itself. Test folds are those of run_fusion.py (same seed), and are never changed.
Scores go to runs/fusion_sexbal_seedN.npz or runs/fusion_sizectrl_seedN.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_baseline import save_meta  # noqa: E402
from run_fusion import cached_features, train_one  # noqa: E402
from vpd import config  # noqa: E402
from vpd.data.splits import speaker_folds  # noqa: E402
from vpd.data.svd import build_index  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402

OUT = {"balanced": "fusion_sexbal", "random": "fusion_sizectrl", "none": "fusion_nobal"}


def subsample(tr, y, sex, mode, rng):
    if mode == "none":
        return tr
    keep = []
    for c in (0, 1):
        groups = [tr[(y[tr] == c) & (sex[tr] == s)] for s in ("m", "w")]
        n = min(len(g) for g in groups)
        if mode == "balanced":
            keep += [rng.choice(g, n, replace=False) for g in groups]
        else:
            pool = tr[y[tr] == c]
            keep.append(rng.choice(pool, 2 * n, replace=False))
    return np.sort(np.concatenate(keep))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(OUT), required=True)
    ap.add_argument("--variants", nargs="+", default=["cnn", "envelope", "source", "full"])
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    index = build_index(str(ROOT / "data"))        # full index, so the feature cache is reused
    y = np.array([r["label"] for r in index])
    spk = np.array([r["speaker_id"] for r in index])
    sex = np.array([r["sex"] for r in index])
    mels, env, src = cached_features(index)
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src, "full": np.hstack([env, src])}
    folds = speaker_folds(y, spk, config.N_FOLDS, args.seed)

    rng = np.random.default_rng(1000 + args.seed)
    train = [subsample(tr, y, sex, args.mode, rng) for tr, _ in folds]
    fold_of = np.zeros(len(y), dtype=int)
    for k, ((_, te), tr) in enumerate(zip(folds, train)):
        fold_of[te] = k
        counts = {f"{'HP'[c]}{s}": int(((y[tr] == c) & (sex[tr] == s)).sum()) for c in (0, 1) for s in "mw"}
        print(f"fold {k}: train {len(tr)} {counts}")

    ref = ROOT / "runs" / f"fusion_seed{args.seed}.npz"
    if ref.exists():
        with np.load(ref) as z:
            assert np.array_equal(z["P1_fold"], fold_of), "folds differ from run_fusion.py"

    out = save_meta(index)
    out["P1_fold"] = fold_of
    path = ROOT / "runs" / f"{OUT[args.mode]}_seed{args.seed}.npz"
    for v in args.variants:
        prob = np.zeros(len(y))
        for k, ((_, te), tr) in enumerate(zip(folds, train)):
            prob[te] = train_one(v, mels, feats_of[v], y, spk, tr, te, seed=args.seed * 100 + k)
        pred = (prob >= 0.5).astype(int)
        out[f"P1_{v}_score"] = prob
        np.savez(path, **out)
        line = f"P1 {args.mode} {v:9s} UAR {100 * E.uar(y, pred):.2f} %, AUC {100 * E.roc_auc(y, prob):.1f} %"
        for s, name in (("m", "men"), ("w", "women")):
            k = sex == s
            line += f" | {name} UAR {100 * E.uar(y[k], pred[k]):.2f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
