"""Proposed model (CNN on log-mel + MLP on handcrafted features) and its ablations.

    python scripts/run_fusion.py                       # P1: all four variants, speaker folds
    python scripts/run_fusion.py --variants full --leaky   # P5: fusion on record folds as well

Variants (protocol P4):
    cnn       CNN branch only
    envelope  MLP on envelope features only (MFCC stats, formants)
    source    MLP on source features only (F0, jitter, shimmer, LPC residual)
    full      CNN + MLP on all handcrafted features (late fusion)

Training: class-weighted binary cross-entropy, Adam, early stopping on the UAR of a validation
split made of 15 % of the training speakers. The decision threshold is 0.5. Features are cached
in data/features/svd.npz.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_baseline import add_clean_args, load_16k, save_meta, score_path, subset_positions  # noqa: E402
from vpd import config  # noqa: E402
from vpd.data.splits import record_folds, speaker_folds  # noqa: E402
from vpd.data.svd import build_index  # noqa: E402
from vpd.eval import metrics as E  # noqa: E402
from vpd.features.recording import ENVELOPE, SOURCE, handcrafted, log_mel  # noqa: E402
from vpd.models.fusion import FeatureMLP, FusionNet, SmallCNN  # noqa: E402

N_FRAMES = 100          # 1 s excerpt for the CNN (10 ms hop)
FEATURE_VERSION = 2     # bump when recording.py changes, so the cache is rebuilt


def cached_features(index):
    cache = ROOT / "data" / "features" / "svd.npz"
    ids = np.array([r["session_id"] for r in index])
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if np.array_equal(z["ids"], ids) and int(z.get("version", 0)) == FEATURE_VERSION:
            return list(z["mels"]), z["env"], z["src"]
    mels, env, src = [], [], []
    t0 = time.time()
    for k, r in enumerate(index, 1):
        x = load_16k(r["path"])
        mels.append(log_mel(x).astype(np.float32))
        h = handcrafted(x)
        env.append(h[ENVELOPE])
        src.append(h[SOURCE])
        if k % 200 == 0:
            print(f"  features {k}/{len(index)} ({time.time() - t0:.0f} s)", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    mel_arr = np.empty(len(mels), dtype=object)
    mel_arr[:] = mels
    np.savez(cache, ids=ids, version=FEATURE_VERSION, mels=mel_arr, env=np.array(env), src=np.array(src))
    return mels, np.array(env), np.array(src)


def crop(m, rng=None):
    """Fixed-length excerpt: random during training, centred otherwise; short ones are padded."""
    n = m.shape[1]
    if n < N_FRAMES:
        return np.pad(m, ((0, 0), (0, N_FRAMES - n)), mode="edge")
    start = rng.integers(0, n - N_FRAMES + 1) if rng is not None else (n - N_FRAMES) // 2
    return m[:, start:start + N_FRAMES]


def make_model(variant, n_feats):
    cnn = SmallCNN() if variant in ("cnn", "full") else None
    mlp = FeatureMLP(n_feats) if variant != "cnn" else None
    return FusionNet(cnn, mlp)


def train_one(variant, mels, feats, y, spk, tr, te, seed, epochs=60, patience=10):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # validation speakers, taken from the training fold only
    tr_spk = np.unique(spk[tr])
    val_spk = set(rng.choice(tr_spk, size=max(1, int(0.15 * len(tr_spk))), replace=False))
    va = tr[np.isin(spk[tr], list(val_spk))]
    fit = tr[~np.isin(spk[tr], list(val_spk))]

    # standardize with statistics of the fitting part
    mu, sd = feats[fit].mean(0), feats[fit].std(0) + 1e-8
    F = torch.tensor((feats - mu) / sd, dtype=torch.float32)
    mel_mu = np.mean([m.mean() for m in (mels[i] for i in fit)])
    mel_sd = np.mean([m.std() for m in (mels[i] for i in fit)]) + 1e-8

    def batch(idx, train):
        S = np.stack([crop(mels[i], rng if train else None) for i in idx])
        S = torch.tensor((S - mel_mu) / mel_sd, dtype=torch.float32).unsqueeze(1)
        return S, F[idx]

    model = make_model(variant, feats.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_weight = torch.tensor((y[fit] == 0).sum() / max((y[fit] == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    yt = torch.tensor(y, dtype=torch.float32)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            S, Fb = batch(idx, False)
            return torch.sigmoid(model(S, Fb)).numpy()

    best, best_state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(fit)
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            S, Fb = batch(idx, True)
            opt.zero_grad()
            loss_fn(model(S, Fb), yt[idx]).backward()
            opt.step()
        score = E.uar(y[va], (predict(va) >= 0.5).astype(int))
        if score > best:
            best, wait = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return predict(te)


def evaluate(variant, mels, feats, y, spk, folds, seed):
    prob, fold_of = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        prob[te] = train_one(variant, mels, feats, y, spk, tr, te, seed=seed * 100 + k)
        fold_of[te] = k
        per_fold.append(E.uar(y[te], (prob[te] >= 0.5).astype(int)))
    return prob, fold_of, per_fold


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["cnn", "envelope", "source", "full"])
    ap.add_argument("--leaky", action="store_true", help="also run record-level folds (P5)")
    ap.add_argument("--seed", type=int, default=config.SEED,
                    help="seed for the folds, the matched subset and the models")
    ap.add_argument("--matched", action="store_true",
                    help="use the age- and sex-matched subset (P6) instead of all recordings")
    add_clean_args(ap)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    index = build_index(str(ROOT / "data"))
    y = np.array([r["label"] for r in index])
    spk = np.array([r["speaker_id"] for r in index])
    print(f"{len(index)} recordings ({(y == 0).sum()} healthy, {(y == 1).sum()} pathological)")
    mels, env, src = cached_features(index)      # always on the full index (shared cache)
    if args.matched or args.svd_clean:
        keep = subset_positions(index, args)
        index = [index[i] for i in keep]
        mels, env, src, y, spk = [mels[i] for i in keep], env[keep], src[keep], y[keep], spk[keep]
        print(f"subset (clean={args.svd_clean}, matched={args.matched}, year={args.match_year}): "
              f"{len(y)} recordings ({(y == 0).sum()} healthy)")
    feats_of = {"cnn": env[:, :0], "envelope": env, "source": src,
                "full": np.hstack([env, src])}

    out = save_meta(index)
    protocols = [("P1", speaker_folds(y, spk, config.N_FOLDS, args.seed))]
    if args.leaky:
        protocols.append(("P5", record_folds(y, config.N_FOLDS, args.seed)))
    for pname, folds in protocols:
        for v in args.variants:
            t0 = time.time()
            prob, fold_of, per_fold = evaluate(v, mels, feats_of[v], y, spk, folds, args.seed)
            pred = (prob >= 0.5).astype(int)
            out[f"{pname}_{v}_score"], out[f"{pname}_fold"] = prob, fold_of
            np.savez(score_path("fusion", args), **out)
            print(f"{pname} {v:9s} UAR {100 * E.uar(y, pred):.2f} % "
                  f"(folds {100 * np.mean(per_fold):.2f} ± {100 * np.std(per_fold):.2f}), "
                  f"sens {100 * E.sensitivity(y, pred):.1f} %, spec {100 * E.specificity(y, pred):.1f} %, "
                  f"AUC {100 * E.roc_auc(y, prob):.1f} %"
                  f"  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
