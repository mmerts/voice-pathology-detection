"""Figure: the CNN input (40 x 100 log-mel excerpt) for one healthy and one pathological /a/.

    python scripts/fig_logmel.py             # writes docs/figures/logmel_pair.png
    python scripts/fig_logmel.py --lang tr   # Turkish labels, docs/figures/logmel_pair_tr.png

The pair is chosen by a fixed rule, so the picture does not show the age/sex difference of SVD:
same sex (women), both inside the age/sex-matched subset P6 (seed 0), the pathological one with
one of the three most frequent SVD diagnoses (a first version without this condition picked a
"Gesangsstimme" = singing-voice session, a poor illustration of a voice disorder; SVD labels
15 sessions with only this diagnosis as pathological, and they are kept as labeled), from the 5-year age bin
with the most such pairs, and within that bin the two recordings closest in age (ties: lowest
session ids). One pair is an illustration only, not evidence that the classes separate.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_fusion import cached_features, crop  # noqa: E402
from vpd import config  # noqa: E402
from vpd.data.splits import age_sex_matched  # noqa: E402
from vpd.data.svd import build_index  # noqa: E402


TEXT = {
    "en": dict(healthy="healthy", path="pathological", session="session", woman="woman", years="y",
               time="time (s)", band="mel band (0-39)", energy="log energy", suffix=""),
    "tr": dict(healthy="sağlıklı", path="hastalıklı", session="kayıt", woman="kadın", years="yaş",
               time="zaman (s)", band="mel bandı (0-39)", energy="log enerji", suffix="_tr"),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=list(TEXT), default="en")
    T = TEXT[ap.parse_args().lang]
    index = build_index(str(ROOT / "data"))
    mels, _, _ = cached_features(index)
    age = np.array([r["age"] for r in index])
    sex = np.array([r["sex"] for r in index])
    y = np.array([r["label"] for r in index])
    keep = age_sex_matched(age, sex, y, seed=0)
    top = [d for d, _ in Counter(d.strip() for r in index if r["label"] == 1
                                 for d in r["diagnosis"].split(";")).most_common(3)]
    women = keep[sex[keep] == "w"]
    ok = np.array([y[k] == 0 or any(d in index[k]["diagnosis"] for d in top) for k in women])
    women = women[ok]
    bins = (age[women] // 5).astype(int)
    pairs = {b: min((y[women[bins == b]] == 0).sum(), (y[women[bins == b]] == 1).sum()) for b in set(bins)}
    best_bin = max(sorted(pairs), key=pairs.get)
    cand = women[bins == best_bin]
    h, p = cand[y[cand] == 0], cand[y[cand] == 1]
    gap = np.abs(age[h][:, None] - age[p][None, :])
    ids = np.array([int(r["session_id"]) for r in index])
    i, j = min(zip(*np.where(gap == gap.min())), key=lambda ij: (ids[h[ij[0]]], ids[p[ij[1]]]))
    pair = [(h[i], T["healthy"]), (p[j], f"{T['path']}: {index[p[j]]['diagnosis']}")]

    M = [crop(mels[k]) for k, _ in pair]
    vmin, vmax = min(m.min() for m in M), max(m.max() for m in M)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, constrained_layout=True)
    for ax, m, (k, title) in zip(axes, M, pair):
        im = ax.imshow(m, origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap="magma",
                       extent=[0, m.shape[1] * config.HOP_MS / 1000, 0, m.shape[0]])
        ax.set_title(f"{title}\n{T['session']} {index[k]['session_id']}, {T['woman']}, "
                     f"{age[k]} {T['years']}", fontsize=9)
        ax.set_xlabel(T["time"])
    axes[0].set_ylabel(T["band"])
    fig.colorbar(im, ax=axes, label=T["energy"])
    out = ROOT / "docs" / "figures" / f"logmel_pair{T['suffix']}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out, [(index[k]["session_id"], t, int(age[k])) for k, t in pair])


if __name__ == "__main__":
    main()
