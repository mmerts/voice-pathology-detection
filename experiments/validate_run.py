"""Validate finished runs: fail if per-sample scores, AUC, seed, config hash or cost is missing.

    python -P experiments/validate_run.py runs/fusion_clean_seed0.npz [...]
    python -P experiments/validate_run.py --all-clean        (every *_clean_* run in runs/)

A run is `runs/<name>.npz` plus its sidecar `runs/<name>.meta.json`. The sidecar must hold
seed, auc {score key: %}, config_hash, cost_usd (and wall_s, protocol). Checks:
  - per-sample scores: at least one score array, finite, same length as y
  - labels: y is 0/1 with both classes present
  - AUC in the sidecar matches the AUC recomputed from the saved scores (0.05 points)
  - seed in the sidecar matches the seed in the file name
Exit code 1 if any run fails.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vpd.eval import metrics as E  # noqa: E402

META_KEYS = {"ids", "y", "speaker", "sex", "age", "db", "site"}
REQUIRED = ("seed", "auc", "config_hash", "cost_usd")


def score_keys(d):
    return [k for k in d.files if k not in META_KEYS and not k.endswith("_fold")]


def auc_table(d, name):
    """AUC (%) per score key. AVFAD runs: on the HSA rows (the primary set) and on VOICED."""
    y = d["y"]
    out = {}
    for k in score_keys(d):
        s = d[k]
        if name.startswith("avfad"):
            hsa = (d["db"] == "AVFAD") & (d["site"] == "HSA")
            vo = d["db"] == "VOICED"
            out[f"{k}@HSA"] = round(100 * E.roc_auc(y[hsa], s[hsa]), 2)
            out[f"{k}@VOICED"] = round(100 * E.roc_auc(y[vo], s[vo]), 2)
        elif name.startswith("pvqd"):
            la, vo = d["site"] == "LA", d["db"] == "VOICED"
            out[f"{k}@LA"] = round(100 * E.roc_auc(y[la], s[la]), 2)
            out[f"{k}@VOICED"] = round(100 * E.roc_auc(y[vo], s[vo]), 2)
        else:
            out[k] = round(100 * E.roc_auc(y, s), 2)
    return out


def validate(npz: Path):
    errs = []
    name = npz.stem
    try:
        d = np.load(npz, allow_pickle=True)
    except Exception as e:  # noqa: BLE001
        return [f"cannot load npz: {e}"]
    if "y" not in d.files:
        errs.append("no y")
        return errs
    y = d["y"]
    if not set(np.unique(y)) <= {0, 1} or len(np.unique(y)) < 2:
        errs.append(f"labels not binary with both classes: {np.unique(y)}")
    keys = score_keys(d)
    if not keys:
        errs.append("no per-sample score arrays")
    for k in keys:
        if len(d[k]) != len(y):
            errs.append(f"{k}: length {len(d[k])} != {len(y)}")
        elif not np.all(np.isfinite(d[k].astype(float))):
            errs.append(f"{k}: non-finite scores")
    meta_p = npz.with_name(name + ".meta.json")
    if not meta_p.exists():
        errs.append("no sidecar .meta.json (seed, AUC, config hash, cost all missing)")
        return errs
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    for r in REQUIRED:
        if meta.get(r) is None:
            errs.append(f"sidecar lacks {r}")
    m = re.search(r"_seed(\d+)$", name)
    if m and meta.get("seed") is not None and int(meta["seed"]) != int(m.group(1)):
        errs.append(f"seed {meta['seed']} != file name seed {m.group(1)}")
    if isinstance(meta.get("auc"), dict) and not errs:
        fresh = auc_table(d, name)
        for k, v in fresh.items():
            if k not in meta["auc"] or abs(meta["auc"][k] - v) > 0.05:
                errs.append(f"AUC {k}: sidecar {meta['auc'].get(k)} vs recomputed {v}")
    return errs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--all-clean", action="store_true")
    args = ap.parse_args()
    paths = [Path(p) for p in args.paths]
    if args.all_clean:
        paths += sorted((ROOT / "runs").glob("*_clean*_seed*.npz"))
    bad = 0
    for p in paths:
        errs = validate(p)
        bad += bool(errs)
        print(f"{'FAIL' if errs else 'ok  '} {p.name}" + "".join(f"\n       - {e}" for e in errs))
    print(f"{len(paths) - bad}/{len(paths)} valid")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
