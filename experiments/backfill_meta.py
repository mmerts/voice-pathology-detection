"""Write the missing sidecars (runs/<name>.meta.json) for the runs finished on 2 Dec 2026.

    python -P experiments/backfill_meta.py

The .npz files are not touched. Per run:
  - seed: from the file name
  - auc: recomputed from the saved per-sample scores, and checked against the AUC printed in
    the run's own log (runs/<name>.txt, 1 decimal) where the log prints one
  - config_hash: sha256 of the script, src/vpd and the arguments AS THEY ARE TODAY, marked
    backfilled=true: the 2 Dec tree was never committed, so this cannot prove it is the same code
  - cost_usd: 0.0 (local CPU, no paid API); wall_s from the chain's START/DONE lines (minutes)
  - label checks: y equals the SVD/VOICED label of each id; subset sizes as frozen
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import state  # noqa: E402
from validate_run import auc_table  # noqa: E402
from vpd.data import svd, voiced  # noqa: E402

CHAIN_LOG = ROOT / "runs" / "chain_2dec.log"   # console log of the 2 Dec runs, not in the repository
EXPECTED = {"fusion_clean": (1460, 658), "fusion_clean_matched": (496, 248),
            "fusion_clean_matchedyear": (364, 182), "cross_clean": (208, 57)}


def tree_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "src" / "vpd").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def job(name):
    """(protocol, script, argv) for a run name, from the file name only."""
    base, seed = re.match(r"(.+)_seed(\d+)$", name).groups()
    if base.startswith("fusion"):
        argv = ["--svd-clean"] + (["--matched"] if "matched" in base else []) \
            + (["--match-year"] if "matchedyear" in base else []) + ["--seed", seed]
        proto = {"fusion_clean": "P1", "fusion_clean_matched": "P6",
                 "fusion_clean_matchedyear": "P6-year"}[base]
        return proto, "scripts/run_fusion.py", argv
    if base == "cross_clean":
        return "P2", "scripts/run_cross.py", ["--svd-clean", "--components", "4", "--seed", seed]
    if base == "avfad_clean":
        return "P7", "scripts/run_avfad.py", ["--svd-clean", "--seed", seed]
    raise ValueError(name)


def wall_seconds(name):
    if not CHAIN_LOG.exists():
        return None
    txt = CHAIN_LOG.read_text(encoding="utf-8", errors="replace")
    a = re.search(rf"=== START {name} (\d+):(\d+)", txt)
    b = re.search(rf"=== DONE {name} (\d+):(\d+)", txt)
    if not (a and b):
        return None
    t = lambda m: int(m.group(1)) * 60 + int(m.group(2))  # noqa: E731
    return 60 * (t(b) - t(a))


def log_aucs(name):
    """{score key: AUC} printed in runs/<name>.txt, mapped to the npz key names."""
    p = ROOT / "runs" / f"{name}.txt"
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(P\d) (\S+)\s+UAR.*AUC ([\d.]+) %", line)
        if not m:
            continue
        proto, model, auc = m.groups()
        key = f"{proto}_{model}_score" if name.startswith("fusion") else \
            ("agesex_score" if model == "age+sex" else f"{model.lower()}_score")
        out[key] = float(auc)
    return out


def label_check(name, d, sv, vo):
    base = re.sub(r"_seed\d+$", "", name)
    y = d["y"]
    msgs = []
    if base in EXPECTED:
        n, h = EXPECTED[base]
        if (len(y), int((y == 0).sum())) != (n, h):
            msgs.append(f"size {len(y)}/{int((y == 0).sum())} healthy, expected {n}/{h}")
    if "ids" in d.files:
        ref = sv if base.startswith("fusion") else vo
        bad = sum(ref.get(i) != int(t) for i, t in zip(d["ids"].tolist(), y.tolist()))
        if bad:
            msgs.append(f"{bad} labels differ from the index")
    else:
        msgs.append("no ids saved: per-id label check not possible")
    return msgs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sv = {r["session_id"]: r["label"] for r in svd.build_index(str(ROOT / "data"))}
    vo = {r["session_id"] if "session_id" in r else r["record"]: r["label"]
          for r in voiced.build_index(str(ROOT / "data"))}
    th = tree_hash()
    rows = {}
    for npz in sorted((ROOT / "runs").glob("*_clean*_seed*.npz")):
        name = npz.stem
        d = np.load(npz, allow_pickle=True)
        proto, script, argv = job(name)
        h = hashlib.sha256((ROOT / script).read_bytes() + th.encode() + " ".join(argv).encode())
        auc = auc_table(d, name)
        mism = {k: (v, auc.get(k)) for k, v in log_aucs(name).items()
                if auc.get(k) is None or abs(auc[k] - v) > 0.051}
        labels = label_check(name, d, sv, vo)
        meta = {"name": name, "protocol": proto, "script": script, "argv": argv,
                "seed": int(re.search(r"_seed(\d+)$", name).group(1)), "auc": auc,
                "config_hash": h.hexdigest()[:16], "cost_usd": 0.0,
                "wall_s": wall_seconds(name), "backfilled": True,
                "backfill_note": "config_hash from the 6 Dec tree; 2 Dec code was uncommitted",
                "log_auc_mismatch": mism, "label_check": labels or "ok"}
        state.atomic_write_text(npz.with_name(name + ".meta.json"),
                                json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        rows[name] = {"protocol": proto, "log_auc_mismatch": len(mism), "label_check": labels or "ok"}
        print(f"{name:32s} {proto:7s} log-mismatch {len(mism)}  labels {labels or 'ok'}")
    return rows


if __name__ == "__main__":
    main()
