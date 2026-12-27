"""Resumable driver for the cleaned-SVD chain (Stage 2). State lives in experiments/STATE.json.

    python -P experiments/run_chain.py            run every job not yet done, in order
    python -P experiments/run_chain.py --status   print the queue and exit
    python -P experiments/stop_chain.py           pause: stop after killing the current job

Each job runs as a subprocess with VPD_RUNS_DIR pointing at runs/_tmp/<name>/. Only after exit 0
does the driver write the sidecar (seed, AUC, config hash, cost), run validate_run on it, and
os.replace the npz, sidecar and log into runs/. A killed job leaves nothing in runs/; on the next
start a job still marked "running" whose PID is gone is marked interrupted and re-queued.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import state  # noqa: E402
from backfill_meta import tree_hash  # noqa: E402
from validate_run import auc_table, validate  # noqa: E402

STOP = ROOT / "experiments" / "STOP"
TMP = ROOT / "runs" / "_tmp"


def queue():
    """(name, protocol, script, argv) in run order. Names fix the output file in runs/."""
    jobs = []
    for s in "012":
        jobs.append((f"baseline_clean_seed{s}", "P1+P5 GMM", "scripts/run_baseline.py",
                     ["--svd-clean", "--seed", s]))
        jobs.append((f"baseline_clean_matched_seed{s}", "P6 GMM", "scripts/run_baseline.py",
                     ["--svd-clean", "--matched", "--seed", s]))
        jobs.append((f"baseline_clean_matchedyear_seed{s}", "P6-year GMM", "scripts/run_baseline.py",
                     ["--svd-clean", "--matched", "--match-year", "--seed", s]))
    for s in "012":
        jobs.append((f"fusion_clean_leaky_seed{s}", "P1+P5 neural", "scripts/run_fusion.py",
                     ["--svd-clean", "--leaky", "--seed", s]))
    for s in "012":                      # P8, protocol frozen in docs/pvqd_protocol.md
        jobs.append((f"pvqd_clean_seed{s}", "P8 PVQD", "scripts/run_pvqd.py", ["--seed", s]))
    return jobs


def pid_alive(pid):
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in out.stdout


def init_state():
    def fn(s):
        jobs = s.setdefault("jobs", {})
        for name, proto, script, argv in queue():
            jobs.setdefault(name, {"protocol": proto, "script": script, "argv": argv,
                                   "status": "pending", "interrupted": 0})
        for name, j in jobs.items():
            if j["status"] == "running" and not pid_alive(j.get("pid")):
                j["status"], j["interrupted"] = "pending", j.get("interrupted", 0) + 1
                j.pop("pid", None)
                shutil.rmtree(TMP / name, ignore_errors=True)
    return state.update(fn)


def set_job(name, **kw):
    state.update(lambda s: s["jobs"][name].update(kw))


def run_job(name, script, argv):
    tmp = TMP / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    log = tmp / f"{name}.txt"
    env = dict(os.environ, VPD_RUNS_DIR=str(tmp), PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-P", script, *argv], cwd=ROOT, env=env,
                             stdout=f, stderr=subprocess.STDOUT)
        set_job(name, status="running", pid=p.pid, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
        rc = p.wait()
    wall = round(time.time() - t0)
    if rc != 0:
        set_job(name, status="failed", rc=rc, wall_s=wall, pid=None)
        return False
    produced = [q for q in tmp.glob("*.npz")]
    if len(produced) != 1:
        set_job(name, status="failed", error=f"expected 1 npz, got {len(produced)}", pid=None)
        return False
    npz = tmp / f"{name}.npz"
    produced[0].rename(npz)
    d = np.load(npz, allow_pickle=True)
    h = hashlib.sha256((ROOT / script).read_bytes() + tree_hash().encode() + " ".join(argv).encode())
    meta = {"name": name, "script": script, "argv": argv, "seed": int(argv[-1]),
            "auc": auc_table(d, name), "config_hash": h.hexdigest()[:16], "cost_usd": 0.0,
            "wall_s": wall, "backfilled": False}
    d.close()
    state.atomic_write_text(tmp / f"{name}.meta.json", json.dumps(meta, indent=2) + "\n")
    errs = validate(npz)
    if errs:
        set_job(name, status="failed", error="; ".join(errs), pid=None)
        return False
    for f in (f"{name}.npz", f"{name}.meta.json", f"{name}.txt"):
        os.replace(tmp / f, ROOT / "runs" / f)
    shutil.rmtree(tmp, ignore_errors=True)
    set_job(name, status="done", pid=None, wall_s=wall, auc=meta["auc"],
            finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return True


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    s = init_state()
    if args.status:
        for n, j in s["jobs"].items():
            print(f"{j['status']:9s} {n}")
        return
    STOP.unlink(missing_ok=True)
    state.update(lambda s: s.update(driver_pid=os.getpid()))
    for name, j in s["jobs"].items():
        if j["status"] == "done" or j.get("script") is None:
            continue
        if STOP.exists():
            break
        ok = run_job(name, j["script"], j["argv"])
        print(f"=== {'DONE' if ok else 'FAIL'} {name} {time.strftime('%H:%M')}", flush=True)
    state.update(lambda s: s.update(driver_pid=None))
    print(f"=== {'STOPPED' if STOP.exists() else 'ALL DONE'} {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    main()
