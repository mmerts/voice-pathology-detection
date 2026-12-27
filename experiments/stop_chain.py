"""Pause the chain cleanly: write the STOP sentinel, then kill only the driver and its current job.

    python -P experiments/stop_chain.py

Kills by the PIDs stored in STATE.json (taskkill /T takes the job's child processes too); it
never touches other Python processes, Docker, minikube or WSL. The killed job leaves nothing in
runs/ and is re-queued as interrupted when run_chain.py starts again.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import state  # noqa: E402
from run_chain import STOP  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    STOP.touch()
    s = state.read()
    pids = [s.get("driver_pid")] + [j.get("pid") for j in s.get("jobs", {}).values()
                                    if j.get("status") == "running"]
    for pid in filter(None, pids):
        r = subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, text=True)
        print(f"PID {pid}: {(r.stdout or r.stderr).strip()}")
    jobs = s.get("jobs", {}).values()
    done = sum(j["status"] == "done" for j in jobs)
    print(f"done {done}/{len(s.get('jobs', {}))}; cost $0.00 (local CPU); "
          f"interrupted now: {[n for n, j in s.get('jobs', {}).items() if j.get('status') == 'running']}")


if __name__ == "__main__":
    main()
