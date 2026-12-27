"""Single writer path for experiments/STATE.json: a lock file plus atomic read-modify-write.

Every change to STATE.json (the chain driver, advisor-log entries, backfills) goes through
`update(fn)`, so two writers can never interleave and a crash never leaves a half-written file.
"""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "experiments" / "STATE.json"
LOCK = STATE.with_suffix(".lock")


def atomic_write_text(path: Path, text: str):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextmanager
def _locked(timeout=60):
    t0 = time.time()
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - LOCK.stat().st_mtime > 300:      # stale lock from a killed writer
                LOCK.unlink(missing_ok=True)
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError(f"STATE lock held: {LOCK}")
            time.sleep(0.2)
    try:
        yield
    finally:
        LOCK.unlink(missing_ok=True)


def read():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def update(fn):
    """fn(state) mutates the dict in place; the result is written atomically and returned."""
    with _locked():
        s = read()
        fn(s)
        s["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        atomic_write_text(STATE, json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        return s
