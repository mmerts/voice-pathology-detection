"""Index of the AVFAD database (Advanced Voice Function Assessment Databases, Univ. of Aveiro).

Access is by request (licence CC BY-NC-ND 4.0): no per-speaker row may be committed.
Expected layout (gitignored):
    data/raw/avfad/tsv/AVFAD.tsv      first sheet of AVFAD_01_00_00.xlsx, tab separated
    data/raw/avfad/a_vowel/XXX002.wav sustained /a/ (three repetitions in one file), 48 kHz

Healthy controls were matched to patients by sex and 5-year age band (Jesus et al. 2017), so age
carries little label information here. The recording site does: every ESSUA speaker is healthy.
"""
from pathlib import Path
import wave

import numpy as np
from scipy.signal import medfilt, resample_poly

FS = 48_000

# Segmentation rule, fixed before any model was tested on AVFAD. A first rule (voiced = within
# 25 dB of the loudest frame, 0.3 s gaps bridged, second run taken) found a single run in 433
# of 709 files: the hospital rooms are noisy, pauses sit only 15-25 dB below the vowel. With the
# adaptive threshold below, 633 of 709 files give exactly three runs (checked on counts only).
SEG_FRAME_S = 0.025
SEG_HOP_S = 0.010
SEG_MEDIAN = 5          # median filter over frame levels (frames)
SEG_LEVEL_FRAC = 0.4    # voiced if level > p10 + 0.4 * (p90 - p10), levels in dB
SEG_MIN_GAP_S = 0.20    # shorter pauses are bridged
SEG_MIN_LEN_S = 0.50    # shorter voiced runs are dropped
SEG_TRIM_S = 0.20       # trimmed from both ends of the chosen repetition


def build_index(root: str):
    """Return a list of dicts: record, path, label (0 healthy / 1 pathological), diagnosis, sex, age, site."""
    base = Path(root) / "raw" / "avfad"
    rows = [line.split("\t") for line in (base / "tsv" / "AVFAD.tsv").read_text(encoding="utf-8").splitlines()]
    head = [c.strip() for c in rows[0]]
    col = {k: head.index(k) for k in ("File ID", "Visit place", "Age", "Sex",
                                      "CMVD-I Dimension 1 (numeric system)",
                                      "CMVD-I Dimension 1 (word system)")}
    index = []
    for r in rows[1:]:
        rec = r[col["File ID"]].strip()
        path = base / "a_vowel" / f"{rec}002.wav"
        sex = r[col["Sex"]].strip().upper()
        if sex not in ("F", "M"):
            raise ValueError(f"unknown sex code {sex!r}")
        index.append({
            "record": rec,
            "path": str(path),
            "label": int(float(r[col["CMVD-I Dimension 1 (numeric system)"]]) != 0),
            "diagnosis": r[col["CMVD-I Dimension 1 (word system)"]].strip(),
            "sex": "w" if sex == "F" else "m",   # SVD coding
            "age": int(float(r[col["Age"]])),
            "site": r[col["Visit place"]].strip(),
        })
    return index


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32768.0, w.getframerate()


def voiced_runs(x: np.ndarray, fs: int) -> list[tuple[int, int]]:
    """Sample ranges [start, end) of the loud runs in x, after the bridging and length rules."""
    flen, hop = round(SEG_FRAME_S * fs), round(SEG_HOP_S * fs)
    n = 1 + max(0, (len(x) - flen) // hop)
    xp = np.pad(x, (0, max(0, flen - len(x))))
    rms = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(xp ** 2, flen)[::hop][:n], axis=1))
    db = medfilt(20 * np.log10(rms + 1e-10), SEG_MEDIAN)
    lo, hi = np.percentile(db, [10, 90])
    on = db > lo + SEG_LEVEL_FRAC * (hi - lo)
    runs, start = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    merged = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) * SEG_HOP_S < SEG_MIN_GAP_S:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = [(s * hop, min(len(x), (e - 1) * hop + flen)) for s, e in merged]
    return [(s, e) for s, e in out if (e - s) / fs >= SEG_MIN_LEN_S]


def segment(x: np.ndarray, fs: int) -> tuple[np.ndarray, int]:
    """The longest voiced run (one full repetition even when another one is split), ends trimmed.
    Returns (segment, number of runs found)."""
    runs = voiced_runs(x, fs)
    if not runs:
        return x, 0
    s, e = max(runs, key=lambda r: r[1] - r[0])
    t = round(SEG_TRIM_S * fs)
    if e - s > 2 * t + round(SEG_MIN_LEN_S * fs / 2):
        s, e = s + t, e - t
    return x[s:e], len(runs)


def load(path: str, fs_out: int = 8000) -> np.ndarray:
    """Chosen /a/ repetition of one file, resampled to fs_out."""
    x, fs = read_wav(path)
    g = np.gcd(fs_out, fs)
    y = resample_poly(x, fs_out // g, fs // g)
    return segment(y, fs_out)[0]
