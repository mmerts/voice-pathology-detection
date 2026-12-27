"""PVQD (Perceptual Voice Qualities Database v4) as an external test set. Rules: docs/pvqd_protocol.md.

Each wav holds /a/, /i/ and the CAPE-V sentences; `load` returns the first steady /a/-like voiced run.
"""
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.signal import resample_poly

from vpd.data.avfad import SEG_MIN_LEN_S, SEG_TRIM_S, voiced_runs

BASE = Path("raw") / "pvqd" / "extracted" / "Perceptual Voice Qualities Database (PVQD)"
A_MAX_LEVEL_SD_DB = 3.0     # steady vowel: s.d. of 25 ms frame levels in the middle half
A_MAX_HIGH_RATIO_DB = -10.0  # energy 1800-3200 Hz relative to 550-1300 Hz (an /i/ is far above)
A_MAX_RUN = 3                # vowels come before the CAPE-V sentences
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def norm_id(s: str) -> str:
    s = re.sub(r"(?i)[ _.]*e_?nss(\.wav)?$", "", s.strip())
    return re.sub(r"[^a-z0-9]", "", s.lower())


def label_of(diagnosis: str):
    d = diagnosis.strip().lower()
    if d == "":
        return None
    return 0 if d == "n" else 1


def read_table(xlsx: Path):
    z = zipfile.ZipFile(xlsx)
    ss = [''.join(t.text or '' for t in si.iter(_NS + 't')) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
    rows = []
    for r in list(ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter(_NS + 'row'))[1:]:
        row = {}
        for c in r.findall(_NS + 'c'):
            v = c.find(_NS + 'v')
            row[re.match(r'[A-Z]+', c.get('r')).group()] = (
                (ss[int(v.text)] if c.get('t') == 's' else v.text) if v is not None else '').strip()
        if row.get('A'):
            rows.append(row)
    return rows


def build_index(root: str, adults_only: bool = True):
    """Labelled speakers with a wav: record, path, label, diagnosis, sex ('w'/'m'), age, site."""
    base = Path(root) / BASE
    files = {norm_id(p.name): p for p in (base / "Audio Files").glob("*.wav")}
    index = []
    for row in read_table(base / "Ratings Spreadsheets" / "Demographics.xlsx"):
        rec = norm_id(row["A"])
        lab = label_of(row.get("D", ""))
        if rec not in files or lab is None:
            continue
        sex = row.get("B", "").strip().lower()[:1]
        if sex not in ("f", "m"):
            raise ValueError(f"{rec}: unknown sex {row.get('B')!r}")
        age = float(row["C"])
        if adults_only and age < 18:
            continue
        index.append({"record": rec, "path": str(files[rec]), "label": lab,
                      "diagnosis": row.get("D", "").strip(), "sex": "w" if sex == "f" else "m",
                      "age": age, "site": re.match(r"[a-z]+", rec).group().upper()})
    return sorted(index, key=lambda r: r["record"])


def read_wav(path: str):
    import wave
    with wave.open(path) as w:
        ch, fs = w.getnchannels(), w.getframerate()
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768.0
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), fs


def _middle(seg):
    n = len(seg)
    return seg[n // 4: 3 * n // 4]


def level_sd_db(seg, fs):
    m = _middle(seg)
    f = round(0.025 * fs)
    fr = m[: len(m) // f * f].reshape(-1, f)
    return float(np.std(20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)))


def high_ratio_db(seg, fs):
    m = _middle(seg)
    S = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    f = np.fft.rfftfreq(len(m), 1 / fs)
    band = lambda a, b: S[(f >= a) & (f < b)].sum() + 1e-12  # noqa: E731
    return float(10 * np.log10(band(1800, 3200) / band(550, 1300)))


def is_a(seg, fs) -> bool:
    return level_sd_db(seg, fs) < A_MAX_LEVEL_SD_DB and high_ratio_db(seg, fs) < A_MAX_HIGH_RATIO_DB


def segment(y, fs):
    """First steady /a/-like run among the first three voiced runs, ends trimmed; (None, -1) if none."""
    for k, (s, e) in enumerate(voiced_runs(y, fs)[:A_MAX_RUN]):
        if is_a(y[s:e], fs):
            t = round(SEG_TRIM_S * fs)
            if e - s > 2 * t + round(SEG_MIN_LEN_S * fs / 2):
                s, e = s + t, e - t
            return y[s:e], k
    return None, -1


def resampled(path: str, fs_out: int = 8000):
    x, fs = read_wav(path)
    g = np.gcd(fs_out, fs)
    return resample_poly(x, fs_out // g, fs // g)


def load(path: str, fs_out: int = 8000) -> np.ndarray:
    seg, _ = segment(resampled(path, fs_out), fs_out)
    if seg is None:
        raise ValueError(f"{path}: no /a/ segment")
    return seg
