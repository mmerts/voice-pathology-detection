"""Index of the VOICED database (external test set, 8 kHz, PhysioNet)."""


from pathlib import Path

import numpy as np

FS = 8000
FOLDER = "voice-icar-federico-ii-database-1.0.0"


def build_index(root: str):
    """Return a list of dicts, one per recording: path, label (0 healthy / 1 pathological), sex, age.

    Labels and metadata come from the per-recording info files distributed with VOICED.
    ``root`` is the data folder; the PhysioNet zip is extracted to raw/voiced/<FOLDER>/.
    ``path`` points to the plain-text signal (voiceNNN.txt), read with :func:`load`.
    """
    folder = Path(root) / "raw" / "voiced" / FOLDER
    index = []
    for info in sorted(folder.glob("voice*-info.txt")):
        fields = {}
        for line in info.read_text(encoding="latin-1").splitlines():
            if ":" in line and "	" in line:
                key, value = line.split("	", 1)
                fields[key.rstrip(":").strip()] = value.strip()
        rec = info.name.replace("-info.txt", "")
        diagnosis = fields["Diagnosis"]
        index.append({
            "record": rec,
            "path": str(folder / f"{rec}.txt"),
            "label": 0 if diagnosis == "healthy" else 1,
            "diagnosis": diagnosis,
            "sex": "w" if fields["Gender"].lower().startswith("f") else "m",   # SVD coding
            "age": int(fields["Age"]),
        })
    return index


def load(path: str) -> np.ndarray:
    """Signal of one recording (8 kHz), as stored in the .txt file (one sample per line)."""
    return np.loadtxt(path, dtype=float)
