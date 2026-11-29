"""Index of the Saarbruecken Voice Database (normal-pitch /a/ recordings).

See data/README.md for how to download and convert the files.
"""


import csv
from datetime import date
from pathlib import Path


def build_index(root: str):
    """Return a list of dicts, one per recording: path, speaker_id, session_id, label (0 healthy /
    1 pathological), diagnosis, sex, age.

    ``root`` is the data folder laid out by scripts/fetch_svd.py:
      raw/svd/overview/*.csv   one overview.csv per Zenodo archive (healthy + each diagnosis)
      interim/svd/<session>-a_n.wav

    A session filed under several diagnoses appears in several CSVs; its rows are merged and
    ``diagnosis`` lists every pathology, joined with "; ". Sessions without an /a/ recording
    are skipped. ``age`` is in whole years at the recording date.
    """
    root = Path(root)
    sessions = {}
    for f in sorted((root / "raw" / "svd" / "overview").glob("*.csv")):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sid = int(r["AufnahmeID"])
                s = sessions.setdefault(sid, {
                    "session_id": sid,
                    "speaker_id": int(r["SprecherID"]),
                    "label": 0 if r["AufnahmeTyp"] == "n" else 1,
                    "sex": r["Geschlecht"],                      # "m" or "w" (weiblich)
                    "age": _age(r["Geburtsdatum"], r["AufnahmeDatum"]),
                    "pathologies": set(),
                })
                if (s["speaker_id"], s["label"]) != (int(r["SprecherID"]), 0 if r["AufnahmeTyp"] == "n" else 1):
                    raise ValueError(f"session {sid} has conflicting rows")
                if r["Pathologien"]:
                    s["pathologies"].add(r["Pathologien"])
    index = []
    wav_dir = root / "interim" / "svd"
    for sid in sorted(sessions):
        wav = wav_dir / f"{sid}-a_n.wav"
        if not wav.exists():
            continue
        s = dict(sessions[sid])
        s["diagnosis"] = "; ".join(sorted(s.pop("pathologies"))) or "healthy"
        s["path"] = str(wav)
        index.append(s)
    return index


def _age(birth: str, recorded: str) -> int:
    b, r = date.fromisoformat(birth), date.fromisoformat(recorded)
    return r.year - b.year - ((r.month, r.day) < (b.month, b.day))
