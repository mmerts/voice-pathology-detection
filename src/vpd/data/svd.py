"""Index of the Saarbruecken Voice Database (normal-pitch /a/ recordings).

See data/README.md for how to download and convert the files.
"""


import csv
import re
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
                    "date": r["AufnahmeDatum"],
                    "pathologies": set(),
                    "notes": set(),
                })
                if (s["speaker_id"], s["label"]) != (int(r["SprecherID"]), 0 if r["AufnahmeTyp"] == "n" else 1):
                    raise ValueError(f"session {sid} has conflicting rows")
                if r["Pathologien"]:
                    s["pathologies"].add(r["Pathologien"])
                if r.get("Diagnose"):
                    s["notes"].add(r["Diagnose"].strip())
    index = []
    wav_dir = root / "interim" / "svd"
    for sid in sorted(sessions):
        wav = wav_dir / f"{sid}-a_n.wav"
        if not wav.exists():
            continue
        s = dict(sessions[sid])
        s["diagnosis"] = "; ".join(sorted(s.pop("pathologies"))) or "healthy"
        s["note"] = " | ".join(sorted(s.pop("notes")))
        s["path"] = str(wav)
        index.append(s)
    return index


def _age(birth: str, recorded: str) -> int:
    b, r = date.fromisoformat(birth), date.fromisoformat(recorded)
    return r.year - b.year - ((r.month, r.day) < (b.month, b.day))


# ---------------------------------------------------------------------------------------------
# Cleaning (frozen 2 Dec 2026, before any model was run on the cleaned set; see
# docs/svd_cleaning.md). Rules adapted from Chuang 2026, avfad-site-checks,
# s0_audit/svd_meta.py (MIT licence), doi:10.5281/zenodo.24553193.

NON_VOICE = {"Balbuties", "Poltersyndrom", "Non-fluency-Syndrom", "Sigmatismus", "Rhinophonie aperta",
             "Rhinophonie clausa", "Rhinophonie mixta", "Orofaciale Dyspraxie", "Velopharyngoplastik",
             "Morbus Down", "Dish-Syndrom", "Mediale Halscyste"}
POST_SURGERY = {"Chordektomie", "Frontolaterale Teilresektion"}
SINGER = {"Gesangsstimme", "Sängerstimme"}
POST_TREATMENT = re.compile(
    r"Zustand (nach|danach)|nach Botox|Aufnahme nach (Botox|Injektion|OP|Therapie)|"
    r"Aufn\. nach Botox|nach (logop\w*\.? )?Therapie|postoperativ", re.IGNORECASE)
TREATMENT_IS_CAUSE = re.compile(r"Struma|Strumektomie|Schilddrüse", re.IGNORECASE)
BAD_A_N_FILES = {139: "speech_egg_swapped", 141: "speech_egg_swapped", 1573: "miscut"}


def exclusion_flags(r: dict) -> dict:
    """Which cleaning rules a recording breaks (True = excluded by that rule)."""
    labels = set(r["diagnosis"].split("; ")) if r["diagnosis"] != "healthy" else set()
    note = r.get("note", "")
    return {
        "minor": r["age"] < 18,
        "singer": bool(labels & SINGER),
        "non_voice": bool(labels & NON_VOICE),
        "post_surgery": bool(labels & POST_SURGERY),
        "post_treatment_note": bool(POST_TREATMENT.search(note)) and not TREATMENT_IS_CAUSE.search(note),
        "bad_file": r["session_id"] in BAD_A_N_FILES,
    }


def clean_positions(index) -> list[int]:
    """Positions (into ``index``) of the cleaned set: recordings that break no rule, then the
    earliest of them per speaker (ties broken by session id). Sorted ascending."""
    eligible = [i for i, r in enumerate(index) if not any(exclusion_flags(r).values())]
    first = {}
    for i in sorted(eligible, key=lambda i: (index[i]["date"], index[i]["session_id"])):
        first.setdefault(index[i]["speaker_id"], i)
    return sorted(first.values())


def year_period(date_str: str) -> int:
    """Recording period used for year matching: 0 = up to 1998, 1 = 1999-2000, 2 = 2001 on."""
    y = int(date_str[:4])
    return 0 if y <= 1998 else (1 if y <= 2000 else 2)
