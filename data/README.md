# Data

Audio and features are **not** committed (see `.gitignore`). Expected layout:

```
data/
  raw/svd/        # archives downloaded from Zenodo
  raw/voiced/     # files downloaded from PhysioNet
  interim/svd/    # .wav files converted from .nsp (normal-pitch /a/ only)
  features/       # cached .npy features
```

## Saarbrücken Voice Database (SVD)

- Zenodo record: https://zenodo.org/records/16874898 (DOI 10.5281/zenodo.16874898), CC BY 4.0.
- The release is 73 zip archives (38 GB). `scripts/fetch_svd.py` downloads only what is needed,
  using HTTP range requests, so no archive is downloaded whole:
  - `data.zip` holds every session (2041 with an /a/ recording) as
    `data/<session>/vowels/<session>-a_n.nsp`; `a_n` is /a/ at normal pitch (`_l`, `_h`, `_lhl`
    are low, high and rising-falling pitch). It has no metadata.
  - `healthy.zip` and each per-diagnosis archive hold an `overview.csv` with the columns
    `AufnahmeID` (session), `AufnahmeTyp` (`n` healthy, `p` pathological), `AufnahmeDatum`,
    `Diagnose`, `SprecherID` (speaker), `Geburtsdatum`, `Geschlecht` (`m` / `w`), `Pathologien`.
- `.nsp` is CSL's IFF format (16-bit mono, 50 kHz); the script converts it to `.wav` itself.
- Counts from the overview files: 2225 sessions (869 healthy, 1356 pathological) from
  1853 speakers. 263 sessions are filed under more than one diagnosis; `src/vpd/data/svd.py`
  merges them. 21 speakers have both a healthy and a pathological session, so folds must be
  built by speaker, not by session.
- Audio: the normal-pitch /a/ exists for 2041 sessions (687 healthy, 1354 pathological). The
  other 182 healthy sessions have no audio in the Zenodo release (checked in `data.zip` and
  `healthy.zip` on 30 Nov 2026). They form one block: session ids 2612–2797, recorded
  February–June 1998, almost all men. The reason they are missing is not known. Huckvale and
  Buciuleac (2021) worked with up to 869 healthy sessions, so their data set is larger than ours.
- Some sessions carry a note in `remarks/<session>-remarks.txt`, for example that the normal-pitch
  /a/ was also labelled as low pitch.

Cite: M. Pützer and W. J. Barry, *Saarbrücken Voice Database* (v2), Zenodo, 2008.

## VOICED

- PhysioNet: https://physionet.org/content/voiced/1.0.0/ (Open Data Commons Attribution License v1.0).
- 208 recordings (151 pathological, 57 healthy, counted from the `Diagnosis` field of the
  `-info.txt` files; the proposal table said 58/150), 5 s sustained /a/, 8 kHz.
- Used only as an external test set (protocol P2).

Cite: U. Cesari *et al.*, "A new database of healthy and pathological voices,"
*Computers & Electrical Engineering*, vol. 68, pp. 310–321, 2018.

## AVFAD (supplementary external test)

- Advanced Voice Function Assessment Databases, University of Aveiro; available on request, CC BY-NC-ND 4.0.
- No recording, per-speaker row or per-speaker score is stored in this repository. Layout: `src/vpd/data/avfad.py`.

Cite: L. M. T. Jesus *et al.*, "The Advanced Voice Function Assessment Databases (AVFAD)," in
*Advances in Speech-Language Pathology*, IntechOpen, 2017, doi:10.5772/intechopen.69643.

## PVQD (small external check)

- Perceptual Voice Qualities Database v4, Mendeley Data, doi:10.17632/9dz247gnyb.4, CC BY 4.0.
- Selection rules: `docs/pvqd_protocol.md`. Layout: `src/vpd/data/pvqd.py`.
