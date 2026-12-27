# PVQD external test (P8): protocol frozen before any voice-model score

Written 2026-12-08, before any voice model was scored on PVQD. What had been seen at that time is
listed at the end, so that the reader can judge which choices could have been influenced.

## Data
- Perceptual Voice Qualities Database v4 (Walden; Mendeley Data, doi:10.17632/9dz247gnyb.4,
  CC BY 4.0). 296 wav files (44.1 kHz or 25 kHz, 16 bit), each holding sustained /a/, /i/ and the
  CAPE-V sentences. `Demographics.xlsx`: file id, sex, age, Diagnosis.
- Join: file name and table id compared after lower-casing and removing the "ENSS" suffix and all
  non-alphanumerics. Expected: 296 files matched, one table row (PT105) without a file.
- Site = alphabetic prefix of the id (BL, LA, NYU, PT, SJ).

## Labels (rule already used for the age+sex check, kept unchanged)
- Diagnosis "N" -> 0 (healthy). The PVQD documentation says "N" means only that the speaker reported
  no voice complaint; it is not a clinical examination. This is a label-validity limitation.
- Diagnosis empty -> excluded (all 20 BL files).
- Anything else ("Y" or a named etiology) -> 1 (pathological).
- Adults only (age >= 18), as in the frozen SVD cleaning rules (docs/svd_cleaning.md).

## Test sets
- Primary: site LA, adults, labelled. LA is the only site with both classes
  (SJ: 67 healthy / 0 pathological; PT 0 / 133; NYU 0 / 29). About 46 speakers; low power expected.
- Descriptive only (not a test of pathology detection): all labelled adults. Site and sampling rate
  are confounded with the label there (all 132 files at 25 kHz are pathological), so any score on
  this set can come from recording site or equipment.
- Sensitivity run (primary set): drop the "Y" cases that have no named etiology.

## /a/ segment (label-blind)
- Resample to 8 kHz; voiced runs found with the AVFAD rules unchanged (`vpd.data.avfad.voiced_runs`).
- Take the first of the FIRST THREE voiced runs that looks like a steady /a/: level s.d. over 25 ms frames in its middle half
  < 3 dB (a sustained vowel, not a sentence) and band energy 1800-3200 Hz relative to 550-1300 Hz
  < -10 dB (an /a/ has F1 near 600-900 Hz and little energy above 1.8 kHz; an /i/ has strong
  energy there). Trim 0.2 s from both ends as for AVFAD.
- No qualifying run among the first three -> the file is excluded; the number excluded is reported by class.
- The rule was designed on the acoustics of all 296 files (run lengths and band ratios) and on the
  47 LA files without looking at their labels.

### Revision 1 (2026-12-08, still before any voice-model score)
The first version searched all voiced runs. A label-blind check on all 267 labelled adults showed
that in about 60 files the chosen run was the 4th to 12th, i.e. most likely inside the CAPE-V
sentences, which follow the vowels. The search is therefore limited to the first three runs.
With this rule 39 of the 46 LA adults have an /a/ segment, all in the first run; 7 are excluded.

## Models and statistics (no tuning on PVQD)
- Exactly P7 (`scripts/run_avfad.py`): cleaned SVD, 8 kHz, age+sex logistic regression, GMM with
  4 components, cnn / envelope / source / full. Seeds 0, 1, 2. VOICED scored in the same run:
  GMM, envelope and source must reproduce `runs/cross_clean_seed*.npz` (cnn/full may differ by
  thread scheduling, as seen for P7).
- Primary statistic: paired bootstrap of AUC(voice model) - AUC(age+sex) on the primary set,
  seed-averaged AUC, class-stratified, B = 20000, two-sided; five models -> Bonferroni 0.01.
- Per-sample scores, ids, site, age, sex saved to `runs/pvqd_clean_seed<s>.npz` with a sidecar,
  checked by `experiments/validate_run.py`.

## Reading of the outcomes, written before running
- Voice models clearly below age+sex (CI of the difference below 0): the VOICED finding repeats
  on a second external database.
- Difference CI covers 0: inconclusive; with about 22 healthy speakers this is the expected outcome.
- Voice models above age+sex: ambiguous, not evidence of a pathology signal. Inside LA the healthy
  speakers are still younger (median 25 vs 46), so a voice model can score by hearing age.
- Recording period and equipment of LA healthy vs LA pathological speakers are unknown.

## Seen before freezing
- Age+sex (SVD-trained) on all labelled PVQD: AUC 81.1 [75.2, 86.6]; adults 83.3; LA only (47,
  all ages): 73.5 [56.5, 88.4].
- The site x label table and the sampling-rate x label table above.
- Run lengths and band ratios of the voiced runs (no labels attached) used to set the /a/ rule.
