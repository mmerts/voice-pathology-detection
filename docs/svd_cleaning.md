# SVD cleaning and the recording-year check (frozen 2 Dec 2026)

Written before any model was trained or evaluated on the cleaned set. Only the counts below
had been looked at (no scores). Code: `vpd.data.svd.exclusion_flags`, `clean_positions`,
`year_period`; tests in `tests/test_svd_clean.py`.

## Why

Chuang (2026, doi:10.5281/zenodo.24553193, `s0_audit/svd_meta.py`, MIT) cleans SVD before use.
Our runs used every normal-pitch /a/ recording (2041 recordings, 1678 speakers), including
recordings made after treatment and several sessions of the same speaker.

## Rules (adapted from Chuang 2026)

A recording is excluded if any rule applies:

| Rule | Definition | Healthy | Pathological |
|---|---|---|---|
| minor | age < 18 at recording | 19 | 21 |
| singer | label "Gesangsstimme" or "Sängerstimme" | 0 | 19 |
| non_voice | not a voice disorder (stuttering, cluttering, sigmatism, rhinophonia, orofacial dyspraxia, velopharyngoplasty, Down syndrome, DISH, median neck cyst) | 0 | 52 |
| post_surgery | "Chordektomie" or "Frontolaterale Teilresektion" | 0 | 92 |
| post_treatment_note | the diagnosis note says the recording was made after treatment ("Zustand nach", "nach Botox", "postoperativ", ...), unless it names thyroid surgery as the cause | 0 | 259 |
| bad_file | sessions 139, 141 (speech/EGG swapped), 1573 (miscut) | 1 | 2 |

Then one recording per speaker: the earliest eligible one (ties by session id).

Result: 1670 eligible recordings, 1460 after one per speaker (658 healthy, 802 pathological).
Median age healthy 22, pathological 51 (before: 22 / 52). Chuang reports 1459 speakers.

## Recording year

In the cleaned set every 1997 recording is healthy (46 / 0) and 2003-2004 is 4 healthy / 98
pathological. Periods used for matching: up to 1998, 1999-2000, 2001 on.

## What is run (3 seeds each, same code paths as before, `--svd-clean`)

- P1 and P5: GMM baseline and the four neural variants on the cleaned set.
- P6: age x sex matching on the cleaned set, and age x sex x period matching (`--match-year`).
- P2: cleaned SVD -> VOICED; P7: cleaned SVD -> AVFAD (HSA primary).
- Year check on cleaned SVD, P1 speaker folds: logistic regression on year only, on age+sex,
  and on age+sex+year (`scripts/svd_year_check.py`).

Readings fixed in advance:
- If year-only UAR is well above 50 % and age+sex+year beats age+sex, the year is an extra
  shortcut and P6 without year matching overstates what audio does.
- If the P6 audio scores stay about the same with year matching, the year does not explain them.
- The headline claims (VOICED: age+sex beats audio; AVFAD-HSA: age+sex at chance, audio above
  it) are restated with the cleaned numbers, whatever they are.

The old (uncleaned) results stay in `docs/results.md`; the cleaned ones are reported next to them.
