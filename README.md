# Voice Pathology Detection — Hybrid Classical–Neural Pipeline

CS 568 Speech Processing (TED University) term project — Mustafa Mert Süerkan.

A non-invasive screening system that labels a sustained /a/ recording as **healthy** or
**pathological**. Classical speech analysis is implemented from scratch (STFT, MFCC, LPC,
F0/jitter/shimmer) and combined with a small CNN in a late-fusion model. An MFCC–GMM classifier
is the baseline. Training uses the Saarbrücken Voice Database (SVD) with speaker-independent
folds; the VOICED database is a fully external test set.

**Final report:** [`docs/report/report.pdf`](docs/report/report.pdf) (numbers from
`scripts/report_tables.py`; PVQD from `scripts/run_pvqd.py --summary`; sex-balanced training, in `docs/results.md`,
from `scripts/analyze.py`).

Proposal: [`docs/proposal/proposal.pdf`](docs/proposal/proposal.pdf)

![Pipeline](docs/proposal/fig_pipeline.png)

## Status

- [x] Front end: `stft.py`, `mfcc.py`, `lpc.py`, `perturbation.py` (all tests in `tests/` pass)
- [x] SVD download, `.nsp` → `.wav`, `data/svd.py` and `data/voiced.py` indexes
- [x] Speaker-independent folds, age/sex-matched subset, metrics (UAR, F1, ROC AUC)
- [x] GMM baseline, CNN + MLP late fusion and ablations
- [x] Cross-database test on VOICED (P2)
- [x] Results for P1, P2, P4, P5, P6 over three seeds: [`docs/results.md`](docs/results.md)
- [x] Per-sex analysis (P3) from saved scores (`scripts/analyze.py`) and sex-balanced training
  (`scripts/run_sexbal.py`, with a size-matched random control)
- [x] Cleaned SVD set (one recording per speaker, [`docs/svd_cleaning.md`](docs/svd_cleaning.md)), used in the report
- [x] Final paper: [`docs/report/`](docs/report/)
- [ ] Presentation

## Setup

```bash
pip install -r requirements.txt
pip install -e .
pytest
```

The librosa-based tests are skipped when librosa is not installed.

## Running the experiments

```bash
python scripts/fetch_svd.py                    # SVD /a/ recordings and labels (about 263 MB)
python scripts/run_baseline.py --seed 0        # GMM baseline, P1 and P5
python scripts/run_fusion.py --leaky --seed 0  # fusion and ablations, P1, P4 and P5
python scripts/run_fusion.py --matched --seed 0   # P6 (same for run_baseline.py)
python scripts/run_cross.py                    # P2: train on SVD at 8 kHz, test on VOICED
python scripts/run_sexbal.py --mode balanced --seed 0   # P3: sex-balanced training (also --mode random)
python scripts/fig_logmel.py                   # docs/figures/logmel_pair.png
python scripts/analyze.py                      # tables, per-sex results (P3), seed statistics
```

Runs used in the final report (cleaned SVD; repeat for seeds 0, 1, 2):

```bash
python scripts/run_baseline.py --svd-clean --seed 0                          # GMM, 5-fold
python scripts/run_baseline.py --svd-clean --matched --seed 0                # age/sex matched
python scripts/run_baseline.py --svd-clean --matched --match-year --seed 0   # + recording period
python scripts/run_fusion.py --svd-clean --seed 0                            # same three for the neural models
python scripts/run_fusion.py --svd-clean --matched --seed 0
python scripts/run_fusion.py --svd-clean --matched --match-year --seed 0
python scripts/run_cross.py --svd-clean --components 4 --seed 0              # SVD -> VOICED
python scripts/run_avfad.py --svd-clean --seed 0                             # SVD -> AVFAD (data on request)
python scripts/run_pvqd.py --seed 0                                          # SVD -> PVQD (docs/pvqd_protocol.md)
python scripts/report_tables.py --figure                                     # tables and Fig. 3 of the report
```

Every run writes its per-recording scores to `runs/*.npz`; `analyze.py` only reads those files.

## Project layout

```
src/vpd/
  config.py              default parameters (Sec. IV of the proposal)
  features/stft.py       pre-emphasis, framing, Hamming window, STFT        (L6)
  features/mfcc.py       mel filterbank, log-mel, DCT-II, MFCC, deltas      (L6, L9)
  features/lpc.py        autocorrelation, Levinson–Durbin, residual, formants (L7)
  features/perturbation.py  F0 (autocorrelation), jitter, shimmer            (L8)
  data/svd.py, voiced.py dataset indexes
  data/splits.py         speaker-independent stratified folds
  eval/metrics.py        UAR, sensitivity, specificity, F1
  models/gmm_baseline.py MFCC–GMM baseline                                   (L11)
  models/fusion.py       CNN + MLP late fusion
scripts/                 data download, experiment runners, analysis
tests/                   unit tests for every signal-processing block
data/README.md           how to obtain the data
docs/proposal/           proposal (LaTeX source, figure, PDF)
docs/report/             final report (LaTeX source, figures, PDF)
experiments/             resumable driver for the long runs, run validation, summary tables
```

## Evaluation protocols

The counts and scores in this section and in `docs/results.md` are for all 2041 SVD recordings, before
cleaning. The report uses the cleaned set of 1460 speakers; the conclusions are the same.

- **P1:** speaker-independent stratified 5-fold cross-validation on SVD.
- **P2:** train on SVD resampled to 8 kHz, test on VOICED without fine-tuning.
- **P3:** results by sex, plus a sex-balanced training run.
- **P4:** ablations (CNN only, envelope features, source features, full fusion).
- **P5:** speaker leakage. The baseline and the full fusion model are run twice: once with
  record-level folds that let a speaker appear in both training and test, once with the
  speaker-independent folds of P1. The gap shows how much a careless split inflates the score.
- **P6:** age and sex confound. P1 is repeated on a subset matched for sex and 5-year age bin
  (321 healthy, 321 pathological recordings), with three seeds.

### Age confound in SVD

The healthy SVD speakers are much younger than the pathological ones: median age 22
(IQR 20–31) against 52 (IQR 38–62). A classifier that sees only age and sex therefore
separates the classes well on the P1 folds, so a P1 score alone does not show that a model
detects pathology from the voice. Estevez et al. (Journal of Voice, 2025,
doi:10.1016/j.jvoice.2025.11.037; page and table numbers below are from the arXiv version
2504.08997v1) report the same effect on SVD phrases: a random forest on age range and gender
alone reaches 83 % accuracy and a pooled UAR of 0.80 (Table 2; the text on p. 16 gives 83 % for both).
P6 removes this shortcut: on the matched subset the age+sex classifier scores at or below
chance (about 45 % UAR over three seeds), and every model is compared with it on the same folds.
Matching also changes the patient group: the matched pathological recordings are younger
(median 32 against 52) and have a different diagnosis mix (more hyperfunctional dysphonia,
fewer recurrent-nerve paralyses). A drop from P1 to P6 therefore reflects both the removed age
shortcut and the different patients. `scripts/analyze.py` (post hoc) reweights P6 sensitivity
to the all-data diagnosis mix; this adjusts for the diagnosis mix only, not for the younger age
of the matched patients.

Primary metric: unweighted average recall (UAR). Also reported: F1, sensitivity, specificity, and ROC AUC.

### Reference point

Huckvale & Buciuleac (Interspeech 2021, pp. 1399–1403, doi:10.21437/Interspeech.2021-1507)
re-implemented published SVD systems under one protocol: five-fold cross-validation with folds
assigned by speaker number, UAR, /a/ at neutral pitch. With all pathologies they report UAR
67.93 % (SVM on 6373 ComParE features, baseline row of Table 2), 67.81 % (CNN) and 69.27 %
(ResNet), against 77 % and 94 % in the original CNN and ResNet papers (Table 3). On their
organic-pathology subset the /a/ results are 73.49 % (SVM), 69.71 % (CNN) and 70.87 % (ResNet).
These are the numbers our P1 results are compared with, on the all-pathologies setting.

Differences from their setup, as described in the paper:
- Data: they used all sessions, up to 869 healthy; the Zenodo release has /a/ audio for 687
  healthy sessions (see `data/README.md`).
- Pre-processing: they resampled to 20 kHz (SVM) or 16 kHz (CNNs) and normalized every
  recording to −20 dB RMS. We resample to 16 kHz and do not normalize the level.
- Folds: they assigned recordings to folds by speaker number; the exact rule and any
  stratification are not given. We use stratified speaker-grouped folds (`StratifiedGroupKFold`).
- Class imbalance: their CNNs used sample weights (not stated for the SVM); we weight the loss.
- CNN input: a 224×224×3 image (amplitude and two time derivatives) with data augmentation;
  ours is a 40×100 log-mel excerpt without augmentation.
- The paper gives the age ranges of the two groups but does not analyze age as a confound.

## Deviations from the proposal

- Jitter and shimmer: glottal periods are measured on the signal low-passed at 2·F0, because
  peak picking on the raw waveform gave about three times Praat's local jitter. On 297 SVD
  recordings the result agrees with Praat (Spearman 0.84 for jitter, 0.85 for shimmer);
  shimmer is still about 35–50 % higher than Praat's in absolute value.
- VOICED has 57 healthy and 151 pathological recordings by its `-info.txt` files, not 58/150
  as in the proposal table.
- P6 was added after the age confound was found.

## Data

See [`data/README.md`](data/README.md). Audio files are not stored in this repository.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses (SVD: CC BY 4.0; VOICED: ODC-By 1.0).
