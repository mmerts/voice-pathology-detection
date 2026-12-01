# Results (30 Nov 2026)

All numbers come from `python scripts/analyze.py` (full output: `docs/analysis.txt`, a copy of `runs/analysis.txt`).
UAR and ROC AUC in %, mean ± sample sd over three seeds unless marked "1 seed". The seed changes
the folds, the model initialization and, for P6, the matched subset. Thresholds: GMM and the
age+sex logistic regression use score > 0, the neural models probability ≥ 0.5.

## Main table

| Protocol | age+sex only | GMM baseline | CNN | envelope MLP | source MLP | full fusion |
|---|---|---|---|---|---|---|
| P1 all SVD, speaker folds (UAR) | 80.7 ± 0.5 | 68.8 ± 0.6 | 70.0 ± 0.4 | 69.3 ± 0.4 | 67.8 ± 0.2 | 70.4 ± 0.8 |
| P1 (AUC) | 87.6 | 75.5 | 77.4 | 75.7 | 73.7 | 77.6 |
| P5 record folds (UAR) | 80.9 ± 0.1 | 69.6 ± 0.4 | 71.0 ± 0.4 | 68.3 ± 1.3 | 68.0 ± 0.1 | 71.0 ± 0.4 |
| P6 age/sex-matched, 321 + 321 (UAR) | 45.2 ± 2.0 | 58.0 ± 1.1 | 57.9 ± 0.3 | 58.8 ± 2.0 | 58.9 ± 1.2 | 59.0 ± 1.1 |
| P6 (AUC) | 42.9 | 62.2 | 61.8 | 61.9 | 62.5 | 62.5 |
| P2 SVD → VOICED, 8 kHz (UAR) | 67.6 | 59.7 ± 0.8 | 60.5 ± 3.0 | 52.7 ± 2.1 | 55.0 ± 1.8 | 55.9 ± 4.1 |
| P2 (AUC) | 71.1 | 61.7 | 64.8 | 59.1 | 60.7 | 63.3 |

Reference (Huckvale & Buciuleac 2021, /a/ neutral, all pathologies, their data): SVM 67.93,
CNN 67.81, ResNet 69.27.

Noise scale: on P6 about ±2 UAR points (321 per class; the three matched subsets overlap, so
the seed sd understates it); on P2 about ±4 (57 healthy VOICED recordings).

## Reading

- P1: the audio models reach about 70 % UAR, the level of Huckvale & Buciuleac, but a model
  that sees only age and sex reaches 80.7 %. Estevez et al. (J. Voice 2025, arXiv:2504.08997) report the same
  for SVD phrases.
- Proposed vs baseline (Sec. 8 of the analysis, speaker-bootstrap 95 % interval): full fusion −
  GMM on P1 is +1.7 [−0.3, +3.9], +2.3 [+0.1, +4.5] and +0.8 [−1.4, +2.9] for seeds 0–2; on P6
  +1.1, +0.8, +1.1 with intervals of about ±4.5; on P2 the fusion model is 3.8 points below
  the GMM in UAR and 1.6 above it in AUC. The fusion model is at most about 1–2 points better
  than the baseline on SVD and not better across databases. The GMM chose the smallest component count (4) in
  every P1 fold, the lower edge of the grid {4, 8, 16, 32}.
- P6: with age and sex matched, every audio model falls to 58–59 % UAR (AUC about 62), about
  8–9 points above chance; about 11 points of the P1 score do not survive matching. The
  age+sex row falls below chance (45 %, AUC 43) because matching within age bins removes its
  signal and cross-validation then inverts the small remaining imbalance; it is not the
  margin to compare against. On the same matched recordings the models trained on all of P1
  score 57.6–61.4 % (post hoc, Sec. 6e), so the drop comes from which recordings are scored,
  not from the smaller training set. The matched patients are younger (median 32 against 52)
  and have a different diagnosis mix; reweighting to the all-data mix changes sensitivity by
  at most 2.3 points, so the mix does not explain the drop, but their younger age may.
- P4 ablations: on P1 the source-only MLP is 2–3 points below the CNN and the full model in
  all three seeds; CNN, envelope and full do not differ reliably (full − CNN: +0.9, +0.4, 0.0).
  On P6 no variant differs from another beyond noise (full − CNN: +2.7, +0.6, 0.0). The
  handcrafted branch adds nothing measurable to the CNN.
- P5: record-level folds change UAR by −1.9 to +1.9 points; only the CNN rises in all three
  seeds (+0.5, +0.6, +1.9). The age+sex row (+0.6, +0.4, −0.4) shows the size of pure fold
  noise. 23.7 % of recordings (seed 0) have their speaker in another P5 fold, and their extra
  score change is within ±0.02 in probability for every model and seed except envelope in
  seed 0 (post hoc, Sec. 6a). Speaker leakage does not measurably inflate the score here.
- P2: on VOICED every audio model scores 53–61 % UAR, below age+sex alone (67.6 %). The GMM
  row now uses 4 components, the rule in `run_cross.py` (most frequent P1 choice); a first
  run used 16 by mistake and gave UAR 58.7 ± 2.5, AUC 65.7 ± 2.6 (level-normalized: 4
  components 58.5 / 63.0, 16 components 56.4 / 64.0). Rerunning P2 with a different CPU thread
  count changed the CNN-based scores slightly (full AUC by up to 2.8 points in one seed), so
  P2 neural rows are reproducible only with the same thread setting; the table keeps the
  first run. Level normalization to −20 dB RMS (post hoc): envelope AUC rises in
  all three seeds (+1.8, +4.7, +5.4), the other models change in both directions. The
  absolute log-mel offset between VOICED and SVD falls from 0.72 to 0.52 log units but does
  not disappear, so most of it is not a gain difference.
- Estevez groups (post hoc, `scripts/estevez_groups.py`, output `docs/estevez_groups.txt`): P1
  scores split into the six age × sex groups of Estevez et al. (14–30, 31–55, 56+; 10 recordings
  under 14 left out). As in their phrase data, pooled scores hide much weaker group-level
  performance: UAR averaged over the six groups is 59.7–61.8 % for the audio models (pooled
  68–71 %) and 53.1 % for age+sex (pooled 81.0 %). UAR is misleading inside groups because a
  global threshold gives one decision to most of a group, so AUC is the better measure here.
  Group-average AUC is 65–68 for the audio models and 62.5 for age+sex. Wide age bins do not
  remove the age signal: in young women (363 healthy, 104 pathological) age+sex has AUC 74.1
  [67.1, 80.1] (seed 0, speaker bootstrap) and is above full fusion by 10.8 [3.4, 18.1] points.
  Full fusion is clearly ahead only in the older groups (+18.5 [0.2, 37.5] in older women,
  +14.8 [−0.2, 30.5] in older men), which have only 19 and 16 healthy recordings. This supports
  matching within 5-year bins in P6 rather than broad age groups. The numbers are not directly
  comparable with Estevez et al. (phrases, HuBERT, speakers not recordings, threshold 0.68).
- P3: per sex (P1), full fusion scores 71.2 ± 1.6 (men) and 69.4 ± 0.2 (women). Sex-balanced
  training against a size-matched random subset changes full fusion by −1.2 (men) and 0.0
  (women) on average; the other cells move in both directions. Balancing does not help.
