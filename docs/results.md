# Results (30 Nov 2026)

All numbers come from `python scripts/analyze.py` (full output: `runs/analysis.txt`, not in git).
UAR and ROC AUC in %, mean ± sample sd over three seeds unless marked "1 seed". The seed changes
the folds, the model initialization and, for P6, the matched subset. Thresholds: GMM and the
age+sex logistic regression use score > 0, the neural models probability ≥ 0.5.

## Main table

| Protocol | age+sex only | GMM baseline | CNN | envelope MLP | source MLP | full fusion |
|---|---|---|---|---|---|---|
| P1 all SVD, speaker folds (UAR) | 80.7 ± 0.5 | 69.4 (1 seed) | 70.0 ± 0.4 | 69.3 ± 0.4 | 67.8 ± 0.2 | 70.4 ± 0.8 |
| P1 (AUC) | 87.6 | 76.2 | 77.4 | 75.7 | 73.7 | 77.6 |
| P5 record folds (UAR) | 80.9 ± 0.1 | 69.7 (1 seed) | 71.0 ± 0.4 | 68.3 ± 1.3 | 68.0 ± 0.1 | 71.0 ± 0.4 |
| P6 age/sex-matched, 321 + 321 (UAR) | 45.2 ± 2.0 | 58.0 ± 1.1 | 57.9 ± 0.3 | 58.8 ± 2.0 | 58.9 ± 1.2 | 59.0 ± 1.1 |
| P6 (AUC) | 42.9 | 62.2 | 61.8 | 61.9 | 62.5 | 62.5 |
| P2 SVD → VOICED, 8 kHz (UAR) | 67.6 | 58.7 ± 2.5 | 60.5 ± 3.0 | 52.7 ± 2.1 | 55.0 ± 1.8 | 55.9 ± 4.1 |
| P2 (AUC) | 71.1 | 65.7 | 64.8 | 59.1 | 60.7 | 63.3 |

Reference (Huckvale & Buciuleac 2021, /a/ neutral, all pathologies, their data): SVM 67.93,
CNN 67.81, ResNet 69.27.

Noise scale: on P6 about ±2 UAR points (321 per class; the three matched subsets overlap, so
the seed sd understates it); on P2 about ±4 (57 healthy VOICED recordings).

## Reading

- P1: the audio models reach about 70 % UAR, the level of Huckvale & Buciuleac, but a model
  that sees only age and sex reaches 80.7 %. Estevez et al. (arXiv:2504.08997) report the same
  for SVD phrases.
- P6: with age and sex matched, every audio model falls to 58–59 % UAR (AUC about 62) while
  age+sex alone falls to 45 %. The audio models stay above chance, but about 11 points of the
  P1 score do not survive matching. On the same matched recordings the models trained on all
  of P1 score 57.6–61.4 % (post hoc, Sec. 6e of the analysis), so the drop comes from which
  recordings are scored, not from the smaller training set. The matched patients are younger
  (median 32 against 52) and have a different diagnosis mix; reweighting to the all-data mix
  changes sensitivity by at most two points.
- P4 ablations: no variant is reliably better than another. Full − CNN: +0.9, +0.4, 0.0 on
  P1 and +2.7, +0.6, 0.0 on P6. Fusion − GMM on P6: +1.1, +0.8, +1.1 (within noise).
- P5: record-level folds change UAR by −1.9 to +1.9 points, with no consistent direction, so
  speaker leakage does not measurably inflate the score here (23.7 % of recordings have their
  speaker in another P5 fold).
- P2: on VOICED every audio model scores 53–61 % UAR, below age+sex alone (67.6 %). Level
  normalization to −20 dB RMS (post hoc) changes AUC by −5.6 to +5.4 points with no consistent
  direction; the VOICED log-mel level stays 0.87 SVD sd above SVD after normalization, so the
  offset is not a gain difference.
- P3: per sex (P1), full fusion scores 71.2 ± 1.6 (men) and 69.4 ± 0.2 (women). Sex-balanced
  training against a size-matched random subset: full −1.2 (men) and −0.0 (women) on average,
  CNN −3.0 for women in all three seeds. Balancing does not help.
