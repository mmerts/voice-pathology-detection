# Literature check, 1 Dec 2026

Checked against the Consensus Deep report (`consensus_deep.md`, `consensus_deep.pdf`).

## Gap-matrix cells that the gap table called "not found"

| Cell | Papers in the cell | Relevant to our finding? |
|---|---|---|
| Matched cohorts × SVD (2) | Huckvale & Buciuleac 2021; Kafentzis 2026 "Separating Voice from Age in COPD Screening" | No. Neither matches healthy and pathological SVD speakers. COPD is not a voice disorder. |
| Matched cohorts × VOICED (1) | Shukla 2026 (Bridge2AI, Parkinson) | No. Different data set and task. Useful as a parallel. |
| Cross-database × VOICED (3) | Shukla 2026; Gupta 2026 "Data-driven refinements for voice disorder classification"; Verde et al. 2019 "Dysphonia Detection Index (DDI)", IEEE Access 7:55689, doi:10.1109/ACCESS.2019.2913444 | **Verde 2019, full text read (IEEE Xplore, open access):** not a rival for (c). It pools MEEI + SVD (685 + 685) + VOICED (all 208) into one set of 2003 /a/ recordings and also tests each database on its own, both with random 70/30 splits. There is no train-on-one, test-on-another experiment. Age and gender are **inputs** to the DDI model ("physiological information about user have been used, such as gender and age"). The paper reports the age gap (SVD healthy 27.6 ± 12 vs pathological 50.1 ± 15.2 years) but does not control for it, and it has no audio-only or metadata-only baseline. Its SVD accuracy (~80 %) may therefore partly reflect age. This supports our argument and is worth citing. Gupta 2026 was not read. |
| Leakage tests × SVD (4) | Vrba 2025 (Reproducible ML…); Turkoglu 2026 "Acoustic Feature-Based Laryngeal Voice Disorder Classification"; **Vrba 2026 "Feature scaling induced data leakage quantification in machine learning-based voice pathology detection" (Applied Soft Computing)**; Kafentzis 2026 | Judging by its title only (full text not read; abstract hidden on Consensus), Vrba 2026 is about leakage from feature scaling, not speaker leakage. If so, it differs from our P5, but it should be cited and the difference stated. Turkoglu 2026 was not read. |

## Metadata (Crossref, 1 Dec 2026)

- Estevez, Bonomi, Ribas, Ortega, Ferrer, "Beyond Global Metrics …", **Journal of Voice, Dec 2025**, doi:10.1016/j.jvoice.2025.11.037. It is published, not only an arXiv preprint.
- Shukla, Naliyatthaliyazchayil, Gichoya, Purkayastha, JMIR 28:e95609, 20 Aug 2026, doi:10.2196/95609.
- Gómez-García, Moro-Velázquez, Godino-Llorente, BSPC 48 (Feb 2019; online 2018), doi:10.1016/j.bspc.2018.09.003.
- Tirronen, Kadiri, Alku, IEEE OJSP 4 (2023), doi:10.1109/ojsp.2023.3242862.

## Content checked in full text

- **Shukla 2026** (jmir.org; abstract and result snippets only, cut at about 100 characters). The full-cohort claim is confirmed: age alone was statistically indistinguishable from the audio spectrogram transformer (PD AUC 0.875 vs 0.843). One snippet gives an age-restricted AUC of 0.787, and the earlier Consensus pro report gave 0.726 (US-only, 60–80), so neither should be quoted as "the" restricted result. The matching results were not seen.
- **Zhang et al. 2022** (Applied Sciences 12:8129, full text). This is a **3-class** task (healthy / neuromuscular / structural) across MEEI, SVD and HUPA. Six transfer directions; JSTL accuracy is 52.03 % (M→S) to 65.83 % (M→H). Sex is mentioned only as a source of variability, not controlled. Confirmed. It is not a binary healthy-vs-pathological task, so it is not directly comparable to our P2.

## Second round (1 Dec 2026)

- **Gupta, Madill, Jin et al. 2026**, "Data-driven refinements for voice disorder classification:
  improving accuracy and generalisability", Frontiers in Digital Health, doi:10.3389/fdgth.2026.1800552.
  Full text read (frontiersin.org). **This is partial prior art for (c).** They train only on SVD,
  with speaker-disjoint splits, and test on MEEI, Uncommon Voice, VOICED and AVFAD. Binary
  detection on VOICED is near chance for wav2vec, UniSpeech-SAT and MFCC models: "VOICED … exhibited
  complete mode collapse in our models, with nearly all samples misclassified as normal".
  Models trained on /a/ do better on VOICED than models trained on phrases. There is no age/sex
  baseline and no age/sex control (no mention of age or demographics found in the text). So
  "audio models trained on SVD do poorly on VOICED" is already published. Our new part is
  narrower: age+sex alone (67.6 % UAR) beats every audio model on SVD→VOICED.
- **Türkoğlu & Özseven 2026**, AICCONF (IEEE), doi:10.1109/AICCONF69182.2026.11600676. Abstract
  read. A 3-class task on SVD (healthy, recurrent nerve paresis, vocal fold polyp) with a
  "patient-based training-test separation … to prevent data leakage". It does not measure how
  much leakage inflates scores, so it is not a rival for (f).
- **Vrba, Steinbach, Jirsa, Homma 2026**, Applied Soft Computing 199:115349,
  doi:10.1016/j.asoc.2026.115349 (CC BY, open access). The highlights, abstract and parts of the
  text were read after the user cleared the captcha. The paper is about **scaler leakage** (scaling
  fitted on all data before splitting), not speaker leakage. It runs 1000 repetitions per setting
  on VOICED and SVD. The leakage effect ranges from −0.14 to +0.14 UAR points on SVD and from −8.3
  to +7.8 on VOICED, with "no consistent substantial bias". Their feature set includes sex and age
  as inputs. It is not a rival for (f), which is about speaker leakage. Cite it as the
  scaling-leakage counterpart. Our pipeline fits all standardization statistics on training data only (code
  read on 1 Dec: run_baseline outer and inner folds, run_fusion fitting part, run_cross and
  run_cross_levelnorm SVD only; run_sexbal and the feature cache not checked).

## Not verified (content)

- **Gómez-García 2018/2019**: only the abstract was read (ScienceDirect, after the captcha; no
  full-text access). Abstract: "for the experiments carried out using the Saarbrüecken voice
  dataset, the area under the ROC curve of the system reached 0.88 in an intra-dataset setting
  and ranged from 0.82 to 0.94 in cross-dataset scenarios". Their final system combines several
  speech tasks hierarchically and uses speaker-recognition methods (UBM). The abstract does not
  name the target corpora; Consensus said GMar, HUPA, ATIC and DN, which is unverified, and
  VOICED is not mentioned. Sex is studied as a variability factor; age is not mentioned.
  **Full text read later on 1 Dec** (ScienceDirect, TED University access):
  - SVD subset: 1538 recordings (568 normophonic, 970 pathological), ages 16–69. Recordings
    "with a low dynamic range or interferences" were removed.
  - Cross-dataset (Sec. 3.4.2): trained on SVD, tested on GMar (/a/, /i/, /u/), HUPA (/a/),
    ATIC (/a/) and DN (/a/). "AUC varying between 0.75 to 0.94. When the vowel /a/ is
    considered AUC is always superior to 0.82." VOICED is **not** among the target sets.
  - Age: shown only as histograms (Fig. 1). No age control and no demographic baseline.
    In ATIC the pathological voices come from ENT services, while the normophonic speakers
    are "teachers and students recruited at Málaga University". The recording sites differ,
    and probably the ages too, so the high cross-dataset AUC may partly reflect that.
  - Sex (Experiment 2): sex-dependent models gain only a little on SVD (AUC 0.78 vs 0.77).
    This matches our P3, where sex-balanced training did not help.
  - Consequence for P2: their 0.82–0.94 is not comparable with our SVD→VOICED AUC of 59–65.
    The target corpora, the SVD subset (filtered) and the system (hierarchical, several speech
    tasks, UBM) all differ. Gupta 2026 (SVD→VOICED near chance) is the closer comparison.
- **Tirronen 2023** baseline numbers (MFCC 72.01 %, SSL 75.65 %): not read.
- Gupta 2026, Verde 2019, Turkoglu 2026, Vrba 2026: not read.
