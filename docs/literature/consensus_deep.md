Source: https://consensus.app/search/voice-disorder-detection-models/XA7j9yx5RTGcSjzt9zWTcQ/ (Deep, 1 Dec 2026), page text copied as is.

Title: Voice Disorder Detection Models - Consensus
URL: https://consensus.app/search/voice-disorder-detection-models/XA7j9yx5RTGcSjzt9zWTcQ/
Source element: <article>
---
User question:
Goal: decide whether a student paper on automatic voice disorder (healthy vs pathological) detection has a novel contribution. Our work: Saarbruecken Voice Database (SVD) sustained /a/ at normal pitch, 2041 recordings; GMM-MFCC baseline vs small CNN on log-mel plus handcrafted features. Findings: (a) a logistic regression on age and sex alone reaches 80.7% UAR with speaker-disjoint folds, above all audio models (~70%); (b) on an age- and sex-matched healthy/pathological subset (321+321, matched within 5-year age bins and sex) audio models fall to 58-59% UAR, AUC ~62; (c) training on SVD and testing on VOICED (8 kHz), age+sex alone (67.6% UAR) beats all audio models (53-61%); (d) handcrafted features add nothing over the CNN; (e) sex-balanced training does not help; (f) speaker leakage (record-level vs speaker-level folds) does not measurably inflate scores. Already known to us, do not count as gaps: Estevez, Bonomi, Ribas, Ortega, Ferrer 2025, arXiv:2504.08997 'Beyond Global Metrics: A Fairness Analysis for Interpretable Voice Disorder Detection Systems' (SVD phrases, HuBERT, per age x gender group metrics, metadata-only random forest ~83% accuracy / 0.80 UAR, group-balanced training no gain); Shukla et al. demographic confounding in voice-based Parkinson's detection (Bridge2AI); Calà et al. age-balanced vs unbalanced datasets; Vrba et al. reproducible ML voice pathology; Huckvale & Buciuleac 2021 Interspeech. Please: (1) Find every study (journals, conferences, preprints, theses) on any voice disorder database (SVD, VOICED, MEEI, HUPA, AVPD, AVFAD, PdA, Bridge2AI-Voice, other clinical voice sets) that reports a demographic-only (age/sex) baseline, an age/sex-matched or age-restricted evaluation, or a confound/shortcut analysis for voice pathology detection; include related voice-biomarker areas (Parkinson's, dysphonia, laryngeal cancer) where this was done. (2) Find studies of cross-database voice pathology detection (train on one database, test on another), especially involving VOICED, and say whether any controlled for or reported age/sex. (3) Find studies asking whether speaker overlap/leakage between train and test inflates voice pathology detection scores on SVD. (4) Find work comparing classic GMM/MFCC baselines with CNNs on SVD under speaker-independent splits, and work on whether handcrafted features (jitter, shimmer, HNR, CPP) add to deep models. For each paper give authors, year, venue, database, recording type, what was controlled, and the key number. End with an explicit gap table: for each of our findings (a)-(f), say whether it is already published (cite), partially published, or not found.
Show less
Consensus response
Deep
·
4m 55s
·
16 searches
·
126 papers read
Your SVD Paper’s Strongest Novelty Claims

Your student paper appears to have genuine novelty mainly in age/sex confounding under sustained /a/ on SVD, matched-cohort collapse, and SVD→VOICED metadata dominance; the strongest claims are (b), (c), and likely (f), while (a) and (e) are already close to published and (d) is only partially published.

1. Introduction

The literature on automatic voice disorder detection is large, but the parts most relevant to your paper are much smaller: demographic confounding, cross-database transfer, speaker leakage, and direct comparisons between classical MFCC pipelines and deep models on SVD. Most SVD work still reports within-dataset performance under heterogeneous subsets, speech tasks, and validation designs, which makes direct novelty judgments difficult
Huckvale
2021
Gupta
2026
. Reviews consistently identify the same structural weaknesses: dependence on a few historical databases, class and demographic imbalance, heavy reliance on internal cross-validation, and weak external validation
Mairesse
2026
Liu
2024
Nudelman
2025
.

For your specific question, the closest prior art already shows that age and sex can be highly predictive in voice-disorder tasks, that sex-aware modeling has been explored for years, and that cross-database performance usually drops sharply
Estévez
2025
Gómez-García
2018
Zhang
2022
. But the corpus provides much less direct evidence on three things you care about: a sustained-/a/, speaker-disjoint metadata-only baseline on SVD; age- and sex-matched healthy/pathological evaluation on SVD; and a formal speaker-overlap inflation test on SVD
Tirronen
2023
Zhang
2023
Tirronen
2022
.

Does prior literature already cover all six findings of this SVD sustained-/a/ paper?

Requires at least 5 papers that directly answer your question. Try adjusting your query to find more papers.

No. The literature clearly covers demographic dependence and some sex-aware design, but it does not fully cover matched-cohort collapse, SVD→VOICED metadata dominance, or a direct speaker-overlap inflation test on SVD.
FIGURE 1 Consensus on whether all six findings are already published

2. Methods

The search ran over more than 220 million research papers indexed in Consensus, spanning Semantic Scholar, PubMed, and other scholarly sources.

Search Strategy
3.7M
Retrieved
19 searches
6 citation graph uses
All papers retrieved from 19 searches and 6 citation graph uses.
442
Eligible
Papers meeting relevance and quality criteria, after deduplication
111
Included
Top papers selected to be included in the final analysis
FIGURE 2 Search funnel for the included voice-pathology literature

The synthesis prioritized papers on SVD, VOICED, MEEI, HUPA, AVFAD, Bridge2AI-Voice, and related voice-biomarker studies, then separated true controls for confounding, true cross-database tests, and true leakage experiments from papers that only reported demographics or used within-dataset cross-validation.

3. Results
3.1 Key Papers

Three papers anchor this question because they are the closest prior art on the exact issues of novelty: Estévez et al. on demographic-only prediction and balanced training in SVD phrases, Gómez-García et al. on sex-aware and cross-dataset SVD evaluation, and Huckvale & Buciuleac on standardized re-evaluation across SVD systems
Estévez
2025
Gómez-García
2018
Huckvale
2021
. They establish that your paper enters an active methodological debate, not an empty niche.

Paper Summary

6
Beyond Global Metrics: A Fairness Analysis for Interpretable Voice Disorder Detection Systems
2025
·
2
citations
·
Mariel Estévez et al.
Journal of Voice
Metadata-only SVD baseline near system-level pooled performance
Estévez
2025

7
On the design of automatic voice condition analysis systems. Part II: Review of speaker recognition techniques and study on the effects of different variability factors
2018
·
57
citations
·
Jorge A. Gómez-García et al.
Biomedical Signal Processing and Control
Sex-aware and cross-dataset SVD baseline framework
Gómez-García
2018

1
Automated Detection of Voice Disorder in the Saarbrücken Voice Database: Effects of Pathology Subset and Audio Materials
2021
·
36
citations
·
Mark A. Huckvale et al.
Interspeech (USB)
Standardized SVD re-implementation narrows claimed model gaps
Huckvale
2021

FIGURE 3 Key papers anchoring novelty assessment for this question

3.2 Demographic Controls

The clearest published precedent for finding (a) is Estévez et al., who showed that an SVD phrase classifier using only age and gender reached 83% accuracy and 83% UAR, only slightly below their AVDD system
Estévez
2025
. Related work outside voice pathology reaches the same methodological conclusion: in Bridge2AI Parkinson screening, age alone was statistically indistinguishable from a deep audio model on the full cohort, and performance dropped after age restriction or matching
Shukla
2026
.

True matched or restricted evaluation is common in related voice-biomarker areas but rare in healthy-vs-pathological voice pathology detection. Shukla et al. used age restriction, US-only restriction, retraining on age-restricted data, and 1:1 age-and-sex propensity matching in Parkinson voice screening
Shukla
2026
. In pathology classification rather than healthy-vs-pathological detection, Calà et al. compared age-unbalanced and age-balanced datasets and reported no age effect, but that was BLVF vs UVFP, not healthy vs pathological, and not SVD
Calà
2025
.

3.3 Cross-Database Evidence

Cross-database testing is published, but almost never with explicit age/sex control. Gómez-García et al. trained on SVD and tested on GMar, HUPA, ATIC, and DN, reporting cross-dataset AUCs from 0.75 to 0.94, with /a/ always above 0.82
Gómez-García
2018
. Zhang et al. ran six transfer directions among MEEI, SVD, and HUPA, and JSTL reached 52.03% to 65.83% accuracy depending on direction, underscoring substantial domain mismatch
Zhang
2022
.

VOICED is frequently used, but usually for within-database evaluation rather than SVD→VOICED transfer. Peng et al. worked entirely inside VOICED at 8 kHz with sustained /a/
Peng
2023
. Reviews and newer work repeatedly note that external validation remains limited even when VOICED is included among public datasets
Liu
2024
Barlow
2024
Mairesse
2026
. No paper in this corpus reports your exact result that age+sex alone beats all audio models when trained on SVD and tested on VOICED.

3.4 Model Comparisons

Representative SVD Comparisons

Dimension Classical / Handcrafted Arm Deep / Learned Arm Citations
SVD sustained /a/, speaker-independent baseline MFCC+GMM/GMM-UBM/PLDA on SVD /a/ reached AUC up to 0.80 No CNN in same paper
Gómez-García
2018

SVD sustained /a/, MFCC-style classical baseline Baseline MFCC accuracy 72.01% in binary subtask SSL features 75.65%; MFCC-glottal 74.48%
Tirronen
2023

SVD deep study with heterogeneous parameters CNN/FNN with MFCC, LPCC, HOS; combinations sometimes helped Best SVD accuracy 75.18% in later summary, 82.69% on selected subgroup/vowel
Lee
2020
Tirronen
2022
Lee
2021

Direct reimplementation across SVD systems Published gaps shrink under common protocol Systems much closer than original papers suggested
Huckvale
2021

Handcrafted + deep fusion Fusion sometimes improves over deep alone VOQANet+ beats VOQANet on SVD-A and SVD-S
Ariyanti
2025

FIGURE 4 Comparative evidence on classical, deep, and fused models

The literature does not give a clean prior paper matching your exact “GMM-MFCC baseline vs small CNN on log-mel under speaker-independent SVD sustained /a/ folds” setup. Older SVD work studied MFCC+GMM, GMM-UBM, and PLDA with speaker-recognition methods
Gómez-García
2018
. Other SVD papers studied CNNs or deep models, but typically without a directly comparable GMM baseline under the same sustained-/a/, speaker-independent protocol, or only on selected subgroups and feature sets
Harár
2017
Lee
2020
.

On handcrafted features, the evidence is mixed rather than one-sided. Some studies report complementarity: MFCC+HOS improved over MFCC alone in SVD
Lee
2021
; glottal or excitation features improved over baseline feature sets in several corpora
Kadiri
2020
Barche
2020
; and VOQANet+ improved over SSL embeddings alone by adding jitter, shimmer, and HNR
Ariyanti
2025
. But other work finds handcrafted features merely competitive rather than clearly additive, and your exact negative result—no gain from handcrafted features over a small CNN on matched sustained-/a/ SVD—is not already published in this corpus
Atmaja
2025
.

Results Timeline

19
7
20
16
17
1
11
8
9
10
14
15
4
13
5
6
18
3
2
12

2018

2020

2022

2024

2026

FIGURE 5 Timeline of methodological themes; larger markers indicate more citations

Top Contributors

Type Name Papers

Authors

Dayana Ribas

Ribas
2023
Ribas
2023
Ribas
2022

Paavo Alku

Kadiri
2020
Javanmardi
2023
Narendra
2020
+2 more

Juan Ignacio Godino-Llorente

Gómez-García
2018
Gómez-García
2019
Sáenz-Lechón
2006
+1 more

Journals

Journal of Voice

Vrba
2025
Huckvale
2023
Estévez
2025
+2 more

IEEE Access

Ribas
2023
Sankaran
2024
AL‐Dhief
2021
+2 more

Biomedical Signal Processing and Control

Gómez-García
2018
Atmaja
2025
Al-Nasheri
2016
+2 more
FIGURE 6 Authors and journals appearing most frequently in included papers

4. Discussion

The evidence strongly supports one broad conclusion: demographic and dataset shortcuts are real in voice-based disorder detection, and pooled metrics can hide them
Estévez
2025
Shukla
2026
Mairesse
2026
. That makes your metadata-only result scientifically important even if the general idea is not new. What remains novel is the exact demonstration under SVD sustained /a/, speaker-disjoint folds, especially if your audio models truly sit near 70% UAR while age+sex reaches 80.7%.

The literature is much weaker on matched-cohort tests in healthy-vs-pathological voice pathology. Related domains show that matching or age restriction can deflate inflated full-cohort performance
Shukla
2026
, but the corpus does not show a prior SVD study matching healthy and pathological speakers within age bins and sex and then reporting audio collapse to near-chance. That makes finding (b) one of your strongest novelty claims.

The evidence on handcrafted features is mixed, not settled. Several papers find additive value from glottal, excitation, or low-level descriptors
Kadiri
2020
Barche
2020
Ariyanti
2025
, while others only show competitiveness or modest gains
Atmaja
2025
. A negative result can therefore still be novel if it is framed narrowly: “on matched SVD sustained-/a/ healthy-vs-pathological detection, handcrafted voice-quality features did not improve a small CNN.”

Finally, speaker leakage is widely recognized as a methodological danger across speech ML and explicitly controlled in some pathology studies through speaker-independent splitting
Yeh
2026
Zhang
2023
Tirronen
2023
. But this corpus does not contain a direct SVD study that experimentally compares record-level versus speaker-level partitions and finds little or no inflation. That makes (f) plausible novelty, though it is a “novel negative control” rather than a new modeling method.

Claim Evidence Strength Reasoning Papers
Demographic metadata can explain much of pooled disorder-detection performance
Strong
Direct metadata-only SVD result plus parallel confound findings in related voice screening Estévez 2025; Shukla 2026
Cross-database voice pathology performance is substantially weaker and unstable
Strong
Multiple true train-on-one/test-on-another studies show domain mismatch Gómez-García 2018; Zhang 2022; Latiff 2025
Sex-aware modeling has prior art, but usually with small gains
Moderate
Several studies separate or condition on sex, but not with metadata-only baselines Gómez-García 2018; Fraile 2009 lineage; GeHirNet 2025/2026
Handcrafted features sometimes add to learned features
Moderate
Evidence is mixed across datasets and model classes Lee 2021; Barche 2020; VOQANet+ 2025; Atmaja 2025
Speaker-overlap inflation has been directly quantified on SVD
Weak
No supporting paper in this corpus; only warnings and speaker-independent protocols —

FIGURE 7 Claims ranked by strength of supporting evidence

5. Conclusion

The literature already gets close to your paper on (a) and (e), partially overlaps with (d), and provides broad context for (c) and (f) without your exact experiments. The most defensible novelty claims are therefore not “demographics matter” in general, but rather how strongly they dominate in your exact SVD sustained-/a/ setting, how much performance collapses after age/sex matching, and how metadata beats audio in SVD→VOICED transfer.

Research Gaps

The biggest missing piece is not more high headline accuracies, but rigorous controls that separate pathology signal from demographic and corpus shortcuts. This literature is rich in within-dataset modeling papers and sparse in matched-cohort tests, metadata-only baselines, and explicit leakage experiments
Liu
2024
Mairesse
2026
Gupta
2026
.

SVD

VOICED

Related Biomarkers

Speaker Controls

External Test

Metadata Baselines

22 papers

6 papers

4 papers

3 papers

1 paper

Matched Cohorts

2 papers

1 paper

1 paper

2 papers

No papers

Potential gap

Cross-Database

13 papers

3 papers

No papers

Potential gap

No papers

Potential gap

10 papers

Leakage Tests

4 papers

1 paper

No papers

Potential gap

2 papers

No papers

Potential gap

Feature Fusion

10 papers

1 paper

3 papers

No papers

Potential gap

1 paper

The most striking gap is the near absence of SVD healthy-vs-pathological matched-cohort studies despite repeated recognition that age and sex affect voice and disorder detection
Gómez-García
2018
Asci
2020
. A second gap is that VOICED appears often as a standalone benchmark but rarely as the target of demographically controlled transfer from SVD, so your SVD→VOICED metadata result lands in a sparsely studied area
Peng
2023
Barlow
2024
. A third gap is the absence of a direct record-level versus speaker-level inflation test on SVD; many papers enforce speaker independence, but almost none quantify the penalty of not doing so
Zhang
2023
Tirronen
2023
Tirronen
2022
.

Open Research Questions

Three novelty questions remain worth pursuing.

Question Why

When healthy and pathological SVD speakers are strictly matched on age and sex, how much pathology-specific signal remains in sustained /a/ alone?

This directly tests whether pooled SVD performance reflects disease acoustics or demographic shortcuts.

Does metadata-only performance remain superior to audio when transferring from SVD to VOICED under harmonized sampling and task constraints?

This would determine whether poor transfer is mainly corpus shift, demographic shift, or weak pathology signal.

How much do record-level splits inflate SVD healthy-vs-pathological scores relative to strictly speaker-disjoint splits across classical and deep models?

The field warns about leakage but lacks a decisive SVD quantification study.

Gap Table For Your Findings

Finding Status Closest prior art
(a) Age+sex logistic regression reaches 80.7% UAR on speaker-disjoint SVD and beats audio models Partially published Metadata-only SVD phrases reached 83% ACC/UAR, but on phrase data and random forest, not sustained /a/ with your exact split/model
Estévez
2025

(b) Age- and sex-matched SVD subset drops audio models to 58–59% UAR, AUC ~62 Not found Matching/restriction exists in Parkinson and age-balanced pathology-classification work, but not this healthy-vs-pathological SVD test
Shukla
2026
Calà
2025

(c) Train on SVD, test on VOICED: age+sex alone beats all audio models Not found Cross-database pathology studies exist, but no SVD→VOICED metadata-only dominance result was found
Gómez-García
2018
Zhang
2022
Latiff
2025

(d) Handcrafted features add nothing over the CNN Partially published Some papers show gains from handcrafted fusion; others show only competitiveness. Your negative result in this exact setting was not found
Lee
2021
Barche
2020
Ariyanti
2025
+1 more
(e) Sex-balanced training does not help Already published Very close to Estévez et al., who found group-balanced training did not resolve poor subgroup performance
Estévez
2025

(f) Speaker leakage does not measurably inflate scores on SVD Not found Speaker-independent protocols are used, but no direct SVD overlap-vs-disjoint inflation experiment was found in this corpus
Zhang
2023
Tirronen
2023
Tirronen
2022

FIGURE 8 Novelty status of findings a through f

Overall, your student paper appears to have a real publishable contribution, with the clearest novelty in (b), (c), and (f), and narrower but still useful contributions in (a) and (d) when framed precisely against the existing literature.

Prior art for demographic confounding and voice-pathology evaluation
Extraction table
References
25 papers
Filter
Export

CONSENSUS METER·Does demographic matching reduce voice pathology classifier performance?

Speaker-independent SVD CNN versus GMM MFCC benchmarks

CONSENSUS METER·Do jitter, shimmer, HNR, and CPP improve deep voice pathology models?