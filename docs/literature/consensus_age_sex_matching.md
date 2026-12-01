# Research question for a voice pathology detection project (automatic healthy vs

**Question:** Research question for a voice pathology detection project (automatic healthy vs pathological classification from voice recordings). Find studies on the Saarbruecken Voice Database (SVD), VOICED, MEEI (Massachusetts Eye and Ear Infirmary), HUPA, AVPD, or other voice-disorder databases that: (1) build an age- and sex-matched (or age/gender-balanced) subset of healthy and pathological speakers for detection evaluation; (2) analyze age or sex/gender as a confounder or shortcut (e.g. a classifier using only age and sex metadata, or showing that the healthy and pathological groups differ in age distribution); (3) do this with sentence/phrase recordings (e.g. SVD 'Guten Morgen, wie geht es Ihnen?') versus sustained vowels; (4) cross-database evaluation that controls for age/sex. For each relevant paper give: authors, year, venue, database, recording type (vowel or phrase), what exactly was matched or controlled, and the reported effect on accuracy/UAR. Explicitly include Estevez et al. 2025 (arXiv:2504.08997) if found and say what it did. Also state clearly if no study does age/sex-matched evaluation on SVD phrase recordings or on VOICED.

# **Age/Sex Confounding** in Voice Pathology Detection

No supplied study performs age- and sex-matched evaluation on SVD phrase recordings or on VOICED; the closest work is a Parkinson's screening audit on Bridge2AI, and Estevez et al. 2025 (arXiv:2504.08997) was not found in the corpus.

## What Matching and Balancing Actually Exists

Most SVD studies balance on **sex or class, not age**. Verde et al. selected 685 pathological and 685 healthy /a/ vocalizations with identical sex counts (257 male, 428 female) [[1.1]](https://consensus.app/papers/verde-pietro-voice-disorder-identification-by-using-machine/w:4e25e5c4-2fbf-42a6-8d6e-239e5881898d/), and Javanmardi et al. used balanced classes of 357 healthy and 357 pathological /a/ vowels from 123 male and 234 female speakers [[2.1]](https://consensus.app/papers/javanmardi-kadiri-a-comparison-of-data-augmentation-methods-in-voice/w:53588d93-ec16-46fd-bfbc-e1ad0d40a6fa/) [[2.2]](https://consensus.app/papers/javanmardi-kadiri-a-comparison-of-data-augmentation-methods-in-voice/w:53588d93-ec16-46fd-bfbc-e1ad0d40a6fa/). Lee drew 259 healthy and 259 pathological samples across /a/, /i/, /u/ [[3.1]](https://consensus.app/papers/lee-experimental-evaluation-of-deep-learning-methods/w:499420dd-6db6-4fcd-84d4-f4dfaf88d5f3/), while Mohammed et al. split 300 training samples into 150 healthy and 150 pathological [[3.2]](https://consensus.app/papers/lee-experimental-evaluation-of-deep-learning-methods/w:499420dd-6db6-4fcd-84d4-f4dfaf88d5f3/). Vrba et al. excluded all speakers under 18 to avoid developmental confounds in fundamental frequency [[4.1]](https://consensus.app/papers/vrba-steinbach-reproducible-machine-learningbased-voice-pathology/w:c1ded476-e6ac-457a-978c-c7e313c9fe7c/) [[4.2]](https://consensus.app/papers/vrba-steinbach-reproducible-machine-learningbased-voice-pathology/w:c1ded476-e6ac-457a-978c-c7e313c9fe7c/), and report UAR of 85.61% (females), 84.69% (males) and 85.22% combined [[4.3]](https://consensus.app/papers/vrba-steinbach-reproducible-machine-learningbased-voice-pathology/w:c1ded476-e6ac-457a-978c-c7e313c9fe7c/).

Age distribution among the sex and voice condition in the used data [[4]](https://consensus.app/papers/vrba-steinbach-reproducible-machine-learningbased-voice-pathology/w:c1ded476-e6ac-457a-978c-c7e313c9fe7c/)

*How to read: Rows break down the study cohort by sex and voice condition; columns give the age distribution within each cell, so you can compare whether healthy and pathological groups span similar ages.*
**Figure 1:** Age distribution by sex and voice condition in SVD subset

## Age and Sex as Confounders or Shortcuts

Only one supplied study directly audits demographic shortcutting. Shukla et al. found that logistic regression on age and sex alone was statistically indistinguishable from an audio spectrogram transformer on the full Bridge2AI cohort (PD AUC 0.875 vs 0.843; dementia 0.905 vs 0.895), indicating a demographic shortcut [[5.1]](https://consensus.app/papers/shukla-naliyatthaliyazchayil-demographic-confounding-in-voicebased-parkinson/w:9f8cb9a8-ee10-40c6-810a-d4a1eecce5f2/). After restricting to ages 60–80, the model beat age-only (PD ΔAUC +0.225; dementia +0.215) [[5.2]](https://consensus.app/papers/shukla-naliyatthaliyazchayil-demographic-confounding-in-voicebased-parkinson/w:9f8cb9a8-ee10-40c6-810a-d4a1eecce5f2/), and the most conservative estimate (US-only, 60–80 years) was AUC 0.726 [[5.3]](https://consensus.app/papers/shukla-naliyatthaliyazchayil-demographic-confounding-in-voicebased-parkinson/w:9f8cb9a8-ee10-40c6-810a-d4a1eecce5f2/). Of 13 published voice-PD studies, only 7 reported case and control age distributions and none reported a demographic-only baseline [[5.4]](https://consensus.app/papers/shukla-naliyatthaliyazchayil-demographic-confounding-in-voicebased-parkinson/w:9f8cb9a8-ee10-40c6-810a-d4a1eecce5f2/).

Sex is more often handled as a design variable than a confounder. Ksibi et al. added gender as a feature and built a two-level gender-then-pathology classifier, reaching 88.84% accuracy [[6.1]](https://consensus.app/papers/ksibi-hakami-voice-pathology-detection-using-a-twolevel/w:df971da1-d57c-47e4-ba00-1fa0a86c7c97/) [[6.2]](https://consensus.app/papers/ksibi-hakami-voice-pathology-detection-using-a-twolevel/w:df971da1-d57c-47e4-ba00-1fa0a86c7c97/). Wu et al. report reduced sex-based performance gaps with a sex-aware hierarchical model (97.2% accuracy, 94.5% MCC) [[7.1]](https://consensus.app/papers/wu-zhao-gehirnet-a-sexaware-hierarchical-model-for-fair/w:079428aa-deca-4866-9c72-a9196a7d15d5/) [[7.2]](https://consensus.app/papers/wu-zhao-gehirnet-a-sexaware-hierarchical-model-for-fair/w:079428aa-deca-4866-9c72-a9196a7d15d5/). Calà et al. compared age-unbalanced (E1) and age-balanced (E2) datasets and concluded age does not influence classification performance, with 76% (F) and 81% (M) accuracy in E1 [[8.1]](https://consensus.app/papers/calà-frassineti-towards-an-explainable-artificial-intelligence/w:9a863bbc-bd94-4680-bdd8-5fa33b922510/) [[8.2]](https://consensus.app/papers/calà-frassineti-towards-an-explainable-artificial-intelligence/w:9a863bbc-bd94-4680-bdd8-5fa33b922510/).

## Phrase Versus Vowel, and Cross-Database Evaluation

| Study | Database | Recording | What was controlled | Reported effect |
|---|---|---|---|---|
| Huckvale et al. 2023 | SVD | Phrase ("Guten Morgen…") | Phonetic-context classifiers, fused | UAR 59%→67% [[9.1]](https://consensus.app/papers/huckvale-liu-automated-voice-pathology-discrimination-from/w:8dc6fefe-a24c-45dc-965f-e9941fc77fd2/) |
| Ribas et al. 2023 | SVD | Phrase | Full pathology set, 5-fold, speaker-disjoint | 93.36% accuracy [[10.1]](https://consensus.app/papers/ribas-pastor-automatic-voice-disorder-detection-using/w:401e3bdb-5084-48d1-92b1-8794fb6da619/) |
| Ribas et al. 2023 (BIOSTEC) | SVD + AVFAD | Phrase and /a/ | SMOTE balancing by sex | 88% phrases, 86% vowel [[11.1]](https://consensus.app/papers/ribas-miguel-on-the-problem-of-data-availability-in-automatic/w:0caa2910-02c9-4d73-987f-4fbe4e3355ae/) |
| Al-nasheri et al. 2016 | SVD, MEEI, AVPD | Vowel /a/ | Cross-database, same 3 pathologies | 99.68% / 88.21% / 72.53% [[12.1]](https://consensus.app/papers/alnasheri-muhammad-an-investigation-of-multidimensional-voice-program/w:6c03d9bf-a314-4059-b965-70b4d5ed7614/) |
| Abdulmajeed et al. 2023 | SVD | Vowel and sentence | Feature sets | 99.2% on sentence samples [[13.1]](https://consensus.app/papers/abdulmajeed-al‐khateeb-voice-pathology-identification-system-using-a-deep/w:4d3bbb0c-ff0c-4595-a410-2c6a41ff222b/) |

**Figure 2:** Comparison of phrase versus vowel and cross-database voice pathology results

Cross-database work exists but controls for recording protocol, not demographics: Al-nasheri et al. attribute accuracy variation to differing recording environments, pathology severity and sample counts [[12.2]](https://consensus.app/papers/alnasheri-muhammad-an-investigation-of-multidimensional-voice-program/w:6c03d9bf-a314-4059-b965-70b4d5ed7614/), and note MEEI's normal and pathological recordings came from different environments [[12.3]](https://consensus.app/papers/alnasheri-muhammad-an-investigation-of-multidimensional-voice-program/w:6c03d9bf-a314-4059-b965-70b4d5ed7614/). Ribas et al. caution that SVD's uneven pathology distribution and multi-label diagnoses complicate performance interpretation [[11.2]](https://consensus.app/papers/ribas-miguel-on-the-problem-of-data-availability-in-automatic/w:0caa2910-02c9-4d73-987f-4fbe4e3355ae/) [[11.3]](https://consensus.app/papers/ribas-miguel-on-the-problem-of-data-availability-in-automatic/w:0caa2910-02c9-4d73-987f-4fbe4e3355ae/).

## The Gap You Should Design Around

No supplied paper builds an age- and sex-matched healthy/pathological subset on SVD phrase recordings, and none does so on VOICED — Vrba et al. note VOICED contains only 208 recordings across three pathologies [[4.4]](https://consensus.app/papers/vrba-steinbach-reproducible-machine-learningbased-voice-pathology/w:c1ded476-e6ac-457a-978c-c7e313c9fe7c/). SVD phrase recordings are widely available and used [[9.2]](https://consensus.app/papers/huckvale-liu-automated-voice-pathology-discrimination-from/w:8dc6fefe-a24c-45dc-965f-e9941fc77fd2/) [[10.2]](https://consensus.app/papers/ribas-pastor-automatic-voice-disorder-detection-using/w:401e3bdb-5084-48d1-92b1-8794fb6da619/), but phrase-based evaluations report UAR without demographic adjustment [[9.1]](https://consensus.app/papers/huckvale-liu-automated-voice-pathology-discrimination-from/w:8dc6fefe-a24c-45dc-965f-e9941fc77fd2/). The Estevez et al. 2025 preprint (arXiv:2504.08997) was not retrieved; the only "Estevez" record in the corpus is an unrelated archival document [[14.1]](https://consensus.app/papers/torreblanca-estevez-aurelio/w:0e4ab079-5d57-4286-8d7b-e11d4ec56655/). A demographic-only baseline plus age-restricted, sex-stratified evaluation on SVD phrases would therefore be a genuine methodological contribution.
 
_These search results were found and analyzed using Consensus, an AI-powered search engine for research. Try it at https://consensus.app. © 2026 Consensus NLP, Inc. Personal, non-commercial use only; redistribution requires copyright holders’ consent._
 
## References
 
`1.` Verde L, De Pietro G, Sannino G. Voice Disorder Identification by Using Machine Learning Techniques. *IEEE Access.* 2018;6:16246-16255. doi:10.1109/access.2018.2816338
 
> [1.1] In detail, we have chosen: - 685 pathological voices (257 male and 428 female); and - 685 healthy voices (257 male and 428 female). (Methods)
 
`2.` Javanmardi F, Kadiri SR, Alku P. A comparison of data augmentation methods in voice pathology detection. *Computer Speech & Language.* 2023;83:101552-101552. doi:10.1016/j.csl.2023.101552
 
> [2.1] The current binary detection study was carried out using balanced classes of only the vowel /a/, produced in normal pitch by 123 male and 234 female speakers. (Methods)
 
> [2.2] In total, the resulting balanced classes consisted of 357 healthy and 357 pathological vowels from SVD. (Methods)
 
`3.` Lee J. Experimental Evaluation of Deep Learning Methods for an Intelligent Pathological Voice Detection System Using the Saarbruecken Voice Database. *Applied Sciences.* 2021;11:7149-7149. doi:10.3390/app11157149
 
> [3.1] In total, 518 voice data samples were obtained from the publicly available Saarbruecken voice database (SVD), comprising recordings of 259 healthy and 259 pathological women and men, respectively, and using /a/, /i/, and /u/ vowels at normal pitch. (Methods)
 
> [3.2] The 300 training samples extracted in the SVD were divided equally into 150 healthy and 150 pathological classes to ensure a balanced training process. (Methods)
 
`4.` Vrba J, Steinbach J, Jirsa T, et al. Reproducible Machine Learning-Based Voice Pathology Detection: Introducing the Pitch Difference Feature. *Journal of Voice.* 2025. doi:10.1016/j.jvoice.2025.03.028
 
> [4.1] Due to developmental changes at a young age, we exclude any recordings of patients under 18 years of age. (Methods)
 
> [4.2] Research 39,40 shows that during development, the characteristics of young voices, such as the fundamental frequency, are distinct from those of fully developed voices. (Methods)
 
> [4.3] Results: Our approach achieves 85.61%, 84.69% and 85.22% unweighted average recall (UAR) for females, males and combined results respectively. (Results)
 
> [4.4] The VOICED database contains 3 different pathologies, Figure 1: Flow diagram of the proposed methodology comprising 21 various disorders, but contains a limited sample size of 208 recordings. (Methods)
 
`5.` Shukla S, Naliyatthaliyazchayil P, Gichoya JW, Purkayastha S. Demographic Confounding in Voice-Based Parkinson Disease Screening: Methodological Analysis of the Bridge2AI Voice Dataset. *Journal of Medical Internet Research.* 2026;28:e95609-e95609. doi:10.2196/95609
 
> [5.1] Results: On the full cohort, age alone was statistically indistinguishable from the AST (PD: AUC 0.875 vs 0.843, DeLong P=.36; dementia: 0.905 vs 0.895, P=.75), indicating a demographic shortcut; because both cohorts share the same 148-person control group, this parallel pattern is one dataset-level artifact, not 2 independent confirmations. (Results)
 
> [5.2] Within ages 60-80 years, the AST exceeded age-only for both conditions (PD: 0.787 vs 0.568, ΔAUC +0.225, 95% CI +0.089 to +0.361; P=.001, n=129; dementia: 0.809 vs 0.598, ΔAUC +0.215, 95% CI +0.056 to +0.375; P=.008, n=95), though the dementia result reflects residual site confounding. (Results)
 
> [5.3] Under the most conservative adjustment (US-only, ages 60-80 years), AST AUC was 0.726, which we consider the least confounded estimate. (Results)
 
> [5.4] Of 13 published voice-PD studies, only 7 reported case and control age distributions, and none reported a demographic-only baseline or an age-restricted evaluation. (Results)
 
`6.` Ksibi A, Hakami NA, Alturki NM, Asiri MM, Zakariah M, Ayadi MF. Voice Pathology Detection Using a Two-Level Classifier Based on Combined CNN–RNN Architecture. *Sustainability.* 2023;15:3204-3204. doi:10.3390/su15043204
 
> [6.1] In contrast to previous studies, the gender feature was added to the pathology diagnosis model and the conventionally extracted audio data. (Introduction)
 
> [6.2] The two-level cascaded model attained an accuracy and F1 score of 88.84% and 87.39%, respectively, which was superior to earlier attempts on the same dataset and provides a steppingstone towards a more precise early diagnosis of voice complications. (Abstract)
 
`7.` Wu F, Zhao K, Fleisch E, Barata F. GeHirNet: A Sex-Aware Hierarchical Model for Fair and Accurate Voice Pathology Classification. *IEEE International Conference on Healthcare Informatics (ICHI).* 2026. doi:10.1109/ichi69079.2026.00043
 
> [7.1] Fairness evaluation shows reduced sex-based performance gaps, while feature representations reveal sex-specific patterns that provide clinical evidence supporting a hierarchical, sex-aware design. (Abstract)
 
> [7.2] Evaluated on a merged dataset from four public repositories, our framework achieves state-of-the-art performance, attaining 97.2% accuracy and 94.5% MCC on average, consistently outperforming a single-stage baseline with an average MCC improvement of approximately 3%. (Abstract)
 
`8.` Calà F, Frassineti L, Cantarella G, et al. Towards an explainable Artificial intelligence system for voice pathology identification and post-treatment characterisation. *Biomedical Signal Processing and Control.* 2025;104:107530-107530. doi:10.1016/j.bspc.2025.107530
 
> [8.1] The comparison between E1 and E2 suggests that age does not influence the classification performance. (Abstract)
 
> [8.2] In E1, 76% (F) and 81% (M) accuracies were obtained. (Abstract)
 
`9.` Huckvale MA, Liu Z, Buciuleac C. Automated voice pathology discrimination from audio recordings benefits from phonetic analysis of continuous speech. *Biomedical Signal Processing and Control.* 2023;86:105201-105201. doi:10.1016/j.bspc.2023.105201
 
> [9.1] The results show that discrimination performance for these broad pathology classes improves from 59% to 67% unweighted average recall when classifiers are trained for each phone-label and the results fused. (Abstract)
 
> [9.2] Each recording session represents a set of audio and electroglottographic recordings for both a short phrase (i.e. "Guten Morgen,wie geht es Ihnen?" ("Good morning, how are you?") and sustained vowels on various pitches (i.e. /i/, /a/ and /u/, in isolation and together, on typical, higher, lower, rising and falling pitch). (Methods)
 
`10.` Ribas D, Pastor MA, Miguel A, Martínez D, Ortega A, Lleida E. Automatic Voice Disorder Detection Using Self-Supervised Representations. *IEEE Access.* 2023;11:14915-14927. doi:10.1109/access.2023.3243986
 
> [10.1] Experimental results using audio samples corresponding to phrases in the SVD dataset, including all pathologies available, show classification accuracy values until 93.36%. (Abstract)
 
> [10.2] We use the phrase included in each recording session: Sentence ''Guten Morgen, wie geht es Ihnen?'' (''Good morning, how are you?''). (Introduction)
 
`11.` Ribas D, Miguel A, Ortega A, Lleida E. On the Problem of Data Availability in Automatic Voice Disorder Detection. *International Joint Conference on Biomedical Engineering Systems and Technologies (BIOSTEC).* 2023. doi:10.5220/0011669300003414
 
> [11.1] The system consists of a representation using spectral, prosody, and voice quality parameters followed by an SVM classifier that can obtain up to 88% accuracy in phrases and 86% in sustained vowel a . (Abstract)
 
> [11.2] Some pathologies only have one audio sample, and they can end up only in the testing set, which is a problem for training AVDD systems. (Body)
 
> [11.3] For instance, there are many audios labeled with more than one pathology, as well as many diagnoses that are not really voice pathologies, such as Cordectomy or Down's Disease. (Body)
 
`12.` Al-Nasheri A, Muhammad G, Alsulaiman MM, et al. An Investigation of Multidimensional Voice Program Parameters in Three Different Databases for Voice Pathology Detection and Classification. *Journal of Voice.* 2016;31:113.e9-113.e18. doi:10.1016/j.jvoice.2016.03.019
 
> [12.1] The best accuracies were obtained by using the three highest ranked MDVP parameters arranged according to the Fisher discrimination ratio: these accuracies were 99.68%, 88.21%, and 72.53% for the Saarbruecken Voice Database, the Massachusetts Eye and Ear Infirmary database, and the Arabic voice pathology database, respectively. (Results)
 
> [12.2] Based on the results, mentioned above, we can infer that the variation in the achieved accuracies from one database to another may be caused by different reasons, namely: (1) the severity of voice pathologies, which are not the same between the three databases, as shown, for instance, in Table 2, where sensitivity (to pathological samples) varies from one database to another; (2) the recording environment and the regulation of the recording are not the same between the three databases; (3) in the case of the MEEI database, the recording environments for pathological and normal samples were not the same; and (4) the numbers of samples taken from each database in this study are not the same. (Discussion)
 
> [12.3] - Training with MEEI does not make the system robust; the system is confused about whether it is classifying the environment or classifying normal versus pathology. (Discussion)
 
`13.` Abdulmajeed NQ, Al‐Khateeb B, Mohammed MA. Voice pathology identification system using a deep learning approach based on unique feature selection sets. *Expert Systems.* 2023;42:e13327. doi:10.1111/exsy.13327
 
> [13.1] The best results achieved by the proposed system showed an accuracy rate of 99.3% for /u/ vowel samples in neutral pitch, 99.2% for /a/ vowel samples in high pitch, 99% for /i/ vowel samples in neutral pitch, and 99.2% for sentence samples. (Abstract)
 
`14.` Torreblanca FAPECFY. ESTEVEZ, Aurelio. *ARCHIVO PLUTARCO ELÍAS CALLES.* 1923.
 
> [14.1] Aurelio Estevez solicita al Gral. (Abstract)
