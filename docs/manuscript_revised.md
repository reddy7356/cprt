# CPRT Manuscript: Development and Exploratory Validation of an LLM-Free Preoperative Triage Pipeline

Draft revised after review of the additional 100-case physician assessment. The second assessment is deliberately described as exploratory: the cases were selected to examine proposed rule changes, and performance is summarized only among cases on which both physicians agreed.

## Title page

**Proposed title:** Cardiopulmonary Preoperative Routing Tool (CPRT): Development and Two-Stage Evaluation of a Hybrid Screening and Deterministic Guideline-Informed Routing System

**Short title:** LLM-free preoperative cardiopulmonary triage

**Authors:** Reddy M. Devarapalli, MD; Sahil Patel; Shusrita [surname]; [additional authors]. Affiliations, ORCID and corresponding-author details to be added.

**Keywords:** preoperative evaluation; perioperative cardiovascular risk; clinical decision support; XGBoost; rule-based system; 2024 ACC/AHA guideline; triage; explainable artificial intelligence

**Word count:** [to be completed] · **Tables:** 4 · **Figures:** 1

## Abstract

**Background.** Preoperative clinics must identify patients with cardiopulmonary disease and route them through perioperative cardiovascular assessment. We developed CPRT, a two-stage, non-generative pipeline combining an XGBoost screening model with Jev AI, a deterministic, rule-based engine informed by the 2024 ACC/AHA perioperative guideline.

**Methods.** We used 5,000 de-identified surgical cases from INSPIRE 1.4.2. Stage 1 passed cases flagged by either silver rules or an XGBoost model. Stage 2 assigned GREEN, YELLOW, RED or OUT_OF_SCOPE and recorded destinations and fired rule IDs. We evaluated Jev AI v1.3.0 in two non-overlapping case sets from the same dataset. The first comprised 48 cases assessed by three clinicians, with a majority-label reference. The second comprised 100 cases deliberately enriched for conditions affected by proposed rule changes and assessed by two physicians. Both physicians completed ratings for all 100 cases; their labels agreed in 68 cases. The second analysis is exploratory and restricted to these 68 cases.

**Results.** Stage 1 passed 2,524/5,000 cases (50.5%); XGBoost out-of-fold ROC-AUC was 0.874. In the first Stage 2 evaluation, Jev AI agreed with the clinician majority in 41/48 cases (85.4%; 95% CI 75.0–93.8%; κ 0.78, 95% CI 0.60–0.91); 7/9 majority-RED cases were routed RED, and none GREEN. In the second, Jev AI agreed in 54/68 physician-agreement cases (79.4%; 95% CI 70.6–88.2%; κ 0.22, 95% CI −0.02–0.44). The physicians agreed on 68/100 cases; 32 were excluded from the agreement-case reference analysis. Of three cases both physicians labeled RED, Jev AI v1.3.0 routed all three GREEN. A retrospective comparison with v1.3.1-review on the same 68 cases found agreement in 18/68 (26.5%; κ 0.04); all three consensus-RED cases were routed YELLOW.

**Conclusion.** CPRT demonstrates a reproducible, non-generative implementation approach, but clinician agreement varied between selected evaluations, and the second evaluation identified three concordant RED cases routed GREEN by v1.3.0. These findings do not establish clinical safety or generalizable performance. Independent adjudication, transparent reporting of selection and labeling, and validation on a new, untouched cohort are needed before clinical use.

## Introduction

Cardiovascular complications remain a leading cause of morbidity after noncardiac surgery, and the 2024 ACC/AHA perioperative guideline provides a stepwise framework for preoperative evaluation [1]. Applying this framework consistently requires assessment of risk factors, active cardiac conditions, surgical risk, functional capacity and clinical modifiers. Automating parts of this workflow may help standardize review, but a clinical decision-support system must make its inputs, rules and limitations inspectable.

Large language models can read records and draft recommendations, but their outputs may vary and may include unsupported statements. A deterministic rules engine offers a different design: its output is reproducible for a given input and can be linked to explicit rules. Determinism does not establish clinical correctness; rules can be incomplete, data can be missing or miscoded, and an engine can route a patient inappropriately.

We developed the Cardiopulmonary Preoperative Routing Tool (CPRT), comprising (1) an XGBoost screen intended to identify patients who may need cardiopulmonary review and (2) Jev AI, a deterministic engine encoding selected guideline-informed routing rules. We evaluated the pipeline retrospectively and report two Stage 2 physician assessments separately because their case selection, number of raters and reference standards differed.

## Methods

### Study design and data source

This was a retrospective development and evaluation study of a clinical decision-support pipeline, reported following TRIPOD+AI where applicable [3]. Data came from INSPIRE version 1.4.2, a de-identified perioperative research dataset [4; complete dataset citation, source institution and period to be added]. We used a 5,000-case working subset (random seed 42, stratified by ASA class) containing operations, ICD-10-CM diagnoses, cardiopulmonary laboratory values and cardiopulmonary medications. Event times were relative to operating-room entry; Stage 2 used preoperative data. [Add institutional review board or exemption determination.]

### Stage 1 reference standard and screening

A Stage 1 silver label was positive if a case had a cardiothoracic booking, a cardiopulmonary ICD-10 history, or a chronic cardiopulmonary medication. Intraoperative vasoactive drugs, perioperative anticoagulant prophylaxis and aspirin alone were excluded. Silver labels were compared with a 100-case clinician-labeled sample. The sampling procedure for this sample and its implications for predictive values should be specified before submission.

Features included demographics, body mass index, ASA class, emergency status, procedure family, preoperative laboratory aggregates and medication-class indicators. Department and diagnosis codes were excluded from model features. Cases were split at patient level for model development and evaluation; five-fold out-of-fold predictions were also generated. The final screen passed a case when the silver rules were positive or the out-of-fold model probability was at least 0.5. The training script currently specifies a default target recall of 0.90; the exact command and target-recall setting used for the reported run must be confirmed because the prior draft described a 0.95 target.

### Stage 2 engine

Jev AI v1.3.0 is a deterministic Python rules engine with Pydantic input and output models. It records the triage track, destinations, recommendations, risk items, data gaps, confirmation flags and fired rule IDs. It does not use a large language model or call an external inference service. The engine includes local rules for low-risk procedures, stroke timing, elevated troponin and a decompensated-heart-failure proxy. These local policies are distinct from guideline recommendations and should not be interpreted as a complete implementation of the guideline.

The engine validates record structure, but structured validation alone cannot establish that source clinical data are complete or correctly coded. Missing values are handled differently by different rules; some missing data lead to a confirmation flag, while absence of a coded finding may contribute to a GREEN route. The number of records that failed input validation and were not triaged in the full-cohort run should be reported.

### Stage 2 physician evaluations

**First evaluation (three raters).** Forty-eight cases not in the Stage 2 development set were selected across Jev AI tracks and enriched for heart failure or atrial fibrillation. Three clinicians labeled the cases; one had no development exposure. Two of the three raters had development exposure, as reported in the study materials. The reference was the majority label. All 48 cases had a majority; one rating was blank, leaving 47 complete cases for analyses requiring all three ratings. The saved v1.3.0 outputs matched the first evaluation key for all 48 cases. The available materials support intended blinding but do not independently establish that raters remained blinded.

**Second evaluation (two raters).** Two physicians completed separate ratings for the same 100-case workbook, with no blank track ratings. The sample was deliberately enriched for cases affected by proposed v1.3.1 changes: 40 model-only cases, 25 data-gap cases, five low-risk-exception cases and 30 cases from other strata. The two physicians agreed on 68 cases and disagreed on 32. The primary descriptive comparison below is restricted to the 68 cases on which both physicians agreed; it is not an estimate of performance in a representative surgical population. There was no majority reference among the two raters for the 32 discordant cases.

The 100 cases had no case or patient overlap with the available Stage 2 development set, the first Stage 2 evaluation set or the Stage 1 gold set; both Stage 2 evaluations nevertheless came from the same underlying dataset. The two workbooks were complete. Instructions asked physicians to label independently and not request engine decisions; the key was stored separately. This supports intended blinding but does not prove that blinding or independence was maintained. Saved v1.3.0 outputs matched the second evaluation key for all 100 cases. This establishes output consistency with the saved key, not that source code was frozen before labeling began.

The same second set was also used for a retrospective comparison with a build labeled v1.3.1-review. This version comparison is exploratory and is not an independent validation of v1.3.1.

### Statistical analysis

For Stage 1, we report ROC-AUC, PR-AUC, recall, precision and specificity against silver labels and the clinician-labeled sample. For Stage 2, we report raw agreement, Cohen's κ and percentile-bootstrap confidence intervals where available, pairwise agreement, Fleiss' κ, track-specific positive predictive value (PPV), RED sensitivity and GREEN routing among RED-labeled cases. The second evaluation's agreement-case analysis is conditioned on physician agreement and is subject to selection bias; all 100 labels and the 32 disagreements are reported separately. We do not report the previously stated 87.8% population-weighted accuracy because its calculation and suitability for the stratified and enriched evaluation samples have not been independently established.

### Operational impact and efficiency

We applied the full pipeline to the 5,000-case subset and summarized Stage 1 and Stage 2 tracks. These retrospective routing counts are not measured clinical outcomes or evidence of reduced clinic workload. Hardware, timing measurements, and excluded-record counts remain to be supplied. External inference cost was zero for the implementation evaluated because it called no paid API.

## Results

### Stage 1: cohort screening

Silver rules labeled 2,135/5,000 cases (42.7%) cardiopulmonary. XGBoost reached ROC-AUC 0.864, PR-AUC 0.865 and recall 0.958 on the held-out test split; out-of-fold performance on all 5,000 cases was ROC-AUC 0.874 and recall 0.957. The hybrid screen passed 2,524 cases (50.5%) to Stage 2, including 389 additional rule-negative cases flagged by the model. In the 100-case clinician-labeled sample, the silver rules had reported sensitivity of 100%, specificity of 61.4% and PPV of 66.2%; XGBoost had reported specificity of 24.6%. These predictive values should be interpreted in light of the case-sampling design, which must be fully described.

### Stage 2: first evaluation

Jev AI v1.3.0 agreed with the three-clinician majority in 41/48 cases (85.4%; 95% CI 75.0–93.8%; Cohen's κ 0.78, 95% CI 0.60–0.91). The three-rater Fleiss' κ was 0.46 on 47 complete cases. Pairwise κ values were 0.30, 0.40 and 0.69 for clinician pairs; Jev AI's pairwise κ with the three clinicians was 0.39, 0.69 and 0.75. The evaluator reported 22 unanimous cases; the definition and denominator for unanimity should be verified because one rating was blank.

The confusion matrix against the majority label was:

| Jev AI v1.3.0 ↓ / majority → | GREEN | YELLOW | RED | OUT_OF_SCOPE |
| --- | ---: | ---: | ---: | ---: |
| GREEN | 16 | 2 | 0 | 0 |
| YELLOW | 2 | 16 | 2 | 0 |
| RED | 0 | 1 | 7 | 0 |
| OUT_OF_SCOPE | 0 | 0 | 0 | 2 |

PPV was 89% for GREEN, 80% for YELLOW, 88% for RED and 100% for OUT_OF_SCOPE. Jev AI routed 7/9 majority-RED cases RED and none GREEN. There were seven disagreements: four lower-intensity engine routes than the majority and three higher-intensity routes. Reported causes included local-rule scope errors, a conduction-code omission and differences in policy interpretation.

### Stage 2: second, targeted physician assessment

Both physicians completed all 100 cases and agreed on 68 (68%); 32 labels were discordant. On the 68 physician-agreement cases, Jev AI v1.3.0 agreed in 54 (79.4%; 95% CI 70.6–88.2%; Cohen's κ 0.22, 95% CI −0.02–0.44). Agreement between the two physicians across all 100 cases was 68% (κ 0.41); Fleiss' κ was 0.40. These results are conditional on physician agreement for the engine comparison and should not be interpreted as a population performance estimate.

Both physicians labeled three cases RED. Jev AI v1.3.0 routed all three GREEN (RED sensitivity 0/3 in the agreed-label subset); none of these three was routed RED. In total, v1.3.0 routed GREEN seven cases where at least one physician labeled RED: cases 7, 29, 52, 63, 74, 76 and 88. Cases 29, 52 and 88 were the concordant-RED cases. The causes and appropriate routes require independent clinical adjudication; these are not treated here as adjudicated engine errors.

In the retrospective v1.3.1-review comparison on the same 68 cases, agreement was 18/68 (26.5%; Cohen's κ 0.04). RED sensitivity remained 0/3; all three physician-agreement RED cases were routed YELLOW rather than GREEN. This difference is descriptive, based on a deliberately selected set, and does not establish that v1.3.1-review performs better overall.

The 32 physician disagreements were: GREEN/YELLOW (10 cases); YELLOW/GREEN (6); RED/YELLOW (7); RED/GREEN (3); OUT_OF_SCOPE/YELLOW (5); and GREEN/OUT_OF_SCOPE (1). Disagreements concerned stroke timing and optimization, whether assessment was needed, emergency routing, pulmonary risk and cardiac-surgery scope. Because there was no third rater or adjudication for these cases, no majority outcome is assigned.

### Operational impact

Applied to all 5,000 cases, CPRT classified 2,476 (49.5%) as not cardiopulmonary, 1,931 (38.6%) as GREEN, 433 (8.7%) as YELLOW, 55 (1.1%) as RED and 105 (2.1%) as OUT_OF_SCOPE. The sum of Stage 1 negatives and GREEN routes was 4,407 (88.1%); 488 cases (9.8%) were YELLOW or RED. These are retrospective pipeline classifications, not observed decisions or workload effects in a clinical service.

### Efficiency

The full Stage 2 run on 2,524 patients completed in [X seconds] on a laptop CPU ([Y ms] per patient), and Stage 1 training plus scoring in [Z minutes]. Hardware details and timing measurements remain to be added. External inference cost was zero because no LLM or paid API was called.

## Discussion

This study describes a hybrid, non-generative screening and routing pipeline and two distinct physician assessments. In the first evaluation, Jev AI v1.3.0 agreed with a three-clinician majority in 85.4% of 48 selected cases. A second, targeted evaluation yielded 79.4% agreement on only the 68 cases where two physicians agreed, with κ 0.22. The second set identified three concordant-RED cases that v1.3.0 routed GREEN. The difference between the two evaluations cannot be interpreted as a change in general performance: case selection, reference standards and raters differed.

**Determinism is not clinical validity.** A deterministic engine can reproduce its output and record which rules fired, but it can still make an unsafe decision because of incomplete rules, imperfect code mappings, missing or inaccurate data, or inappropriate local policy. In the second evaluation, the three concordant-RED cases routed GREEN under v1.3.0 highlight why reproducibility and auditability must be assessed separately from clinical safety.

**Interpretation of physician agreement.** The first set used three raters and a majority reference; two raters had development exposure. The second set used two raters, and the engine comparison excluded the 32 cases on which they disagreed. The lower κ in the second assessment and its three consensus-RED/GREEN cases merit attention, but the selected sample cannot quantify performance in a consecutive clinical population. The discordant cases also show that a two-rater reference without adjudication leaves substantial uncertainty.

**Version comparison.** v1.3.1-review routed the three consensus-RED cases to YELLOW rather than GREEN but had lower overall agreement with physician-agreement labels in the selected set. It should not be characterized as safer or less accurate on this basis alone. Any changes informed by review of these cases require evaluation on a new, untouched validation cohort.

**Operational and privacy implications.** Local, non-generative execution avoids external model-inference calls in this implementation. The observed cohort routing percentages do not demonstrate shorter queues, lower cost to a health system, or improved outcomes. HIPAA compliance is a property of the deployment and governance controls, not of the algorithm itself.

## Limitations

1. **Selected, small evaluations.** Both Stage 2 sets were selected from one underlying dataset. The second deliberately oversampled cases affected by proposed rule changes and is not representative. Three concordant-RED cases are too few to estimate RED sensitivity precisely.
2. **Different reference standards.** The first set used a three-rater majority; two raters had development exposure and one rating was missing. The second used two physicians; only their 68 agreed cases were used for the engine-agreement calculation, excluding 32 disagreements. Neither reference is a clinical outcome standard.
3. **Blinding and version provenance.** Separate keys and instructions support intended blinding, but do not prove it was maintained. Matching saved engine outputs to evaluation keys supports reproducibility, not proof that the source code was frozen before labeling.
4. **Post hoc version review.** v1.3.1-review was compared on cases deliberately selected to examine proposed changes. The same cases informed review, so this is not independent validation. A fresh validation set is required for any revised version.
5. **Clinical adjudication outstanding.** Cases where either physician labeled RED and v1.3.0 labeled GREEN, especially the three concordant-RED cases, require independent clinical review. This manuscript does not adjudicate which route is clinically correct.
6. **Missing data and proxies.** INSPIRE lacks natriuretic peptides, functional capacity, echocardiographic severity and vital signs. Detection of unstable arrhythmia and decompensated heart failure relies on codes and treatment proxies. Structured input validation cannot establish source-data completeness.
7. **Coding granularity.** Diagnoses use three-character ICD-10 codes; code dates may not equal event dates, and codes such as Z95 do not distinguish device types. Some laboratory values may be binned for de-identification.
8. **Local rules.** The low-risk exception and stroke-timing rules reflect local policy and may depart from strict guideline recommendations. The targeted validation exposed cases in which the low-risk exception may change routing; its scope requires review.
9. **Stage 1 sampling and reproducibility.** The sampling procedure for the clinician gold set, exact training command and target-recall setting need fuller reporting. Predictive values from a sampled set may not transport to the source population.
10. **Retrospective design.** Operational impact and timing were estimated, patient outcomes were not assessed, and no prospective clinical workflow was evaluated.

## Conclusions

CPRT implements a deterministic, non-generative routing approach, but the available retrospective evaluations do not establish clinical safety or generalizable performance. In a targeted second assessment, v1.3.0 routed all three cases both physicians labeled RED to GREEN. This finding, the 32 physician disagreements, the selected sampling and the distinct reference standards require transparent reporting and independent adjudication. Any rule revision should be tested on a new, untouched cohort before clinical use.

## Tables and figures

**Table 1. Stage 1 screening performance**

| Method | Evaluated against | n | Sensitivity | Specificity | PPV | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | Silver labels, test split | 1,000 | 0.958 | 0.342 | 0.520 | 0.864 |
| XGBoost | Silver labels, out-of-fold | 5,000 | 0.957 | 0.341 | 0.520 | 0.874 |
| XGBoost | Clinician gold, out-of-fold | 100 | 0.953 | 0.246 | 0.488 | 0.763 |
| Silver rules | Clinician gold | 100 | 1.000 | 0.614 | 0.662 | — |
| Hybrid (rules or XGBoost p ≥0.5) | Clinician gold | 100 | 1.000 | 0.544 | — | — |

*The clinician gold-set sampling design and the operating threshold used for the reported metrics must be confirmed.*

**Table 2. Stage 2 evaluation design and principal results**

| Feature | First evaluation | Second targeted assessment |
| --- | --- | --- |
| Cases | 48 | 100 |
| Raters | 3 clinicians | 2 physicians |
| Reference for engine comparison | Majority; all 48 had a majority | Physician agreement; 68 agreed, 32 disagreed |
| Selection | Across engine tracks; enriched for HF/AF | 40 model-only, 25 data-gap, 5 low-risk-exception, 30 other strata |
| v1.3.0 agreement | 41/48 (85.4%); κ 0.78 (95% CI 0.60–0.91) | 54/68 (79.4%); κ 0.22 (95% CI −0.02–0.44) |
| Clinician agreement | Fleiss' κ 0.46 (47 complete cases) | 68/100 (68%); κ 0.41 |
| RED findings | 7/9 majority-RED cases routed RED; 0 routed GREEN | 0/3 consensus-RED cases routed RED; 3 routed GREEN |
| v1.3.1-review | Not assessed | 18/68 agreement (26.5%); κ 0.04; all 3 consensus-RED cases routed YELLOW |

*The two evaluations used different samples and reference standards; these estimates are not directly comparable. The second sample was targeted, and its engine-agreement result is conditioned on physician agreement.*

**Table 3. First evaluation confusion matrix: Jev AI v1.3.0 versus three-clinician majority**

| Jev AI ↓ / Majority → | GREEN | YELLOW | RED | OUT_OF_SCOPE |
| --- | ---: | ---: | ---: | ---: |
| GREEN | 16 | 2 | 0 | 0 |
| YELLOW | 2 | 16 | 2 | 0 |
| RED | 0 | 1 | 7 | 0 |
| OUT_OF_SCOPE | 0 | 0 | 0 | 2 |

*PPV: GREEN 89%, YELLOW 80%, RED 88%, OUT_OF_SCOPE 100%. The evaluator reported 22 unanimous cases; confirm the unanimity definition given one missing rating. No population-weighted accuracy is reported.*

**Table 4. Second assessment physician disagreements and RED/GREEN routes**

| Physician labels | Number of cases |
| --- | ---: |
| GREEN / YELLOW | 10 |
| YELLOW / GREEN | 6 |
| RED / YELLOW | 7 |
| RED / GREEN | 3 |
| OUT_OF_SCOPE / YELLOW | 5 |
| GREEN / OUT_OF_SCOPE | 1 |

*v1.3.0 was GREEN in seven cases where at least one physician labeled RED (cases 7, 29, 52, 63, 74, 76 and 88). Three of these (29, 52 and 88) were labeled RED by both physicians. Case-level clinical interpretation requires independent adjudication.*

### Figure 1. Patient flow through CPRT

![Figure 1. Patient flow through CPRT](figure1_patient_flow.png)

Stage 1 passes half the cohort to Jev AI; Stage 1 negatives plus GREEN routes totaled 4,407 cases. YELLOW or RED routes totaled 488. These retrospective categories do not establish prospective workload or clinical outcomes.

## Declarations

**Use of AI tools.** An AI assistant (Claude, Anthropic) helped write analysis code and draft this manuscript. All clinical labels, adjudication decisions and local policies were made by the authors, who verified all results. [Adjust to target journal's policy.]

**Data availability.** INSPIRE is available to credentialed users through PhysioNet [4]. Analysis code and the Jev AI rule registry will be made available at https://github.com/reddy7356/cprt.

**Funding and conflicts of interest:** [to be added].

## References

1. Thompson A, Fleischmann KE, Smilowitz NR, et al. 2024 AHA/ACC/ACS/ASNC/HRS/SCA/SCCT/SCMR/SVM guideline for perioperative cardiovascular management for noncardiac surgery. *Circulation*. 2024;150:e351–e442. [verify volume and pages]
2. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016:785–794.
3. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378.
4. [INSPIRE dataset citation: authors, title, journal and PhysioNet DOI; version 1.4.2]
5. Lee TH, Marcantonio ER, Mangione CM, et al. Derivation and prospective validation of a simple index for prediction of cardiac risk of major noncardiac surgery. *Circulation*. 1999;100:1043–1049.
6. Fleiss JL. Measuring nominal scale agreement among many raters. *Psychol Bull*. 1971;76:378–382.
7. [Typesafe / Jev AI architecture documentation, if applicable]

References 1, 3 and 4 should be verified against publisher or dataset records before submission.
