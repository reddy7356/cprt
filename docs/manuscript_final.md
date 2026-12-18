**Short title:** Safety audit of an LLM-free preoperative triage engine

**Authors:** Reddy M. Devarapalli, MD; Sahil Patel; Shusrita
\[surname\]; \[additional authors\]. Affiliations, ORCID identifiers and
corresponding-author details to be added per BJA title-page
requirements.

**Keywords:** preoperative evaluation; perioperative cardiovascular
risk; clinical decision support; rule-based system; XGBoost; 2024
ACC/AHA guideline; triage; inter-rater reliability; safety audit

**Word count (Introduction–Conclusions):** about 2,950; abstract about
330 · **Tables:** 6 · **Supplementary tables:** 3

## Key messages

**What is already known:** The 2024 ACC/AHA perioperative guideline
provides a stepwise flowchart for preoperative cardiac triage, but
applying it consistently to every scheduled patient is labour-intensive.
Large language models can assist but are non-deterministic and can
generate unsupported statements.

**What this study adds:** A two-stage, non-generative pipeline (an
XGBoost screen followed by a versioned rules engine, Jev AI) was
validated in two rounds of blinded clinician review and audited at code
level. The audit and the second validation exposed two opposite failure
modes: the original engine routed some patients with recent stroke to
GREEN, and the corrected engine over-triaged unconfirmed screening
flags.

**Clinical implication:** Deterministic rules make triage errors
visible, attributable to a named rule and correctable, but neither
engine version is ready to replace clinician review. Agreement estimates
are bounded by moderate agreement among clinicians themselves.

# Abstract

**Background.** Preoperative clinics must identify patients with
cardiopulmonary disease and route them through the 2024 ACC/AHA
perioperative guideline. We developed CPRT, a two-stage triage system
that uses no large language model: an XGBoost screen followed by Jev AI,
a deterministic, type-safe rules engine that encodes the guideline
flowchart. We report its development, two rounds of clinician validation
and a code-level safety audit.

**Methods.** We used 5,000 de-identified surgical cases from the INSPIRE
1.4.2 dataset (Seoul National University Hospital, 2011–2020). Stage 1
passed a case if rule-based labels or the model (out-of-fold probability
≥0.5) flagged it. Stage 2 assigned GREEN (proceed), YELLOW (action
before surgery) or RED (defer or urgent review). The original engine
(jev-1.3.0) was frozen after development on 52 adjudicated cases. A
post-hoc audit produced a corrected engine (jev-1.3.1-review) that holds
unconfirmed model-only flags and missing-data cases in YELLOW. Both
engines were scored against round 1 (48 cases, three clinicians,
majority vote) and round 2 (100 stratified cases enriched for audit
groups, two clinicians with no development role).

**Results.** The hybrid screen passed 2,524 cases (50.5%) with no missed
positives among 100 clinician-labelled cases. In round 1, jev-1.3.0
agreed with the majority in 41/48 cases (85.4%; κ 0.78, 95% CI
0.61–0.91) and jev-1.3.1-review in 40/48 (83.3%; κ 0.75, 0.57–0.90);
neither routed a majority-RED case GREEN. In round 2, the two naive
clinicians agreed with each other moderately (κ 0.41); agreement with
jev-1.3.0 was κ 0.29–0.30 and with jev-1.3.1-review κ 0.03–0.09.
jev-1.3.0 routed GREEN 7 and 3 cases that each clinician called RED,
mostly recent stroke before low-risk procedures under a local exception;
jev-1.3.1-review routed none GREEN but over-triaged model-only flags, of
which clinicians judged 5% and 18% needed action. Estimated cases
needing action before surgery were 9.8% (jev-1.3.0) and 21.3%
(jev-1.3.1-review) of the cohort; the two clinicians implied 11.6% and
21.0%.

**Conclusions.** A deterministic, LLM-free engine reproduced clinician
triage closely against development-familiar raters, but agreement fell
against naive raters, and a code audit revealed under-triage in one
version and over-triage in the other. Making each error traceable to a
rule is the system's main strength; prospective validation is needed
before clinical use.

# Introduction

Cardiovascular complications remain a leading cause of morbidity after
noncardiac surgery, and the 2024 ACC/AHA perioperative guideline gives
clinicians a stepwise flowchart for preoperative evaluation \[1\]. The
flowchart asks whether the patient has cardiovascular risk factors,
disease or symptoms; screens for active conditions such as acute
coronary syndrome, unstable arrhythmia and decompensated heart failure;
then estimates risk and applies modifiers such as valvular disease,
pulmonary hypertension, prior stents, recent stroke and implanted
devices. Applying it consistently to every scheduled patient is
labour-intensive, and preoperative clinics vary in how they apply it.

Large language models (LLMs) could automate this triage, but in a
safety-critical pathway they have three drawbacks: identical inputs can
yield different outputs; they can produce fluent statements unsupported
by the record; and sending patient data to external services complicates
privacy compliance. A triage decision that must be reproducible,
auditable and traceable to a guideline node does not need generative
text.

We therefore built the Cardiopulmonary Preoperative Routing Tool (CPRT)
from two non-generative components. **XGBoost (Stage 1, screening)** is
a gradient-boosted decision-tree classifier \[2\] that learns patterns
in laboratory values, demographics and medications associated with
cardiopulmonary disease. **Jev AI (Stage 2, routing)** is a
deterministic, type-safe rules engine in which each flowchart node is an
explicit, versioned rule. Missing data trigger clinician confirmation
rather than a silent default, identical inputs always receive identical
output, and every decision lists the rules that fired.

This paper reports the pipeline's development, two rounds of blinded
clinician validation, and a code-level safety audit that produced a
corrected engine. We present it as a methods and safety-audit study: the
aim is to show how a deterministic engine's errors can be found,
attributed and measured, not to claim that either engine version is
ready for clinical use.

# Methods

## Study design and data source

This was a retrospective development, validation and audit study of a
clinical decision-support pipeline, reported following TRIPOD+AI where
applicable \[3\]. Data came from INSPIRE version 1.4.2, a publicly
available, de-identified perioperative dataset of approximately 130,000
operations at Seoul National University Hospital, South Korea, between
2011 and 2020 \[4\]. INSPIRE categorises laboratory and other measured
values into 5th-percentile bins for anonymity \[4\]. We drew a
5,000-case working subset (random seed 42, stratified by ASA class)
containing operations, ICD-10-CM diagnoses (3-character codes),
cardiopulmonary laboratory values and cardiopulmonary medications with
route. Event times are relative to operating-room entry, and only data
recorded before surgery were used for Stage 2 decisions. Because the
data were de-identified and publicly released under PhysioNet's
credentialed-access terms, \[institutional review board determination to
be added\].

## Stage 1: screening

Rule-based ("silver") labels marked a case cardiopulmonary if it had a
cardiothoracic booking, a cardiopulmonary ICD-10 history (I10–I52,
I60–I74, J40–J99, C34 and related codes) or a chronic cardiopulmonary
medication (excluding intraoperative vasoactives, anticoagulant
prophylaxis and aspirin alone; two or more antihypertensive agents
without a hypertension code counted as hypertension). The XGBoost model
used 105 features (demographics, body mass index, ASA class, emergency
status, procedure family, laboratory aggregates and medication classes);
department and diagnosis codes were excluded to prevent label leakage.
Data were split 60/20/20 at patient level, and every case was also
scored by five-fold out-of-fold models. The model's reported recall used
a threshold of 0.14, set to reach 95% validation recall; the screen
applied to the cohort used the more lenient hybrid rule of rules OR
out-of-fold probability ≥0.5. Boosting-round selection shared a
validation fold, so out-of-fold estimates are not fully nested.

## Stage 2: Jev AI and its two versions

Jev AI translates the 2024 ACC/AHA flowcharts (main algorithm,
functional-capacity and biomarker branch, seven risk modifiers and
valvular sub-pathways) into a versioned rule registry. It evaluates, in
order: scope (cardiac surgery out of scope); presence of any
cardiovascular finding; active cardiac conditions (acute coronary
syndrome, cardiac arrest, unstable arrhythmia, decompensated heart
failure, recent stroke); emergency status; Revised Cardiac Risk Index
(RCRI) \[5\]; risk modifiers; and the biomarker branch. A parallel
pulmonary flag routes chronic lung disease, lung cancer or lung
resection to pulmonary optimisation. Inputs and outputs are pydantic
models; a record failing validation is reported, never triaged.

Development on 52 cases labelled by two clinicians and adjudicated in
consensus meetings produced four local rules, documented separately from
guideline rules: (1) a **low-risk-procedure exception** allowing
procedures with expected 30-day major adverse cardiac events below 1%
(ophthalmic, skin and breast, thyroid, dental, endoscopic, minor
gynaecological, superficial, minor ear) to proceed despite recent
myocardial infarction or stroke; (2) **stroke timing** (stroke or
intracranial haemorrhage within 14 days RED; 15–90 days before cancer
surgery YELLOW; 15–90 days before elective unrelated surgery RED); (3)
**troponin** (elevated troponin without an acute coronary syndrome code
YELLOW for low-risk and RED for elevated-risk surgery); and (4) a
**decompensated heart failure proxy** (pulmonary oedema within 30 days
with a heart failure code RED). The low-risk exception is institutional
policy; the guideline recommends delaying elective noncardiac surgery
for at least three months after stroke \[1\] \[verify class of
recommendation\]. The resulting engine, **jev-1.3.0**, was frozen before
round-1 validation.

A subsequent code and output audit produced **jev-1.3.1-review**, which
differs only in Stage 2 routing: (a) cases that passed Stage 1 only on
the XGBoost flag, with no corroborating diagnosis, medication or rule,
are held in YELLOW pending confirmation unless they are emergencies; (b)
missing data that block a routine GREEN (for example no pre-operative
creatinine, or diabetes with insulin use unknown) are held in YELLOW;
(c) the low-risk exception is blocked by active acute coronary syndrome
and otherwise requires confirmation; (d) the cancer-surgery timing
exception requires that the procedure treat the diagnosed cancer; and
(e) missing timestamps raise an error instead of an all-time fallback.
The low-risk exception itself was retained in both versions by the
authors' decision. No rule was changed after either validation round was
labelled.

## Reference standards and raters

Clinicians assigned each case GREEN, YELLOW, RED or OUT_OF_SCOPE
(cardiac surgery), plus the single most important destination and a
confidence rating, using a structured case row (age, sex, ASA class,
emergency status, department, procedure code, pre-operative diagnoses
with days before surgery, drugs in the prior 30 days with route, and
laboratory values from the prior 7 days). Engine output was hidden.

**Round 1** used 48 cases not used in development, sampled across
jev-1.3.0's tracks and enriched for heart failure and atrial
fibrillation. Three clinicians labelled them; two (R1, R2) had taken
part in development adjudication and one (R3) had not. The reference
standard was the majority vote.

**Round 2** used 100 new cases, excluding every case used previously (n
= 195), sampled with a fixed seed to over-sample the audit groups: 40
model-only flags moved GREEN→YELLOW by jev-1.3.1-review, 25
rule-positive cases moved by the missing-data gate, 5 low-risk-exception
cases, and 30 from the remaining tracks. Two clinicians with no
development role (raters A and B) labelled them after five unscored
practice cases, blinded to engine output and not told the local rules;
they were asked to triage as in their own clinic, following the
guideline and their clinical judgment. With two raters there is no
majority, so each rater is reported separately.

## Statistical analysis

We report agreement, Cohen's κ with bootstrap 95% confidence intervals
(2,000–4,000 resamples) and quadratic-weighted κ over the ordered tracks
GREEN \< YELLOW \< RED; Fleiss' κ for round 1; positive predictive value
per track; RED sensitivity with exact binomial intervals; and
directional disagreements, with particular attention to rater-RED cases
routed GREEN (severe under-triage). Round-2 results were weighted back
to the 2,524 Stage-1-positive cases by stratum size to estimate the
cohort share needing action before surgery. Rater work quality was
described before scoring using completeness, answer runs, confidence
distribution, note content, time per case where recorded, and
instruction errors. All analyses used Python (pandas, scikit-learn,
xgboost, pydantic).

# Results

## Stage 1: screening

Silver rules labelled 2,135 of 5,000 cases (42.7%) cardiopulmonary.
XGBoost reached ROC-AUC 0.864 and recall 0.958 on the test split and
0.874 and 0.957 out of fold (Table 1). The hybrid screen passed 2,524
cases (50.5%): 2,135 rule positives and 389 model-only flags. Against
100 clinician-labelled cases it had 43 true positives, 0 false
negatives, 26 false positives and 31 true negatives (sensitivity 100%,
specificity 54.4%). Four model-only flags fell in that gold set; none
was gold-positive.

**Reproducibility.** The Stage 1 run is deterministic on one machine but
not across library versions: re-running unchanged code with xgboost 3.2
and scikit-learn 1.7 gave 349 model-only flags instead of 389, of which
232 overlapped. All Stage 2 results use the archived Stage 1 output, and
library versions are recorded with the code.

## Round 1 validation

All 48 cases had a majority label (22 unanimous; Fleiss κ 0.46). Against
the majority, jev-1.3.0 agreed in 41/48 cases (85.4%; κ 0.78) and
jev-1.3.1-review in 40/48 (83.3%; κ 0.75) (Table 2). RED sensitivity was
7/9 (78%; 95% CI 40–97%) and 8/9 (89%; 52–100%) respectively, and
neither engine routed a majority-RED case GREEN (Table 3).
jev-1.3.1-review routed six majority-GREEN cases to YELLOW.

Agreement depended on the rater rather than on development exposure. The
development-naive rater (R3) agreed with jev-1.3.0 at κ 0.75 and with
jev-1.3.1-review at κ 0.66; the two development-exposed raters agreed at
κ 0.39 and 0.69 (jev-1.3.0) and κ 0.27 and 0.61 (jev-1.3.1-review).
Rater-to-rater κ ranged from 0.30 to 0.69. The seven jev-1.3.0
disagreements are listed in Supplementary Table S1.

## Engine audit: the GREEN reduction

On the identical 2,524 Stage-1-positive cases, jev-1.3.1-review reduced
GREEN from 1,931 to 1,355 (−576), raised YELLOW from 433 to 1,005 and
RED from 55 to 59; out of scope was unchanged at 105. The 576-case
reduction had three causes (Table 4): 341 model-only flags (59%); 210
rule-positive, low-RCRI cases held by the missing-data gate (36%); and
25 low-risk-exception cases (4%), of which 2 with active acute coronary
syndrome moved to RED. Of the other 48 model-only flags, 42 were
emergencies kept GREEN, 4 were already YELLOW and 2 were out of scope.
Two further cases moved YELLOW→RED after cancer-site matching was added.

## Round 2 validation with naive raters

Both raters returned all 100 tracks and the five practice cases. Rater B
recorded a median of 177 seconds per case. The two raters agreed on 68
cases (κ 0.41, 95% CI 0.27–0.55). jev-1.3.0 agreed with each in 68% of
cases (κ 0.29 and 0.30); jev-1.3.1-review in 29% and 36% (κ 0.09 and
0.03). Where both raters agreed (68 cases), jev-1.3.0 matched them in 54
(79%) and jev-1.3.1-review in 18 (26%) (Table 5).

By audit group (Supplementary Table S2), raters judged that 2/40 (5%)
and 7/40 (18%) model-only flags needed action, 12/25 (48%) and 9/25
(36%) missing-data cases, and 5/5 and 4/5 low-risk-exception cases with
recent stroke or myocardial infarction. jev-1.3.0 routed GREEN 7 cases
rater A called RED and 3 cases rater B called RED (cases called RED by
both: 3); five of the seven were low-risk-exception cases with stroke
within 90 days. jev-1.3.1-review routed no rater-RED case GREEN, holding
these cases in YELLOW.

**Rater work quality** (Supplementary Table S3). Neither rater showed
signs of careless completion: no long runs of identical answers, all
practice cases done, and correct GREEN on all three emergency cases
without cardiovascular findings. Rater A wrote specific clinical notes,
rated 89% of cases High confidence and labelled five lung resections
booked under cardiothoracic surgery OUT_OF_SCOPE, contrary to the
instructions. Rater B's notes were mostly one to three words, he called
RED none of the eight cases both engines called RED, and he routed GREEN
three elective patients with recent stroke. Excluding the six cases with
scope errors changed rater-to-rater κ to 0.45 and engine κ by ≤0.09.
Primary results use the labels as returned.

## Operational impact

Applied to all 5,000 cases, jev-1.3.0 left 4,407 (88.1%) to proceed
without further cardiac work-up and 488 (9.8%) needing action before
surgery; jev-1.3.1-review left 3,831 (76.6%) and 1,064 (21.3%). Weighted
from round 2, the two naive raters' labels imply 11.6% and 21.0%; cases
flagged by both imply 7.5% and by either 25.2% (Table 6). Both engine
estimates lie within the range spanned by the two clinicians.

## Efficiency

On a four-core Linux virtual machine on an Apple-silicon laptop, Stage 2
triaged the 2,524 Stage-1-positive patients in 9 seconds including data
loading (about 3.6 ms per patient) for either engine version, and Stage
1 training plus scoring took 2.4 seconds. No LLM or paid service was
called, so external inference cost was zero. For comparison, rater B
took a median of 177 seconds per case.

# Discussion

A two-stage pipeline with no generative component reproduced clinician
preoperative triage in 85% of round-1 cases (κ 0.78) and never sent a
majority-RED patient to proceed. Two later checks qualified that result.
A code audit showed that the original engine let unconfirmed screening
flags and incomplete records pass as GREEN, and naive clinicians, who
were not told the local rules, disagreed with the engine far more often
(κ 0.29–0.30) and flagged a specific under-triage pathway: recent stroke
before a low-risk procedure.

**Two opposite failure modes.** jev-1.3.0 under-triaged a small,
identifiable group through the low-risk-procedure exception.
jev-1.3.1-review removed every observed rater-RED-to-GREEN route but
over-triaged model-only flags, of which clinicians judged only 5–18%
needed action. Neither version is clearly better: one trades safety for
workload, the other the reverse. Because each error maps to a named
rule, both failure modes were found, counted and attributed, which an
LLM's errors rarely allow.

**The low-risk-procedure exception.** The exception reflects
institutional consensus that low-risk procedures under monitored
anaesthesia care may proceed after recent events. It departs from the
guideline's recommendation to delay elective surgery for at least three
months after stroke \[1\], and naive raters judged most such cases to
need action. We retained it, as it is the policy our clinicians apply,
but report it as a local deviation that other centres should review
before adoption.

**The screen's model-only flags.** The XGBoost component was intended to
catch undercoded disease. The clinician reviews do not support that
claim: none of four model-only flags in the original gold set was
positive, and few in round 2 were judged to need action. A lenient
screen is safe only if Stage 2 treats an unconfirmed flag differently
from a confirmed finding; jev-1.3.0 did not, and jev-1.3.1-review does
so at a high workload cost. A future version could let such cases
proceed with a note to confirm the history, which would need its own
validation.

**Clinician variability is the ceiling.** Agreement among clinicians
ranged from κ 0.30 to 0.69, and the engine's measured agreement depended
as much on which clinician was the reference as on the engine version.
Making policy explicit, versioned and auditable may itself reduce this
variation, because an institution can agree on a rule once and apply it
to every patient.

**Privacy and cost.** Deterministic, on-premises execution keeps
protected health information within the institution, which simplifies
HIPAA-aligned deployment compared with cloud-hosted LLM services;
compliance remains a property of the deployment (access control,
logging, agreements), not of the algorithm alone. The pipeline runs in
seconds on commodity hardware with no per-query cost.

# Limitations

1.  **Imperfect reference standard.** There is no error-free reference
    for preoperative triage. Clinicians in both rounds disagreed with
    one another (round 1 κ 0.30–0.69; round 2 κ 0.41), and two raters in
    round 2 gave no majority. Adding further adjudicators would not
    remove this: senior clinicians also differ in judgment and make
    occasional errors, just as any decision system, including LLMs, can.
    All agreement figures should therefore be read as agreement with
    particular clinicians, not as accuracy against ground truth, and we
    did not perform a third adjudication round.

2.  **Rater quality in round 2.** Rater A misapplied the out-of-scope
    definition to five lung resections; rater B's brief notes, absence
    of RED calls on engine-RED cases and GREEN routing of recent-stroke
    patients suggest under-calling. Both rounds are reported in full
    rather than excluding raters after their results were known.

3.  **Development exposure in round 1.** Two of three round-1 raters
    took part in development adjudication, and five development labels
    were re-adjudicated after engine output was seen; development
    agreement is therefore not reported as accuracy.

4.  **Local policy.** The low-risk-procedure exception and stroke-timing
    rules reflect institutional consensus and depart from the
    guideline's three-month delay after stroke; naive raters disagreed
    with the exception in most cases.

5.  **The corrected engine is not prospectively validated.**
    jev-1.3.1-review was built after round 1 and evaluated in round 2
    only; its operational estimate (21.3%) is a corrected-code scenario,
    and its over-triage of model-only flags is a known cost.

6.  **Missing and coarse data.** INSPIRE lacks natriuretic peptides,
    functional capacity, echocardiographic severity and vital signs;
    biomarker-branch patients were routed to "obtain BNP" rather than
    resolved. Diagnoses are 3-character ICD-10 codes and laboratory
    values are binned into 5th-percentile categories, so the troponin
    rule is an approximation and code dates may not equal event dates.

7.  **Setting and generalisability.** Data come from one South Korean
    academic centre, while the guideline is a United States guideline.
    Validation sets were small and stratified rather than consecutive,
    and patient outcomes (INSPIRE records in-hospital death) were not
    analysed.

8.  **Known engine gaps.** The I45 conduction-disorder code is not in
    the arrhythmia list, the pulmonary pathway lacks a
    low-risk-procedure exception, and emergencies share the GREEN track
    rather than a separate flag.

9.  **Reproducibility and model tuning.** The Stage 1 output depends on
    library versions, and cross-validation was not fully nested; Stage 2
    results are tied to the archived Stage 1 output.

# Conclusions

CPRT, a hybrid of XGBoost screening and the deterministic Jev AI rules
engine, reproduced clinician preoperative cardiopulmonary triage closely
against development-familiar clinicians, with a full audit trail,
identical results for identical inputs, negligible cost and on-site
data. Validation against naive clinicians and a code audit revealed
under-triage through a local exception in the original engine and
over-triage of unconfirmed screening flags in the corrected one.
Deterministic rules make these errors measurable and correctable;
prospective, multicentre validation with richer data is required before
either version is used clinically.

# Declarations

**Authors' contributions.** \[To be added.\]

**Acknowledgements.** We thank the two clinicians who labelled the
round-2 cases \[names, with their permission\].

**Declaration of interests.** \[To be added.\]

**Use of AI tools.** An AI assistant (Claude, Anthropic) helped write
analysis code, perform the code and output audit, and draft this
manuscript. All clinical labels, adjudication decisions and local
policies were made by the authors and raters, who reviewed all results
and take full responsibility for the content. XGBoost and Jev AI are the
methods under study, not writing tools.

**Funding.** \[To be added.\]

**Data and code availability.** INSPIRE is available to credentialed
users through PhysioNet \[4\]. Analysis code, both engine versions and
the rule registry are available at https://github.com/reddy7356/cprt. No
patient-level data are included in the repository.

# References

1.  Thompson A, Fleischmann KE, Smilowitz NR, et al. 2024
    AHA/ACC/ACS/ASNC/HRS/SCA/SCCT/SCMR/SVM guideline for perioperative
    cardiovascular management for noncardiac surgery. *Circulation*
    2024; 150: e351–e442.

2.  Chen T, Guestrin C. XGBoost: a scalable tree boosting system. In:
    *Proceedings of the 22nd ACM SIGKDD International Conference on
    Knowledge Discovery and Data Mining*. 2016: 785–94.

3.  Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated
    guidance for reporting clinical prediction models that use
    regression or machine learning methods. *BMJ* 2024; 385: e078378.

4.  Lim L, Lee H, Jung CW, et al. INSPIRE, a publicly available research
    dataset for perioperative medicine. *Sci Data* 2024; 11: 655.

5.  Lee TH, Marcantonio ER, Mangione CM, et al. Derivation and
    prospective validation of a simple index for prediction of cardiac
    risk of major noncardiac surgery. *Circulation* 1999; 100: 1043–9.

6.  Fleiss JL. Measuring nominal scale agreement among many raters.
    *Psychol Bull* 1971; 76: 378–82.

\[Check all references against the publisher before submission.\]

# Tables

**Table 1. Stage 1 screening performance**

| **Method**                       | **Evaluated against**       | **n** | **Sensitivity** | **Specificity** | **PPV** | **ROC-AUC** |
|----------------------------------|-----------------------------|-------|-----------------|-----------------|---------|-------------|
| XGBoost                          | Silver labels, test split   | 1,000 | 0.958           | 0.342           | 0.520   | 0.864       |
| XGBoost                          | Silver labels, out-of-fold  | 5,000 | 0.957           | 0.341           | 0.520   | 0.874       |
| XGBoost                          | Clinician gold, out-of-fold | 100   | 0.953           | 0.246           | 0.488   | 0.763       |
| Silver rules                     | Clinician gold              | 100   | 1.000           | 0.614           | 0.662   | —           |
| Hybrid (rules or XGBoost p ≥0.5) | Clinician gold              | 100   | 1.000           | 0.544           | 0.623   | —           |

Hybrid against clinician gold: TP 43, FN 0, FP 26, TN 31. XGBoost recall
threshold 0.14; hybrid screen threshold 0.5.

**Table 2. Round 1 agreement (n = 48)**

| **Comparison**                     | **jev-1.3.0 agreement** | **jev-1.3.0 κ (95% CI)** | **jev-1.3.1-review agreement** | **jev-1.3.1-review κ (95% CI)** |
|------------------------------------|-------------------------|--------------------------|--------------------------------|---------------------------------|
| Engine vs majority                 | 41/48 (85.4%)           | 0.78 (0.61–0.91)         | 40/48 (83.3%)                  | 0.75 (0.57–0.90)                |
| Engine vs R1 (development-exposed) | 29/47 (61.7%)           | 0.39 (0.18–0.59)         | 26/47 (55.3%)                  | 0.27 (0.05–0.47)                |
| Engine vs R2 (development-exposed) | 38/48 (79.2%)           | 0.69 (0.52–0.85)         | 35/48 (72.9%)                  | 0.61 (0.42–0.78)                |
| Engine vs R3 (development-naive)   | 40/48 (83.3%)           | 0.75 (0.56–0.90)         | 37/48 (77.1%)                  | 0.66 (0.46–0.82)                |

Quadratic-weighted κ vs majority: 0.86 (jev-1.3.0) and 0.83
(jev-1.3.1-review). Rater-to-rater κ: R1–R2 0.30, R1–R3 0.40, R2–R3
0.69; Fleiss κ 0.46. R1 left one case blank.

**Table 3. Round 1 confusion matrices against the clinician majority
(rows: engine; columns: majority)**

| **Engine track**              | **GREEN** | **YELLOW** | **RED** | **Out of scope** | **PPV** |
|-------------------------------|-----------|------------|---------|------------------|---------|
| jev-1.3.0 GREEN               | 16        | 2          | 0       | 0                | 89%     |
| jev-1.3.0 YELLOW              | 2         | 16         | 2       | 0                | 80%     |
| jev-1.3.0 RED                 | 0         | 1          | 7       | 0                | 88%     |
| jev-1.3.0 Out of scope        | 0         | 0          | 0       | 2                | 100%    |
| jev-1.3.1-review GREEN        | 12        | 0          | 0       | 0                | 100%    |
| jev-1.3.1-review YELLOW       | 6         | 18         | 1       | 0                | 72%     |
| jev-1.3.1-review RED          | 0         | 1          | 8       | 0                | 89%     |
| jev-1.3.1-review Out of scope | 0         | 0          | 0       | 2                | 100%    |

RED sensitivity 7/9 (95% CI 40–97%) for jev-1.3.0 and 8/9 (52–100%) for
jev-1.3.1-review. Majority-RED cases routed GREEN: 0 for both.
Population-weighted accuracy of jev-1.3.0: 87.8% (track distribution of
jev-1.3.0).

**Table 4. Causes of the 576-case GREEN reduction (jev-1.3.0 →
jev-1.3.1-review, same 2,524 cases)**

| **Cause**                                                    | **Cases** | **Moved to** |
|--------------------------------------------------------------|-----------|--------------|
| Model-only XGBoost flag, unconfirmed                         | 341       | YELLOW       |
| Missing-data gate: diabetes, insulin use unknown             | 101       | YELLOW       |
| Missing-data gate: no pre-operative creatinine               | 87        | YELLOW       |
| Missing-data gate: both                                      | 22        | YELLOW       |
| Low-risk exception now requires confirmation                 | 23        | YELLOW       |
| Low-risk exception blocked by active acute coronary syndrome | 2         | RED          |
| Total                                                        | 576       |              |

**Table 5. Round 2 agreement with two development-naive raters (n =
100)**

| **Comparison**              | **Agreement** | **κ (95% CI)**       | **Quadratic-weighted κ** |
|-----------------------------|---------------|----------------------|--------------------------|
| Rater A vs rater B          | 68%           | 0.41 (0.27–0.55)     | 0.55                     |
| jev-1.3.0 vs rater A        | 68%           | 0.29 (0.13–0.43)     | 0.41                     |
| jev-1.3.0 vs rater B        | 68%           | 0.30 (0.15–0.45)     | 0.21                     |
| jev-1.3.1-review vs rater A | 29%           | 0.09 (0.00–0.17)     | 0.26                     |
| jev-1.3.1-review vs rater B | 36%           | 0.03 (−0.06 to 0.13) | 0.06                     |

Cases stratified to over-sample audit groups. On the 68 cases where both
raters agreed: jev-1.3.0 matched 54 (79%), jev-1.3.1-review 18 (26%).
Rater-RED cases routed GREEN: jev-1.3.0, 7 (rater A) and 3 (rater B);
jev-1.3.1-review, 0 and 0.

**Table 6. Estimated cases needing action before surgery (YELLOW or
RED), full 5,000-case cohort**

| **Source**                              | **Cases** | **% of 5,000** |
|-----------------------------------------|-----------|----------------|
| Both round-2 raters agree action needed | 374       | 7.5%           |
| jev-1.3.0                               | 488       | 9.8%           |
| Rater A                                 | 580       | 11.6%          |
| Rater B                                 | 1,052     | 21.0%          |
| jev-1.3.1-review                        | 1,064     | 21.3%          |
| Either round-2 rater says action needed | 1,258     | 25.2%          |

Rater rows weighted from the 100 stratified round-2 cases to the 2,524
Stage-1-positive cases; the 2,476 Stage-1 negatives are counted as
proceed.

# Supplementary tables

**Table S1. Round 1 disagreements of jev-1.3.0 with the majority**

| **Case**                                                     | **jev-1.3.0** | **Majority** | **Direction** | **Cause**                                                         | **Status in jev-1.3.1-review**            |
|--------------------------------------------------------------|---------------|--------------|---------------|-------------------------------------------------------------------|-------------------------------------------|
| Endoscopic bladder-tumour resection; stroke 23 d, angina, AF | YELLOW        | RED          | Under         | Low-risk exception applied despite active angina                  | ACS/angina now blocks the exception (RED) |
| Laryngeal procedure; stroke 20 d, unrelated gastric cancer   | YELLOW        | RED          | Under         | Cancer-timing rule applied to a procedure not treating the cancer | Site matching added                       |
| Liver resection; cancer, no cardiovascular finding           | GREEN         | YELLOW       | Under         | Agreed "no cardiovascular finding → proceed" policy               | Unchanged (policy)                        |
| Thyroidectomy; I45 conduction disorder 15 d                  | GREEN         | YELLOW       | Under         | I45 not in arrhythmia code list                                   | Not yet fixed                             |
| Cataract; atrial fibrillation 26 d                           | YELLOW        | GREEN        | Over          | Stable AF before low-risk surgery (grey zone)                     | Unchanged                                 |
| Cataract; hypertension, asthma                               | YELLOW        | GREEN        | Over          | Pulmonary flag on a low-risk ophthalmic procedure                 | Not yet fixed                             |
| Spinal fusion; TIA 39 d                                      | RED           | YELLOW       | Over          | TIA treated as stroke for timing                                  | Open guideline-interpretation question    |

**Table S2. Round 2: share of each stratum judged to need action before
surgery**

| **Stratum**                             | **n** | **jev-1.3.0** | **jev-1.3.1-review** | **Rater A** | **Rater B** |
|-----------------------------------------|-------|---------------|----------------------|-------------|-------------|
| Model-only flag moved to YELLOW         | 40    | 0%            | 100%                 | 5%          | 18%         |
| Missing-data gate (low RCRI)            | 25    | 0%            | 100%                 | 48%         | 36%         |
| Low-risk exception, recent stroke or MI | 5     | 0%            | 100%                 | 100%        | 80%         |
| RED in both engines                     | 8     | 100%          | 100%                 | 88%         | 50%         |
| YELLOW in both engines                  | 9     | 100%          | 100%                 | 22%         | 100%        |
| GREEN in both engines (rule-positive)   | 9     | 0%            | 0%                   | 22%         | 33%         |
| Emergency, model-only, GREEN            | 3     | 0%            | 0%                   | 0%          | 0%          |
| Out of scope                            | 1     | 0%            | 0%                   | 0%          | 0%          |

Missing-data gate by gap: diabetes with insulin use unknown, action
judged in 7/11 (A) and 6/11 (B); missing creatinine only, 5/14 and 3/14.

**Table S3. Round 2 rater work-quality checks**

| **Check**                                                  | **Rater A**      | **Rater B**     |
|------------------------------------------------------------|------------------|-----------------|
| Tracks completed                                           | 100/100          | 100/100         |
| Practice cases completed                                   | 5/5              | 5/5             |
| Longest run of identical tracks                            | 6                | 5               |
| Confidence High / Medium / Low (blank)                     | 89 / 6 / 0 (5)   | 33 / 58 / 8 (1) |
| Track mix GREEN / YELLOW / RED / out of scope              | 64 / 17 / 13 / 6 | 62 / 33 / 3 / 2 |
| Notes written (distinct)                                   | 73 (53)          | 100 (40)        |
| Median note length, characters                             | 27               | 12              |
| Track–destination contradictions                           | 2                | 3               |
| OUT_OF_SCOPE on noncardiac surgery                         | 5                | 1               |
| RED on the 8 cases both engines call RED                   | 5/8              | 0/8             |
| GREEN on 3 emergency cases without cardiovascular findings | 3/3              | 3/3             |
| Time per case, median (range)                              | not recorded     | 177 s (0–360)   |
