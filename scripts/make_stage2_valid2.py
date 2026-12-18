"""
CPRT Stage 2 validation round 2 - fully naive raters, BLINDED workbooks.
Validates jev-1.3.1-review (and reports jev-1.3.0 for comparison) on 100 new cases,
over-sampling the two groups the reviewer asked about:
  A  model-only XGBoost flags moved GREEN -> YELLOW by 1.3.1        n=40
  B  rule-positive cases moved GREEN -> YELLOW by the data-gap gate  n=30
  C  everything else (RED / YELLOW / GREEN / emergency / scope)      n=30
plus 5 unscored practice cases from outside the 100.
Excludes every case used before (52 development, 48 validation, 100 Stage-1 gold).

Run from cprt_subset_v1/:
  python3 cprt_corrected_source_extracted/scripts/make_stage2_valid2.py \
      --v130 review_check_2026-11-08/stage2_v130_nov6/stage2_jev_triage.csv \
      --v131 review_check_2026-11-08/stage2_v131_nov6/stage2_jev_triage.csv
Outputs (gold_labeling/): stage2_valid2_rater1.xlsx, stage2_valid2_rater2.xlsx,
  stage2_valid2_KEY.csv  (engine answers - DO NOT give to raters)
"""
import argparse, os, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

ap = argparse.ArgumentParser()
ap.add_argument("--v130", required=True); ap.add_argument("--v131", required=True)
ap.add_argument("--seed", type=int, default=20261111); ap.add_argument("--raters", type=int, default=2)
ap.add_argument("--tag", default="stage2_valid2"); ap.add_argument("--out", default="gold_labeling")
A = ap.parse_args(); DAY = 1440

a = pd.read_csv(A.v130).fillna({"audit": "", "data_gaps": ""}); b = pd.read_csv(A.v131).fillna({"audit": "", "data_gaps": ""})
m = a[["op_id", "subject_id", "stage1_route", "track", "audit"]].merge(
    b[["op_id", "track", "priority", "destination", "red_flags", "audit", "data_gaps", "needs_confirmation"]],
    on="op_id", suffixes=("_130", "_131"))
last = lambda s: s.str.split(r" \|\| ").str[-1].str.split(":").str[0]
m["rule_131"] = last(m.audit_131)

used = set()
for f, col in [("gold_labeling/stage2_gold_final.csv", "op_id"), ("gold_labeling/stage2_valid_KEY.csv", "op_id"), ("gold_labeling/gold100_KEY.csv", "op_id")]:
    if os.path.exists(f): used |= set(pd.read_csv(f)[col])
print(f"excluded previously used cases: {len(used)}")
pool = m[~m.op_id.isin(used)].copy()

moved = (pool.track_130 == "GREEN") & (pool.track_131 != "GREEN")
PLAN = [
    ("A_model_only_moved_to_YELLOW", moved & (pool.stage1_route == "MODEL_SAFETY_NET"), 40),
    ("B_data_gap_gate_low_RCRI",     moved & (pool.stage1_route == "RULES") & (pool.rule_131 == "E0"), 25),
    ("B_low_risk_exception_confirm", moved & (pool.stage1_route == "RULES") & (pool.rule_131 == "R4L"), 5),
    ("C_RED",                        pool.track_131 == "RED", 8),
    ("C_YELLOW_unchanged",           (pool.track_130 == "YELLOW") & (pool.track_131 == "YELLOW"), 9),
    ("C_GREEN_unchanged",            (pool.track_131 == "GREEN") & (pool.stage1_route == "RULES"), 9),
    ("C_emergency_model_only_GREEN", (pool.track_131 == "GREEN") & (pool.stage1_route == "MODEL_SAFETY_NET"), 3),
    ("C_OUT_OF_SCOPE",               pool.track_131 == "OUT_OF_SCOPE", 1),
]
taken, rows = set(), []
for name, mask, n in PLAN:
    p = pool[mask & ~pool.op_id.isin(taken)]
    pick = p.sample(min(n, len(p)), random_state=A.seed); taken |= set(pick.op_id)
    rows.append(pick.assign(stratum=name)); print(f"{name:32s} available={len(p):5d} sampled={len(pick)}")
S = pd.concat(rows).sample(frac=1, random_state=A.seed).reset_index(drop=True)

# 5 practice cases: one per kind, never in the 100
prac = []
for name, mask in [("P_GREEN", pool.track_131 == "GREEN"), ("P_YELLOW", (pool.track_130 == "YELLOW")),
                   ("P_RED", pool.track_131 == "RED"), ("P_model_only", moved & (pool.stage1_route == "MODEL_SAFETY_NET")),
                   ("P_data_gap", moved & (pool.rule_131 == "E0"))]:
    p = pool[mask & ~pool.op_id.isin(taken)].sample(1, random_state=A.seed + 1)
    taken |= set(p.op_id); prac.append(p.assign(stratum=name))
P = pd.concat(prac).reset_index(drop=True)

ops = pd.read_csv("operations_5k.csv.gz")
dx = pd.read_csv("diagnosis_5k.csv.gz"); icd = next(c for c in dx.columns if "icd" in c.lower())
dx["code"] = dx[icd].astype(str).str.replace(".", "", regex=False).str[:3].str.upper()
med = pd.read_csv("medications_cardiopulm_5k.csv.gz"); lab = pd.read_csv("labs_cardiopulm_5k.csv.gz")
lab["value"] = pd.to_numeric(lab["value"], errors="coerce"); info = ops.set_index("op_id")
rc = next((c for c in med.columns if "route" in c.lower()), None)

def summary(op_id, subject_id):
    t0 = info.loc[op_id, "orin_time"]
    d = dx[(dx.subject_id == subject_id) & (dx.chart_time <= t0)]
    d = d.assign(days=((t0 - d.chart_time) / DAY).round().astype(int)).sort_values("days").drop_duplicates("code")
    dx_s = "; ".join(f"{c}({x}d)" if x <= 90 else c for c, x in zip(d.code, d.days))
    mm = med[(med.subject_id == subject_id) & (med.chart_time <= t0) & (med.chart_time >= t0 - 30 * DAY)]
    mm = mm.assign(days=((t0 - mm.chart_time) / DAY).round().astype(int)).sort_values("days").drop_duplicates(["drug_name"] + ([rc] if rc else []))
    md_s = "; ".join(f"{dn}{' [' + str(r) + ']' if rc else ''}({x}d)" for dn, r, x in zip(mm.drug_name, mm[rc] if rc else [""] * len(mm), mm.days))
    l = lab[(lab.subject_id == subject_id) & (lab.chart_time <= t0) & (lab.chart_time >= t0 - 7 * DAY)]
    lb_s = "; ".join(f"{k}: max {v.max():.2f} / last {v.iloc[-1]:.2f}" for k, v in l.sort_values("chart_time").groupby("item_name").value
                     if k in ("troponin_i", "troponin_t", "ckmb", "creatinine", "potassium", "pao2", "ph"))
    return dx_s, md_s, lb_s

def table(df, prefix):
    out = []
    for i, o in enumerate(df.itertuples(), 1):
        r = info.loc[o.op_id]; dx_s, md_s, lb_s = summary(o.op_id, o.subject_id)
        out.append(dict(case_no=f"{prefix}{i}", op_id=o.op_id, age=r.get("age"), sex=r.get("sex"), asa=r.get("asa"),
                        emergency=int(r.get("emop", 0) == 1), department=r.get("department"), procedure_pcs=r.get("icd10_pcs"),
                        preop_diagnoses=dx_s, preop_drugs_30d=md_s, preop_labs_7d=lb_s))
    return pd.DataFrame(out)
C, PR = table(S, ""), table(P, "P")

GUIDE = [
 ("TASK", "Triage each patient as you would in your own pre-op clinic, following the 2024 ACC/AHA perioperative guideline. Where it is silent or the data are thin, use your clinical judgment and write why in Notes."),
 ("Data", "Use only the data shown. BNP, functional capacity (METs/DASI), echo results and vital signs are not available in this dataset. Missing values are missing, not normal."),
 ("Codes", "Diagnoses: ICD-10 (3 characters); 'I63(12d)' = coded 12 days before surgery (days shown only if <=90). Drugs: name [route](days before surgery), last 30 days. Labs: max / last value, last 7 days."),
 ("GREEN", "Proceed to surgery with standard care (includes emergencies that must proceed)."),
 ("YELLOW", "Proceed only after one action: a test (ECG/echo/BNP), a consult (cardiology/pulmonary/ACHD/CIED/neuro), or a multidisciplinary decision."),
 ("RED", "Defer, or urgent cardiology/multidisciplinary review (e.g., ACS, unstable arrhythmia, decompensated HF, recent stroke)."),
 ("OUT_OF_SCOPE", "Cardiac surgery - the noncardiac surgery guideline does not apply."),
 ("Destination", "Pick the single most important next step."),
 ("Confidence", "High / Medium / Low. If unsure, still choose a track, set Low and explain in Notes. Do not leave rows blank."),
 ("Practice sheet", "Do the 5 Practice cases first. They are not scored; send questions on them to the coordinator."),
 ("Rules", "Label ALONE. Do not discuss cases with the other rater. Do not ask what the engine decided. Questions go to the coordinator; answers are sent to both raters."),
 ("Returning", "Save in Excel, close, reopen to check your labels are there, rename to <file>_DONE_<yourname>.xlsx, send only to the coordinator."),
]
DEST = '"Proceed,ECG,Echo (TTE),Obtain BNP/troponin,Cardiology consult,Pulmonary optimization,Neuro/vascular team,ACHD/CIED/other consult,MDT timing decision,Defer surgery,Cardiac surgery pathway"'
Y = PatternFill("solid", fgColor="FFF2CC")

def sheet(wb, title, df, r):
    ws = wb.create_sheet(title); cols = list(df.columns) + [f"track_{r}", f"destination_{r}", f"confidence_{r}", f"notes_{r}"]
    ws.append(cols)
    for row in df.itertuples(index=False): ws.append(list(row) + ["", "", "", ""])
    n, b = len(df) + 1, len(df.columns)
    for c in range(1, len(cols) + 1):
        ws.cell(1, c).font = Font(name="Arial", bold=True)
        if c > b: ws.cell(1, c).fill = Y
        for rr in range(2, n + 1):
            x = ws.cell(rr, c); x.font = Font(name="Arial"); x.alignment = Alignment(wrap_text=True, vertical="top")
            if c > b: x.fill = Y
    L = lambda i: ws.cell(1, i).column_letter
    for i, opts in [(b + 1, '"RED,YELLOW,GREEN,OUT_OF_SCOPE"'), (b + 2, DEST), (b + 3, '"High,Medium,Low"')]:
        dv = DataValidation(type="list", formula1=opts, allow_blank=True); ws.add_data_validation(dv); dv.add(f"{L(i)}2:{L(i)}{n}")
    for i, w in enumerate([7, 11, 5, 4, 4, 5, 6, 9, 45, 50, 38, 13, 22, 11, 35], 1): ws.column_dimensions[L(i)].width = w
    ws.freeze_panes = "C2"

os.makedirs(A.out, exist_ok=True)
for i in range(1, A.raters + 1):
    wb = Workbook(); g = wb.active; g.title = "Guide"
    for k, (x, y) in enumerate(GUIDE, 1):
        g.cell(k, 1, x).font = Font(name="Arial", bold=True); g.cell(k, 2, y).font = Font(name="Arial"); g.cell(k, 2).alignment = Alignment(wrap_text=True)
    g.column_dimensions["A"].width, g.column_dimensions["B"].width = 16, 120
    sheet(wb, "Practice", PR, f"r{i}"); sheet(wb, "Cases", C, f"r{i}")
    path = f"{A.out}/{A.tag}_rater{i}.xlsx"
    if os.path.exists(path): raise SystemExit(f"{path} already exists - refusing to overwrite")
    wb.save(path)
key = pd.concat([C[["case_no", "op_id"]].merge(S, on="op_id"), PR[["case_no", "op_id"]].merge(P, on="op_id")])
key[["case_no", "op_id", "stratum", "stage1_route", "track_130", "track_131", "priority", "destination", "red_flags", "data_gaps", "rule_131", "audit_131"]] \
    .to_csv(f"{A.out}/{A.tag}_KEY.csv", index=False)
print(f"\nSaved {len(C)} cases + {len(PR)} practice -> {A.out}/{A.tag}_rater1..{A.raters}.xlsx and {A.tag}_KEY.csv")
print("jev-1.3.1 track mix in the 100 (hidden):", S.track_131.value_counts().to_dict())
print("jev-1.3.0 track mix in the 100 (hidden):", S.track_130.value_counts().to_dict())
