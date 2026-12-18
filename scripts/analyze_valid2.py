"""CPRT validation round 2: two fully naive raters vs jev-1.3.0 and jev-1.3.1-review (100 stratified cases)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score as K
r1f, r2f, keyf = sys.argv[1:4]
r1 = pd.read_excel(r1f, sheet_name="Cases"); r2 = pd.read_excel(r2f, sheet_name="Cases")
key = pd.read_csv(keyf)
d = r1[["op_id", "case_no", "procedure_pcs", "department", "emergency", "track_r1", "notes_r1"]].merge(
    r2[["op_id", "track_r2", "notes_r2", "Time (s)"]], on="op_id").merge(key.drop(columns="case_no"), on="op_id")
for c in ["track_r1", "track_r2"]: d[c] = d[c].astype(str).str.strip().str.upper()
L = {"GREEN": 0, "YELLOW": 1, "RED": 2}
# cohort size of each stratum among the 2,524 Stage-1 positives (from the full 1.3.0 vs 1.3.1 comparison)
POP = {"A_model_only_moved_to_YELLOW": 341, "B_data_gap_gate_low_RCRI": 210, "B_low_risk_exception_confirm": 23,
       "C_RED": 59, "C_YELLOW_unchanged": 431, "C_GREEN_unchanged": 1313, "C_emergency_model_only_GREEN": 42, "C_OUT_OF_SCOPE": 105}
d["w"] = d.stratum.map(POP) / d.groupby("stratum").op_id.transform("size")
assert abs(d.w.sum() - 2524) < 1e-6
rng = np.random.default_rng(42)

def stats(a, b, df):
    p = df[[a, b]].dropna()
    agree = (p[a] == p[b]).mean(); k = K(p[a], p[b])
    o = p[p[a].isin(L) & p[b].isin(L)]
    kq = K(o[a].map(L), o[b].map(L), weights="quadratic")
    boots = []
    for _ in range(2000):
        s = p.sample(len(p), replace=True, random_state=rng.integers(1e9)); boots.append(K(s[a], s[b]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return dict(n=len(p), agreement=round(agree, 3), kappa=round(k, 2), kappa_CI=f"{lo:.2f}-{hi:.2f}", quadratic_kappa=round(kq, 2))

def act(s): return s.isin(["YELLOW", "RED"])

out = []
print("=== AGREEMENT (all 100, labels as returned) ===")
for a, b in [("track_r1", "track_r2"), ("track_130", "track_r1"), ("track_130", "track_r2"), ("track_131", "track_r1"), ("track_131", "track_r2")]:
    s = stats(a, b, d); out.append({"comparison": f"{a} vs {b}", **s}); print(f"{a:10s} vs {b:9s}", s)
cons = d[d.track_r1 == d.track_r2]
print(f"\n=== ON THE {len(cons)} CASES WHERE BOTH RATERS AGREE ===")
for e in ["track_130", "track_131"]:
    print(f"{e}: agrees on {(cons[e] == cons.track_r1).sum()}/{len(cons)} = {(cons[e] == cons.track_r1).mean():.1%}")

print("\n=== BY STRATUM: share each rater says needs action (YELLOW/RED) ===")
g = d.groupby("stratum").apply(lambda x: pd.Series({"n": len(x), "jev130_action": act(x.track_130).mean(), "jev131_action": act(x.track_131).mean(),
        "r1_action": act(x.track_r1).mean(), "r2_action": act(x.track_r2).mean(), "both_raters_action": (act(x.track_r1) & act(x.track_r2)).mean(),
        "either_rater_action": (act(x.track_r1) | act(x.track_r2)).mean()}), include_groups=False).round(2)
print(g.to_string())

print("\n=== COHORT-WEIGHTED estimate of 'needs action before surgery' (out of 5,000; 2,476 Stage-1 negatives = proceed) ===")
for col in ["track_130", "track_131", "track_r1", "track_r2"]:
    n = (d.w * act(d[col])).sum(); print(f"{col:10s}: {n:6.0f} of 5000 = {n/5000:.1%}")
n = (d.w * (act(d.track_r1) & act(d.track_r2))).sum(); print(f"both raters : {n:6.0f} = {n/5000:.1%}")
n = (d.w * (act(d.track_r1) | act(d.track_r2))).sum(); print(f"either rater: {n:6.0f} = {n/5000:.1%}")

print("\n=== SAFETY: engine GREEN where a rater said RED ===")
for e in ["track_130", "track_131"]:
    for r in ["track_r1", "track_r2"]:
        x = d[(d[e] == "GREEN") & (d[r] == "RED")]; print(f"{e} GREEN & {r} RED: {len(x)} {x.case_no.tolist()}")
print("\n=== RED detection: cases either rater called RED ===")
for r in ["track_r1", "track_r2"]:
    x = d[d[r] == "RED"]; print(r, len(x), "| jev131 tracks:", x.track_131.value_counts().to_dict(), "| jev130:", x.track_130.value_counts().to_dict())
print("\nRater-2 time per case (s): median %.0f, IQR %.0f-%.0f, total %.1f h" % (d["Time (s)"].median(), d["Time (s)"].quantile(.25), d["Time (s)"].quantile(.75), d["Time (s)"].sum()/3600))
pd.DataFrame(out).to_csv("agreement_summary.csv", index=False); g.to_csv("by_stratum.csv"); d.to_csv("merged_cases.csv", index=False)
