"""Where 2024 mortgage applications fall out, and how much of it an intake check could see.

Inputs (from src/fetch.py): national action-taken totals and the public Modified LAR
for a fixed random panel of 60 lenders. Outputs go to results/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"

ACTIONS = {1: "originated", 2: "approved_not_accepted", 3: "denied", 4: "withdrawn", 5: "closed_incomplete"}
DENIAL = {1: "debt_to_income", 2: "employment_history", 3: "credit_history", 4: "collateral",
          5: "insufficient_cash", 6: "unverifiable_information", 7: "credit_application_incomplete",
          8: "mortgage_insurance_denied", 9: "other"}
# reasons that are about the file (documents, verification, completeness), not the borrower's credit
FILE_REASONS = {6, 7}
PURPOSE = {1: "purchase", 2: "home_improvement", 31: "refinance", 32: "cash_out_refi", 4: "other", 5: "na"}
DTI_ORDER = ["<20%", "20%-<30%", "30%-<36%", "36-39", "40-44", "45-49", "50%-60%", ">60%"]
CLTV_BINS = [0, 60, 80, 90, 95, 97, 1e9]
CLTV_LABELS = ["<=60", "60-80", "80-90", "90-95", "95-97", ">97"]
COLS = ["lei", "loan_type", "loan_purpose", "occupancy_type", "loan_amount", "action_taken", "income",
        "lien_status", "denial_reason_1", "denial_reason_2", "denial_reason_3", "denial_reason_4",
        "debt_to_income_ratio", "combined_loan_to_value_ratio", "property_value", "total_units",
        "submission_of_application", "reverse_mortgage", "open_end_line_of_credit",
        "business_or_commercial_purpose", "construction_method", "preapproval"]

# Lender type by charter. Names come from the FFIEC filer list; published outputs are anonymized.
CREDIT_UNIONS = {"ELEVATIONS", "Mid Oregon"}


def lender_type(name):
    n = name.upper()
    if "CREDIT UNION" in n or name in CREDIT_UNIONS:
        return "credit_union"
    if "BANK" in n or "FSB" in n or "NATIONAL ASSOCIATION" in n:
        return "bank"
    return "nonbank"


def dti_bucket(v):
    if v in ("<20%", "20%-<30%", "30%-<36%", "50%-60%", ">60%"):
        return v
    try:
        x = int(v)
    except (TypeError, ValueError):
        return None
    if 36 <= x <= 39:
        return "36-39"
    if 40 <= x <= 44:
        return "40-44"
    if 45 <= x <= 49:
        return "45-49"
    return None


def load():
    lenders = json.loads((RAW / "panel_lenders.json").read_text())["lenders"]
    frames = []
    for lei in lenders:
        f = RAW / "mlar" / f"{lei}.txt"
        df = pd.read_csv(f, sep="|", usecols=COLS, dtype=str, low_memory=False)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in ["loan_type", "loan_purpose", "occupancy_type", "action_taken", "lien_status",
              "submission_of_application", "reverse_mortgage", "open_end_line_of_credit",
              "business_or_commercial_purpose", "construction_method", "preapproval",
              "denial_reason_1", "denial_reason_2", "denial_reason_3", "denial_reason_4"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["loan_amount", "income", "combined_loan_to_value_ratio", "property_value"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    names = {l: n for l, n in lenders.items()}
    df["lender_type"] = df["lei"].map(lambda l: lender_type(names[l]))
    return df, lenders


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def main():
    OUT.mkdir(exist_ok=True)
    res = {}

    # ---- A. national baseline from the FFIEC aggregation API ----
    nat = json.loads((RAW / "national_actions_2024.json").read_text())["aggregations"]
    n = {int(a["actions_taken"]): a["count"] for a in nat}
    apps = sum(n[k] for k in ACTIONS)
    res["national"] = {
        "applications_actions_1_to_5": apps,
        "withdrawn": n[4], "closed_incomplete": n[5], "denied": n[3], "originated": n[1],
        "withdrawn_pct": pct(n[4], apps), "closed_incomplete_pct": pct(n[5], apps),
        "fallout_pct": pct(n[4] + n[5], apps), "denied_pct": pct(n[3], apps),
        "originated_pct": pct(n[1], apps),
    }

    # ---- B. panel ----
    df, lenders = load()
    res["panel"] = {"lenders": len(lenders), "rows_total": int(len(df))}
    # closed-end forward consumer mortgages that were real applications (not purchased loans / preapproval-only)
    m = (df.action_taken.isin(ACTIONS)) & (df.reverse_mortgage != 1) & (df.open_end_line_of_credit != 1) \
        & (df.business_or_commercial_purpose != 1)
    a = df[m].copy()
    res["panel"]["applications"] = int(len(a))
    res["panel"]["lenders_with_apps"] = int(a.lei.nunique())
    cnt = a.action_taken.value_counts()
    for k, v in ACTIONS.items():
        res["panel"][f"{v}_pct"] = pct(cnt.get(k, 0), len(a))
    res["panel"]["fallout_pct"] = pct(cnt.get(4, 0) + cnt.get(5, 0), len(a))

    # fallout by purpose and by channel
    a["purpose"] = a.loan_purpose.map(PURPOSE)
    by_purpose = a.groupby("purpose").action_taken.agg(
        apps="size",
        withdrawn_pct=lambda s: pct((s == 4).sum(), len(s)),
        incomplete_pct=lambda s: pct((s == 5).sum(), len(s)),
        denied_pct=lambda s: pct((s == 3).sum(), len(s)),
    ).reset_index()
    by_purpose = by_purpose[by_purpose.purpose != "na"]
    by_purpose.to_csv(OUT / "fallout_by_purpose.csv", index=False)
    res["by_purpose"] = by_purpose.set_index("purpose").to_dict(orient="index")

    a["channel"] = a.submission_of_application.map({1: "direct_retail", 2: "via_broker_or_correspondent"})
    by_channel = a.dropna(subset=["channel"]).groupby("channel").action_taken.agg(
        apps="size",
        withdrawn_pct=lambda s: pct((s == 4).sum(), len(s)),
        incomplete_pct=lambda s: pct((s == 5).sum(), len(s)),
        denied_pct=lambda s: pct((s == 3).sum(), len(s)),
    ).reset_index()
    by_channel.to_csv(OUT / "fallout_by_channel.csv", index=False)
    res["by_channel"] = by_channel.set_index("channel").to_dict(orient="index")

    # per-lender spread (anonymized; only lenders with at least 500 applications)
    g = a.groupby("lei")
    per = pd.DataFrame({
        "lender_type": g.lender_type.first(),
        "apps": g.size(),
        "withdrawn_pct": g.action_taken.apply(lambda s: pct((s == 4).sum(), len(s))),
        "incomplete_pct": g.action_taken.apply(lambda s: pct((s == 5).sum(), len(s))),
        "denied_pct": g.action_taken.apply(lambda s: pct((s == 3).sum(), len(s))),
    })
    per["fallout_pct"] = (per.withdrawn_pct + per.incomplete_pct).round(1)
    per = per[per.apps >= 500].sort_values("fallout_pct").reset_index(drop=True)
    per.index = [f"lender_{i + 1:02d}" for i in range(len(per))]
    per.index.name = "lender"
    per.to_csv(OUT / "lender_fallout_anonymized.csv")
    q = per.fallout_pct.quantile([0.1, 0.5, 0.9])
    qi = per.incomplete_pct.quantile([0.1, 0.5, 0.9])
    res["lender_spread"] = {
        "lenders_ge_500_apps": int(len(per)),
        "fallout_p10": round(q[0.1], 1), "fallout_median": round(q[0.5], 1), "fallout_p90": round(q[0.9], 1),
        "incomplete_p10": round(qi[0.1], 1), "incomplete_median": round(qi[0.5], 1),
        "incomplete_p90": round(qi[0.9], 1),
        "by_type_median_fallout": per.groupby("lender_type").fallout_pct.median().round(1).to_dict(),
        "by_type_n": per.groupby("lender_type").size().to_dict(),
    }

    # same spread on purchase loans only, so purpose mix can't explain it
    pu = a[a.loan_purpose == 1].groupby("lei").action_taken.agg(
        apps="size", incomplete_pct=lambda s: pct((s == 5).sum(), len(s)))
    pu = pu[pu.apps >= 500]
    qp = pu.incomplete_pct.quantile([0.1, 0.5, 0.9])
    res["lender_spread"].update({
        "purchase_lenders_ge_500": int(len(pu)),
        "purchase_incomplete_p10": round(qp[0.1], 1), "purchase_incomplete_median": round(qp[0.5], 1),
        "purchase_incomplete_p90": round(qp[0.9], 1),
    })
    inc_by_lender = a[a.action_taken == 5].groupby("lei").size().sort_values(ascending=False)
    res["lender_spread"]["top5_lenders_share_of_incomplete_pct"] = pct(inc_by_lender.head(5).sum(), inc_by_lender.sum())

    # ---- C. denial reasons ----
    d = a[a.action_taken == 3]
    rcols = ["denial_reason_1", "denial_reason_2", "denial_reason_3", "denial_reason_4"]
    reasons = d[rcols].apply(lambda r: {int(x) for x in r if x in DENIAL}, axis=1)
    has_reason = reasons.map(len) > 0
    rs = reasons[has_reason]
    rows = []
    for k, v in DENIAL.items():
        rows.append({"reason_code": k, "reason": v, "denials_citing": int(rs.map(lambda s: k in s).sum()),
                     "pct_of_denials": pct(rs.map(lambda s: k in s).sum(), len(rs))})
    pd.DataFrame(rows).to_csv(OUT / "denial_reasons.csv", index=False)
    file_only = rs.map(lambda s: bool(s) and s <= FILE_REASONS).sum()
    file_any = rs.map(lambda s: bool(s & FILE_REASONS)).sum()
    res["denials"] = {
        "denials": int(len(d)), "denials_with_reason": int(len(rs)),
        "pct_citing_file_reason": pct(file_any, len(rs)),
        "pct_file_reason_only": pct(file_only, len(rs)),
        "pct_citing_incomplete": pct(rs.map(lambda s: 7 in s).sum(), len(rs)),
        "pct_citing_unverifiable": pct(rs.map(lambda s: 6 in s).sum(), len(rs)),
        "pct_citing_dti": pct(rs.map(lambda s: 1 in s).sum(), len(rs)),
        "pct_citing_credit_history": pct(rs.map(lambda s: 3 in s).sum(), len(rs)),
        "pct_citing_collateral": pct(rs.map(lambda s: 4 in s).sum(), len(rs)),
    }
    # applications lost to paperwork = closed incomplete + denied for incomplete/unverifiable only
    lost = int(cnt.get(5, 0) + file_only)
    res["paperwork_loss"] = {"applications": lost, "pct_of_applications": pct(lost, len(a))}

    # ---- D. intake pre-screen: can fields known at intake rank denials? ----
    dec = a[a.action_taken.isin([1, 2, 3])].copy()
    dec["dti"] = dec.debt_to_income_ratio.map(dti_bucket)
    dec["cltv"] = pd.cut(dec.combined_loan_to_value_ratio, CLTV_BINS, labels=CLTV_LABELS, right=True)
    dec = dec.dropna(subset=["dti", "cltv", "income", "loan_amount"])
    dec = dec[dec.income > 0]
    dec["lti_bin"] = pd.cut(dec.loan_amount / (dec.income * 1000), [0, 2, 3, 4, 5, 1e9],
                            labels=["<2", "2-3", "3-4", "4-5", ">5"])
    dec["denied"] = (dec.action_taken == 3).astype(int)
    # denial rate by DTI bucket (a readable rule table)
    dti_tab = dec.groupby("dti").denied.agg(apps="size", denial_pct=lambda s: pct(s.sum(), len(s)))
    dti_tab = dti_tab.reindex(DTI_ORDER).reset_index()
    dti_tab.to_csv(OUT / "denial_by_dti.csv", index=False)
    res["denial_by_dti"] = dti_tab.set_index("dti").to_dict(orient="index")

    feats = ["dti", "cltv", "lti_bin", "loan_type", "loan_purpose", "lien_status", "occupancy_type",
             "construction_method", "submission_of_application"]
    X = pd.get_dummies(dec[feats].astype(str), drop_first=False).astype(np.float32)
    y = dec.denied.values
    # split by lender so the test lenders are never seen in training
    leis = sorted(dec.lei.unique())
    rng = np.random.RandomState(7)
    rng.shuffle(leis)
    test_leis = set(leis[: len(leis) // 2])
    te = dec.lei.isin(test_leis).values
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X[~te], y[~te])
    p = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], p)
    yt = y[te]
    order = np.argsort(-p)
    top10 = order[: max(1, len(order) // 10)]
    top20 = order[: max(1, len(order) // 5)]
    bottom50 = order[len(order) // 2:]
    res["prescreen"] = {
        "decided_apps_with_fields": int(len(dec)), "train_lenders": len(leis) - len(test_leis),
        "test_lenders": len(test_leis), "test_apps": int(te.sum()),
        "test_denial_rate_pct": pct(yt.sum(), len(yt)),
        "auc": round(float(auc), 3),
        "top_decile_denial_rate_pct": pct(yt[top10].sum(), len(top10)),
        "top_decile_share_of_denials_pct": pct(yt[top10].sum(), yt.sum()),
        "top_quintile_share_of_denials_pct": pct(yt[top20].sum(), yt.sum()),
        "bottom_half_denial_rate_pct": pct(yt[bottom50].sum(), len(bottom50)),
    }
    # DTI-only baseline: flag DTI >= 50
    hi = dec[te].dti.isin(["50%-60%", ">60%"]).values
    res["prescreen"]["dti50_flag_share_of_apps_pct"] = pct(hi.sum(), len(hi))
    res["prescreen"]["dti50_flag_share_of_denials_pct"] = pct(yt[hi].sum(), yt.sum())
    res["prescreen"]["dti50_flag_denial_rate_pct"] = pct(yt[hi].sum(), hi.sum())

    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
