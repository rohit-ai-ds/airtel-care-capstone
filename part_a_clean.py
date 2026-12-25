import pandas as pd
import os
import json
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
import hashlib
from schema_check import report_rows
import random
df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
MISSING = {"", "NA", "null", "None"}

def miss(col):
    return col.str.strip().isin(MISSING)

import pandas as pd

df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
MISSING = {"", "NA", "null", "None"}

def miss(col):
    return col.str.strip().isin(MISSING)

ten = pd.to_numeric(df["tenure_months"], errors="coerce")
chg = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
tot = pd.to_numeric(df["total_billed_inr"], errors="coerce")
ok = ten.between(1, 72) & (chg > 0)
plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
pid = df["plan_id"].str.strip()


audit = [
    ("rows", len(df)),
    ("exact_duplicate_rows", df.duplicated().sum()),
    ("key_duplicate_rows_after_exact", df.drop_duplicates().duplicated(subset="subscriber_id").sum()),
    ("missing_tenure_months", miss(df["tenure_months"]).sum()),
    ("missing_monthly_charges_inr", miss(df["monthly_charges_inr"]).sum()),
    ("missing_support_calls_30d", miss(df["support_calls_30d"]).sum()),
    ("missing_plan_id", miss(df["plan_id"]).sum()),
    ("contract_distinct_raw", df["contract"].nunique()),
    ("city_distinct_raw", df["city"].nunique()),
    ("tenure_out_of_range", ((ten < 1) | (ten > 72)).sum()),
    ("monthly_charges_not_positive", (chg <= 0).sum()),
    ("billing_total_mismatch", (ok & (tot != ten * chg)).sum()),
    ("unparseable_signup_date", pd.to_datetime(df["signup_date"], errors="coerce").isna().sum()),
    ("unknown_plan_id", ((pid != "") & ~pid.isin(plans["plan_id"])).sum()),
]
pd.DataFrame(audit, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)



def step1_trim(df):
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING))
    return df


def step3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].str.lower().str.replace(" ", "-").replace("mnth-to-month", "month-to-month")
    df["city"] = df["city"].str.title()
    return df


def step4_dedupe(df):
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    exact = before - len(df)
    df = df.sort_values("last_updated", kind="stable")
    mid = len(df)
    df = df.drop_duplicates(subset="subscriber_id", keep="last")
    return df, exact, mid - len(df)


def step5_reject(df, plans):
    df = df.copy()
    valid = set(plans["plan_id"])
    missing = df["plan_id"].isna()
    bad = missing | ~df["plan_id"].isin(valid)
    rejected = df[bad].copy()
    rejected["reason"] = missing[bad].map({True: "missing_plan_id", False: "unknown_plan_id"})
    return df[~bad], rejected

def step6_numbers(df):
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df["tenure_months"].mask((df["tenure_months"] < 1) | (df["tenure_months"] > 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].mask(df["monthly_charges_inr"] <= 0)
    return df


def step7_impute(df):
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df

def step8_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    df = df.copy()
    checked = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = checked & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df

COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
           "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
           "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
           "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def step10_write(df, path="data/clean/subscribers.csv"):
    df = df[COLUMNS].copy()
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


def clean_subscribers(raw, plans):
    d = step3_normalise(step2_missing(step1_trim(raw)))
    d, exact, stale = step4_dedupe(d)
    d, rejected = step5_reject(d, plans)
    d = step9_billing(step8_dates(step7_impute(step6_numbers(d))))
    return step10_write(d), rejected, exact, stale

TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                  "city", "agent_id", "resolution_hours", "text"]


def clean_tickets(tickets, subs, path="data/clean/tickets.csv"):
    t = pd.DataFrame(tickets)
    ok = t["subscriber_id"].isin(subs["subscriber_id"])
    rejected = t[~ok]
    t = t[ok].copy()
    t["created_at"] = pd.to_datetime(t["created_at"])
    t = t.sort_values("ticket_id").reset_index(drop=True)[TICKET_COLUMNS]
    t.to_csv(path, index=False)
    return t, rejected


def clean_usage(usage, subs, path="data/clean/monthly_usage.csv"):
    ok = usage["subscriber_id"].isin(subs["subscriber_id"])
    rejected = usage[~ok]
    usage[ok].to_csv(path, index=False)
    return usage[ok], rejected


def build_rejected(sub_rej, t_rej, u_rej, path="outputs/rejected_rows.csv"):
    a = pd.DataFrame({"entity": "subscriber", "record_id": sub_rej["subscriber_id"], "reason": sub_rej["reason"]})
    b = pd.DataFrame({"entity": "ticket", "record_id": t_rej["ticket_id"], "reason": "orphan_subscriber"})
    c = pd.DataFrame({"entity": "monthly_usage", "record_id": u_rej["subscriber_id"] + "|" + u_rej["month"], "reason": "orphan_subscriber"})
    out = pd.concat([a, b, c], ignore_index=True)
    out.to_csv(path, index=False)
    return out

def run_clean():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    subs, sub_rej, exact, stale = clean_subscribers(raw, plans)
    tickets, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    t, t_rej = clean_tickets(tickets, subs)
    u, u_rej = clean_usage(usage, subs)
    return raw, subs, sub_rej, t, t_rej, u, u_rej, exact, stale


def file_hash(path="data/clean/subscribers.csv"):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    raw, subs, sub_rej, t, t_rej, u, u_rej, exact, stale = run_clean()
    hash1 = file_hash()
    run_clean()
    hash2 = file_hash()
    build_rejected(sub_rej, t_rej, u_rej)
    log = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(sub_rej),
        "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
        "subscribers_out": len(subs),
        "tickets_out": len(t),
        "usage_rows_out": len(u),
        "rejected_tickets": len(t_rej),
        "rejected_usage_rows": len(u_rej),
        "sha256_run1": hash1,
        "sha256_run2": hash2,
    }
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)
    clean_strings = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    rows = report_rows("raw", raw.to_dict("records")) + report_rows("clean", clean_strings.to_dict("records"))
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv("outputs/validation_report.csv", index=False)
    imputation_experiment(subs)
    print(log)




def imputation_experiment(subs, path="outputs/imputation_experiment.csv"):
    pool = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(pool)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    test = pool.loc[hidden]
    rest = pool.drop(index=hidden)
    true = test["monthly_charges_inr"]
    mean_pred = rest["monthly_charges_inr"].mean()
    median_pred = rest["monthly_charges_inr"].median()
    plan_median = rest.groupby("plan_id")["monthly_charges_inr"].median()
    plan_pred = test["plan_id"].map(plan_median)
    rows = [
        ("global_mean", float((true - mean_pred).abs().mean())),
        ("global_median", float((true - median_pred).abs().mean())),
        ("plan_median", float((true - plan_pred).abs().mean())),
    ]
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).to_csv(path, index=False)
    return rows

if __name__ == "__main__":
    main() 