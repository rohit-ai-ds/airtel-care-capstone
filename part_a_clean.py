import pandas as pd

df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
MISSING = {"", "NA", "null", "None"}

def miss(col):
    return col.str.strip().isin(MISSING)
print(len(df))
print(df.duplicated().sum())
print(df.drop_duplicates().duplicated(subset="subscriber_id").sum())
print(miss(df["tenure_months"]).sum())
print(miss(df["monthly_charges_inr"]).sum())
print(miss(df["support_calls_30d"]).sum())
print(miss(df["plan_id"]).sum())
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