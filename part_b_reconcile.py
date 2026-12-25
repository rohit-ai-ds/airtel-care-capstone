# Why the comparison uses a tolerance of 0.01 + 1e-9 and not a bare 0.01: SQLite's ROUND() rounds a
# half away from zero while pandas rounds it to the even digit, so the two engines can differ by exactly
# 0.01 on an exact half (q08, S1861: SQLite -15.63 vs pandas -15.62). In floating point the difference
# abs(-15.63 - -15.62) is 0.010000000000001563, which a literal "<= 0.01" test rejects.
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9
TABLES = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]


def load_tables():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con, {t: pd.read_sql_query("SELECT * FROM " + t, con) for t in TABLES}


def same(df_sql, df_other):
    if df_sql.shape != df_other.shape:
        return False
    for col in df_sql.columns:
        a = df_sql[col].reset_index(drop=True)
        b = df_other[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a):
            if not np.allclose(a.to_numpy(float), b.to_numpy(float), atol=TOL, rtol=0, equal_nan=True):
                return False
        elif not (a.astype(str) == b.astype(str)).all():
            return False
    return True


def pandas_q02(t):
    g = t["subscribers"].groupby("plan_id")
    out = pd.DataFrame({
        "subscribers": g["subscriber_id"].count(),
        "avg_charges_inr": g["monthly_charges_inr"].mean(),
        "churned": g["churned"].sum(),
    }).reset_index()
    out["churn_rate_pct"] = 100.0 * out["churned"] / out["subscribers"]
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pandas_q03(t):
    counts = t["subscribers"].groupby("plan_id")["subscriber_id"].count().rename("subscribers")
    out = t["plans"].merge(counts, on="plan_id", how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out[["plan_id", "plan_name", "subscribers"]].sort_values("plan_id")


def pandas_q05(t):
    tk = t["tickets"]
    billing = set(tk.loc[tk["category"] == "billing", "subscriber_id"])
    router = set(tk.loc[tk["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(t):
    s = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]].copy()
    s = s.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    g = s.groupby("city")
    s["row_num"] = g.cumcount() + 1
    s["rnk"] = g["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = g["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = g["monthly_charges_inr"].transform("mean").round(2)
    return s[s["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(t):
    u = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev_gb"] = g.shift(1)
    u["avg_3m"] = g.transform(lambda x: x.rolling(3, min_periods=1).mean())
    oct_rows = u[u["month"] == "2026-10"].copy()
    oct_rows["usage_change_pct"] = (100.0 * (oct_rows["data_gb"] - oct_rows["prev_gb"]) / oct_rows["prev_gb"]).round(2)
    oct_rows["usage_3m_avg_gb"] = oct_rows["avg_3m"].round(2)
    out = oct_rows.rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"})
    return out[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


Q07_DUCK = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT * FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
"""

Q08_DUCK = """
WITH trend AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
    FROM monthly_usage
)
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM trend WHERE month = '2026-10' ORDER BY subscriber_id
"""


def duckdb_run(sql, t):
    d = duckdb.connect()
    for name, frame in t.items():
        d.register(name, frame)
    return d.sql(sql).df()


def timed(func, *args):
    start = time.perf_counter()
    result = func(*args)
    return result, time.perf_counter() - start


def main():
    con, t = load_tables()
    sql = {q: pd.read_csv("outputs/sql_%s.csv" % q) for q in
           ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations", "q07_top_per_city", "q08_usage_trend"]}
    checks = [
        ("q02", "pandas", "q02_plan_summary", pandas_q02(t)),
        ("q03", "pandas", "q03_plan_leftjoin", pandas_q03(t)),
        ("q05", "pandas", "q05_set_operations", pandas_q05(t)),
        ("q07", "pandas", "q07_top_per_city", pandas_q07(t)),
        ("q08", "pandas", "q08_usage_trend", pandas_q08(t)),
        ("q07", "duckdb", "q07_top_per_city", duckdb_run(Q07_DUCK, t)),
    ]
    rows = []
    for query, engine, name, other in checks:
        rows.append((query, engine, len(sql[name]), len(other), same(sql[name], other)))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    q01 = open("queries.sql", encoding="utf-8").read().split("-- name: q01_filter")[1].split("-- name: q02")[0]
    unpaged = q01.split("LIMIT")[0]
    n = len(pd.read_sql_query(unpaged.strip().rstrip(";"), con))
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write(str(n) + "\n")

    q07_sqlite = open("queries.sql", encoding="utf-8").read().split("-- name: q07_top_per_city")[1].split("-- name: q08")[0]
    q08_sqlite = open("queries.sql", encoding="utf-8").read().split("-- name: q08_usage_trend")[1].split("-- name: q09")[0]
    timing = []
    for engine, query, func, args in [
        ("sqlite", "q07", lambda: pd.read_sql_query(q07_sqlite.strip().rstrip(";"), con), ()),
        ("sqlite", "q08", lambda: pd.read_sql_query(q08_sqlite.strip().rstrip(";"), con), ()),
        ("pandas", "q07", pandas_q07, (t,)),
        ("pandas", "q08", pandas_q08, (t,)),
        ("duckdb", "q07", duckdb_run, (Q07_DUCK, t)),
        ("duckdb", "q08", duckdb_run, (Q08_DUCK, t)),
    ]:
        _, seconds = timed(func, *args)
        timing.append((engine, query, round(seconds, 4)))
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()


if __name__ == "__main__":
    main()
