import json

import numpy as np
import pandas as pd
from scipy import stats

OUT = "outputs/"
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    tickets = pd.read_csv("data/clean/tickets.csv", parse_dates=["created_at"])
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def task1_descriptives(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("n", len(hours)), ("mean", hours.mean()), ("median", hours.median()),
            ("std_sample", hours.std(ddof=1)), ("std_population", hours.std(ddof=0)),
            ("skew", hours.skew()), ("q1", q1), ("q3", q3)]
    pd.DataFrame(rows, columns=["metric", "value"]).round(2).to_csv(OUT + "descriptives.csv", index=False)
    z = (hours - hours.mean()) / hours.std(ddof=0)
    out = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in [1.0, 1.5, 3.0]]
    out.append(("zscore", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(out, columns=["method", "parameter", "count"]).to_csv(OUT + "outliers.csv", index=False)


def task2_sampling(df):
    hours = df["resolution_hours"]
    pop_share = df["city"].value_counts(normalize=True)

    def describe(method, sample):
        share = sample["city"].value_counts(normalize=True).reindex(pop_share.index).fillna(0)
        tvd = 0.5 * float((share - pop_share).abs().sum())
        error = abs(sample["resolution_hours"].mean() - hours.mean())
        return (method, len(sample), round(error, 2), round(tvd, 3))

    srs = df.sample(400, random_state=7)
    strat = df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7)
    conv = df.sort_values(["city", "ticket_id"]).head(400)
    pd.DataFrame([describe("srs", srs), describe("stratified", strat), describe("convenience", conv)],
                 columns=["method", "n", "mean_error", "city_tvd"]).to_csv(OUT + "sampling.csv", index=False)

    rng = np.random.default_rng(42)
    values = hours.to_numpy()
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    clt = {
        "empirical_sd_of_means": round(float(means.std(ddof=1)), 4),
        "theoretical_se": round(float(se), 4),
        "ratio": round(float(means.std(ddof=1) / se), 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(float(hours.skew()), 4),
    }
    with open(OUT + "clt.json", "w") as f:
        json.dump(clt, f, indent=2)


def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


def task3_tests(df):
    hours = df["resolution_hours"].to_numpy()
    rows = []
    n = len(hours)
    t1 = (hours.mean() - 24) / (hours.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "One-sample: mean resolution time equals 24 hours", t1, n - 1, p1))

    weekday = df.loc[df["created_at"].dt.dayofweek < 5, "resolution_hours"].to_numpy()
    weekend = df.loc[df["created_at"].dt.dayofweek >= 5, "resolution_hours"].to_numpy()
    n1, n2 = len(weekday), len(weekend)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    p2 = 2 * stats.t.sf(abs(t2), n1 + n2 - 2)
    rows.append(("T2", "Two-sample: weekday vs weekend mean resolution time", t2, n1 + n2 - 2, p2))

    agents = pd.read_csv("data/agents.csv")
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "Paired: agent hours before minus after training", t3, len(d) - 1, p3))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    grand = metro["resolution_hours"].mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    dfb, dfw = len(groups) - 1, len(metro) - len(groups)
    f = (ssb / dfb) / (ssw / dfw)
    p4 = stats.f.sf(f, dfb, dfw)
    rows.append(("T4", "One-way ANOVA: mean resolution time across four metro cities", f, dfb, p4))

    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table, correction=False)
    rows.append(("T5", "Chi-square: channel mix independent of city", chi2, dof, p5))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["decision"] = out["p_value"].map(decision)
    out["statistic"] = out["statistic"].round(4)
    out["p_value"] = out["p_value"].map(lambda p: float("%.6g" % p))
    out.to_csv(OUT + "hypothesis_tests.csv", index=False)


def task4_intervals(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"]
        n = len(x)
        half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, round(x.mean(), 2), round(x.mean() - half, 2), round(x.mean() + half, 2)))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
        OUT + "confidence_intervals.csv", index=False)

    base = df["resolution_hours"].to_numpy()
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = base - base.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > crit
        rows.append((true_mean, size, round(rejected / 2000, 4)))
    pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        OUT + "error_rates.csv", index=False)


def main():
    df = load_closed()
    task1_descriptives(df["resolution_hours"])
    task2_sampling(df)
    task3_tests(df)
    task4_intervals(df)


if __name__ == "__main__":
    main()
