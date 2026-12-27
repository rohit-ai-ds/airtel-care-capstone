import json

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def build_table():
    results = pd.read_csv("outputs/extraction_results.csv")
    accepted = results[results["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    table = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    return table


def churn_rate(queue, churned_by_subscriber):
    subscribers = set(queue["subscriber_id"])
    return len(subscribers), sum(churned_by_subscriber[s] for s in subscribers) / len(subscribers)


def main():
    table = build_table()
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = dict(zip(features["subscriber_id"], features["churned"]))
    records = table.to_dict("records")
    urgency_only = sorted(records, key=lambda r: (URGENCY_ORDER[r["urgency"]], r["created_at"], r["ticket_id"]))[:25]
    risk_aware = sorted(records, key=lambda r: (URGENCY_ORDER[r["urgency"]], BAND_ORDER[r["risk_band"]],
                                                r["created_at"], r["ticket_id"]))[:25]
    pd.DataFrame(risk_aware)[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                              "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)
    base = features["churned"].mean()
    n_urgent, rate_urgent = churn_rate(pd.DataFrame(urgency_only), churned)
    n_risk, rate_risk = churn_rate(pd.DataFrame(risk_aware), churned)
    evaluation = {
        "base_churn_rate": round(float(base), 4),
        "urgency_only_distinct_subscribers": n_urgent,
        "urgency_only_churn_rate": round(rate_urgent, 4),
        "risk_aware_distinct_subscribers": n_risk,
        "risk_aware_churn_rate": round(rate_risk, 4),
        "risk_aware_lift": round(rate_risk / base, 2),
        "urgency_only_low_band_tickets": sum(r["risk_band"] == "Low" for r in urgency_only),
    }
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)


if __name__ == "__main__":
    main()
