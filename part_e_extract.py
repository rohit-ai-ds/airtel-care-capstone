import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompt_chars = 0
    reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = "Your previous response was invalid: it was not a single valid JSON object."
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def run_sample(sample, max_attempts):
    outcomes = []
    for row in sample.itertuples():
        outcome = extract(row.ticket_id, clean_for_prompt(row.text), max_attempts)
        outcome["ticket_id"] = row.ticket_id
        outcome["category"] = row.category
        outcomes.append(outcome)
    return outcomes


def main():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    rows = []
    for max_attempts in [1, 2, 3]:
        outcomes = run_sample(tickets, max_attempts)
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        calls = sum(o["attempts"] for o in outcomes)
        rows.append((max_attempts, accepted, len(outcomes) - accepted, round(calls / len(outcomes), 4),
                     sum(o["prompt_chars"] for o in outcomes)))
        if max_attempts == 2:
            second = outcomes
    pd.DataFrame(rows, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)

    results = []
    for o in second:
        accepted = o["status"] == "accepted"
        results.append((o["ticket_id"], o["status"], o["attempts"], o["failure_reason"],
                        o["result"]["issue_type"] if accepted else "",
                        o["result"]["urgency"] if accepted else ""))
    pd.DataFrame(results, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type",
                                   "urgency"]).to_csv("outputs/extraction_results.csv", index=False)

    before = int(tickets["text"].str.len().sum())
    after = int(tickets["text"].map(lambda t: len(clean_for_prompt(t))).sum())
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    good = [o for o in second if o["status"] == "accepted"]
    agree = sum(o["result"]["issue_type"] == CATEGORY_TO_ISSUE[o["category"]] for o in good) / len(good)
    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({"accepted": len(good), "issue_type_agreement": round(agree, 4)}, f, indent=2)


if __name__ == "__main__":
    main()
