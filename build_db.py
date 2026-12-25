import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
SUB_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
               "cancellation_reason", "retention_offer_declined", "churned"]


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_tables():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = connect()
    with open("schema.sql") as f:
        con.executescript(f.read())
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    subs = subs[SUB_COLUMNS]
    plans.to_sql("plans", con, if_exists="append", index=False)
    agents.to_sql("agents", con, if_exists="append", index=False)
    subs.to_sql("subscribers", con, if_exists="append", index=False)
    tickets.to_sql("tickets", con, if_exists="append", index=False)
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()
    return con


def write_counts(con):
    rows = []
    for table in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        n = con.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
        rows.append((table, n))
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

BASE_SUB = {"subscriber_id": "S9001", "name": "Test User", "phone": "9000000001", "city": "Delhi",
            "plan_id": "P01", "contract": "month-to-month", "tenure_months": 12,
            "monthly_charges_inr": 299.0, "support_calls_30d": 0, "autopay": 1,
            "signup_date": "2026-01-01", "cancellation_reason": None,
            "retention_offer_declined": 0, "churned": 0}


def insert_subscriber(con, **changes):
    row = dict(BASE_SUB)
    row.update(changes)
    columns = ", ".join(row)
    marks = ", ".join("?" * len(row))
    con.execute("INSERT INTO subscribers (" + columns + ") VALUES (" + marks + ")", list(row.values()))


def attempt(con, test, action):
    try:
        action()
        result = (test, False, "no error")
    except sqlite3.IntegrityError as e:
        result = (test, True, str(e))
    con.rollback()
    return result


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    results = [
        attempt(con, "fk_unknown_plan", lambda: insert_subscriber(con, plan_id="P99")),
        attempt(con, "pk_duplicate", lambda: insert_subscriber(con, subscriber_id="S0001")),
        attempt(con, "unique_phone", lambda: insert_subscriber(con, phone=existing_phone)),
        attempt(con, "not_null_name", lambda: insert_subscriber(con, name=None)),
        attempt(con, "fk_unknown_subscriber", lambda: con.execute(
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
            "agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', '2026-01-01 10:00:00', 'billing', "
            "'call', 'High', 'Delhi', 'A01', 5.0, 'test')")),
    ]
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, autopay, retention_offer_declined, churned) "
        "VALUES ('S9002', 'Default Test', '9000000002', 'Delhi', 'P01', 'month-to-month', 12, 299.0, 1, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9002'").fetchone()
    con.rollback()
    results.append(("defaults", False, "country=" + country + ";support_calls_30d=" + str(calls)))
    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)

def main():
    con = load_tables()
    write_counts(con)
    run_constraint_tests(con)
    con.close()


if __name__ == "__main__":
    main()