import os
import time 
import json 
import requests 
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    rows = []
    page = 1
    stats = {"calls": 0, "rate_limited_429": 0, "timeouts": 0,"pages_with_data": 0,
"simulated_wait_seconds": 0}
    failures = 0
    while True:
        stats["calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            failures += 1
            stats["timeouts"] += 1
            if failures >= 5:
                raise
            wait = 2 ** (failures - 1)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue
        failures = 0                  
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 1))
            stats["rate_limited_429"] += 1
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue
        if resp.status_code !=200:
            raise RuntimeError("status " + str(resp.status_code))
        data = resp.json()
        if not data:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
    stats["raw_rows_fetched"] = len(rows)
    seen = set()
    unique_rows = []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique_rows.append(row)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)
    


    return unique_rows, stats   

if __name__ == "__main__":
    api = MockTicketAPI()
    rows, stats = fetch_all(api, sleep=lambda s: None)

    bad = MockTicketAPI()
    os.environ["CARE_API_TOKEN"] = "wrong-key"
    try:
        fetch_all(bad, sleep=lambda s: None)
        auth_status = None
    except RuntimeError as e:
        auth_status = int(str(e).split()[-1])
    os.environ["CARE_API_TOKEN"] = "demo-key"

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": bad.calls > 1,
    }
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)
