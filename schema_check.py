import collections
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}
def safe_int(x):
    try:
        return int(x)
    except (ValueError, TypeError):
        return None


def safe_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None
    MISSING = {"", "NA", "null", "None"}

    

MISSING = {"", "NA", "null", "None"}
def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = str(record.get(field, "")).strip()
        if value in MISSING:
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        if rules["type"] == "int":
            num = safe_int(value)
        elif rules["type"] == "float":
            num = safe_float(value)
        else:
            num = value
        if num is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and num < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and num > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
def count_violations(rows):
    counts = collections.Counter()
    bad_rows = 0
    for record in rows:
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        counts.update(problems)
    return counts, bad_rows


def report_rows(stage, rows):
    counts, bad_rows = count_violations(rows)
    out = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    out.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return out