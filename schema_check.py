import math
import os

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True,
                "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True,
                "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        if isinstance(value, bool):
            return None, False
        return int(str(value).strip()), True
    except (ValueError, TypeError, OverflowError):
        return None, False


def safe_float(value):
    try:
        number = float(value)
        return (number, True) if math.isfinite(number) else (None, False)
    except (ValueError, TypeError, OverflowError):
        return None, False


def is_missing(value):
    if value is None:
        return True
    return str(value).strip().casefold() in {"", "na", "null", "none", "nan"}


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        if rules.get("required") and is_missing(value):
            violations.append((field, "required"))
            continue

        expected = rules.get("type")
        typed = value
        if expected == "int":
            typed, valid = safe_int(value)
            if not valid:
                violations.append((field, "type"))
                continue
        elif expected == "float":
            typed, valid = safe_float(value)
            if not valid:
                violations.append((field, "type"))
                continue
        elif expected == "str":
            typed = str(value).strip() if value is not None else ""

        if "min" in rules and typed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and typed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules:
            allowed = rules["allowed"]
            candidate = typed.casefold() if isinstance(typed, str) else typed
            normalized = [item.casefold() if isinstance(item, str) else item for item in allowed]
            if candidate not in normalized:
                violations.append((field, "allowed"))
    return violations


def run_validation(records, stage_name):
    rule_counts = {}
    rows_with_violations = 0
    for record in records:
        violations = validate_record(record)
        if violations:
            rows_with_violations += 1
            for field, rule in violations:
                rule_counts[(field, rule)] = rule_counts.get((field, rule), 0) + 1

    results = [
        {"stage": stage_name, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(rule_counts.items())
    ]
    results.append({
        "stage": stage_name,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations,
    })
    return results


if __name__ == "__main__":
    import pandas as pd

    os.makedirs("outputs", exist_ok=True)
    source = "data/raw_subscribers.csv"
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Subscriber validation input not found: {source}")
    raw = pd.read_csv(source, dtype=str, keep_default_na=False)
    pd.DataFrame(run_validation(raw.to_dict(orient="records"), "raw")).to_csv(
        "outputs/schema_validation.csv", index=False
    )
    print("Raw stage validation complete.")
