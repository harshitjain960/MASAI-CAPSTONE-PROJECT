import csv
import os

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000,
    },
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(val):
    try:
        return int(val), True
    except (ValueError, TypeError):
        return None, False

def safe_float(val):
    try:
        return float(val), True
    except (ValueError, TypeError):
        return None, False

def is_missing(val):
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s in ("NA", "null", "None")


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        val = record.get(field)
        
        # 1. Check required
        if rules.get("required"):
            if is_missing(val):
                violations.append((field, "required"))
                continue

        
        # 2. Check type
        expected_type = rules.get("type")
        typed_val = val
        if expected_type == "int":
            typed_val, ok = safe_int(val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            typed_val, ok = safe_float(val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "str":
            typed_val = str(val) if val is not None else ""

        # 3. Check min
        if "min" in rules:
            if typed_val < rules["min"]:
                violations.append((field, "min"))
                
        # 4. Check max
        if "max" in rules:
            if typed_val > rules["max"]:
                violations.append((field, "max"))
                
        # 5. Check allowed
        if "allowed" in rules:
            if typed_val not in rules["allowed"]:
                violations.append((field, "allowed"))
                
    return violations


def run_validation(records, stage_name):
    rule_counts = {}
    rows_with_violations = 0
    
    for rec in records:
        v_list = validate_record(rec)
        if v_list:
            rows_with_violations += 1
            for field, rule in v_list:
                key = (field, rule)
                rule_counts[key] = rule_counts.get(key, 0) + 1
                
    results = []
    for (field, rule), count in sorted(rule_counts.items()):
        results.append({
            "stage": stage_name,
            "field": field,
            "rule": rule,
            "violations": count
        })
    results.append({
        "stage": stage_name,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })
    return results


if __name__ == "__main__":
    import pandas as pd
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    raw_recs = raw_df.to_dict(orient="records")
    raw_res = run_validation(raw_recs, "raw")
    print("Raw stage validation complete.")
