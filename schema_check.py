import pandas as pd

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
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"na", "null", "none", "nan"}:
        return None
    try:
        num = float(s)
        if pd.isna(num) or not num.is_integer():
            return None
        return int(num)
    except (ValueError, TypeError):
        return None


def safe_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"na", "null", "none", "nan"}:
        return None
    try:
        num = float(s)
        if pd.isna(num):
            return None
        return float(num)
    except (ValueError, TypeError):
        return None


def _is_missing_raw(val):
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s.lower() in {"na", "null", "none", "nan"}


def validate_record(record, schema=SCHEMA):
    violations = []

    for field, rules in schema.items():
        raw_val = record.get(field) if isinstance(record, dict) else None
        is_req = rules.get("required", False)

        if _is_missing_raw(raw_val):
            if is_req:
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        parsed_val = None

        if expected_type == "str":
            parsed_val = str(raw_val).strip()
        elif expected_type == "int":
            parsed_val = safe_int(raw_val)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            parsed_val = safe_float(raw_val)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        else:
            parsed_val = raw_val

        if "min" in rules and parsed_val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed_val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed_val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations