"""Small record validator used before and after cleaning subscriber data."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    """Return an integer, or None when conversion is not possible."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """Return a float, or None when conversion is not possible."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_record(record, schema=SCHEMA):
    """Return all (field, rule) problems found in one record."""
    problems = []
    missing_values = {"", "na", "null", "none"}

    for field, rules in schema.items():
        value = str(record.get(field, "")).strip()
        if value.lower() in missing_values:
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        data_type = rules.get("type")
        if data_type == "int":
            converted = safe_int(value)
        elif data_type == "float":
            converted = safe_float(value)
        else:
            converted = value

        if converted is None:
            problems.append((field, "type"))
            continue

        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))

    return problems
