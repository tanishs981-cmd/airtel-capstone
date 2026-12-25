import json

CONTRACT = {
    "reasoning": "string (one sentence)",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["urgent", "normal", "low"],
    "refund_requested": "boolean",
    "amount_inr": "number or null (a boolean is not a number)",
}

ALLOWED_ISSUE_TYPES = set(CONTRACT["issue_type"])
ALLOWED_URGENCIES = set(CONTRACT["urgency"])
REQUIRED_KEYS = list(CONTRACT.keys())


def clean_for_prompt(text):
    if text is None:
        return ""
    return " ".join(str(text).replace("\r", " ").split())


def build_prompt(text, feedback=""):
    cleaned_text = clean_for_prompt(text)
    contract_json = json.dumps(CONTRACT, indent=2)
    parts = [
        "Write only valid JSON following this contract.",
        f"Contract:\n{contract_json}",
    ]
    if feedback:
        parts.append(feedback.strip())
    parts.append(f"MESSAGE: {cleaned_text}")
    return "\n".join(parts)


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("Response must be a raw JSON string.")
    stripped = raw.strip()
    if stripped.startswith("```"):
        raise ValueError("Code fences are not allowed; output raw JSON only.")
    try:
        obj = json.loads(stripped)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON must be an object.")
    return obj


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["Result is not a dict."]

    for key in REQUIRED_KEYS:
        if key not in result:
            problems.append(f"Missing required key: {key}")

    if "reasoning" in result:
        if not isinstance(result["reasoning"], str) or not result["reasoning"].strip():
            problems.append("reasoning must be a non-empty string")

    if "customer_name" in result:
        if result["customer_name"] is not None and not isinstance(result["customer_name"], str):
            problems.append("customer_name must be string or null")

    if "product" in result:
        if result["product"] is not None and not isinstance(result["product"], str):
            problems.append("product must be string or null")

    if "issue_type" in result:
        if not isinstance(result["issue_type"], str) or result["issue_type"] not in ALLOWED_ISSUE_TYPES:
            problems.append(f"issue_type outside allowed values: {result.get('issue_type')}")

    if "urgency" in result:
        if not isinstance(result["urgency"], str) or result["urgency"] not in ALLOWED_URGENCIES:
            problems.append(f"urgency outside allowed values: {result.get('urgency')}")

    if "refund_requested" in result:
        if not isinstance(result["refund_requested"], bool):
            problems.append("refund_requested must be boolean")

    if "amount_inr" in result:
        val = result["amount_inr"]
        is_num = isinstance(val, (int, float)) and not isinstance(val, bool)
        if val is not None and not is_num:
            problems.append("amount_inr must be number or null (not boolean)")

    return problems