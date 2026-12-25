import csv
import inspect
import json
from pathlib import Path
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
import mock_llm


def _call_mock_extract(prompt, ticket_id, attempt):
    fn = mock_llm.mock_extract
    sig = inspect.signature(fn)
    params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) >= 3:
        return fn(prompt, ticket_id, attempt)
    if len(params) == 2:
        return fn(prompt, ticket_id)
    return fn(prompt)


def extract(ticket_id, text, max_attempts):
    feedback = ""
    last_reason = None
    attempts_used = 0

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = build_prompt(text, feedback=feedback)
        raw_reply = _call_mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw_reply)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempts_used,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": attempts_used,
        "failure_reason": last_reason or "parse",
        "issue_type": "",
        "urgency": "",
    }


def _map_category_to_issue_type(cat):
    c = str(cat).strip().lower()
    if c == "billing":
        return "billing"
    if c in {"router", "roaming", "sim"}:
        return "technical"
    if c == "cancellation":
        return "cancellation"
    return "other"


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    tickets_df = pd.read_csv("data/clean/tickets.csv")
    sample_df = tickets_df.sort_values("ticket_id", ascending=True).head(300).copy()

    raw_texts = sample_df["text"].fillna("").astype(str).tolist()
    chars_before = sum(len(t) for t in raw_texts)
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2) if chars_before else 0.0

    Path("outputs/prompt_cleaning.json").write_text(
        json.dumps(
            {
                "chars_before": int(chars_before),
                "chars_after": int(chars_after),
                "reduction_pct": reduction_pct,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sample_rows = list(zip(sample_df["ticket_id"].tolist(), cleaned_texts))

    tradeoff_rows = []
    results_for_2 = None

    for max_att in [1, 2, 3]:
        # Track prompt chars by reconstructing prompts during a measured pass
        total_prompt_chars = 0
        total_calls = 0
        accepted_cnt = 0
        rejected_cnt = 0
        run_results = []

        for tid, ctext in sample_rows:
            fb = ""
            res_record = None
            for att in range(1, max_att + 1):
                p = build_prompt(ctext, feedback=fb)
                total_prompt_chars += len(p)
                total_calls += 1
                raw_reply = _call_mock_extract(p, tid, att)
                try:
                    parsed = parse(raw_reply)
                except ValueError as exc:
                    fb = f"Your previous response was invalid: {exc}"
                    last_r = "parse"
                    continue
                probs = check(parsed)
                if probs:
                    fb = f"Your previous response was invalid: {'; '.join(probs)}"
                    last_r = "validation"
                    continue
                res_record = {
                    "ticket_id": tid,
                    "status": "accepted",
                    "attempts": att,
                    "failure_reason": "",
                    "issue_type": parsed["issue_type"],
                    "urgency": parsed["urgency"],
                }
                break

            if res_record is None:
                res_record = {
                    "ticket_id": tid,
                    "status": "rejected",
                    "attempts": max_att,
                    "failure_reason": last_r,
                    "issue_type": "",
                    "urgency": "",
                }
                rejected_cnt += 1
            else:
                accepted_cnt += 1
            run_results.append(res_record)

        tradeoff_rows.append(
            {
                "max_attempts": max_att,
                "accepted": accepted_cnt,
                "rejected": rejected_cnt,
                "mean_attempts": round(total_calls / len(sample_rows), 4),
                "prompt_chars": int(total_prompt_chars),
            }
        )
        if max_att == 2:
            results_for_2 = run_results

    with open("outputs/extraction_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    with open("outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
        )
        writer.writeheader()
        writer.writerows(results_for_2)

    cat_map = dict(zip(sample_df["ticket_id"].tolist(), sample_df["category"].tolist()))
    accepted_rows = [r for r in results_for_2 if r["status"] == "accepted"]
    agreements = sum(
        1 for r in accepted_rows if r["issue_type"] == _map_category_to_issue_type(cat_map[r["ticket_id"]])
    )
    agreement_rate = round(agreements / len(accepted_rows), 4) if accepted_rows else 0.0

    Path("outputs/extraction_quality.json").write_text(
        json.dumps(
            {
                "accepted": len(accepted_rows),
                "issue_type_agreement": agreement_rate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("E1 completed.")
    print("Prompt cleaning:", Path("outputs/prompt_cleaning.json").read_text(encoding="utf-8"))
    print("Tradeoff:\n", pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("Quality:", Path("outputs/extraction_quality.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()