import json
import os
import time
from pathlib import Path
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    seen_ids = set()
    duplicates_removed = 0
    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0
    auth_failure_status = None
    auth_failure_retried = False

    page = 1
    consecutive_failures = 0

    while True:
        try:
            api_calls += 1
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            timeouts += 1
            consecutive_failures += 1
            if consecutive_failures > 5:
                raise RuntimeError(f"Exceeded max retries on page {page} after timeout")
            wait_sec = 2 ** (consecutive_failures - 1)
            simulated_wait_seconds += wait_sec
            sleep(wait_sec)
            continue

        status = resp.status_code

        if status in (400, 401):
            if status == 401 and auth_failure_status is None:
                auth_failure_status = 401
                auth_failure_retried = False
            raise RuntimeError(f"HTTP {status} error on page {page}")

        if status == 429:
            rate_limited_429 += 1
            consecutive_failures += 1
            if consecutive_failures > 5:
                raise RuntimeError(f"Exceeded max retries on page {page} after 429")
            retry_after_raw = resp.headers.get("Retry-After")
            if retry_after_raw is not None:
                wait_sec = int(float(retry_after_raw))
            else:
                wait_sec = 2 ** (consecutive_failures - 1)
            simulated_wait_seconds += wait_sec
            sleep(wait_sec)
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP {status} on page {page}")

        consecutive_failures = 0
        payload = resp.json()

        if not payload:
            break

        pages_with_data += 1
        for item in payload:
            rows.append(item)
            tid = item.get("ticket_id")
            if tid in seen_ids:
                duplicates_removed += 1
            else:
                seen_ids.add(tid)

        page += 1

    unique_tickets = []
    seen_unique = set()
    for item in rows:
        tid = item.get("ticket_id")
        if tid not in seen_unique:
            seen_unique.add(tid)
            unique_tickets.append(item)

    stats = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique_tickets),
        "duplicates_removed": duplicates_removed,
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }
    return unique_tickets, stats


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    api = MockTicketAPI("data/ticket_store.json")
    tickets, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    probe_api = MockTicketAPI("data/ticket_store.json")
    probe_resp = probe_api.get(page=1, per_page=50, headers={})
    stats["auth_failure_status"] = probe_resp.status_code
    stats["auth_failure_retried"] = False

    Path("outputs/ingest_report.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    print("Fetched unique tickets count:", len(tickets))


if __name__ == "__main__":
    main()