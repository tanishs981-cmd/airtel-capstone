import csv
import sqlite3
from pathlib import Path
import pandas as pd


def get_connection(db_path="data/care.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _clean_str(val, default=""):
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if s.lower() in {"nan", "none", "null"}:
        return default
    return s


def _clean_float_or_none(val):
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    return float(s)


def _autopay_to_int(val):
    s = _clean_str(val).lower()
    if s in {"1", "yes", "true"}:
        return 1
    return 0


def build_database(db_path="data/care.db", schema_path="schema.sql"):
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()
    db_file.parent.mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)

    conn = get_connection(db_path)
    schema_sql = Path(schema_path).read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.execute("PRAGMA foreign_keys = ON;")

    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    subs_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    agents_df = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
    tickets_df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    usage_df = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)

    with conn:
        for _, r in plans_df.iterrows():
            conn.execute(
                """
                INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    _clean_str(r["plan_id"]),
                    _clean_str(r["plan_name"]),
                    _clean_str(r["line"]),
                    float(r["monthly_price_inr"]),
                    float(r["data_cap_gb"]),
                ),
            )

        for _, r in subs_df.iterrows():
            signup = _clean_str(r.get("signup_date", ""))
            signup_val = signup if signup else None
            conn.execute(
                """
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, country, plan_id, contract,
                    tenure_months, monthly_charges_inr, total_billed_inr,
                    support_calls_30d, autopay, signup_date, cancellation_reason,
                    retention_offer_declined, churned
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _clean_str(r["subscriber_id"]),
                    _clean_str(r["name"]),
                    _clean_str(r["phone"]),
                    _clean_str(r["city"]),
                    "India",
                    _clean_str(r["plan_id"]),
                    _clean_str(r["contract"]).lower(),
                    int(float(r["tenure_months"])),
                    float(r["monthly_charges_inr"]),
                    float(r["total_billed_inr"]),
                    int(float(r["support_calls_30d"])),
                    _autopay_to_int(r["autopay"]),
                    signup_val,
                    _clean_str(r.get("cancellation_reason", "")),
                    int(float(r.get("retention_offer_declined", 0) or 0)),
                    int(float(r.get("churned", 0) or 0)),
                ),
            )

        for _, r in agents_df.iterrows():
            conn.execute(
                """
                INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    _clean_str(r["agent_id"]),
                    _clean_str(r["agent_name"]),
                    _clean_str(r["city"]),
                    float(r["hours_before"]),
                    float(r["hours_after"]),
                ),
            )

        for _, r in tickets_df.iterrows():
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel,
                    priority, city, agent_id, resolution_hours, text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _clean_str(r["ticket_id"]),
                    _clean_str(r["subscriber_id"]),
                    _clean_str(r["created_at"]),
                    _clean_str(r["category"]),
                    _clean_str(r["channel"]),
                    _clean_str(r["priority"]),
                    _clean_str(r["city"]),
                    _clean_str(r["agent_id"]),
                    _clean_float_or_none(r.get("resolution_hours", "")),
                    _clean_str(r["text"]),
                ),
            )

        for _, r in usage_df.iterrows():
            conn.execute(
                """
                INSERT INTO monthly_usage (subscriber_id, month, data_gb)
                VALUES (?, ?, ?)
                """,
                (
                    _clean_str(r["subscriber_id"]),
                    _clean_str(r["month"]),
                    float(r["data_gb"]),
                ),
            )

    table_order = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts_rows = []
    for tbl in table_order:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts_rows.append([tbl, cnt])

    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "rows"])
        writer.writerows(counts_rows)

    # Task 2: Constraint tests (rolled back so counts remain unchanged)
    constraint_results = []
    valid_plan_id = conn.execute("SELECT plan_id FROM plans LIMIT 1").fetchone()[0]
    valid_agent_id = conn.execute("SELECT agent_id FROM agents LIMIT 1").fetchone()[0]
    existing_phone = conn.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]

    def run_failing_insert(test_name, sql, params):
        try:
            with conn:
                conn.execute(sql, params)
            constraint_results.append([test_name, False, "did not raise"])
        except sqlite3.IntegrityError as exc:
            constraint_results.append([test_name, True, str(exc)])

    # 1. fk_unknown_plan
    run_failing_insert(
        "fk_unknown_plan",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, country, plan_id, contract,
            tenure_months, monthly_charges_inr, total_billed_inr,
            support_calls_30d, autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "S99901", "Test User", "9000000001", "Delhi", "India", "P99",
            "month-to-month", 6, 500.0, 3000.0, 0, 1, "2025-01-01", "", 0, 0,
        ),
    )

    # 2. pk_duplicate (second subscriber S0001)
    run_failing_insert(
        "pk_duplicate",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, country, plan_id, contract,
            tenure_months, monthly_charges_inr, total_billed_inr,
            support_calls_30d, autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "S0001", "Dup Sub", "9000000002", "Delhi", "India", valid_plan_id,
            "month-to-month", 6, 500.0, 3000.0, 0, 1, "2025-01-01", "", 0, 0,
        ),
    )

    # 3. unique_phone
    run_failing_insert(
        "unique_phone",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, country, plan_id, contract,
            tenure_months, monthly_charges_inr, total_billed_inr,
            support_calls_30d, autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "S99902", "Phone Dup", existing_phone, "Delhi", "India", valid_plan_id,
            "month-to-month", 6, 500.0, 3000.0, 0, 1, "2025-01-01", "", 0, 0,
        ),
    )

    # 4. not_null_name
    run_failing_insert(
        "not_null_name",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, country, plan_id, contract,
            tenure_months, monthly_charges_inr, total_billed_inr,
            support_calls_30d, autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "S99903", None, "9000000003", "Delhi", "India", valid_plan_id,
            "month-to-month", 6, 500.0, 3000.0, 0, 1, "2025-01-01", "", 0, 0,
        ),
    )

    # 5. fk_unknown_subscriber (ticket for S9999)
    run_failing_insert(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "T999999", "S9999", "2025-01-02 10:00:00", "Billing", "App",
            "Low", "Delhi", valid_agent_id, 2.0, "Test unknown subscriber",
        ),
    )

    # 6. defaults test (insert without country or support_calls_30d, read back, then delete)
    with conn:
        conn.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, total_billed_inr,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S99999", "Default Check", "9000000099", "Delhi", valid_plan_id,
                "month-to-month", 5, 500.0, 2500.0, 1, "2025-01-01", "", 0, 0,
            ),
        )
    row_def = conn.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S99999'"
    ).fetchone()
    with conn:
        conn.execute("DELETE FROM subscribers WHERE subscriber_id = 'S99999'")

    constraint_results.append([
        "defaults",
        False,
        f"country={row_def[0]};support_calls_30d={row_def[1]}",
    ])

    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "raised", "message"])
        writer.writerows(constraint_results)

    conn.close()
    print("DB built successfully.")
    for r in counts_rows:
        print(f"  {r[0]}: {r[1]}")
    for c in constraint_results:
        print(f"  {c[0]} -> raised={c[1]} | {c[2]}")


if __name__ == "__main__":
    build_database()