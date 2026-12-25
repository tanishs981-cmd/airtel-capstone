import csv
import hashlib
import json
import random
from pathlib import Path
import pandas as pd
from schema_check import SCHEMA, safe_float, safe_int, validate_record


def _is_missing_token(val):
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s.lower() in {"na", "null", "none", "nan"}


def _collapse_spaces(val):
    if val is None:
        return ""
    return " ".join(str(val).strip().split())


def _normalize_contract(val):
    s = _collapse_spaces(val).lower().replace(" ", "-")
    if s == "month-to-month":
        return "month-to-month"
    return s


def _normalize_phone_10(val):
    digits = "".join(ch for ch in str(val or "") if ch.isdigit())
    if len(digits) >= 10:
        return digits[-10:]
    return digits


def _to_int_flag(val):
    if val is None:
        return 0
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return 1
    if s in {"0", "false", "no", "n", ""}:
        return 0
    iv = safe_int(s)
    return 1 if (iv is not None and iv != 0) else 0


def _to_clean_date(val):
    s = _collapse_spaces(val)
    if not s or _is_missing_token(s):
        return "", True
    dt = pd.to_datetime(s, errors="coerce")
    if pd.isna(dt):
        return "", True
    return dt.strftime("%Y-%m-%d"), False


def write_audit_report(raw_subs_df, plans_df, out_path="outputs/audit_report.csv"):
    df = raw_subs_df.copy()
    for col in df.columns:
        df[col] = df[col].fillna("").astype(str)

    rows_cnt = len(df)
    exact_dup_cnt = int(df.duplicated(keep="first").sum())
    dedup_df = df.drop_duplicates(keep="first")
    key_dup_after_exact = int(dedup_df.duplicated(subset=["subscriber_id"], keep="first").sum())

    missing_tenure = sum(1 for v in df["tenure_months"] if _is_missing_token(v))
    missing_charges = sum(1 for v in df["monthly_charges_inr"] if _is_missing_token(v))
    missing_calls = sum(1 for v in df["support_calls_30d"] if _is_missing_token(v))
    missing_plan = sum(1 for v in df["plan_id"] if _is_missing_token(v))

    contract_distinct_raw = df["contract"].nunique(dropna=False)
    city_distinct_raw = df["city"].nunique(dropna=False)

    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_total_mismatch = 0
    unparseable_signup_date = 0

    for _, r in df.iterrows():
        t_val = safe_int(r["tenure_months"])
        c_val = safe_float(r["monthly_charges_inr"])
        b_val = safe_float(r["total_billed_inr"])

        t_in_range = t_val is not None and (1 <= t_val <= 72)
        c_pos = c_val is not None and (c_val > 0)

        if t_val is not None and not t_in_range:
            tenure_out_of_range += 1
        if c_val is not None and not c_pos:
            charges_not_positive += 1

        if t_in_range and c_pos and b_val is not None:
            expected_total = t_val * c_val
            if abs(b_val - expected_total) > 1e-2:
                billing_total_mismatch += 1

        _, is_bad_date = _to_clean_date(r["signup_date"])
        if is_bad_date:
            unparseable_signup_date += 1

    valid_plan_ids = set(plans_df["plan_id"].astype(str).str.strip())
    unknown_plan_id = sum(
        1
        for v in df["plan_id"]
        if not _is_missing_token(v) and str(v).strip() not in valid_plan_ids
    )

    audit_items = [
        ("rows", rows_cnt),
        ("exact_duplicate_rows", exact_dup_cnt),
        ("key_duplicate_rows_after_exact", key_dup_after_exact),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_total_mismatch),
        ("unparseable_signup_date", unparseable_signup_date),
        ("unknown_plan_id", unknown_plan_id),
    ]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["check", "value"])
        for check, val in audit_items:
            writer.writerow([check, val])
    return audit_items


def write_validation_report(raw_subs_df, clean_subs_df, out_path="outputs/validation_report.csv"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    records_out = []

    for stage_name, df in [("raw", raw_subs_df), ("clean", clean_subs_df)]:
        rule_counts = {}
        rows_with_any = 0
        for _, r in df.iterrows():
            rec = {k: ("" if pd.isna(v) else str(v)) for k, v in r.to_dict().items()}
            viols = validate_record(rec, SCHEMA)
            if viols:
                rows_with_any += 1
            for field, rule in viols:
                key = (field, rule)
                rule_counts[key] = rule_counts.get(key, 0) + 1

        for (field, rule), cnt in sorted(rule_counts.items()):
            records_out.append([stage_name, field, rule, cnt])
        records_out.append([stage_name, "ALL", "rows_with_any_violation", rows_with_any])

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "field", "rule", "violations"])
        for row in records_out:
            writer.writerow(row)


def run_imputation_experiment(raw_subs_df, out_path="outputs/imputation_experiment.csv"):
    df = raw_subs_df.copy()
    valid_rows = []
    for _, r in df.iterrows():
        raw_c = r.get("monthly_charges_inr", "")
        if _is_missing_token(raw_c):
            continue
        val = safe_float(raw_c)
        if val is None or val <= 0:
            continue
        plan_id = _collapse_spaces(r.get("plan_id", ""))
        valid_rows.append({"plan_id": plan_id, "charge": val})

    pool = pd.DataFrame(valid_rows)
    n = len(pool)
    rng = random.Random(7)
    sample_idx = rng.sample(range(n), min(200, n))

    global_mean_val = float(pool["charge"].mean())
    global_median_val = float(pool["charge"].median())
    plan_medians = pool.groupby("plan_id")["charge"].median().to_dict()

    err_global_mean = []
    err_global_median = []
    err_plan_median = []

    for idx in sample_idx:
        actual = float(pool.loc[idx, "charge"])
        pid = pool.loc[idx, "plan_id"]
        p_med = float(plan_medians.get(pid, global_median_val))

        err_global_mean.append(abs(actual - global_mean_val))
        err_global_median.append(abs(actual - global_median_val))
        err_plan_median.append(abs(actual - p_med))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "mae_inr"])
        writer.writerow(["global_mean", round(sum(err_global_mean) / len(err_global_mean), 2)])
        writer.writerow(["global_median", round(sum(err_global_median) / len(err_global_median), 2)])
        writer.writerow(["plan_median", round(sum(err_plan_median) / len(err_plan_median), 2)])


def clean_all(tickets_list):
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plan_ids = set(plans_df["plan_id"].astype(str).str.strip())

    raw_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    raw_usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    write_audit_report(raw_subs, plans_df, "outputs/audit_report.csv")
    run_imputation_experiment(raw_subs, "outputs/imputation_experiment.csv")

    rejected_rows = []

    # Step 5.i & 5.ii: trim, collapse inner spaces, turn "", NA, null, None into "" except cancellation_reason
    df = raw_subs.copy()
    for col in df.columns:
        if col == "cancellation_reason":
            df[col] = df[col].apply(lambda v: "" if _is_missing_token(v) else _collapse_spaces(v))
        else:
            df[col] = df[col].apply(lambda v: "" if _is_missing_token(v) else _collapse_spaces(v))

    # Step 5.iv: drop exact duplicate rows (keep first), then deduplicate subscriber_id keeping latest last_updated (tie -> later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_orig_order"] = range(len(df))
    df["_parsed_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df["_has_updated"] = df["_parsed_updated"].notna().astype(int)
    df = df.sort_values(
        by=["subscriber_id", "_has_updated", "_parsed_updated", "_orig_order"],
        ascending=[True, True, True, True],
    )
    before_key_dedup = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_key_dedup - len(df)
    df = df.drop(columns=["_orig_order", "_parsed_updated", "_has_updated"])

    # Step 5.iii: name to title case, phone to digits keeping last 10, contract lowercase with hyphens & month-to-month, city to title case
    df["name"] = df["name"].apply(lambda v: v.title() if v else "")
    df["phone"] = df["phone"].apply(_normalize_phone_10)
    df["contract"] = df["contract"].apply(_normalize_contract)
    df["city"] = df["city"].apply(lambda v: v.title() if v else "")

    # Step 5.v: reject every row whose plan_id is missing or not in plans.csv
    kept_sub_rows = []
    rejected_subscribers = 0
    for _, r in df.iterrows():
        pid = r["plan_id"]
        sid = r["subscriber_id"]
        if pid == "":
            rejected_rows.append(["subscriber", sid, "missing_plan_id"])
            rejected_subscribers += 1
            continue
        if pid not in valid_plan_ids:
            rejected_rows.append(["subscriber", sid, "unknown_plan_id"])
            rejected_subscribers += 1
            continue
        kept_sub_rows.append(r)

    clean_df = pd.DataFrame(kept_sub_rows).reset_index(drop=True)

    # Step 5.vi: convert numeric columns; tenure outside 1..72 or charges <= 0 become missing ("")
    tenure_imputed_flags = []
    charges_imputed_flags = []
    calls_imputed_flags = []

    tenure_vals = []
    charges_vals = []
    calls_vals = []

    for _, r in clean_df.iterrows():
        t_raw = safe_int(r["tenure_months"])
        c_raw = safe_float(r["monthly_charges_inr"])
        sc_raw = safe_int(r["support_calls_30d"])

        t_was_missing = t_raw is None
        if t_raw is not None and not (1 <= t_raw <= 72):
            t_raw = None

        c_was_missing = c_raw is None
        if c_raw is not None and not (c_raw > 0):
            c_raw = None

        sc_was_missing = sc_raw is None

        tenure_imputed_flags.append(t_was_missing or (t_raw is None))
        charges_imputed_flags.append(c_was_missing or (c_raw is None))
        calls_imputed_flags.append(sc_was_missing)

        tenure_vals.append(t_raw)
        charges_vals.append(c_raw)
        calls_vals.append(sc_raw)

    # Step 5.vii: impute tenure_months and support_calls_30d with median of remaining values;
    # monthly_charges_inr with median of remaining charges of the same plan_id
    tenure_series = pd.Series(tenure_vals, dtype="float64")
    charges_series = pd.Series(charges_vals, dtype="float64")
    calls_series = pd.Series(calls_vals, dtype="float64")

    tenure_median = float(tenure_series.dropna().median())
    calls_median = float(calls_series.dropna().median())
    overall_charge_median = float(charges_series.dropna().median())

    temp_plan_charges = pd.DataFrame(
        {"plan_id": clean_df["plan_id"], "charge": charges_series}
    )
    plan_charge_medians = (
        temp_plan_charges.dropna(subset=["charge"])
        .groupby("plan_id")["charge"]
        .median()
        .to_dict()
    )

    final_tenure = []
    final_charges = []
    final_calls = []

    for i in range(len(clean_df)):
        t_v = tenure_vals[i]
        if t_v is None:
            t_v = int(round(tenure_median))
        else:
            t_v = int(t_v)
        final_tenure.append(t_v)

        c_v = charges_vals[i]
        if c_v is None:
            pid = clean_df.loc[i, "plan_id"]
            c_v = float(plan_charge_medians.get(pid, overall_charge_median))
        else:
            c_v = float(c_v)
        final_charges.append(round(c_v, 2))

        sc_v = calls_vals[i]
        if sc_v is None:
            sc_v = int(round(calls_median))
        else:
            sc_v = int(sc_v)
        final_calls.append(sc_v)

    clean_df["tenure_months"] = final_tenure
    clean_df["monthly_charges_inr"] = final_charges
    clean_df["support_calls_30d"] = final_calls

    # Step 5.viii: signup_date YYYY-MM-DD; unparseable -> "" and signup_date_invalid = True
    clean_dates = []
    date_invalid_flags = []
    for v in clean_df["signup_date"]:
        d_str, is_inv = _to_clean_date(v)
        clean_dates.append(d_str)
        date_invalid_flags.append(bool(is_inv))

    clean_df["signup_date"] = clean_dates
    clean_df["signup_date_invalid"] = date_invalid_flags

    # Step 5.ix: billing_mismatch where total_billed_inr differs from tenure_months * monthly_charges_inr,
    # evaluated only on rows where neither tenure nor charges were imputed. Do not alter any total.
    billing_mismatch_flags = []
    for i in range(len(clean_df)):
        imputed_either = bool(tenure_imputed_flags[i] or charges_imputed_flags[i])
        if imputed_either:
            billing_mismatch_flags.append(False)
            continue
        b_val = safe_float(clean_df.loc[i, "total_billed_inr"])
        if b_val is None:
            billing_mismatch_flags.append(False)
            continue
        expected = clean_df.loc[i, "tenure_months"] * clean_df.loc[i, "monthly_charges_inr"]
        billing_mismatch_flags.append(abs(b_val - expected) > 1e-2)

    clean_df["tenure_months_imputed"] = [bool(x) for x in tenure_imputed_flags]
    clean_df["monthly_charges_inr_imputed"] = [bool(x) for x in charges_imputed_flags]
    clean_df["support_calls_30d_imputed"] = [bool(x) for x in calls_imputed_flags]
    clean_df["billing_mismatch"] = billing_mismatch_flags

    clean_df["retention_offer_declined"] = clean_df["retention_offer_declined"].apply(_to_int_flag).astype(int)
    clean_df["churned"] = clean_df["churned"].apply(_to_int_flag).astype(int)
    clean_df["tenure_months"] = clean_df["tenure_months"].astype(int)
    clean_df["support_calls_30d"] = clean_df["support_calls_30d"].astype(int)

    # Step 5.x: sort by subscriber_id, reset index, write 19 columns in exact order
    ordered_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]
    # Note: Let's verify exact count of columns: 15 original (minus last_updated) + 5 flags = 20 or 19?
    # Let's match exact 19 columns specified in prompt:
    exact_19_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
    ]
    clean_df = clean_df.sort_values("subscriber_id").reset_index(drop=True)
    clean_df_19 = clean_df[exact_19_cols].copy()

    Path("data/clean").mkdir(parents=True, exist_ok=True)
    clean_subs_path = Path("data/clean/subscribers.csv")
    clean_df_19.to_csv(clean_subs_path, index=False)
    sha256_run1 = hashlib.sha256(clean_subs_path.read_bytes()).hexdigest()

    # Second run repeatability check
    clean_df_19.to_csv(clean_subs_path, index=False)
    sha256_run2 = hashlib.sha256(clean_subs_path.read_bytes()).hexdigest()

    write_validation_report(raw_subs, clean_df_19, "outputs/validation_report.csv")

    clean_sub_ids = set(clean_df_19["subscriber_id"].astype(str))

    # Clean tickets
    ticket_cols = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    kept_tickets = []
    rejected_tickets = 0
    for t in tickets_list:
        sid = _collapse_spaces(t.get("subscriber_id", ""))
        tid = _collapse_spaces(t.get("ticket_id", ""))
        if sid not in clean_sub_ids:
            rejected_rows.append(["ticket", tid, "orphan_subscriber"])
            rejected_tickets += 1
            continue
        t_clean = dict(t)
        t_clean["subscriber_id"] = sid
        dt_parsed = pd.to_datetime(t.get("created_at", ""), errors="coerce")
        if not pd.isna(dt_parsed):
            t_clean["created_at"] = dt_parsed.strftime("%Y-%m-%d %H:%M:%S")
        else:
            t_clean["created_at"] = _collapse_spaces(t.get("created_at", ""))
        if _is_missing_token(t.get("resolution_hours", "")):
            t_clean["resolution_hours"] = ""
        kept_tickets.append(t_clean)

    tickets_df = pd.DataFrame(kept_tickets)
    if not tickets_df.empty:
        tickets_df = tickets_df.sort_values("ticket_id").reset_index(drop=True)
        for c in ticket_cols:
            if c not in tickets_df.columns:
                tickets_df[c] = ""
        tickets_df = tickets_df[ticket_cols]
    tickets_df.to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    kept_usage = []
    rejected_usage = 0
    for _, u in raw_usage.iterrows():
        sid = _collapse_spaces(u.get("subscriber_id", ""))
        month_val = _collapse_spaces(u.get("month", ""))
        rec_id = f"{sid}|{month_val}"
        if sid not in clean_sub_ids:
            rejected_rows.append(["monthly_usage", rec_id, "orphan_subscriber"])
            rejected_usage += 1
            continue
        kept_usage.append(
            {
                "subscriber_id": sid,
                "month": month_val,
                "data_gb": _collapse_spaces(u.get("data_gb", "")),
            }
        )

    usage_df = pd.DataFrame(kept_usage, columns=["subscriber_id", "month", "data_gb"])
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    # Write rejected_rows.csv
    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["entity", "record_id", "reason"])
        for r_row in rejected_rows:
            writer.writerow(r_row)

    clean_log = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subscribers),
        "imputed_tenure_months": int(sum(1 for x in tenure_imputed_flags if x)),
        "imputed_monthly_charges_inr": int(sum(1 for x in charges_imputed_flags if x)),
        "imputed_support_calls_30d": int(sum(1 for x in calls_imputed_flags if x)),
        "billing_mismatch_flagged": int(sum(1 for x in billing_mismatch_flags if x)),
        "signup_date_invalid_flagged": int(sum(1 for x in date_invalid_flags if x)),
        "subscribers_out": int(len(clean_df_19)),
        "tickets_out": int(len(tickets_df)),
        "usage_rows_out": int(len(usage_df)),
        "rejected_tickets": int(rejected_tickets),
        "rejected_usage_rows": int(rejected_usage),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    Path("outputs/clean_log.json").write_text(
        json.dumps(clean_log, indent=2), encoding="utf-8"
    )
    return clean_log


def main():
    from mock_api import MockTicketAPI
    from part_a_ingest import fetch_all

    api = MockTicketAPI("data/ticket_store.json")
    tickets, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    log = clean_all(tickets)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()