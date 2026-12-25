"""
Note on rounding differences (e.g., S1861 in q08):
SQLite's ROUND() rounds half away from zero, whereas Python/pandas rounds
half to even (banker's rounding). On a value right at a half boundary
(such as -15.625), SQLite produces -15.63 while pandas produces -15.62,
which can differ by exactly 0.01.
"""

import csv
import sqlite3
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


def _values_match(a, b, tol=0.01):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return bool(abs(float(a) - float(b)) <= tol + 1e-9)
    return str(a).strip() == str(b).strip()


def _dfs_match(df_sql, df_other, tol=0.01):
    if len(df_sql) != len(df_other):
        return False
    if list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col].reset_index(drop=True)
        s2 = df_other[col].reset_index(drop=True)
        for v1, v2 in zip(s1, s2):
            if not _values_match(v1, v2, tol=tol):
                return False
    return True


def pandas_q02(plans_df, subs_df):
    m = plans_df.merge(subs_df, on="plan_id", how="inner")
    grp = (
        m.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id", ascending=True)
        .reset_index(drop=True)
    )
    grp["avg_charges_inr"] = grp["avg_charges_inr"].round(2)
    grp["churn_rate_pct"] = (100.0 * grp["churn_sum"] / grp["subscribers"]).round(2)
    return grp[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(plans_df, subs_df):
    m = plans_df.merge(subs_df, on="plan_id", how="left")
    grp = (
        m.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id", ascending=True)
        .reset_index(drop=True)
    )
    return grp[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(tickets_df):
    billing_set = set(tickets_df.loc[tickets_df["category"] == "billing", "subscriber_id"].dropna().unique())
    router_set = set(tickets_df.loc[tickets_df["category"] == "router", "subscriber_id"].dropna().unique())

    n_union_all = len(billing_set) + len(router_set)
    n_union = len(billing_set | router_set)
    n_intersect = len(billing_set & router_set)
    n_billing_only = len(billing_set - router_set)

    return pd.DataFrame(
        [
            {
                "n_union_all": n_union_all,
                "n_union": n_union,
                "n_intersect": n_intersect,
                "n_billing_only": n_billing_only,
            }
        ]
    )


def pandas_q07(subs_df):
    df = subs_df.copy()
    city_avg = df.groupby("city")["monthly_charges_inr"].transform("mean")
    df["city_avg_charges_inr"] = city_avg.round(2)
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1

    # Standard competition rank (RANK) and dense rank (DENSE_RANK) descending by monthly_charges_inr per city
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)

    top3 = df[df["row_num"] <= 3].sort_values(["city", "row_num"], ascending=[True, True]).reset_index(drop=True)
    return top3[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ]


def pandas_q08(usage_df):
    df = usage_df.sort_values(["subscriber_id", "month"], ascending=[True, True]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    oct_df = df[df["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = np.where(
        oct_df["usage_sep_gb"].notna() & (oct_df["usage_sep_gb"] != 0),
        100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"],
        np.nan,
    )
    oct_df["usage_change_pct"] = pd.Series(oct_df["usage_change_pct"], index=oct_df.index).round(2)
    oct_df["usage_3m_avg_gb"] = oct_df["usage_3m_avg_gb"].round(2)
    oct_df = oct_df.sort_values("subscriber_id", ascending=True).reset_index(drop=True)
    return oct_df[
        ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    ]


def duckdb_q07(subscribers):
    sql_q07_ddb = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city ASC, row_num ASC
    """
    return duckdb.sql(sql_q07_ddb).df()


def duckdb_q08(monthly_usage):
    sql_q08_ddb = """
    WITH monthly_ordered AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
            ) AS prev_month_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS rolling_3m_avg
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        prev_month_gb AS usage_sep_gb,
        CASE
            WHEN prev_month_gb IS NOT NULL AND prev_month_gb != 0
                THEN ROUND(100.0 * (data_gb - prev_month_gb) / prev_month_gb, 2)
            ELSE NULL
        END AS usage_change_pct,
        ROUND(rolling_3m_avg, 2) AS usage_3m_avg_gb
    FROM monthly_ordered
    WHERE month = '2026-10'
    ORDER BY subscriber_id ASC
    """
    return duckdb.sql(sql_q08_ddb).df()


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON;")

    plans_df = pd.read_sql_query("SELECT * FROM plans", con)
    subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets_df = pd.read_sql_query("SELECT * FROM tickets", con)
    monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    # Unpaged q01
    unpaged_q01 = pd.read_sql_query(
        """
        SELECT subscriber_id, name, city, monthly_charges_inr
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        """,
        con,
    )
    Path("outputs/q01_unpaged_rows.txt").write_text(f"{len(unpaged_q01)}\n", encoding="utf-8")

    # Load SQL outputs for q02, q03, q05, q07, q08
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    pd_q02 = pandas_q02(plans_df, subscribers)
    pd_q03 = pandas_q03(plans_df, subscribers)
    pd_q05 = pandas_q05(tickets_df)
    pd_q07 = pandas_q07(subscribers)
    pd_q08 = pandas_q08(monthly_usage)
    ddb_q07 = duckdb_q07(subscribers)

    recon_rows = [
        ["q02_plan_summary", "pandas", len(sql_q02), len(pd_q02), _dfs_match(sql_q02, pd_q02)],
        ["q03_plan_leftjoin", "pandas", len(sql_q03), len(pd_q03), _dfs_match(sql_q03, pd_q03)],
        ["q05_set_operations", "pandas", len(sql_q05), len(pd_q05), _dfs_match(sql_q05, pd_q05)],
        ["q07_top_per_city", "pandas", len(sql_q07), len(pd_q07), _dfs_match(sql_q07, pd_q07)],
        ["q07_top_per_city", "duckdb", len(sql_q07), len(ddb_q07), _dfs_match(sql_q07, ddb_q07)],
        ["q08_usage_trend", "pandas", len(sql_q08), len(pd_q08), _dfs_match(sql_q08, pd_q08)],
    ]

    with open("outputs/sql_pandas_reconciliation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "engine", "rows_sql", "rows_other", "match"])
        writer.writerows(recon_rows)

    # Engine timing comparison for q07 and q08 across sqlite, pandas, duckdb
    sql_q07_str = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
            RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
            DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
    FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
    """
    sql_q08_str = """
    WITH monthly_ordered AS (
        SELECT
            subscriber_id, month, data_gb,
            LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS prev_month_gb,
            AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_avg
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        prev_month_gb AS usage_sep_gb,
        CASE WHEN prev_month_gb IS NOT NULL AND prev_month_gb != 0 THEN ROUND(100.0 * (data_gb - prev_month_gb) / prev_month_gb, 2) ELSE NULL END AS usage_change_pct,
        ROUND(rolling_3m_avg, 2) AS usage_3m_avg_gb
    FROM monthly_ordered WHERE month = '2026-10' ORDER BY subscriber_id ASC
    """

    engine_rows = []
    for q_name, sql_txt, pd_fn, ddb_fn in [
        ("q07_top_per_city", sql_q07_str, lambda: pandas_q07(subscribers), lambda: duckdb_q07(subscribers)),
        ("q08_usage_trend", sql_q08_str, lambda: pandas_q08(monthly_usage), lambda: duckdb_q08(monthly_usage)),
    ]:
        t0 = time.perf_counter()
        pd.read_sql_query(sql_txt, con)
        engine_rows.append(["sqlite", q_name, round(time.perf_counter() - t0, 6)])

        t0 = time.perf_counter()
        pd_fn()
        engine_rows.append(["pandas", q_name, round(time.perf_counter() - t0, 6)])

        t0 = time.perf_counter()
        ddb_fn()
        engine_rows.append(["duckdb", q_name, round(time.perf_counter() - t0, 6)])

    with open("outputs/engine_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "query", "seconds"])
        writer.writerows(engine_rows)

    con.close()
    print("=== RECONCILIATION ===")
    for r in recon_rows:
        print(f"  {r[0]} ({r[1]}): sql={r[2]}, other={r[3]}, match={r[4]}")
    print("=== ENGINE COMPARISON ===")
    for e in engine_rows:
        print(f"  {e[0]} | {e[1]} | {e[2]}s")


if __name__ == "__main__":
    main()