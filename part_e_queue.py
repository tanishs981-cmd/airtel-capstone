import csv
import json
from pathlib import Path
import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    ext_df = pd.read_csv("outputs/extraction_results.csv")
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    scores_df = pd.read_csv("outputs/churn_scores.csv")
    feat_df = pd.read_csv("outputs/subscriber_features.csv")

    accepted = ext_df[ext_df["status"] == "accepted"].copy()
    accepted["ticket_id_str"] = accepted["ticket_id"].astype(str).str.strip()

    t_sub = tickets_df[["ticket_id", "subscriber_id", "created_at"]].copy()
    t_sub["ticket_id_str"] = t_sub["ticket_id"].astype(str).str.strip()
    t_sub["subscriber_id_str"] = t_sub["subscriber_id"].astype(str).str.strip()

    s_sub = scores_df[["subscriber_id", "churn_probability", "risk_band"]].copy()
    s_sub["subscriber_id_str"] = s_sub["subscriber_id"].astype(str).str.strip()

    merged = accepted.merge(
        t_sub[["ticket_id_str", "subscriber_id_str", "created_at"]],
        on="ticket_id_str",
        how="left",
    ).merge(
        s_sub[["subscriber_id_str", "churn_probability", "risk_band"]],
        on="subscriber_id_str",
        how="left",
    )

    merged["urg_rank"] = merged["urgency"].astype(str).str.lower().map(URGENCY_RANK).fillna(99)
    merged["band_rank"] = merged["risk_band"].astype(str).map(BAND_RANK).fillna(99)
    merged["created_at_str"] = merged["created_at"].fillna("").astype(str)

    # Queue 1: urgency only -> order by urgency, then created_at, then ticket_id
    urg_only = merged.sort_values(
        by=["urg_rank", "created_at_str", "ticket_id_str"],
        ascending=[True, True, True],
        kind="mergesort",
    ).head(25)

    # Queue 2: risk aware -> order by urgency, then risk_band, then created_at, then ticket_id
    risk_aware = merged.sort_values(
        by=["urg_rank", "band_rank", "created_at_str", "ticket_id_str"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).head(25)

    queue_rows = []
    for _, r in risk_aware.iterrows():
        queue_rows.append(
            {
                "ticket_id": r["ticket_id"],
                "subscriber_id": r["subscriber_id_str"],
                "urgency": r["urgency"],
                "issue_type": r["issue_type"],
                "risk_band": r["risk_band"],
                "churn_probability": r["churn_probability"],
            }
        )

    with open("outputs/priority_queue.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ticket_id",
                "subscriber_id",
                "urgency",
                "issue_type",
                "risk_band",
                "churn_probability",
            ],
        )
        writer.writeheader()
        writer.writerows(queue_rows)

    feat_df["sub_str"] = feat_df["subscriber_id"].astype(str).str.strip()
    churn_map = dict(zip(feat_df["sub_str"], feat_df["churned"].astype(float)))
    base_churn_rate = float(feat_df["churned"].astype(float).mean())

    urg_subs = sorted(set(urg_only["subscriber_id_str"].dropna()))
    urg_churn_rate = (
        float(sum(churn_map.get(s, 0.0) for s in urg_subs) / len(urg_subs)) if urg_subs else 0.0
    )

    risk_subs = sorted(set(risk_aware["subscriber_id_str"].dropna()))
    risk_churn_rate = (
        float(sum(churn_map.get(s, 0.0) for s in risk_subs) / len(risk_subs)) if risk_subs else 0.0
    )

    lift = float(risk_churn_rate / base_churn_rate) if base_churn_rate > 0 else 0.0
    low_band_cnt = int((urg_only["risk_band"] == "Low").sum())

    eval_obj = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(lift, 4),
        "urgency_only_low_band_tickets": low_band_cnt,
    }
    Path("outputs/queue_evaluation.json").write_text(
        json.dumps(eval_obj, indent=2), encoding="utf-8"
    )

    print("E5 completed.")
    print("Queue evaluation:", json.dumps(eval_obj))
    print("\nTop 5 priority queue rows:\n", pd.DataFrame(queue_rows).head(5).to_string(index=False))


if __name__ == "__main__":
    main()