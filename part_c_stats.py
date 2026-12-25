import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    # Load clean tickets and keep closed tickets (non-empty resolution_hours)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"])
    closed["created_at_dt"] = pd.to_datetime(closed["created_at"])

    vals = closed["resolution_hours"].to_numpy()
    n = len(vals)
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    # 1. outputs/descriptives.csv
    descriptives = pd.DataFrame(
        [
            {"metric": "n", "value": n},
            {"metric": "mean", "value": round(mean_val, 2)},
            {"metric": "median", "value": round(median_val, 2)},
            {"metric": "std_sample", "value": round(std_sample, 2)},
            {"metric": "std_population", "value": round(std_pop, 2)},
            {"metric": "skew", "value": round(skew_val, 2)},
            {"metric": "q1", "value": round(q1, 2)},
            {"metric": "q3", "value": round(q3, 2)},
        ]
    )
    descriptives.to_csv("outputs/descriptives.csv", index=False)

    # 1b. outputs/outliers.csv
    outlier_rows = []
    for k in [1.0, 1.5, 3.0]:
        upper = q3 + k * iqr
        cnt = int(np.sum(vals > upper))
        outlier_rows.append({"method": "IQR", "parameter": k, "count": cnt})

    z_scores = np.abs((vals - mean_val) / std_pop)
    z_cnt = int(np.sum(z_scores > 3))
    outlier_rows.append({"method": "z_score", "parameter": 3, "count": z_cnt})

    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling: outputs/sampling.csv
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def calc_tvd(sample_df):
        samp_shares = sample_df["city"].value_counts(normalize=True)
        all_cities = pop_city_shares.index.union(samp_shares.index)
        diffs = abs(
            samp_shares.reindex(all_cities, fill_value=0.0)
            - pop_city_shares.reindex(all_cities, fill_value=0.0)
        )
        return float(0.5 * diffs.sum())

    srs_df = closed.sample(n=400, random_state=7)
    strat_df = closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7
    )
    conv_df = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, s_df in [
        ("srs", srs_df),
        ("stratified", strat_df),
        ("convenience", conv_df),
    ]:
        s_mean = float(s_df["resolution_hours"].mean())
        sampling_rows.append(
            {
                "method": name,
                "n": len(s_df),
                "mean_error": round(abs(s_mean - mean_val), 2),
                "city_tvd": round(calc_tvd(s_df), 4),
            }
        )
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    # 2b. CLT: outputs/clt.json
    rng_clt = np.random.default_rng(42)
    sample_means = np.array(
        [rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)]
    )
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    Path("outputs/clt.json").write_text(json.dumps(clt_out, indent=2), encoding="utf-8")

    # 3. Hypothesis tests at alpha = 0.05 -> outputs/hypothesis_tests.csv
    alpha = 0.05
    ht_rows = []

    # T1: one-sample H0 mean = 24, two-sided
    t1_stat = (mean_val - 24.0) / (std_sample / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    ht_rows.append(
        {
            "test_id": "T1",
            "description": "One-sample t-test vs 24h",
            "statistic": round(float(t1_stat), 4),
            "df": t1_df,
            "p_value": t1_p,
            "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
        }
    )

    # T2: two-sample weekday vs weekend (Welch SE, df = n1 + n2 - 2)
    is_weekend = closed["created_at_dt"].dt.dayofweek >= 5
    wkday = closed.loc[~is_weekend, "resolution_hours"].to_numpy()
    wkend = closed.loc[is_weekend, "resolution_hours"].to_numpy()
    n1, n2 = len(wkday), len(wkend)
    s1_sq = np.var(wkday, ddof=1)
    s2_sq = np.var(wkend, ddof=1)
    t2_stat = (np.mean(wkday) - np.mean(wkend)) / np.sqrt(s1_sq / n1 + s2_sq / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    ht_rows.append(
        {
            "test_id": "T2",
            "description": "Two-sample weekday vs weekend",
            "statistic": round(float(t2_stat), 4),
            "df": t2_df,
            "p_value": t2_p,
            "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
        }
    )

    # T3: paired agents hours_before - hours_after
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    n_ag = len(diff)
    t3_stat = np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(n_ag))
    t3_df = n_ag - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    ht_rows.append(
        {
            "test_id": "T3",
            "description": "Paired t-test agents before vs after",
            "statistic": round(float(t3_stat), 4),
            "df": t3_df,
            "p_value": t3_p,
            "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
        }
    )

    # T4: one-way ANOVA across 4 metro cities
    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    groups = [
        closed.loc[closed["city"] == c, "resolution_hours"].to_numpy()
        for c in metro_cities
    ]
    f_stat, f_p = stats.f_oneway(*groups)
    t4_df = len(metro_cities) - 1
    ht_rows.append(
        {
            "test_id": "T4",
            "description": "One-way ANOVA across 4 metro cities",
            "statistic": round(float(f_stat), 4),
            "df": t4_df,
            "p_value": float(f_p),
            "decision": "reject_H0" if f_p < alpha else "fail_to_reject_H0",
        }
    )

    # T5: chi-square independence city vs channel (4 metro cities)
    metro_df = closed[closed["city"].isin(metro_cities)]
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, chi2_p, chi2_df, _ = stats.chi2_contingency(ct)
    ht_rows.append(
        {
            "test_id": "T5",
            "description": "Chi-square test city vs channel",
            "statistic": round(float(chi2_stat), 4),
            "df": int(chi2_df),
            "p_value": float(chi2_p),
            "decision": "reject_H0" if chi2_p < alpha else "fail_to_reject_H0",
        }
    )

    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence intervals: outputs/confidence_intervals.csv
    ci_rows = []
    for c in metro_cities:
        c_vals = closed.loc[closed["city"] == c, "resolution_hours"].to_numpy()
        nc = len(c_vals)
        mc = float(np.mean(c_vals))
        sc = float(np.std(c_vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=nc - 1))
        margin = t_crit * sc / np.sqrt(nc)
        ci_rows.append(
            {
                "city": c,
                "n": nc,
                "mean": round(mc, 2),
                "ci_low": round(mc - margin, 2),
                "ci_high": round(mc + margin, 2),
            }
        )
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # 4b. Error rates simulation: outputs/error_rates.csv
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        rng_sim = np.random.default_rng(11)
        pop_shifted = vals - mean_val + true_mean
        t_crit_sim = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejects = 0
        for _ in range(2000):
            draw = rng_sim.choice(pop_shifted, size=sample_size, replace=True)
            d_mean = float(np.mean(draw))
            d_std = float(np.std(draw, ddof=1))
            t_s = abs(d_mean - 24.0) / (d_std / np.sqrt(sample_size))
            if t_s > t_crit_sim:
                rejects += 1
        err_rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": round(rejects / 2000.0, 4),
            }
        )
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)

    print("Part C stats completed.")
    print(descriptives.to_string(index=False))
    print("\nCLT:", json.dumps(clt_out))
    print("\nHypothesis Tests:\n", pd.DataFrame(ht_rows).to_string(index=False))
    print("\nConfidence Intervals:\n", pd.DataFrame(ci_rows).to_string(index=False))
    print("\nError Rates:\n", pd.DataFrame(err_rows).to_string(index=False))


if __name__ == "__main__":
    main()