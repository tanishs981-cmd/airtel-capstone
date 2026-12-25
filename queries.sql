-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id ASC;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id ASC;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id ASC;

-- name: q05_set_operations
WITH billing_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all_set AS (
    SELECT subscriber_id FROM billing_subs
    UNION ALL
    SELECT subscriber_id FROM router_subs
),
union_set AS (
    SELECT subscriber_id FROM billing_subs
    UNION
    SELECT subscriber_id FROM router_subs
),
intersect_set AS (
    SELECT subscriber_id FROM billing_subs
    INTERSECT
    SELECT subscriber_id FROM router_subs
),
billing_only_set AS (
    SELECT subscriber_id FROM billing_subs
    EXCEPT
    SELECT subscriber_id FROM router_subs
)
SELECT
    (SELECT COUNT(*) FROM union_all_set) AS n_union_all,
    (SELECT COUNT(*) FROM union_set) AS n_union,
    (SELECT COUNT(*) FROM intersect_set) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_set) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
    SELECT
        subscriber_id,
        ticket_id,
        resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
global_avg AS (
    SELECT AVG(resolution_hours) AS avg_hrs
    FROM closed_billing
),
sub_stats AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS raw_avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT
    s.subscriber_id,
    s.n_tickets,
    ROUND(s.raw_avg_hours, 2) AS avg_hours
FROM sub_stats s
CROSS JOIN global_avg g
WHERE s.raw_avg_hours > g.avg_hrs
ORDER BY s.raw_avg_hours DESC, s.subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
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
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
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
),
oct_rows AS (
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
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    usage_change_pct,
    usage_3m_avg_gb
FROM oct_rows
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH ticket_all_90d AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(resolution_hours) AS avg_res_hrs
    FROM tickets
    GROUP BY subscriber_id
),
ticket_high_prio AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_trend_cte AS (
    WITH u_ord AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
            ) AS prev_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS avg_3m
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        CASE
            WHEN prev_gb IS NOT NULL AND prev_gb != 0
                THEN ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2)
            ELSE NULL
        END AS usage_change_pct,
        ROUND(avg_3m, 2) AS usage_3m_avg_gb
    FROM u_ord
    WHERE month = '2026-10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    COALESCE(t90.tickets_90d, 0) AS tickets_90d,
    ROUND(t90.avg_res_hrs, 2) AS avg_resolution_hours,
    COALESCE(th.high_priority_tickets, 0) AS high_priority_tickets,
    ut.usage_change_pct,
    ut.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_all_90d t90
    ON s.subscriber_id = t90.subscriber_id
LEFT JOIN ticket_high_prio th
    ON s.subscriber_id = th.subscriber_id
LEFT JOIN usage_trend_cte ut
    ON s.subscriber_id = ut.subscriber_id
ORDER BY s.subscriber_id ASC;