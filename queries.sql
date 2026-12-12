-- q01_filter
SELECT s.subscriber_id, s.name, s.city, p.monthly_fee_inr AS monthly_charges_inr
FROM subscribers s
JOIN plans p ON s.plan_id = p.plan_id
WHERE s.city IN ('Delhi', 'Pune')
  AND p.monthly_fee_inr BETWEEN 600 AND 900
  AND s.name LIKE 'A%'
ORDER BY p.monthly_fee_inr DESC, s.subscriber_id ASC
LIMIT 10 OFFSET 5;

-- q02_plan_summary
SELECT p.plan_name,
       COUNT(s.subscriber_id) AS subscriber_count,
       ROUND(AVG(p.monthly_fee_inr), 2) AS avg_fee,
       SUM(p.monthly_fee_inr) AS total_revenue
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
HAVING subscriber_count > 0
ORDER BY subscriber_count DESC;

-- q03_plan_leftjoin
SELECT p.plan_name,
       COUNT(s.subscriber_id) AS subscriber_count,
       COALESCE(SUM(p.monthly_fee_inr), 0) AS total_revenue
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY subscriber_count DESC;

-- q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents a
LEFT JOIN tickets t ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL;

-- q05_set_operations
SELECT subscriber_id, name, city, 'High Usage' AS category
FROM subscribers
WHERE subscriber_id IN (SELECT DISTINCT subscriber_id FROM monthly_usage WHERE data_used_gb > 50)
UNION
SELECT subscriber_id, name, city, 'Ticket Raised' AS category
FROM subscribers
WHERE subscriber_id IN (SELECT DISTINCT subscriber_id FROM tickets);

-- q06_slow_billing_subscribers
SELECT s.subscriber_id, s.name, AVG(t.resolution_hours) AS avg_resolution_hours
FROM subscribers s
JOIN tickets t ON s.subscriber_id = t.subscriber_id
WHERE t.category = 'billing'
GROUP BY s.subscriber_id, s.name
HAVING AVG(t.resolution_hours) > (
    SELECT AVG(resolution_hours)
    FROM tickets
    WHERE category = 'billing'
);

-- q07_top_per_city
WITH RankedSubs AS (
    SELECT s.subscriber_id, s.name, s.city, p.monthly_fee_inr,
           ROW_NUMBER() OVER (PARTITION BY s.city ORDER BY p.monthly_fee_inr DESC, s.subscriber_id ASC) AS rank
    FROM subscribers s
    JOIN plans p ON s.plan_id = p.plan_id
)
SELECT subscriber_id, name, city, monthly_fee_inr
FROM RankedSubs
WHERE rank <= 3;

-- q08_usage_trend
SELECT u.subscriber_id, u.month, u.data_used_gb,
       LAG(u.data_used_gb) OVER (PARTITION BY u.subscriber_id ORDER BY u.month) AS prev_month_data,
       ROUND(u.data_used_gb - LAG(u.data_used_gb) OVER (PARTITION BY u.subscriber_id ORDER BY u.month), 2) AS data_diff
FROM monthly_usage u;

-- q09_features
SELECT s.subscriber_id, s.city, s.status, p.plan_name, p.monthly_fee_inr,
       COALESCE(u.avg_data, 0) AS avg_data_gb,
       COALESCE(u.total_overage, 0) AS total_overage_inr,
       COALESCE(t.ticket_count, 0) AS total_tickets,
       COALESCE(t.urgent_tickets, 0) AS urgent_tickets,
       COALESCE(t.avg_resolution, 0) AS avg_resolution_hours
FROM subscribers s
LEFT JOIN plans p ON s.plan_id = p.plan_id
LEFT JOIN (
    SELECT subscriber_id,
           AVG(data_used_gb) AS avg_data,
           SUM(overage_charges_inr) AS total_overage
    FROM monthly_usage
    GROUP BY subscriber_id
) u ON s.subscriber_id = u.subscriber_id
LEFT JOIN (
    SELECT subscriber_id,
           COUNT(ticket_id) AS ticket_count,
           SUM(CASE WHEN urgency = 'urgent' THEN 1 ELSE 0 END) AS urgent_tickets,
           AVG(resolution_hours) AS avg_resolution
    FROM tickets
    GROUP BY subscriber_id
) t ON s.subscriber_id = t.subscriber_id;
