-- name: q01_filter
SELECT subscriber_id,name,city,monthly_charges_inr FROM subscribers
WHERE city IN ('Delhi','Pune') AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT p.plan_id, COUNT(s.subscriber_id) AS subscribers, ROUND(AVG(s.monthly_charges_inr),2) AS avg_charges_inr,
 ROUND(100.0*SUM(CASE WHEN s.churned=1 THEN 1 ELSE 0 END)/COUNT(s.subscriber_id),2) AS churn_rate_pct
FROM plans p INNER JOIN subscribers s ON p.plan_id=s.plan_id GROUP BY p.plan_id ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id,p.plan_name,COUNT(s.subscriber_id) AS subscribers
FROM plans p LEFT JOIN subscribers s ON p.plan_id=s.plan_id GROUP BY p.plan_id,p.plan_name ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id,a.agent_name FROM agents a LEFT JOIN tickets t ON a.agent_id=t.agent_id
WHERE t.ticket_id IS NULL ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (SELECT DISTINCT subscriber_id FROM tickets WHERE category='billing'),
router AS (SELECT DISTINCT subscriber_id FROM tickets WHERE category='router')
SELECT (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing UNION ALL SELECT subscriber_id FROM router)) AS n_union_all,
 (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing UNION SELECT subscriber_id FROM router)) AS n_union,
 (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing INTERSECT SELECT subscriber_id FROM router)) AS n_intersect,
 (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing EXCEPT SELECT subscriber_id FROM router)) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
 SELECT subscriber_id, COUNT(*) AS n_tickets, AVG(resolution_hours) AS avg_hours
 FROM tickets WHERE category='billing' AND resolution_hours IS NOT NULL GROUP BY subscriber_id
), above_overall AS (
 SELECT * FROM closed_billing WHERE avg_hours > (SELECT AVG(resolution_hours) FROM tickets WHERE category='billing' AND resolution_hours IS NOT NULL)
)
SELECT subscriber_id,n_tickets,ROUND(avg_hours,1) AS avg_hours FROM above_overall
ORDER BY avg_hours DESC,subscriber_id LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
 SELECT s.city,s.subscriber_id,s.monthly_charges_inr,
 ROW_NUMBER() OVER(PARTITION BY s.city ORDER BY s.monthly_charges_inr DESC,s.subscriber_id) AS row_num,
 RANK() OVER(PARTITION BY s.city ORDER BY s.monthly_charges_inr DESC) AS rnk,
 DENSE_RANK() OVER(PARTITION BY s.city ORDER BY s.monthly_charges_inr DESC) AS dense_rnk,
 AVG(s.monthly_charges_inr) OVER(PARTITION BY s.city) AS city_avg_charges_inr
 FROM subscribers s
)
SELECT city,subscriber_id,monthly_charges_inr,row_num,rnk,dense_rnk,ROUND(city_avg_charges_inr,2) AS city_avg_charges_inr
FROM ranked WHERE row_num<=3 ORDER BY city,row_num;

-- name: q08_usage_trend
WITH ordered AS (
 SELECT subscriber_id,month,data_gb,
 LAG(data_gb,1) OVER(PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
 AVG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS usage_3m
 FROM monthly_usage
), october AS (
 SELECT subscriber_id,data_gb AS usage_oct_gb,usage_sep_gb,usage_3m
 FROM ordered WHERE month='2026-10'
)
SELECT subscriber_id,ROUND(usage_oct_gb,1) AS usage_oct_gb,ROUND(usage_sep_gb,1) AS usage_sep_gb,
 ROUND(100.0*(usage_oct_gb-usage_sep_gb)/usage_sep_gb,2) AS usage_change_pct,
 ROUND(usage_3m,2) AS usage_3m_avg_gb FROM october ORDER BY subscriber_id;

-- name: q09_features
WITH ticket_agg AS (
 SELECT subscriber_id,COUNT(*) AS tickets_90d,ROUND(AVG(resolution_hours),2) AS avg_resolution_hours
 FROM tickets GROUP BY subscriber_id
), high_agg AS (
 SELECT subscriber_id,COUNT(*) AS high_priority_tickets FROM tickets WHERE priority='High' GROUP BY subscriber_id
), usage_ordered AS (
 SELECT subscriber_id,month,data_gb,LAG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
 AVG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS usage_3m
 FROM monthly_usage
), usage_oct AS (
 SELECT subscriber_id,ROUND(100.0*(data_gb-usage_sep_gb)/usage_sep_gb,2) AS usage_change_pct,
 ROUND(usage_3m,2) AS usage_3m_avg_gb FROM usage_ordered WHERE month='2026-10'
)
SELECT s.subscriber_id,p.line,s.contract,s.tenure_months,s.monthly_charges_inr,s.support_calls_30d,
 CASE WHEN s.autopay=1 THEN 1 ELSE 0 END AS autopay,t.tickets_90d,t.avg_resolution_hours,h.high_priority_tickets,
 u.usage_change_pct,u.usage_3m_avg_gb,s.cancellation_reason,s.retention_offer_declined,s.churned
FROM subscribers s INNER JOIN plans p ON s.plan_id=p.plan_id
LEFT JOIN ticket_agg t ON s.subscriber_id=t.subscriber_id
LEFT JOIN high_agg h ON s.subscriber_id=h.subscriber_id
LEFT JOIN usage_oct u ON s.subscriber_id=u.subscriber_id
ORDER BY s.subscriber_id;
