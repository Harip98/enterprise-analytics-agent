-- Synthetic dataset retail-2024-v1. Monetary values in USD.
-- Recognize refunds in original order period, not return processing period.
SELECT
  (SELECT SUM(quantity * unit_price - discount_amount) FROM order_items)
  - COALESCE((SELECT SUM(refund_amount) FROM returns), 0) AS net_revenue;

SELECT r.name,
       SUM(oi.quantity * oi.unit_price - oi.discount_amount
           - COALESCE(ret.refund_amount, 0)) AS net_revenue
FROM orders o
JOIN regions r ON r.id = o.region_id
JOIN order_items oi ON oi.order_id = o.id
LEFT JOIN returns ret ON ret.order_item_id = oi.id
GROUP BY r.name ORDER BY net_revenue DESC;

SELECT SUM(ret.quantity)::numeric / NULLIF((SELECT SUM(quantity) FROM order_items), 0)
       AS unit_return_rate FROM returns ret;
