"""SQL for ingestion and feature extraction, kept apart from the Python that runs it."""

TABLE_COLUMNS = {
    "customers": ("customer_id", "customer_state"),
    "sellers": ("seller_id", "seller_state"),
    "products": ("product_id", "category", "weight_g"),
    "orders": ("order_id", "customer_id", "approved_at", "promised_date"),
    "items": ("order_id", "item_id", "product_id", "seller_id", "price", "freight"),
    "payments": ("order_id", "sequence", "payment_type", "installments", "value"),
    "outcomes": ("order_id", "delivered_at", "available_at"),
}


def _insert(table: str, suffix: str = "") -> str:
    columns = TABLE_COLUMNS[table]
    names = ", ".join(columns)
    values = ", ".join(":" + name for name in columns)
    return f"INSERT INTO {table} ({names}) VALUES ({values}){suffix}"


# Reference rows are immutable: insert what is new, then compare what is there.
INSERT_DIMENSION = {
    table: _insert(table, f" ON CONFLICT ({TABLE_COLUMNS[table][0]}) DO NOTHING")
    for table in ("customers", "sellers", "products")
}
SELECT_DIMENSION = {
    table: f"SELECT {', '.join(TABLE_COLUMNS[table])} FROM {table} WHERE {TABLE_COLUMNS[table][0]} = ANY(:ids)"
    for table in ("customers", "sellers", "products")
}
INSERT_FACT = {table: _insert(table) for table in ("orders", "items", "payments", "outcomes")}

ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:batch_id))"

SELECT_RECEIPT = """
SELECT batch_id, payload_sha256, kind, available_at, ingested_at
FROM ingestion_receipts
WHERE batch_id = :batch_id
"""

INSERT_RECEIPT = """
INSERT INTO ingestion_receipts (batch_id, payload_sha256, kind, available_at)
VALUES (:batch_id, :sha, :kind, :available_at)
RETURNING batch_id, payload_sha256, kind, available_at, ingested_at
"""

COMMITTED_ORDERS = "SELECT order_id FROM orders WHERE order_id = ANY(:ids) ORDER BY order_id"

# First outcome (in batch order) that has no order or is delivered before approval.
OUTCOME_PROBLEMS = """
SELECT v.order_id, o.order_id IS NULL AS unknown
FROM unnest(CAST(:ids AS text[]), CAST(:delivered AS timestamptz[])) WITH ORDINALITY
         AS v(order_id, delivered_at, position)
LEFT JOIN orders o ON o.order_id = v.order_id
WHERE o.order_id IS NULL OR v.delivered_at < o.approved_at
ORDER BY v.position
LIMIT 1
"""

INSERT_QUARANTINE = """
INSERT INTO ingestion_quarantine (batch_id, payload, rejection_reason)
VALUES (:batch_id, CAST(:payload AS jsonb), :reason)
"""

FEATURES = """
WITH item_agg AS (
    SELECT
        i.order_id,
        COUNT(*)::int AS item_count,
        COUNT(DISTINCT i.seller_id)::int AS seller_count,
        -- numeric sums are exact, so parallel plans cannot change the result by adding in another order
        SUM(i.price::numeric)::float AS total_price,
        SUM(i.freight::numeric)::float AS total_freight,
        SUM(p.weight_g::numeric)::float AS total_weight_g,
        AVG(
            CASE
                WHEN s.seller_state <> c.customer_state
                THEN 1.0
                ELSE 0.0
            END
        )::float AS interstate_fraction
    FROM items i
    JOIN products p
        ON p.product_id = i.product_id
    JOIN sellers s
        ON s.seller_id = i.seller_id
    JOIN orders o
        ON o.order_id = i.order_id
    JOIN customers c
        ON c.customer_id = o.customer_id
    WHERE i.order_id IN :ids
    GROUP BY i.order_id
),
primary_item AS (
    SELECT DISTINCT ON (i.order_id)
        i.order_id,
        s.seller_state AS primary_seller_state,
        p.category AS primary_category
    FROM items i
    JOIN sellers s
        ON s.seller_id = i.seller_id
    JOIN products p
        ON p.product_id = i.product_id
    WHERE i.order_id IN :ids
    ORDER BY
        i.order_id,
        i.price DESC,
        i.item_id ASC
),
payment_agg AS (
    SELECT
        order_id,
        SUM(value::numeric)::float AS payment_total,
        MAX(installments)::int AS max_installments
    FROM payments
    WHERE order_id IN :ids
    GROUP BY order_id
),
primary_payment AS (
    SELECT DISTINCT ON (order_id)
        order_id,
        payment_type AS primary_payment_type
    FROM payments
    WHERE order_id IN :ids
    ORDER BY
        order_id,
        value DESC,
        sequence ASC
)
SELECT
    o.order_id,
    ia.item_count,
    ia.seller_count,
    ia.total_price,
    ia.total_freight,
    ia.total_weight_g,
    pa.payment_total,
    pa.max_installments,
    (
        o.promised_date
        - (
            o.approved_at
            AT TIME ZONE 'America/Sao_Paulo'
        )::date
    )::int AS promise_days,
    EXTRACT(
        HOUR FROM
        o.approved_at
        AT TIME ZONE 'America/Sao_Paulo'
    )::int AS approval_hour,
    (
        EXTRACT(
            ISODOW FROM
            o.approved_at
            AT TIME ZONE 'America/Sao_Paulo'
        )::int - 1
    ) AS approval_weekday,
    ia.interstate_fraction,
    c.customer_state,
    pi.primary_seller_state,
    pi.primary_category,
    pp.primary_payment_type,
    CASE
        WHEN (
            ou.delivered_at
            AT TIME ZONE 'America/Sao_Paulo'
        )::date > o.promised_date
        THEN 1
        ELSE 0
    END AS late_label
FROM orders o
JOIN customers c
    ON c.customer_id = o.customer_id
LEFT JOIN item_agg ia
    ON ia.order_id = o.order_id
LEFT JOIN primary_item pi
    ON pi.order_id = o.order_id
LEFT JOIN payment_agg pa
    ON pa.order_id = o.order_id
LEFT JOIN primary_payment pp
    ON pp.order_id = o.order_id
LEFT JOIN outcomes ou
    ON ou.order_id = o.order_id
    AND ou.available_at <= :cutoff
    AND :labeled
WHERE o.order_id IN :ids
  AND o.approved_at <= :cutoff
  AND (
      NOT :labeled
      OR ou.order_id IS NOT NULL
  )
"""
