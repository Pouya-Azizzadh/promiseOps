
BEGIN;

CREATE TABLE IF NOT EXISTS customers (
    customer_id varchar(128) PRIMARY KEY,
    customer_state char(2) NOT NULL CHECK (customer_state ~ '^[A-Z]{2}$')
);
CREATE TABLE IF NOT EXISTS sellers (
    seller_id varchar(128) PRIMARY KEY,
    seller_state char(2) NOT NULL CHECK (seller_state ~ '^[A-Z]{2}$')
);
CREATE TABLE IF NOT EXISTS products (
    product_id varchar(128) PRIMARY KEY,
    category varchar(100) NOT NULL CHECK (length(category) > 0),
    weight_g double precision NOT NULL CHECK (weight_g BETWEEN 0 AND 1000000 AND weight_g <> 'NaN'::double precision)
);
CREATE TABLE IF NOT EXISTS orders (
    order_id varchar(128) PRIMARY KEY,
    customer_id varchar(128) NOT NULL REFERENCES customers(customer_id),
    approved_at timestamptz NOT NULL,
    promised_date date NOT NULL,
    CONSTRAINT promise_after_approval CHECK (promised_date >= (approved_at AT TIME ZONE 'America/Sao_Paulo')::date)
);
CREATE TABLE IF NOT EXISTS items (
    order_id varchar(128) NOT NULL REFERENCES orders(order_id),
    item_id integer NOT NULL CHECK (item_id >= 1),
    product_id varchar(128) NOT NULL REFERENCES products(product_id),
    seller_id varchar(128) NOT NULL REFERENCES sellers(seller_id),
    price double precision NOT NULL CHECK (price BETWEEN 0 AND 10000000 AND price <> 'NaN'::double precision),
    freight double precision NOT NULL CHECK (freight BETWEEN 0 AND 10000000 AND freight <> 'NaN'::double precision),
    PRIMARY KEY (order_id, item_id)
);
CREATE TABLE IF NOT EXISTS payments (
    order_id varchar(128) NOT NULL REFERENCES orders(order_id),
    sequence integer NOT NULL CHECK (sequence >= 1),
    payment_type varchar(40) NOT NULL CHECK (length(payment_type) > 0),
    installments integer NOT NULL CHECK (installments BETWEEN 0 AND 100),
    value double precision NOT NULL CHECK (value BETWEEN 0 AND 10000000 AND value <> 'NaN'::double precision),
    PRIMARY KEY (order_id, sequence)
);
CREATE TABLE IF NOT EXISTS outcomes (
    order_id varchar(128) PRIMARY KEY REFERENCES orders(order_id),
    delivered_at timestamptz NOT NULL,
    available_at timestamptz NOT NULL,
    CONSTRAINT outcome_available_after_delivery CHECK (available_at >= delivered_at)
);

-- A success receipt must be inserted in the SAME transaction as source rows.
CREATE TABLE IF NOT EXISTS ingestion_receipts (
    batch_id varchar(128) PRIMARY KEY,
    payload_sha256 char(64) NOT NULL CHECK (payload_sha256 ~ '^[0-9a-f]{64}$'),
    kind varchar(8) NOT NULL CHECK (kind IN ('orders','outcomes')),
    available_at timestamptz NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now()
);

-- Write rejected payloads in a SEPARATE transaction after rolling back source inserts.
-- Restrict database role access to this table: it can contain private source data.
CREATE TABLE IF NOT EXISTS ingestion_quarantine (
    quarantine_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id text,
    payload jsonb,
    rejection_reason text NOT NULL,
    rejected_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_orders_approved_at ON orders (approved_at);
CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_items_product_id ON items (product_id);
CREATE INDEX IF NOT EXISTS idx_items_seller_id ON items (seller_id);
CREATE INDEX IF NOT EXISTS idx_outcomes_available_at ON outcomes (available_at);
CREATE INDEX IF NOT EXISTS idx_receipts_available_at ON ingestion_receipts (available_at);
COMMIT;
