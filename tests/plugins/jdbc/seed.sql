-- Seed for the local DuckDB source (tests/plugins/jdbc/smoke.py, the JDBC plugin README's example).
-- Runs on every first open of the source, so it replaces what is there.
CREATE OR REPLACE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR, region VARCHAR);
INSERT INTO customers VALUES
  (1, 'Acme', 'west'), (2, 'Globex', 'east'), (3, 'Initech', 'west'), (4, 'Umbrella', 'north'), (5, 'Hooli', 'west');

CREATE OR REPLACE TABLE orders (
  id INTEGER PRIMARY KEY,
  customer_id INTEGER,
  amount DECIMAL(10, 2),
  status VARCHAR,
  ordered_on DATE
);
INSERT INTO orders
SELECT i, 1 + (i % 5), CAST(10 + (i * 7) % 90 AS DECIMAL(10, 2)),
       CASE WHEN i % 4 = 0 THEN 'pending' ELSE 'shipped' END,
       DATE '2026-01-01' + CAST(i AS INTEGER)
FROM range(1, 121) AS r(i);
