# PromiseOps — Data Quality and Preprocessing Report

## 1. Data source

- Dataset: Olist Brazilian E-Commerce Public Dataset.
- License: CC BY-NC-SA 4.0.
- Source and preparation details: `docs/DATA_NOTICE.md`.
- Dataset used: course-prepared real-data feed.
- Imported records: 96,393 orders and 96,393 outcomes.
- Successfully imported batches: 42.
- Environment: local PostgreSQL database.

## 2. Data preparation performed upstream

According to `docs/DATA_NOTICE.md`, the course dataset preparation included:

- Selecting completed and delivered orders with valid dates and complete relational records.
- Excluding records with invalid chronology or missing relationships.
- Replacing missing product weights with zero.
- Replacing missing product categories with `unknown`.
- Normalizing timestamps assuming Sao Paulo local time.
- Excluding outcome-related and future information from order-feature releases to prevent data leakage.
- Publishing chronological two-week batches and separately publishing outcomes with an artificial seven-day reporting delay.

These operations were performed during upstream dataset preparation. They are not claimed as transformations newly implemented by the PromiseOps ingestion code.

## 3. Referential integrity checks

SQL checks were executed against the imported PostgreSQL data.

| Check | Invalid records |
|---|---:|
| Orders without customers | 0 |
| Items without orders | 0 |
| Items without products | 0 |
| Items without sellers | 0 |
| Payments without orders | 0 |
| Outcomes without orders | 0 |
| Orders without items | 0 |
| Orders without payments | 0 |

Result: No broken relationships were detected in the checked relationships.

## 4. Missing and invalid values

| Check | Records |
|---|---:|
| Missing customer state | 0 |
| Missing seller state | 0 |
| Missing or unknown product category | 584 |
| Missing or zero product weight | 6 |
| Invalid item price or freight | 0 |
| Invalid payment value or installments | 0 |

### Missing product categories

584 product records have a missing, blank or `unknown` category.

The upstream preparation policy substitutes `unknown` for missing categories.

This preserves the product record while making the missing category explicit.

### Missing or zero product weights

6 product records have a missing or nonpositive weight.

The upstream preparation policy substitutes zero for missing weights.

The database-level check does not establish how many of these values were originally missing versus originally zero.

## 5. Date and chronology validation

| Check | Invalid records |
|---|---:|
| Missing approval or promised date | 0 |
| Promised date before approval date | 0 |
| Missing delivery or outcome availability date | 0 |
| Outcome available before delivery | 0 |

Result: No anomalies were detected by these checks.

These checks do not constitute exhaustive timezone or chronology validation.

## 6. Duplicate detection

| Duplicate key | Duplicate groups |
|---|---:|
| orders.order_id | 0 |
| customers.customer_id | 0 |
| products.product_id | 0 |
| items.(order_id, item_id) | 0 |
| payments.(order_id, sequence) | 0 |
| outcomes.order_id | 0 |

Result: No duplicate key groups were detected.

## 7. Ingestion validation

The PromiseOps ingestion implementation includes checks for:

- Batch payload integrity using SHA256.
- Batch availability relative to `as_of`.
- Idempotent batch replay.
- Relational consistency.
- Conflicting dimension records.
- Transactional insertion.
- Quarantine handling for rejected batches.

These checks are implemented in the `src/promiseops/data/` package (`validate.py`, `ingest.py`).

Integration coverage is provided by `tests/test_data_integration.py`.

## 8. Findings and decisions

| Finding | Decision | Status |
|---|---|---|
| 584 unknown/missing product categories | Preserve upstream `unknown` representation | Documented |
| 6 missing/zero product weights | Preserve upstream zero representation; do not interpret as measured zero | Documented |
| Broken relational links | Reject inconsistent incoming batches through ingestion validation | No issues found in imported data |
| Duplicate keys | Enforce key integrity and idempotent replay | No duplicate groups found |
| Invalid dates | Validate relevant dates and availability | No issues found in executed SQL checks |
| Invalid batch integrity | Reject and quarantine invalid batches | Covered by integration test |

## 9. Limitations and follow-up

- The audit covers the course-prepared feed imported into local PostgreSQL, not every row of the original raw Olist CSV files.
- The upstream exclusion and substitution decisions are described in `DATA_NOTICE.md`; the original excluded rows were not independently audited here.
- Counts of unknown categories and zero weights describe the imported data, not necessarily the original missing-value counts.
- Some checks are preliminary and do not cover every possible chronology, outlier, or business-rule anomaly.
- The imported database is local and is not transferred to teammates by merging Git changes.
- Re-run the audit when the input dataset or preparation pipeline changes.

## 10. Conclusion

The imported PromiseOps dataset passed the executed referential-integrity,
chronology, amount-validation and duplicate-key checks.

Two noteworthy quality findings were observed: 584 products with unknown or
missing categories and 6 products with missing or nonpositive weights.

The upstream preprocessing policies and the PromiseOps ingestion controls
are documented separately to distinguish dataset preparation from
application-level validation.
