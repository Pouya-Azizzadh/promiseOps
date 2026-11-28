"""PromiseOps data layer: transactional batch ingestion and leakage-safe shared features."""

from .errors import BatchRejected
from .features import FEATURE_COLUMNS, build_features
from .ingest import ingest_batch

__all__ = ["FEATURE_COLUMNS", "BatchRejected", "build_features", "ingest_batch"]
