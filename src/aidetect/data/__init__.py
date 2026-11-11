"""Dataset adapters."""

from .parquet_source import Sample, iter_parquet

__all__ = ["Sample", "iter_parquet"]
