"""Shared DOGMA-seq representation benchmark utilities."""

from .adapters import ADAPTERS, MethodAdapter, adapter_for_method
from .io import load_raw_matrix

__all__ = ["ADAPTERS", "MethodAdapter", "adapter_for_method", "load_raw_matrix"]
