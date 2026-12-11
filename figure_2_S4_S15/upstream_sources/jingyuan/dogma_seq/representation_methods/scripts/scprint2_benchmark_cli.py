#!/usr/bin/env python
"""Run the official scPRINT-2 CLI with benchmark-safe dataset guards.

The model's native 200-gene cell filter remains unchanged.  Only the generic
dataset rejection guards are relaxed so very deeply thinned DOGMA matrices can
return embeddings for their surviving cells.  Each invocation also runs in an
isolated working directory, handled by the parent adapter, because scPRINT-2
uses a relative ``data/`` scratch directory internally.
"""

from __future__ import annotations

import scdataloader


_OfficialPreprocessor = scdataloader.Preprocessor


class BenchmarkPreprocessor(_OfficialPreprocessor):
    def __init__(self, *args, **kwargs):
        kwargs["min_dataset_size"] = 1
        kwargs["maxdropamount"] = 1000
        super().__init__(*args, **kwargs)


scdataloader.Preprocessor = BenchmarkPreprocessor

from scprint2.__main__ import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
