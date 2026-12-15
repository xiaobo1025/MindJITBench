"""Unified workload adapter selected through ``TORCHBENCH_MODEL``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_MINDBENCH_ROOT = Path(__file__).resolve().parents[3]
if str(_MINDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_MINDBENCH_ROOT))

from benchmark_models.torchbench.models.registry import create_registered_case

WORKLOAD_NAME = os.environ.get("TORCHBENCH_MODEL", "")


def create_benchmark_case(mode="infer", seed=0, batch_size=None):
    del seed
    if not WORKLOAD_NAME:
        raise RuntimeError("Set TORCHBENCH_MODEL or invoke run_model.sh <model>.")
    return create_registered_case(WORKLOAD_NAME, mode, batch_size)
