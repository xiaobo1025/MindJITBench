#!/usr/bin/env python3
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from collections import Counter
from benchmark_models.registry import MODELS

for name, spec in sorted(MODELS.items()):
    print(f"{name}\t{spec.class_name}")
counts = Counter(spec.suite for spec in MODELS.values())
print("\n" + " ".join(f"{suite}={counts[suite]}" for suite in sorted(counts)))
print(f"total={len(MODELS)}")
