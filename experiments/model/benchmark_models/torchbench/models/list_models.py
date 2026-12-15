#!/usr/bin/env python3
from registry import MODELS


for name, spec in sorted(MODELS.items()):
    print(f"{name:40} {spec.category:15} {spec.status}")
