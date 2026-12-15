from __future__ import annotations

import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def create_case(module_name, class_name, mode, batch_size=None):
    module = importlib.import_module(
        f"common.torchbench_port.models.{module_name}"
    )
    case_class = getattr(module, class_name)
    return case_class(mode=mode, batch_size=batch_size)
