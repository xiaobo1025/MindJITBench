from pathlib import Path
import importlib.util
import sys

WORKLOAD_NAME = "train_transformer_block"
_THIS_DIR = Path(__file__).resolve().parent
_SUBGRAPHS_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_SUBGRAPHS_DIR))
sys.path.insert(0, str(_THIS_DIR))
_spec = importlib.util.spec_from_file_location("source_train_transformer_block_subgraph".replace("-", "_"), _THIS_DIR / "source_model.py")
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
assert _spec.loader is not None
_spec.loader.exec_module(_module)

make_inputs = _module.make_inputs
workload = _module.workload
if hasattr(_module, "SCENARIO_NAME"):
    SCENARIO_NAME = _module.SCENARIO_NAME
if hasattr(_module, "build_shape_tag"):
    build_shape_tag = _module.build_shape_tag
