from pathlib import Path
import importlib.util
import sys

WORKLOAD_NAME = "llama_swiglu_gqa"
_THIS_DIR = Path(__file__).resolve().parent
_SOURCE_DIR = _THIS_DIR / "source"
sys.path.insert(0, str(_SOURCE_DIR))
_spec = importlib.util.spec_from_file_location("source_llama_swiglu_gqa_model", _SOURCE_DIR / "model.py")
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
assert _spec.loader is not None
_spec.loader.exec_module(_module)

create_model = _module.create_model
make_inputs = _module.make_inputs
