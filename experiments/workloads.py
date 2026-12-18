"""Paper workload identifiers and forward entries for isolated workers."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))


def paper_cases():
    from benchmark_models.registry import MODELS
    cases = [f"ops/{path.parent.name}/{2**exponent}"
             for path in sorted((ROOT / "ops").glob("*/workload.py"))
             for exponent in range(14)]
    cases.extend(f"subgraph/{path.parent.name}"
                 for path in sorted((ROOT / "subgraph").glob("*/workload.py"))
                 if not path.parent.name.startswith("train_"))
    return cases + sorted(MODELS) + ["model/LLMs/qwen3"]


def prepare(name, seed, batch_size, *, operator_only=False):
    if name.startswith(("ops/", "subgraph/", "model/")):
        if name.startswith("ops/"):
            directory, size = name.rsplit("/", 1)
        else:
            directory = name
        path = ROOT / directory / "workload.py"
        spec = importlib.util.spec_from_file_location("bench_workload", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if name.startswith("ops/"):
            op = module.create_op(int(size))
            if hasattr(op, "set_train"):
                op.set_train(False)

            if operator_only:
                return op, module.make_inputs(int(size), seed), module.OP_NAME, ""

            def forward(*values):
                return op(*values)
            return forward, module.make_inputs(int(size), seed), module.OP_NAME, ""
        if name.startswith("subgraph/"):
            return module.workload, module.make_inputs(seed), module.WORKLOAD_NAME, ""
        net = module.create_model()
        if hasattr(net, "set_train"):
            net.set_train(False)
        def forward(*values):
            return net(*values)
        return forward, module.make_inputs(seed), module.WORKLOAD_NAME, ""

    from benchmark_models.registry import create_case
    from benchmark_models.torchbench.fullgraph_capture.infer_adapter import prepare_infer
    case = create_case(name, "infer", batch_size or None)
    forward, inputs = prepare_infer(case)
    return forward, inputs, type(case).__name__, case.batch_size
