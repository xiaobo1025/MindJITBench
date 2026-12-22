"""Bytecode-O1 module-boundary diagnostic for Fig. 5, independent of timing.

Run with the paper's MindSpore 2.8.0 build on Ascend in a scratch directory:
    python /path/to/check_bytecode_boundary.py > bytecode-boundary.csv
The allowlist is internal to this build. Use separate processes for the two
settings because PIJit keeps the known modules in process-wide state.
"""
import csv
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def collect(setting):
    sys.path.insert(0, str(HERE.parents[1] / "experiments"))
    import mindspore as ms
    import numpy as np
    from mindspore.common._pijit_context import Unsupported
    from paper30 import perturb
    from workloads import prepare

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
    with (HERE / "capture-selected.csv").open() as stream:
        cases = [r["case"] for r in csv.DictReader(stream)
                 if r["config"] == "bytecode_O1" and r["case"].startswith("subgraph/")]
    assert len(set(cases)) == len(cases) == 12
    for case in cases:
        random.seed(0)
        np.random.seed(0)
        ms.set_seed(0)
        forward, inputs, _, _ = prepare(case, 0, None)
        samples = [tuple(inputs)] + [(perturb(inputs[0], i, ms), *inputs[1:]) for i in (1, 2)]
        print("CASE", case, flush=True)
        context = ms.jit(capture_mode="bytecode", fullgraph=True, jit_level="O1",
                         dynamic=0, backend="ms_backend")
        if setting == "allow_graph_ops":
            context.config["allowed_inline_modules"] = ["graph_ops"]
        run = context(forward)
        completed, reason, line = 0, "", ""
        try:
            for sample in samples:
                run(*sample)
                ms.runtime.synchronize()
                completed += 1
        except Unsupported as exc:
            reason = str(exc).splitlines()[0].removeprefix("Reason: ")
            lines = re.findall(r"source_model\.py:(\d+)", str(exc))
            line = lines[-1] if lines else ""
        print("RESULT", json.dumps([case, setting, forward.__qualname__, completed, reason, line]), flush=True)


def report():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "setting", "entry", "completed", "stop_reason", "source_model_line", "first_forbidden"])
    for setting in ("default", "allow_graph_ops"):
        proc = subprocess.run([sys.executable, __file__, setting], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              env=dict(os.environ, MS_JIT_BYTECODE_LOGS="graph_break"))
        Path(f"bytecode-{setting}.log").write_text(proc.stdout)
        proc.check_returncode()
        forbidden = ""
        for line in proc.stdout.splitlines():
            if line.startswith("CASE "):
                forbidden = ""
            if "KeyFinderSkipModule] func " in line and not forbidden:
                forbidden = re.sub(r" at 0x[0-9a-f]+", "", line.split("KeyFinderSkipModule] func ")[1]).strip()
            if line.startswith("RESULT "):
                writer.writerow([*json.loads(line[7:]), forbidden])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report()
    else:
        collect(sys.argv[1])
