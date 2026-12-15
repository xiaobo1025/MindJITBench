"""Secondary-device validation. Run with the same Python and MindSpore build as the full batch."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "model/benchmark_models/performance/run.py"
QWEN = "model/LLMs/qwen3"
TKE = "torchbench/pyhpc_turbulent_kinetic_energy"


def diagnostic(case, config, output):
    import random
    import numpy as np
    import mindspore as ms
    from workloads import prepare
    from benchmark_models.performance.profile import experimental_config
    random.seed(0)
    np.random.seed(0)
    ms.set_seed(0)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
    forward, inputs, _, _ = prepare(case, 0, None)
    run = forward if config == "eager" else ms.jit(forward, capture_mode="trace",
              jit_level="O0", backend="ms_backend", fullgraph=False, dynamic=0)
    checks = []
    capture_reference = None
    for label in ["capture", "replay", "changed"]:
        values = inputs if label != "changed" else (inputs[0] * 0.5,) + tuple(inputs[1:])
        ref = forward(*values).asnumpy()
        got = run(*values).asnumpy()
        if capture_reference is None:
            capture_reference = ref.copy()
        assert got.shape == ref.shape and got.dtype == ref.dtype
        diff = abs(ref.astype(float) - got.astype(float))
        atol, rtol = (1e-2, 1e-2) if ref.dtype == np.float16 else (1e-4, 1e-4)
        checks.append(dict(input=label, shape=list(ref.shape), dtype=str(ref.dtype),
                           max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                           reference_delta=float(abs(ref.astype(float)-capture_reference).max()),
                           atol=atol, rtol=rtol, passed=bool(np.allclose(ref, got, atol=atol, rtol=rtol))))
    (output/"numerics.json").write_text(json.dumps(checks, indent=2))
    for _ in range(20):
        run(*inputs)
        ms.runtime.synchronize()
    with ms.profiler.profile(activities=[ms.profiler.ProfilerActivity.CPU, ms.profiler.ProfilerActivity.NPU],
             schedule=ms.profiler.schedule(wait=0, warmup=1, active=4, repeat=1),
             on_trace_ready=ms.profiler.tensorboard_trace_handler(str(output/"profile")),
             experimental_config=experimental_config(ms)) as prof:
        for _ in range(5):
            run(*inputs)
            ms.runtime.synchronize()
            prof.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", nargs=3, metavar=("CASE", "CONFIG", "OUT"))
    args = parser.parse_args()
    if args.diagnostic:
        case, config, out = args.diagnostic
        diagnostic(case, config, Path(out))
        return
    import importlib.metadata
    assert importlib.metadata.version("mindspore") == "2.8.0"
    out = ROOT/"validation"/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/"device.txt").write_text(subprocess.check_output(["npu-smi","info"], text=True))
    (out/"environment.json").write_text(json.dumps(dict(python=sys.version, executable=sys.executable,
        mindspore=importlib.metadata.version("mindspore"), numpy=importlib.metadata.version("numpy"),
        pythonpath=os.environ.get("PYTHONPATH"), seed=0), indent=2))
    jobs = []
    for i in range(3):
        for case, alternate, steps in [(QWEN,"ast_O1",750), (TKE,"bytecode_O0",100)]:
            pair = ["eager", alternate]
            for config in pair if i%2==0 else reversed(pair):
                jobs.append((f"pair{i+1}",case,config,steps))
    for case in ["subgraph/geglu","torchbench/resnet152"]:
        for config in ["eager","trace_O0"]:
            jobs.append(("profile",case,config,0))
    for group,case,config,steps in jobs:
        item = out/group/case/config
        item.mkdir(parents=True)
        if steps:
            mode, level = config.split("_") if config != "eager" else ("ast","O0")
            cmd = [str(WORKER),"--_worker","--_model",case,"--_study","compile","--_config",config,
                   "--_jit-enabled",str(config!="eager"),"--_capture-mode",mode,"--_jit-level",level,
                   "--steps",str(steps),"--_out",str(item)]
        else:
            cmd = [str(Path(__file__).resolve()),"--diagnostic",case,config,str(item)]
        with (item/"run.log").open("w") as log:
            rc = subprocess.run([sys.executable,*cmd],cwd=item,stdout=log,stderr=subprocess.STDOUT,timeout=1200).returncode
        print(group,case,config,rc,flush=True)
        if rc:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
