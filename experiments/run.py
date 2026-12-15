"""Collect one immutable batch using the 68-model synchronous forward protocol."""
import argparse
import csv
import hashlib
import json
import os
import importlib.util
import platform
from importlib.metadata import version
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from workloads import ROOT, paper_cases

runner = ROOT / "model/benchmark_models/performance/run.py"
p = argparse.ArgumentParser()
p.add_argument("cases", nargs="*", help="IDs, or ops, subgraph, model, all")
p.add_argument("--list", action="store_true")
p.add_argument("--device-id", type=int, default=0)
args = p.parse_args()
cases = paper_cases()
if args.list:
    print("\n".join(cases))
    sys.exit()
selected = []
for item in args.cases:
    if item in cases:
        selected.append(item)
    elif item in ("all", "ops", "subgraph", "model"):
        selected.extend(c for c in cases if item == "all" or c.split("/")[0] == item
                        or item == "model" and c.split("/")[0] in ("torchbench","huggingface","timm"))
    else:
        p.error(f"unknown workload {item}")
if not selected:
    p.error("select workloads or use --list")
# Prefer the research build on this machine, keeping CANN paths in PYTHONPATH.
build = Path(os.environ.get("MINDBENCH_MS_PACKAGE", "/home/ma-user/work/mindspore/build/package"))
if build.joinpath("mindspore", "__init__.py").exists():
    sys.path.insert(0, str(build))
    old_path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(build) + (os.pathsep + old_path if old_path else "")
if version("mindspore") != "2.8.0":
    p.error("the paper protocol uses MindSpore 2.8.0; select its environment or set MINDBENCH_MS_PACKAGE")
batch = ROOT / "data" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
batch.mkdir()
selected = list(dict.fromkeys(selected))
(batch / "metadata.json").write_text(json.dumps(dict(cases=selected, device=args.device_id,
    steps=100, steady_start=20, seed=0, python=sys.executable, configs=["eager"] +
    [f"{m}_{l}" for m in ("ast","bytecode","trace") for l in ("O0","O1")]),indent=2))
sources = [f for f in ROOT.rglob("*.py") if not any(x in f.relative_to(ROOT).parts for x in ("history", "data"))]
environment = {
    "python": platform.python_version(), "mindspore": version("mindspore"),
    "mindspore_module": importlib.util.find_spec("mindspore").origin,
    "numpy": version("numpy"), "platform": platform.platform(),
    "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
}
package = Path(importlib.util.find_spec("mindspore").origin).parent
cann_info = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "aarch64-linux/ascend_toolkit_install.info"
environment_file = batch / "environment.json"
if (package / ".commit_id").is_file():
    environment["mindspore_commit"] = (package / ".commit_id").read_text().strip()
if cann_info.is_file():
    environment["cann_toolkit"] = cann_info.read_text().splitlines()
environment_file.write_text(json.dumps(environment, indent=2) + "\n")
with (batch / "device.txt").open("w") as device:
    subprocess.run(["npu-smi", "info"], stdout=device, stderr=subprocess.STDOUT)
from benchmark_models.performance import run as performance
print(batch, flush=True)
for case in selected:
    out = batch / case
    out.mkdir(parents=True)
    rows = []
    failures = []
    for mode,level in [("eager","")] + [(m,l) for m in ("ast","bytecode","trace") for l in ("O0","O1")]:
        name = f"{mode}_{level}" if level else mode
        item = out / name
        item.mkdir()
        cmd = [sys.executable,str(runner),"--_worker","--_model",case,"--_study","compile",
               "--_config",name,"--_jit-enabled",str(bool(level)),"--_capture-mode",mode,
               "--_jit-level",level,"--device-id",str(args.device_id),"--_out",str(item)]
        with (item / "run.log").open("w") as log:
            try:
                rc = subprocess.run(cmd,cwd=item,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        if rc:
            failures.append(dict(config=name,returncode=rc))
        else:
            with (item/"summary.csv").open() as stream:
                rows.extend(csv.DictReader(stream))
        performance.add_comparisons(rows)
        performance.write_csv(out/"summary.csv", rows, performance.FIELDS)
        performance.write_csv(out/"failures.csv", failures, ["config","returncode"])
        print(case,name,rc,flush=True)

subprocess.run([sys.executable, str(ROOT / "analyze.py"), str(batch)], check=True)
