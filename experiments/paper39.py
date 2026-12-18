"""39 个负载的增量实验。fullgraph 只跑新增 9 例，profile 只跑新增 3 个模型。"""
import argparse
from pathlib import Path
import subprocess
import sys

ADDED = {
    "Operators": [("ops/nonzero/1024", "NonZero"), ("ops/reshape/1024", "Reshape"),
                  ("ops/split/1024", "Split")],
    "Subgraphs": [("subgraph/nasnet_cell", "NASNet"), ("subgraph/senet_block", "SENet"),
                  ("subgraph/swiglu", "SwiGLU")],
    "Models": [("torchbench/hf_Bert", "BERT"), ("torchbench/dcgan", "DCGAN"),
               ("torchbench/alexnet", "AlexNet")],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["fullgraph", "profile"])
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--list", action="store_true", help="仅列出任务")
    args = parser.parse_args()
    groups = ADDED if args.study == "fullgraph" else ["Models"]
    cases = [case for group in groups for case, _ in ADDED[group]]
    cmd = [sys.executable, str(Path(__file__).with_name("paper30.py")), args.study,
           "--device-id", str(args.device_id), "--timeout", str(args.timeout), "--cases", *cases]
    if args.study == "profile":
        cmd += ["--stages", "cold", "steady"]
    if args.list:
        cmd.append("--list")
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
