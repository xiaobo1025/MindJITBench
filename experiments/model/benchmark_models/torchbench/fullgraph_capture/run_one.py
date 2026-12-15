#!/usr/bin/env python3
"""在独立进程中测试一个模型的一种 fullgraph 捕获方式。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


MINDBENCH_ROOT = Path(__file__).resolve().parents[3]
if str(MINDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(MINDBENCH_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--capture-mode", required=True, choices=("ast", "bytecode", "trace"))
    parser.add_argument("--fullgraph", choices=("true", "false"), default="true")
    parser.add_argument("--mode", choices=("infer", "train"), default="infer")
    parser.add_argument("--batch-size", type=int, default=0, help="0 表示使用模型默认值")
    parser.add_argument("--device-target", default="Ascend")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    return parser.parse_args()


def summarize(value):
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [summarize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): summarize(item) for key, item in value.items()}
    return type(value).__name__


def main() -> None:
    args = parse_args()
    fullgraph = args.fullgraph == "true"

    import mindspore as ms

    from benchmark_models.torchbench.fullgraph_capture.infer_adapter import prepare_infer
    from benchmark_models.torchbench.models.registry import create_registered_case

    ms.set_seed(args.seed)
    ms.set_context(
        mode=ms.PYNATIVE_MODE,
        device_target=args.device_target,
        device_id=args.device_id,
    )

    case = create_registered_case(args.model, args.mode, args.batch_size or None)
    if args.mode == "infer":
        forward, inputs = prepare_infer(case)
    else:
        # 当前整图实验默认只运行 infer；保留 train 入口供后续单独适配。
        forward, inputs = case.train_step, ()

    # 直接装饰真实 Cell.construct，不捕获 BenchmarkCase 的 Python 包装层。
    # 所有 JIT 参数均显式指定；capture_mode 和 fullgraph 由命令行选择。
    compiled_step = ms.jit(
        capture_mode=args.capture_mode,
        jit_level="O0",
        dynamic=0,
        fullgraph=fullgraph,
        backend="ms_backend",
    )(forward)

    started = time.perf_counter()
    output = None
    for _ in range(args.repeat):
        output = compiled_step(*inputs)
        if hasattr(ms.runtime, "synchronize"):
            ms.runtime.synchronize()

    result = {
        "model": args.model,
        "mode": args.mode,
        "capture_mode": args.capture_mode,
        "jit_level": "O0",
        "dynamic": 0,
        "fullgraph": fullgraph,
        "backend": "ms_backend",
        "batch_size": case.batch_size,
        "repeat": args.repeat,
        "elapsed_seconds": time.perf_counter() - started,
        "output": summarize(output),
        "fullgraph_passed": True,
    }
    print("FULLGRAPH_RESULT=" + json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
