from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import mindspore as ms


def set_context(
    device_target: str = "Ascend",
    mode: str = "GRAPH_MODE",
    device_id: int | None = None,
    jit_level: str | None = None,
) -> None:
    execution_mode = ms.GRAPH_MODE if mode.upper() == "GRAPH_MODE" else ms.PYNATIVE_MODE
    context_kwargs: dict[str, Any] = {
        "mode": execution_mode,
        "device_target": device_target,
    }
    if device_id is not None:
        context_kwargs["device_id"] = device_id
        if hasattr(ms, "set_device"):
            ms.set_device(device_target, device_id)
    if jit_level is not None:
        context_kwargs["jit_config"] = {"jit_level": jit_level}
    ms.set_context(**context_kwargs)


def _summarize(value: Any) -> Any:
    if isinstance(value, ms.Tensor):
        return {"shape": tuple(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [_summarize(v) for v in value]
    if isinstance(value, dict):
        return {k: _summarize(v) for k, v in value.items()}
    return type(value).__name__


@dataclass
class RunResult:
    model: str
    mode: str
    batch_size: int
    elapsed_ms: float
    output: Any


@dataclass
class AclGraphRunResult:
    model: str
    mode: str
    batch_size: int
    eager_elapsed_ms: float
    aclgraph_elapsed_ms: float
    speedup: float
    output: Any
    skip_ops: list[str]


def _synchronize() -> None:
    if hasattr(ms.runtime, "synchronize"):
        ms.runtime.synchronize()


class BenchmarkCase:
    name: str = ""
    default_mode: str = "infer"
    default_batch_size: int = 1
    correctness_atol: float = 0.0

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.mode = mode or self.default_mode
        self.batch_size = int(batch_size or self.default_batch_size)

    def run_once(self) -> Any:
        if self.mode == "train":
            return self.train_step()
        return self.infer_step()

    def infer_step(self) -> Any:
        raise NotImplementedError

    def train_step(self) -> Any:
        raise NotImplementedError(f"{self.name} does not implement training")

    def benchmark(self, warmup: int = 1, repeat: int = 3) -> RunResult:
        for _ in range(warmup):
            self.run_once()
        _synchronize()
        start = time.perf_counter()
        output = None
        for _ in range(repeat):
            output = self.run_once()
        _synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(1, repeat)
        return RunResult(
            model=self.name,
            mode=self.mode,
            batch_size=self.batch_size,
            elapsed_ms=elapsed_ms,
            output=_summarize(output),
        )

    def benchmark_aclgraph(
        self,
        warmup: int = 1,
        repeat: int = 3,
        skip_ops: list[str] | None = None,
    ) -> AclGraphRunResult:
        if not hasattr(ms.runtime, "set_kernel_launch_capture"):
            raise RuntimeError("mindspore.runtime.set_kernel_launch_capture is not available")

        skip_ops = list(skip_ops or [])
        eager_elapsed_ms, _ = self._benchmark_phase(False, warmup, repeat, [])
        aclgraph_elapsed_ms, output = self._benchmark_phase(True, warmup, repeat, skip_ops)
        speedup = eager_elapsed_ms / aclgraph_elapsed_ms if aclgraph_elapsed_ms > 0 else 0.0
        return AclGraphRunResult(
            model=self.name,
            mode=self.mode,
            batch_size=self.batch_size,
            eager_elapsed_ms=eager_elapsed_ms,
            aclgraph_elapsed_ms=aclgraph_elapsed_ms,
            speedup=speedup,
            output=output,
            skip_ops=skip_ops,
        )

    def _benchmark_phase(
        self,
        capture: bool,
        warmup: int,
        repeat: int,
        skip_ops: list[str],
    ) -> tuple[float, Any]:
        ms.runtime.set_kernel_launch_capture(capture, skip_ops if capture else [])
        output = None
        try:
            for _ in range(warmup):
                output = self.run_once()
            _synchronize()

            start = time.perf_counter()
            for _ in range(repeat):
                output = self.run_once()
            _synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(1, repeat)
            return elapsed_ms, _summarize(output)
        finally:
            ms.runtime.set_kernel_launch_capture(False)


def flatten_tensors(items: Iterable[Any]) -> list[ms.Tensor]:
    out = []
    for item in items:
        if isinstance(item, ms.Tensor):
            out.append(item)
        elif isinstance(item, (tuple, list)):
            out.extend(flatten_tensors(item))
    return out
