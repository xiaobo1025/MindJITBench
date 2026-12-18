# BERT、DCGAN 与 AlexNet 的时间线复核

[论文第 8 节](MindJITBench-zh.md#8-性能剖析首次开销与稳态收益的来源) · [图 11](profile3-models.svg) · [代表步](profile3-selected.csv) · [逐步记录](profile3-steps.csv)

[原始批次](../../experiments/profiling/20261218_133502_286365/)为 `20261218_133502_286365`，设备为 Ascend 910B2。三个模型均使用 MindSpore 2.8.0 和默认捕获设置（JIT 的 `fullgraph=False`）。每个模型七种配置分别采集首次和稳态，共 42 个进程。表中的 `main_ms` 来自 910B1 无插桩批次 `20261208_114721_746682`。所有时间分量均在同一条 910B2 时间线上计算。

## 复算

在本目录执行 `python analyze_profile3.py` 读取原始记录并重建两个 CSV 和图 11。仅有仓库文件时执行 `python analyze_profile3.py --plot-only`。两种方式均无需 NPU。首轮独立批次见[图 10 核验记录](Profile6-notes.md)。

## 在 Chrome 中定位

将代表步表的 `trace` 列拼接到原始目录，在 `chrome://tracing/` 打开，检索 `Python::PythonObserved::ProfilerStep#` 及下表编号。首次均取 #0，稳态从 #2–11 按步时升序取第 5 步。十步均保留，包括 AlexNet 的 PyNative 中一次 25.765 ms 的长步。

| 模型 | 配置 | 稳态步号 | 核对内容 |
|---|---|---:|---|
| BERT | trace_O1 | 10 | `RunGraph` 后三次 `Asnumpy` 在步内 17.038、40.092、62.920 ms 开始。末任务结束于 17.472 ms |
| DCGAN | ast_O1、bytecode_O1 | 8、8 | 比较首个任务启动时间，检查两次 `PIJitGuard` |
| DCGAN | trace_O1 | 4 | 依次展开三次结果转换及其间隔 |
| AlexNet | ast_O1、bytecode_O1、trace_O1 | 8、10、5 | 对齐首个设备任务，比较准备时间 |

## 统计边界

- `kernel_details.csv` 按 Step ID 匹配，任务时间按纳秒取并集。`clipped_ns` 保存裁剪至步内前后的差。BERT 与 DCGAN 的 PyNative 首步各裁剪 20,204 和 11,780 ns。BERT 的 `step_trace_time.csv` 中 Computing 对应未裁剪值，DCGAN 对应裁剪值。其余 229 步无需裁剪。
- `op_statistic.csv` 的计数总和与任务表行数逐文件核对。`api_statistic.csv` 的 opCompile 总时间与各步同名区间并集之和相差小于 1 μs。统计 CSV 覆盖整个采集文件。
- `before`、`between` 和 `after` 分别表示与首任务前、首末任务之间（含设备执行）以及末任务后的交集。`numpy_starts_ms` 为各次 Asnumpy 相对步起点的时间。三个模型的 Trace 稳态步各有一次 RunGraph，`numpy_after_run` 为其返回后启动的转换数。Asnumpy 可嵌套同步与复制，覆盖时间不能直接解释为纯数据传输时间。

## Trace 源码路径

本机包位于 `/home/ma-user/work/mindspore/build/package/mindspore/common/`。缓存命中时，`jit_trace.py:285` 格式化输入，306 行调用 run_graph，309、363、193 行依次格式化结果。`tensor.py:449–454` 中 Tensor.__str__ 在有数据指针的普通张量上调用 asnumpy。采集脚本 `experiments/profile_representative.py` 的循环只执行前向、设备同步和 prof.step()。当前证据支持将格式化列为候选原因，尚无 Python 堆栈或关闭格式化的消融结果来确定独立贡献。
