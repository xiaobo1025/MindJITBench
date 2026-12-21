# 第 4.3 节失败案例的证据与复算

[论文](MindJITBench-zh.md#431-默认执行与严格整图) · [逐项证据](failure-evidence.csv) · [离线脚本](analyze_failures.py)

在保留原始批次的仓库根目录运行 `python TPDS-paper/representative/analyze_failures.py`。脚本只读取已有记录，不使用 NPU。CSV 中的日志和负载源码路径均相对于 `experiments/`。原始日志及 IR 保留在实验机，仓库中的 CSV 记录了用于核对的错误文本、源码行号和 IR 摘要。

| 批次 | 记录 | 用途 |
|---|---|---|
| `data/20261208_114721_746682` | 4 条 timing | 两档 Trace 的两个失败子图。主实验重复相同输入 |
| `fullgraph/20261217_113012_324038` | 4 条 replay | 同一对子图在换值调用时的状态，包含成功但重新构图的 MoE |
| 同一整图批次 | 20 条 fullgraph | 两档 Bytecode 各 10 个子图的首次异常 |
| `fullgraph/20261218_130259_792728` | 6 条 fullgraph | 910B2 上 NASNet、SENet 和 SwiGLU 的两档 Bytecode 首次异常 |

34 条证据包含同一负载在不同协议和优化级别下的记录。主性能实验的失败计数为 4/234。

## 从日志定位到实现

以下路径以实验机 `/home/ma-user/work/mindspore/` 为根。Python 文件来自主实验环境记录的包位置，C++ 文件来自本地源码树，核查时 HEAD 为 `afba8da321c`。该工作树有未提交修改，提交号不能单独标识实验二进制。

- **Embedding mixer**。在主批次的 `rank_0/om/analyze_fail.ir` 中，失败节点为 `Embedding(%para1_arg0, %para5_arg4, ...)`。对照[输入顺序](../../experiments/subgraph/embedding_mixer/source_model.py#L54)，`arg4` 是 token 表。`build/package/mindspore/ops/auto_generate/gen_ops_prim.py:9551` 将 weight 标为 `RW_WRITE`。`mindspore/ccsrc/frontend/operator/composite/do_signature.cc:468–481,530–539` 给出引用类型及原地操作的判断。主批次日志中 Python 退出阶段的 GIL 异常发生在 TypeError 之后，换值批次也复现了相同的 TypeError。
- **MoE branches**。`build/package/mindspore/common/jit_trace.py:219–235,302–306,367–374` 分别定义参数过滤、命中缓存和新图执行路径。`mindspore/ccsrc/frontend/jit/ps/executor/executor_py.cc:643–661` 对已初始化的实参列表按下标更新，越界时报告当前下标与列表长度。主批次日志定位到缓存分支，未记录精确失败步号。单参数 IR 来自独立的换值实验，脚本逐一核对两档共 12 份类型推断及执行 IR。源码树的 `mindspore/ccsrc/frontend/jit/trace/trace_recorder.cc` 在 `GetTupleNode` 与 `SetTupleNode` 处有本地修改。尚不能将参数越界归因于某项源码改动，或外推到其他构建。
- **Bytecode**。从 `run.log` 提取 `Unsupported: Reason` 和最内层 `source_model.py` 位置，与当前负载的源码行逐字核对。`mindspore/ccsrc/frontend/jit/pi/utils/stop_trace_reason.h` 中的 `Trace loop control flow failed` 是 Bytecode 前端的循环跟踪错误，这里的 Trace 字样不代表实验使用 Trace 模式。表中表达式按源码位置分组，不将该行涉及的所有函数都判为不支持。
