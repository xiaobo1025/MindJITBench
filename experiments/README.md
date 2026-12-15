# MindJITBench 论文实验

从本目录维护论文实验代码。原始计时和派生指标按批次保存在 `data/`。[中文论文](../TPDS-paper/representative/MindJITBench-zh.md)使用[主批次](data/20261208_114721_746682/)的逐步计时。

| 目录 | 内容 |
|---|---|
| `ops/<算子>/` | 19 种算子的实现、输入构造和形状描述。每种算子取 1 到 8192 的 14 个二次幂规模，合计 266 个实例。规模参数的含义由各自的 `shape_desc` 定义。 |
| `subgraph/<名称>/` | 13 个推理子图和 6 个原有训练子图，包含源码和共享的 `graph_ops.py`。论文推理矩阵使用前 13 个。 |
| `model/benchmark_models/` | 45 个 TorchBench、15 个 Hugging Face、8 个 TIMM 注册条目的实现、注册表与直接前向适配器。[模型到源码的索引](model/standard-models.csv) |
| `model/cnns/`、`model/transformers/`、`model/LLMs/` | 20 个 CNN 等模型入口、3 个 Transformer 入口、5 个 LLM 或相关模型入口。保留同名的不同实现。Qwen3-0.6B 单独进入论文推理矩阵。 |
| `common/` | 模型移植代码和共享构造器。 |
| `data/<批次>/` | 新测量的参数、软件版本、源码校验值、设备信息、逐步时间、失败日志与离线分析表。 |

[旧目录到新目录的 66 个工作负载入口](workloads.csv)与标准模型注册表分别计数，同一架构可能出现于两份名单。Qwen 的权重与 MindOne 路径沿用 `model/LLMs/qwen3/source/model.py` 的环境配置。上游 TorchBench 参考仓库沿用历史位置。

## 统一测量协议

一组测试包含 PyNative、AST-O0、AST-O1、Bytecode-O0、Bytecode-O1、Trace-O0、Trace-O1。每组使用同一工作负载入口、默认输入配置和种子 0。每个配置在独立进程中运行，固定 `PYNATIVE_MODE`、`ms_backend`、`fullgraph=False`、`dynamic=0`。运行超时为 900 秒。严格整图与 Trace IR 测试作为单独研究保留在历史索引中。

开始循环前同步一次设备，每次前向后再次同步。100 次调用分为首次、19 次过渡和 80 次稳态。稳态延迟取最后 80 次排序后中间 40 次的均值，100 次累计延迟取全部 100 次之和。输入构造、模型加载在计时外。成功状态表示完成计时；该状态只用于执行覆盖率与性能统计。

## 运行与复用

在本目录执行以下命令。本机运行器优先加载原研究的 MindSpore 2.8.0 构建目录 `/home/ma-user/work/mindspore/build/package`，保留现有 CANN 路径。也可用 `MINDBENCH_MS_PACKAGE` 指向包含 `mindspore/` 的另一个同版本目录。每个批次的 `environment.json` 记录实际模块位置与版本。默认设备号为 0，可用 `--device-id` 指定。

```bash
python run.py --list
python run.py ops/add/1024 subgraph/geglu torchbench/alexnet
python run.py all
```

第一条列出 348 个正式测量对象。第二条运行三个指定对象。第三条运行全部 348 个对象，共 2,436 个配置进程。也可按 `ops`、`subgraph`、`model` 选组。每次采集建立新批次，记录实际选择的对象。

已有批次的分析使用以下命令，将批次号替换为对应目录名。该命令仅需 Python 标准库。

```bash
python analyze.py data/<批次号>
```

批次下每个工作负载目录的 `summary.csv` 含首次延迟、稳态延迟、相对同一工作负载 PyNative 的加速比和回本估算。`failures.csv` 对应具体配置和返回码，各配置目录保存 `run.log`、`step_raw.csv` 与原始汇总。离线脚本从逐步记录重建 `paired_metrics.csv`，按批次清单标出成功、失败和待测项，可供全文图表反复读取。

## 仓库数据范围

GitHub 仅保留主批次的 `metadata.json`、`step_raw.csv`、`failures.csv` 和 `paired_metrics.csv`。上文描述的环境快照与详细运行日志保存在采集机器。重新运行 NPU 测试需要自行配置 MindSpore、CANN、模型依赖与权重。本地归档中的上游 TorchBench 参考目录未随仓库分发。

[返回项目首页](../README.md)
