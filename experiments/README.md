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

一组测试包含 PyNative、AST-O0、AST-O1、Bytecode-O0、Bytecode-O1、Trace-O0、Trace-O1。每组使用同一工作负载入口、默认输入配置和种子 0。每个配置在独立进程中运行，固定 `PYNATIVE_MODE`、`ms_backend`、`fullgraph=False`、`dynamic=0`。运行超时为 900 秒。严格整图与 Trace 前向审计采用下文的独立实验。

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

## 图 5 的算子前向审计

已完成批次 `20261221_210223_986372`。使用 [trace_ops1024.py](trace_ops1024.py) 补测 10 个算子的 Trace-O0 和 Trace-O1，规模参数固定为 1,024。与 `20261218_130259_792728` 的 NonZero、Reshape、Split 合并后，每档覆盖 13 个直接算子入口。只审计首次前向的验证图。采集命令为 `python trace_ops1024.py --device-id 0`，加 `--list` 可预览原补测清单。

在保留原始图的实验机上，运行 `python ../TPDS-paper/representative/audit_trace.py` 可离线重建[26 条算子审计记录](../TPDS-paper/representative/trace-ops1024.csv)。使用仓库内已有 CSV 时只需执行 `python ../TPDS-paper/representative/analyze_fullgraph.py --plot-only` 即可重绘图 5。旧批次中的 3 个算子仅在合并后的算子表中计数。

## 图 5 的完整模型补测

已完成批次 `20261221_153534_095609` 覆盖全部 336 项。较早的 `20261221_152259_452955` 未跑完，不参与合并。复算使用 [analyze_model_capture.py](../TPDS-paper/representative/analyze_model_capture.py)，合并原 13 个模型的记录与补测结果，生成 [414 条模型证据](../TPDS-paper/representative/model-capture.csv)。再用 `analyze_fullgraph.py --plot-only` 重建[分层汇总](../TPDS-paper/representative/capture-overview.csv)和图 5。复算无需再次运行下方采集命令。

在本目录使用原实验环境执行。以下命令仅补测 69 个模型中缺少图捕获证据的 56 个，保留已有 13 个模型的记录。包含默认模式计时失败的配置，不重复性能测试或 profiling。

```bash
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" paper30.py fullgraph --remaining-models --list
"$PY" paper30.py fullgraph --remaining-models --device-id 0 --timeout 1800
```

共 336 个独立进程。AST 和 Bytecode 设置 `fullgraph=True`，原输入与两组换值输入均完成同步前向即通过，关闭图导出。Trace 延续已有 JIT 参数以保持编译设置一致，仅执行首次前向并用 `save_graphs=2` 导出 MindIR。Trace 的执行状态和 IR 文件数量均不代表审计结论。保留 `capture/graphs/` 供离线核对输入值依赖与回退节点。

启动时的 `Results:` 指向新批次目录。中断后使用 `"$PY" paper30.py fullgraph --remaining-models --device-id 0 --resume fullgraph/实际批次名` 跳过已结束任务。查看 `results.csv` 的状态和阶段，准备失败、超时和缺失 IR 需单独核查。完成所有任务后，存在失败项时程序返回非零状态。

## 本轮增量实验

[paper39.py](paper39.py) 复用已有性能主批次。两条命令依次执行，各自创建独立批次，先前结果保留。命令末尾加 `--list` 只预览。先做整图，检查结果后再启动 profiling。

```bash
cd /home/ma-user/work/MindJITBench/experiments
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" paper39.py fullgraph --device-id 0
"$PY" paper39.py profile --device-id 0
```

| 任务 | 负载与配置 | 输出目录 |
|---|---|---|
| fullgraph | NonZero、Reshape、Split、NASNet、SENet、SwiGLU、BERT、DCGAN、AlexNet，各 6 种 JIT 配置，共 54 个进程 | `fullgraph/<批次>/` |
| profile | BERT、DCGAN、AlexNet 各 7 种配置，分别采首次 1 步、稳态 10 步，共 42 个进程 | `profiling/<批次>/` |

算子直接编译算子函数。整图实验不运行 PyNative 参考前向，Trace 保存前向 MindIR，另记缓存日志用于诊断。profiling 不重复计时、不比对输出、不另跑 IR 导出。每个批次完成后查看 `results.csv`，整图另有 `coverage.csv`。若有任务失败，先保留日志用于分析。中断续跑按下方说明使用 `paper30.py` 和已保存的批次清单。

## 39 个论文负载的通用运行器

[实验入口](paper30.py)直接读取[论文配对表](../TPDS-paper/representative/metrics.csv)中的 13 个算子、13 个子图和 13 个模型。每组独立启动进程，使用主实验的输入、种子 0、MindSpore 2.8.0、PyNative 模式、`dynamic=0` 和 `ms_backend`。每个批次独立保存命令所选的任务、源码校验值和设备信息。

### 全量整图捕获（本轮无需执行）

在当前 Ascend 实验机上运行。默认卡号为 0，使用其他卡时传入 `--device-id`。

```bash
cd /home/ma-user/work/MindJITBench/experiments
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" paper30.py fullgraph --device-id 0
```

算子直接将 `create_op` 返回的函数传给 JIT。完整运行计划为 39 × 3 × 2，共 234 个隔离进程。先查看终端打印的 `fullgraph/<批次>/coverage.csv`，再用 `results.csv` 定位具体配置。每个配置下的 `capture/` 保存运行日志、Trace 缓存记录和 IR。主性能批次的执行结果和加速比以 `main_status`、`main_speedup` 关联，只用于交叉统计。

每个进程用同一个 JIT 实例依次执行原输入和两组换值输入。仅改变首个数据参数，浮点输入加入固定种子的扰动，嵌入索引沿末维循环移位，MoE 修改四个 token 桶。其余参数不变。

| 列 | 解释 |
|---|---|
| `planned / pending / failed / timeout` | 计划数、待完成、异常退出与超时。先检查 `pre_jit_failed`，输入或环境错误不应解释为编译器拒绝捕获。 |
| `run_ok` | 三次 JIT 前向及设备同步均成功。 |
| `strict_run` | AST、Bytecode 在 `fullgraph=True` 下三次前向均成功的用例数。 |
| `trace_replay` | 仅 Trace。要求同一 phase 首次构图后连续两次命中缓存，且 Python 前向调用次数为 1/0/0。缺少本地构建的缓存日志时需人工核查。 |
| `execute_ir_found / fallback_flagged` | 找到最终 execute IR 的配置数，以及其中出现 PyExecute 或 PyInterpret 文本的配置数。需回看 `audit.json`、`graphs/`、`run.log`，文本筛查不能证明完整依赖链。 |

[MindSpore 2.8.0 的 jit 接口](https://www.mindspore.cn/docs/en/r2.8.0/api_python/mindspore/mindspore.jit.html)仅对 AST 和 Bytecode 定义严格整图约束。Trace 同样传入 `fullgraph=True`，严格指标填 NA。论文使用[审计脚本](../TPDS-paper/representative/audit_trace.py)检查首次前向 validate 图中返回值对顶层输入的值依赖和 Python 回退节点。缓存命中不参与判定。不同级别分别统计，整图成功率分母只包括进入 JIT 的任务。失败任务单独核对日志。

初始代表集合合并了首轮数据和 910B2 批次 `20261218_130259_792728`。AST 和 Bytecode 各覆盖 39 个用例，[Trace 前向审计](../TPDS-paper/representative/trace-mindir.csv)覆盖 3 个算子、13 个子图和 13 个模型。`capture-summary.csv` 中 `planned` 为计划数，`pre_jit_failed` 为进入 JIT 前退出数，`tested` 为可判定数。各档优化级别独立计数。[逐例记录](../TPDS-paper/representative/capture-cases.csv)

### 首轮 6 个负载的剖析（本轮无需重复）

默认选择下表中的 3 个子图和 3 个模型，每个负载完整运行 PyNative、AST-O0/O1、Bytecode-O0/O1、Trace-O0/O1。沿用[主实验](../TPDS-paper/representative/metrics.csv)的输入、批量和 `fullgraph=False`，结果单独保存在 `profiling/<批次>/`。

| 代表负载 | 主实验中的稳态观察 | 剖析重点 |
|---|---|---|
| ResNet Block | Trace-O1 稳态 39.236 ms，PyNative 为 0.206 ms | 定位 Trace 的额外耗时，与完整 ResNet 对照 |
| MQA | Bytecode-O1 为 0.854×，AST-O1 为 0.317× | 检查 Bytecode 相对 AST 节省的时间分布 |
| CBAM Block | Bytecode-O1 为 0.088×，AST-O1 为 0.339× | 与 MQA 对照，检查捕获方式排序反转时的主机与设备活动 |
| ResNet-50 | AST-O1 为 2.457×，Trace-O1 为 1.855× | 比较三种捕获方式的主机下发间隔和设备执行时间 |
| ResNet-152 | AST-O1 为 1.899×，Trace-O1 为 2.947× | 检查 AST 与 Trace 的排序变化，核对 O0 和 O1 下的算子序列 |
| Speech Transformer | AST-O0 快于 AST-O1，Bytecode-O1 快于 Bytecode-O0 | 比较同一模型内不同捕获方式对优化级别的响应 |

两种 ResNet 的批量分别为 4 和 2，排序差异不能单独归因于深度。

```bash
cd /home/ma-user/work/MindJITBench/experiments
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" paper30.py profile --list
"$PY" paper30.py profile --device-id 0
```

共 42 个负载与配置组合，串行启动 84 个独立进程。每个组合分别采集首次调用（无预热，1 步）和稳态（先运行 20 步，Profiler 预热 2 步，再采集 10 步）。首次延迟和稳态加速比复用统一主实验数据。默认不重复 100 步计时，也不单独导出 IR。

CPU 和 NPU Level2 采集保留 `trace_view.json` 和 `kernel_details.csv`。先核对 `results.csv`，再分析时间线。更换负载时用 `--cases` 指定负载 ID，省略 `--configs` 即运行全部 7 种配置。

### 选择任务和续跑

```bash
"$PY" paper30.py fullgraph --list
"$PY" paper30.py fullgraph --cases ops/relu/1024 subgraph/geglu torchbench/resnet50
"$PY" paper30.py profile --cases torchbench/resnet50 --list
"$PY" paper30.py fullgraph --resume fullgraph/实际批次名 --device-id 0
"$PY" paper30.py profile --resume profiling/实际批次名 --device-id 0 --retry-failed
```

每个任务默认超时 1,800 秒，可用 `--timeout` 修改。失败后继续其他任务，存在失败时批次最终返回非零。中断后用原卡号和批次目录续跑，已记录任务默认跳过，加 `--retry-failed` 可重试失败或超时任务，旧目录改名保留。不要同时向同一批次写入。完整 IR 占用空间较大，剩余空间低于 10 GiB 时在下一任务开始前暂停。
