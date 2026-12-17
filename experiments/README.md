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

一组测试包含 PyNative、AST-O0、AST-O1、Bytecode-O0、Bytecode-O1、Trace-O0、Trace-O1。每组使用同一工作负载入口、默认输入配置和种子 0。每个配置在独立进程中运行，固定 `PYNATIVE_MODE`、`ms_backend`、`fullgraph=False`、`dynamic=0`。运行超时为 900 秒。严格整图与 Trace 重放采用下文的独立实验。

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

## 30 个论文负载的整图实验与性能剖析

[实验入口](paper30.py)直接读取[论文配对表](../TPDS-paper/representative/metrics.csv)中的 10 个算子、10 个子图和 10 个模型。每组独立启动进程，使用主实验的输入、前向入口、种子 0、MindSpore 2.8.0、PyNative 模式、`dynamic=0` 和 `ms_backend`。每个批次独立保存命令所选的任务、源码校验值和设备信息。

### 第一步　整图捕获

在当前 Ascend 实验机上运行。默认卡号为 0，使用其他卡时传入 `--device-id`。

```bash
cd /home/ma-user/work/MindJITBench/experiments
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" paper30.py fullgraph --device-id 0
```

主矩阵为 30 × 3 × 2，共 180 个隔离进程。先查看终端打印的 `fullgraph/<批次>/coverage.csv`，再用 `results.csv` 定位具体配置。每个配置下的 `capture/` 保存运行日志、逐输出误差、Trace 缓存记录和 IR。主性能批次的执行结果和加速比以 `main_status`、`main_speedup` 关联，只用于交叉统计。

每个进程先用同一前向和权重取得三份 PyNative 参考，再用同一个 JIT 实例依次执行原输入和两组换值输入。仅改变首个数据参数，浮点输入加入固定种子的扰动，嵌入索引沿末维循环移位，MoE 修改四个 token 桶。其余参数不变。逐叶检查容器、形状、类型与数值，整数精确比较，浮点要求有限且绝对与相对容差各为 1e−4，半精度各为 1e−2。三份参考结果须两两可区分，否则标记为缺少输出敏感性证据。

| 列 | 解释 |
|---|---|
| `planned / pending / failed / timeout` | 计划数、待完成、异常退出与超时。先检查 `pre_jit_failed`，输入、参考或环境错误不应解释为编译器拒绝捕获。 |
| `run_ok` | 三次 JIT 调用完成并成功导出比较记录。数值不一致仍可计入运行成功。 |
| `strict_run / strict_checked` | 仅 AST、Bytecode。前者是严格 API 下运行成功数，后者再要求全部数值核对通过且参考输出能区分输入。 |
| `trace_replay` | 仅 Trace。要求参考可区分、数值通过、同一 phase 首次构图后连续两次命中缓存，且 Python 前向调用次数为 1/0/0。缺少本地构建的缓存日志时需人工核查。 |
| `execute_ir_found / fallback_flagged` | 找到最终 execute IR 的配置数，以及其中出现 PyExecute 或 PyInterpret 文本的配置数。需回看 `audit.json`、`graphs/`、`run.log`，文本筛查不能证明完整依赖链。 |

[MindSpore 2.8.0 的 jit 接口](https://www.mindspore.cn/docs/en/r2.8.0/api_python/mindspore/mindspore.jit.html)仅对 AST 和 Bytecode 定义严格整图约束。Trace 同样传入 `fullgraph=True`，严格指标填 NA。重放检查只覆盖当前签名和所测路径。论文中报告路径级捕获前，仍须检查最终图输入至输出的依赖、主机端常量固化及图外执行。不同级别分别统计，每层分母 10，合计 30。失败任务单独核对日志。

若算子在 `workloads.py` 的 `op(*values)` 处失败，可独立运行下列对照。对照直接将 `create_op` 返回的函数传给 JIT，覆盖 10 × 6 个配置，结果目录带 `_direct_ops` 后缀，不合并到主矩阵。

```bash
"$PY" paper30.py fullgraph --direct-ops --device-id 0
```

### 第二步　代表子图与模型的全配置性能剖析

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

CPU 和 NPU Level2 采集保留 `trace_view.json` 和 `kernel_details.csv`。先核对 `results.csv` 和 JIT 稳态目录的 `numerics.json`，再分析时间线。更换负载时用 `--cases` 指定负载 ID，省略 `--configs` 即运行全部 7 种配置。

### 选择任务和续跑

```bash
"$PY" paper30.py fullgraph --list
"$PY" paper30.py fullgraph --cases ops/relu/1024 subgraph/geglu torchbench/resnet50
"$PY" paper30.py profile --cases torchbench/resnet50 --list
"$PY" paper30.py fullgraph --resume fullgraph/实际批次名 --device-id 0
"$PY" paper30.py profile --resume profiling/实际批次名 --device-id 0 --retry-failed
```

每个任务默认超时 1,800 秒，可用 `--timeout` 修改。失败后继续其他任务，存在失败时批次最终返回非零。中断后用原卡号和批次目录续跑，已记录任务默认跳过，加 `--retry-failed` 可重试失败或超时任务，旧目录改名保留。不要同时向同一批次写入。完整 IR 占用空间较大，剩余空间低于 10 GiB 时在下一任务开始前暂停。

## 算子入口性能对照

[compare_op_entries.py](compare_op_entries.py) 使用论文 10 个规模为 1024 的算子，对比公共包装函数与直接算子函数。保持主性能实验的 `fullgraph=False`、种子 0、同步计时方式和稳态均值定义。默认只测直连的 PyNative、AST、Bytecode 和 Trace，JIT 各测 O0/O1。包装入口复用论文主批次 `20261208_114721_746682` 的 metrics.csv 数据，跨批次比较可能受环境差异影响。仅在需要同批复测两种入口时加 `--paired`（每轮 140 个进程）。

```bash
cd /home/ma-user/work/MindJITBench/experiments
PY=/home/ma-user/work/miniconda/envs/minbench_env/bin/python
"$PY" compare_op_entries.py --device-id 0
```

默认 1 轮共 70 个直连进程，输出到独立的 `entry_performance/<批次>/`。可用 `--rounds 3` 独立重复三轮。只测试 Bytecode 时加 `--configs bytecode_O0 bytecode_O1`，PyNative 自动保留。小规模预检可加 `--ops relu transpose`。用 `--list` 预览任务。中断后传入 `--resume entry_performance/实际批次名` 和原卡号，若需重跑失败进程再加 `--retry-failed`。用 `--summarize entry_performance/实际批次名` 可离线重新汇总。

- `results.csv` 保留每个入口的首次、稳态、首次额外成本及核验结果。每个目录下的 `step_raw.csv` 保存全部 100 次同步耗时。
- `pairs.csv` 中的 `wrapped_over_direct` 是包装入口稳态延迟除以直连入口稳态延迟，大于 1 表示直连更快。`saved_us` 表示包装入口减直连入口的微秒差。两列 `wrapped_speedup` 和 `direct_speedup` 各以同入口、同轮次的 PyNative 为基线。
- 计时完成后另取原输入和两组换值输入的输出，与独立 PyNative 进程逐叶比较。输出保存在 x0、x1、x2 三份 NPZ 文件，核验细节见 `numerics.json`。默认查看 `direct_verified`，历史包装入口的核验字段留空。`--paired` 时另有 `verified`，表示两个入口都通过核验。失败或未完成时可能为空。先检查这列，再解释性能差异。若存在失败或核验异常，最终返回非零，保留数据。
