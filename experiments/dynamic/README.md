# 动态控制流与日志调用对 MindSpore JIT 的影响

这里的实验独立于主文第 4 节。它们复用主文模型、种子和输入构造，改变输入值或前向代码，不注册新模型，不写入主实验的计时、捕获、剖析或论文目录。主文的 249 个实例、69 个模型和 1,494 个 JIT 组合均保持不变。新结果只用于案例研究。

## 第 5 节独立成对测量

[中文案例研究](case-study-zh.md) · [22 组实验协议与复现方法](paired-protocol.md) · [分组结果](paired-results/summary.csv) · [原版与改写版配对](paired-results/pairs.csv) · [与同批 PyNative 对比](paired-results/vs-eager.csv)

2027 年 1 月 2 日的独立批次覆盖完整 BART 的 Bytecode 消融、BART 保护语句的 Trace 分支切换、完整 BioGPT 的 AST 掩码切换。以下清单和先导实验用于选例及定位，性能比较只使用新批次内部的记录。

## 现有模型能回答什么问题

[逐模型清单](inventory.csv)对齐[默认计时](../../TPDS-paper/representative/all-metrics.csv)与[独立捕获检查](../../TPDS-paper/representative/capture-selected.csv)。每种优化等级下，69 个模型的 Bytecode 严格整图检查结果如下，O0 和 O1 的分类逐模型一致。

| 严格检查结果 | 模型数 | 证据 |
|---|---:|---|
| 通过 | 53 | 前向执行和设备同步成功 |
| 严格检查异常指向日志调用 | 6 | BART、T5 各三个条目，均指向 `logger.warning` |
| 严格检查异常指向数据依赖条件 | 2 | BioGPT 的 mask 判断、Phi-4 的 LongRoPE 判断 |
| 其他不支持的函数 | 1 | Qwen3 的入口调用 |
| 运行时错误 | 7 | 拷贝、同步等错误，无法据此归因为 Python 分支 |

每行按模型计数。严格检查在遇到首个障碍时就可能退出，无法统计后续中断次数。默认模式下同一模型可能成功执行、分段执行或以不同错误退出。Trace 使用前向 MindIR 审计，没有同等严格检查。清单中 `unconfirmed` 表示未确认目标机制，不能作为无动态性的证明。

### 模型和输入

| 本地条目 | 进入前向的条件 | 主测试覆盖范围 | 适合做的对照 |
|---|---|---|---|
| huggingface/biogpt | [适配器](../model/benchmark_models/huggingface/graphmend_cases.py#L37)根据 mask 中是否有零决定传 Tensor 还是 None | 固定 [1,512]，末位为零，始终传 Tensor | 固定 token 和形状，在全一、末位零、内部与末位零三种 mask 间切换。对二值 mask、无缓存的当前 MindOne 实现，测试始终显式传 mask |
| huggingface/Phi-4-mini-instruct | [配置与替换点](../model/benchmark_models/huggingface/graphmend_cases.py#L120)调用 MindOne Phi3 的 LongRoPE。max(position_ids)+1 大于 4096 才选长因子 | 位置 0–511，只走短分支 | 固定 512 个位置，分别让最大位置加一为 512、4096、4097。仅重放真实旋转位置编码模块，用标量条件选择整组因子 |
| huggingface/bart-base、bart-large-cnn | [FP16 配置](../model/benchmark_models/huggingface/seq2seq_cases.py#L60)和[编码器保护](../model/benchmark_models/huggingface/seq2seq_models.py#L217)根据是否存在 Inf 或 NaN 决定是否裁剪整个张量 | 固定 token，未记录溢出分支命中率 | 模型级做日志与分支的交叉消融。单独提取保护语句，注入有限值、正负无穷和 NaN 验证两条路径 |
| huggingface/BartForConditionalGeneration | [同一模型类](../model/benchmark_models/huggingface/paper_cases.py#L107)，未显式转 FP16 | dtype 可能短路。日志仍存在 | 作为日志对照，不计为已验证的 FP16 分支 |
| huggingface/t5-small、t5-base、T5ForConditionalGeneration | [前向入口](../model/benchmark_models/huggingface/seq2seq_models.py#L149)连续三次日志调用 | 三个条目均在首条日志处停止严格捕获 | 保留日志频率、顺序与文本，外移至每次调用前，检查下一处障碍 |

**来源限制。** 本地 BART、T5 移植把三条警告直接放在每次前向的开头。上游 Transformers 4.52.4 的 [BART](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/bart/modeling_bart.py#L1117-L1141) 和 [T5](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/t5/modeling_t5.py#L910-L943) 有条件判断及去重日志。BioGPT 的[上游判断](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/biogpt/modeling_biogpt.py#L443-L449)也依赖注意力实现。本地适配器保留了这类写法，不能据此推断上游默认推理的日志频率或中断率。[BART 的 FP16 判断](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/bart/modeling_bart.py#L514-L518)可直接对照上游。论文中宜明确标为 MindSpore 移植和受控重放。

### 是否需要另加模型

当前最值得验证的是相同形状和 dtype 下，张量取值改变执行路径。现有四个候选条目覆盖三种条件，足以启动第 5 节。普通残差选择、模型配置、固定层数循环和 train/eval 分支不能据此算作动态输入。其他两类动态性应独立测量。

- **TorchBench** 的 [vision_maskrcnn](https://github.com/pytorch/benchmark/tree/main/torchbenchmark/models/vision_maskrcnn) 可延伸到[检测后处理](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/roi_heads.py)。[本地移植](../common/torchbench_port/models/detection.py#L52-L64)直接返回预测头输出，未执行按分数筛选和 NMS。可单列后处理重放，测空候选、少量及大量候选，验证框、类别和排序。这是数据依赖输出长度。
- **TIMM** 的 [ViT 动态分辨率](https://github.com/huggingface/pytorch-image-models/blob/main/hfdocs/source/model_api.mdx)可在 224、384、224 间切换并检查位置嵌入重采样和编译复用。[当前 ViT](../model/benchmark_models/timm/paper_models.py#L33-L46)固定 197 个位置，直接改尺寸会破坏输入约定。这是输入形状变化。
- **Hugging Face** 若继续扩展，可从 [GraphMend 表 2](https://arxiv.org/pdf/2509.16248#page=9) 的 Grounding DINO 中选混合案例。先确认实际执行路径，再区分 Tensor 条件、变长输出和算子支持。表中 PyTorch 的中断数和加速比不迁移到 MindSpore。

## 复现

在本目录执行。清单核对只需 Python 标准库。原始捕获日志保存在本机 `../fullgraph/<batch>/<model>/<config>/capture/run.log`，没有随 Git 分发。无原始日志时，默认命令仅复核已保存的分类与主表状态，不能独立重建错误原因。

```bash
python audit.py
python audit.py --raw
```

设备实验沿用本机 MindSpore 2.8.0 构建和 Ascend 环境。每个命令创建独立子进程，写入忽略版本控制的 `runs/`，失败时保留异常和已完成的检查。单卡串行执行。部分命令预期会失败，详见 pilot.csv。数值检查完成但出现 PI 编译器错误时，运行脚本返回 2。

```bash
source /home/ma-user/work/start_mindbench_env.sh
for v in original logs guard both; do
    bash run.sh bart-base "$v" bytecode --strict
done
bash run.sh t5-base logs bytecode --strict
bash run.sh bart_guard rewrite bytecode --strict
bash run.sh rope rewrite bytecode --strict
bash run.sh biogpt rewrite bytecode --strict
```

可用 `--level O1` 切换等级，去掉 `--strict` 检查默认模式。分支重放支持 `original`、`rewrite` 和 `--reverse`。每种输入的预期结果均来自同一进程、同一参数的原始 PyNative。先正序、逆序、正序逐次校验，再单独循环计时。完整 BART/T5 仅使用主测试固定输入，校验首末输出。日志外移仍计入每次前向耗时。所有探针在 JIT 前先运行 PyNative，不能把首次读数当成主文冷启动。短循环仅作诊断。

## 先导试验记录

[第 5 节独立草稿](case-study-zh.md)和[试验汇总](pilot.csv)使用 Ascend 910B2、Python 3.11、MindSpore 2.8.0 本地构建、MindOne 工作树（HEAD a327a675）。运行环境依赖与原仓库相同，BioGPT 和 Phi-4 需要本机 MindOne。部署到其他机器时，先检查 [graphmend_cases.py](../model/benchmark_models/huggingface/graphmend_cases.py) 的路径设置。

```bash
bash run.sh bart-base both bytecode --strict --restore-fp32 --cycles 99
bash run.sh bart_guard original trace
bash run.sh bart_guard original trace --reverse
bash run.sh bart_guard rewrite trace
bash run.sh rope rewrite bytecode --strict --precompute
bash run.sh biogpt rewrite ast
bash run.sh biogpt rewrite ast --strict
bash run.sh biogpt rewrite ast --strict --axes
python report.py --latest
```

- `--restore-fp32` 在图返回后把 BART 的 logits 转为 FP32。转换包含在计时中。它只能恢复接口类型，若已经损失精度，转换无法重新获得精度。
- `--axes` 把 BioGPT 注意力模块的三个两轴交换写为完整排列，包括四维的 (0,2,1,3) 和三维的 (0,2,1)。只在原始参考值计算完毕后修改子进程中的方法，不覆盖 MindOne 源文件。
- `--precompute` 在调用 LongRoPE 前算好配置决定的两组逆频率向量，在图内保留依赖位置编号的选择。
- `python report.py` 读取本机全部尝试，含脚本调试。加 `--latest` 按模型、改写、前端、优化级别和各开关保留最近一次，用于生成 pilot.csv。运行 ID 对应 runs 下目录的时间前缀。失败行的 calls=0 表示没有完整计时文件，不能据此断言未调用过模型。checks 是已记录的比较次数，包含可能失败的比较。exact_values 只比较数值，NaN 要求位置相同。replay_ok 表示通过指定输入检查，不代表已经查明图缓存复用机制。
- 验证 BART/T5 时以 PyNative 输出类型选择绝对和相对容差，FP32 均为 1e-4，FP16 均为 1e-2。其他重放均为 1e-4。steady_ms 只对成功完成 100 次的 BART 或 T5 计算，沿用后 80 次排序取中间 40 次均值。外部版本、路径、日志、编译模式或预热流程不同的两个批次不能直接计算加速比。

## 第 5.1 节的模型级修复验证

在上述 MindSpore 环境下，运行 `bash verify.sh O0` 可逐项复查改写后的严格检查。脚本遇到失败会继续检查其余模型，最后用非零退出码表示有未通过项。只复查某一项时可运行以下命令。

```bash
bash run.sh bart-large-cnn both bytecode --strict --verify-only --restore-fp32
bash run.sh biogpt rewrite bytecode --strict --verify-only --axes
bash run.sh phi4 rewrite bytecode --strict --verify-only --rope-reshape --phi-path
bash run.sh t5-small logs bytecode --strict --verify-only
bash run.sh t5-small bias bytecode --strict --verify-only
```

- `--verify-only` 跳过计时。BART 和 T5 对同一输入检查首次调用和一次重放。BioGPT 和 Phi-4 按 ABCA 检查三个输入以及返回 A 后的结果。前者改变二值掩码，后者固定长度 512，将位置编号整体平移 0、3584 或 3585，使最大位置编号加一分别为 512、4096 和 4097。Phi-4 比较完整 logits。
- 先用原模型取得 PyNative 参考，再在同一进程内复用权重进行改写。T5 的 `bias` 在外移日志的基础上用 `ops.expand_dims` 代替增加首维的切片。Phi-4 的 `rewrite` 在所有层复用相同配置下预计算的两组频率向量。
- `runs/` 保存各进程的源码副本、设置、输出比较与日志。`python report.py --latest` 中 `verified` 表示短验证通过，`calls` 只统计计时文件的行数。即使数值通过，出现 PI 编译错误也不记为整图修复成功。

[repairs.csv](repairs.csv) 汇总严格检查及单项对照，保留运行 ID，不含性能指标。`pi_error` 表示日志是否出现 PI 错误。`replay_ok` 与 `verified` 分别对应已有重放流程和新增的短验证流程。bart-base 的组合改写和 t5-base 的仅日志对照等已有记录可按运行 ID 与 [pilot.csv](pilot.csv) 交叉核对。bart-large-cnn 在启用短验证开关前运行了 4 次，比较首尾输出。Phi-4 的 `checks` 记录完整 logits 的比较次数，`ABCA` 对应短位置、阈值、越过阈值、短位置。未取得输出时保留失败状态，不填误差。

### BioGPT 的 Bytecode 内联对照

[逐项检查](biogpt-capture.csv)使用原模型的 24 个解码层和原始权重。所有改写仅作用于独立子进程，原版参考在替换方法前生成。检查覆盖无缓存、FP32、二值掩码、仅返回 logits 的推理配置，输入长度 512。A 为全一掩码，B 屏蔽最后一个位置，C 在 B 的基础上再屏蔽下标 256。每次比较完整输出，包括首次编译的输入和切回该输入后的结果。

```bash
base=(biogpt rewrite bytecode --strict --verify-only --axes)
fixed=(--slices --mask-guard --required-mask --fixed-output)
# 原模块内改写，不添加内联模块
bash run.sh "${base[@]}" "${fixed[@]}" --local-axes
bash run.sh "${base[@]}" "${fixed[@]}" --local-axes --level O1 --reverse
# 保留独立的 replay 模块，仅改变内联范围
bash run.sh "${base[@]}" "${fixed[@]}"
bash run.sh "${base[@]}" "${fixed[@]}" --inline replay
```

- `axes` 表示三处转置改为完整轴排列。默认改写把两个方法放在独立模块 `replay`。加 `--local-axes` 后保留原方法的模块与限定名。独立模块是实验脚本引入的，不能将该边界归因于上游 BioGPT。
- `--inline replay` 沿用[第 4.2.2 节的内部配置](../../TPDS-paper/representative/check_bytecode_boundary.py)。内联范围会在进程中保留，每个条件均需使用独立进程。
- `--slices` 去掉无缓存时位置编码的恒等切片，将两个掩码的扩维索引改为 reshape。`--mask-guard` 复用创建因果掩码的原始条件。`--required-mask` 直接使用适配器保证存在的掩码，保留形状检查。`--fixed-output` 在禁用其他输出时直接构造单元素元组。
- `pi_error` 和 `isolated_node_warning` 分别表示 PI 编译错误及静态分析器的 ClearIsolatedNodes 警告。默认内联策略下的完整改写在 O0 和 O1 均有此警告，涉及因果掩码构造及 arange。两档各 4 次完整输出均与参考逐元素一致。严格检查不能证明其他输入下的正确性或性能收益。

### Phi-4 的分支与索引对照

本节使用 Ascend 910B2、Python 3.11.14、MindSpore 2.8.0 本地构建（源码 afba8da321c）和 MindOne a327a675。运行时使用与主实验相同的本地 MindSpore 包。下列命令逐项运行，原版、恢复分支以及保留问题索引的对照预期会失败或记录 PI 错误。所有模型命令均跳过计时。

```bash
bash run.sh rope original bytecode --strict --verify-only
bash run.sh rope rewrite bytecode --strict --verify-only --precompute
bash run.sh rope rewrite bytecode --strict --verify-only --precompute --rope-reshape
bash run.sh phi4 rewrite bytecode --strict --verify-only
bash run.sh phi4 rewrite bytecode --strict --verify-only --rope-reshape --phi-path
bash run.sh phi4 rewrite bytecode --strict --verify-only --rope-reshape --phi-path --restore-if
```

[逐项结果](phi4-capture.csv)中，`rope` 是 LongRoPE 模块，`phi4` 是完整模型。保有主实验原始日志和本机重放日志时，可使用 `python phi_report.py` 重新汇总。原模型的两档诊断来自批次 20261221_153534_095609，计数范围为抛出条件异常之前的日志。其余行取各改写在独立进程中的最新完整记录，`must_be_call` 为日志出现次数，不能当作独立图中断数量。

- `precompute` 在图外按原公式计算频率。完整模型的 `rewrite` 自动启用该步骤。运行时仍按最大位置编号加一选择频率，输入长度、掩码和词元固定，A、B、C 对应 512、4096、4097。
- `rope_reshape` 将两处切片扩维改为 reshape 和 expand_dims。`phi_path` 在相同 32 层和原始参数上继续改写 QKV、部分旋转和重复 KV 的索引，消除无缓存路径上等长掩码的切片与原地赋值。仅取 logits，设定 `return_dict=False`，比较完整 logits，不验证可选返回字段。组合实验不能证明这些附加改动逐项必要。
- `restore_if` 保留相同的频率、扩维方式和完整模型改写，仅用原阈值的 Python 条件替换 ops.where。完整改写通过时仍有 ClearIsolatedNodes 警告，指向因果掩码与 arange。将静态分析警告和 PI 编译错误分开记录。

#### 无条件分支的最小对照

```bash
export PYTHONPATH="${MINDBENCH_MS_PACKAGE:-/home/ma-user/work/mindspore/build/package}:${PYTHONPATH:-}"
python index_probe.py indexed
python index_probe.py reshaped
```

[最小对照结果](index-probe.csv)保留实际反汇编指令和 PI 错误计数。两个进程分别检查同一组 48 元素 FP32 输入的两次调用。索引版本即使输出一致并正常退出，日志也记录了 `must be call`，须同时检查标准错误流。

本地源码提供了与实验相符的解释。下列路径相对于 MindSpore 的 `mindspore/ccsrc/frontend/jit/pi/`。这些检查用于解释该构建下的观测，未修改或重编译框架。

1. `graph_capture/graph_build.cc:1750` 将 BINARY_SUBSCR 交给 DoGetItem。第 1464–1472 行在张量路径中加载 `__getitem__`，随后以 CALL_FUNCTION 调用 DoCall。
2. 构建所用 Python 3.11 的 opcode.h 没有定义 CALL_FUNCTION。`utils/opcode_declare.h:135–137` 将缺失的指令映射到 ILLEGAL_OPCODE。`utils/opcode_util.cc:24` 将其归为 kNop。
3. `utils/opcode_util.h:84` 的 IsCall 要求 kCall。`graph_capture/graph_build.cc:672` 在此检查失败时给出与实测日志一致的错误。这个最小例子只定位出一条可触发该错误的路径。
