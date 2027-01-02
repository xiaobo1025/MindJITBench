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
| 首次报告不支持日志调用 | 6 | BART、T5 各三个条目，均指向 `logger.warning` |
| 首次报告不支持数据依赖条件 | 2 | BioGPT 的 mask 判断、Phi-4 的 LongRoPE 判断 |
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
