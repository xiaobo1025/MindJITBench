# Ascend NPU 上 MindSpore JIT 的性能与适用性研究

*Characterizing the Performance and Applicability of MindSpore JIT on Ascend NPUs*

## 摘要

即时编译（Just-in-Time Compilation，JIT）能够通过图捕获（Graph Capture）和编译优化提升深度学习模型的执行效率。然而，成功完成图捕获并不意味着一定能够获得稳态性能提升，而即使获得了性能提升，其收益也未必足以在有限的执行次数内抵消首次调用所产生的额外开销。目前，现有针对昇腾 NPU 的评估工作主要聚焦于硬件特性和工作负载性能，而深度学习编译器相关研究则主要面向其他框架和硬件平台，对于 MindSpore JIT 中上述相互关联的问题，尚缺乏充分的研究。因此，有必要针对不同工作负载和编译策略开展系统性评估，以明确图捕获在何种情况下能够转化为执行加速，以及这种加速在何种情况下能够带来累积性能收益。

为此，我们提出了 MindJITBench，一个面向昇腾 NPU 上 MindSpore JIT 的基准测试套件，包含 264 个输入实例，涵盖 13 类算子、13 个代表性子图，以及来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外对 Qwen3-0.6B 进行了评估。以 MindSpore 的 PyNative 执行模式作为基线，我们在两种编译优化等级（O0 和 O1）下对三种图捕获策略（AST、Bytecode 和 Trace）进行了评估。MindJITBench 从适用性、稳态性能和累计收益三个相互补充的维度开展评估。

在 1,584 个 JIT 组合中，1,548 个完成执行。在全部 69 个模型上，AST 和 Bytecode 在 O0 和 O1 下每档分别有 68 和 53 个模型通过严格整图检查。Trace 采用独立的单次前向 MindIR 审计，每档有 65 个模型通过。即使通过严格整图检查，AST 和 Bytecode 每档仍分别有 29 和 26 个模型未获得稳态加速。

全部 1,092 个算子组合与 74 个成功子图组合均出现稳态减速。在完成全部配置的 56 个模型中，AST、Bytecode 和 Trace 每档分别加速 33、27 和 14 个模型。CPU/NPU 时间线显示，设备任务间隙的缩短可带来端到端收益，但图调用准备及结果处理开销也可能抵消这一收益。

在 69 个模型的 382 个成功 JIT 组合中，162 个取得稳态加速。实测前 100 次调用的累计耗时均高于 PyNative。按首次与稳态延迟估计，这 162 个组合需要在首次之后再调用 113–27,781 次才能持平。MindJITBench 将捕获证据、稳态性能和成本摊销纳入同一评测协议，为不同调用预算下的配置选择提供定量依据。

**关键词**　性能表征，MindSpore，即时编译，昇腾 NPU

## 1 Introduction

深度学习框架通常提供动态图（eager execution）接口，使开发者能够以 Python 表达控制流、构造网络并逐算子执行。动态图的灵活性降低了模型开发与调试成本，但也意味着运行时需要反复处理算子参数、推导输出属性、准备内存并提交设备任务。在细粒度算子密集的程序中，主机端工作可能限制加速器接收计算任务的速度，而逐算子执行也限制了编译器观察跨算子依赖的范围。即时编译（Just-in-Time Compilation，JIT）通过在运行时捕获计算区域、形成中间表示并生成可复用的执行计划，使编译器能够分析跨算子依赖、融合计算或消除中间数据移动，并使运行时能够优化原本分散的算子下发过程，从而为提升程序执行效率提供了机会 [1, 3, 9, 10]。

然而，将动态图转换为 JIT 编译执行并不必然带来性能改善。首先，前端需要从程序中捕获可编译的计算区域，Python 控制流、函数调用链、容器对象和数据依赖行为等都可能影响捕获边界。在允许部分捕获或回退的情况下，未捕获的部分仍以逐算子形式下发。其次，即使编译产物能够被成功复用，图级优化与运行时调度所减少的开销也必须足以抵消图调用引入的数据准备、执行调度及结果处理等额外开销，才能获得稳态加速。最后，首次调用通常包含图捕获、编译和运行时资源准备等额外开销。即使 JIT 能够提供稳态加速，其收益也可能不足以在有限的执行次数内抵消首次成本。因此，同一工作负载在不同执行预算下可能适合不同的执行配置。

昇腾 NPU 及其 CANN 软件栈为研究上述问题提供了具体的系统环境。MindSpore 支持 PyNative 动态执行模式，并允许开发者通过 JIT 接口选择 AST、Bytecode 和 Trace 三种图捕获策略，以及 O0 和 O1 两种编译优化等级 [1]。已有针对 Ascend NPU 的研究通过微基准测量昇腾处理器的矩阵运算、向量运算与数据传输能力 [6]，或从算子、模型及优化策略等层次评估 MindSpore 的执行性能，以及比较同一平台上 MindSpore 与 PyTorch 的性能表现 [7, 8]。这些研究为理解 Ascend NPU 的硬件能力和软件栈性能提供了重要基础。然而，现有研究尚缺乏针对 MindSpore 不同 JIT 捕获策略与优化等级的系统性表征，尤其缺乏对图捕获能力、稳态执行性能以及首次成本摊销之间关系的深入分析。因此，有必要针对不同工作负载和编译策略开展系统性研究，以明确图捕获在何种情况下能够转化为执行加速，以及稳态加速在何种条件下能够产生累积性能收益。

为此，本文构建 MindJITBench，一个面向 Ascend NPU 上 MindSpore JIT 的多粒度表征基准，包含 264 个输入实例，涵盖 13 类算子、13 个代表性子图以及来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外对 Qwen3-0.6B 进行了评估。以 MindSpore 的 PyNative 执行模式为基线，MindJITBench 对 AST、Bytecode 和 Trace 三种图捕获策略在 O0 和 O1 两种优化等级下的执行表现进行系统性评估。具体而言，本文围绕以下三个相互关联的维度开展研究。

- **Applicability** 评估不同 JIT 策略下工作负载的执行兼容性与计算图捕获能力，刻画不同捕获策略的适用性及捕获边界。

- **Performance** 评估不同图捕获策略和优化等级下，从单个算子到完整神经网络模型的稳态执行性能，并结合 MindIR 分析与 CPU/NPU 性能剖析，揭示不同 JIT 配置产生性能提升或下降的运行时机制。

- **Profitability** 联合考虑首次调用的额外开销与稳态执行过程中的时间节省，确定 JIT 相较于 PyNative 达到盈亏平衡所需的执行次数，并评估不同执行预算下的累积性能收益及配置选择。

我们的评估揭示了执行兼容性与图捕获能力之间的差异。68 个标准模型及 Qwen3-0.6B 均能在 PyNative 下执行。对这 69 个模型，AST、Bytecode 和 Trace 在 O0 和 O1 下每档分别完成 68、57 和 66 个模型的计时。启用严格整图约束后，AST 仍有 68 个模型通过，Bytecode 则有 4 个在默认模式下能够执行的模型未能通过。Trace 不支持相同的严格整图约束。通过单次前向 MindIR 审计，我们发现 67 个生成验证图的模型中有 2 个未保留全部顶层输入到返回值的显式值依赖。

除图捕获之外，不同工作负载粒度、图捕获策略和优化等级下的稳态性能同样存在显著差异。在六种 JIT 配置各自的成功集合上，算子级和子图级工作负载的几何平均加速比分别处于 0.016–0.152× 和 0.014–0.207×。在能够于全部六种 JIT 配置下成功执行的 55 个共同标准模型上，AST 在 O0/O1 优化等级下的几何平均加速比分别为 1.229×/1.220×，Bytecode 为 1.028×/1.016×，Trace 为 0.352×/0.353×。进一步的 MindIR 与 CPU/NPU 性能剖析表明，JIT 的性能收益不仅与设备端计算优化有关，也受到主机端调度与设备任务衔接效率的影响。设备任务间隙的缩短能够带来稳态性能收益，而图调用前后的数据准备、守卫检查及结果处理等持续性开销则可能抵消这些收益。因此，成功的图捕获或更高的编译优化等级均不能保证稳态性能提升。

即使 JIT 能够带来显著的稳态加速，其额外的首次调用开销仍可能延迟累积性能收益的实现。例如，Qwen3-0.6B 在 AST-O1 配置下实现了 3.953× 的稳态加速比，但相较于 PyNative 产生了约 37.875 秒的额外首次调用开销，预计需要 499 次后续执行才能摊销首次成本。进一步的评估表明，首次成本与稳态收益之间的权衡也会影响不同 JIT 配置在有限执行预算下的相对性能，使得稳态性能最优的配置未必能够最早实现累积收益。这些发现强调了在评价 JIT 的实际收益时，同时考虑稳态执行性能和任务生命周期成本的重要性。

我们的研究结果表明，成功的图捕获并不能保证执行加速，而稳态加速也不一定能够带来累积性能收益。MindJITBench 建立了从图捕获适用性、稳态执行性能到累积性能收益的统一表征体系，为评估不同工作负载和 JIT 策略下的图捕获能力、执行性能以及开销摊销提供了系统性的基础，并为根据工作负载特征和预期执行次数选择 MindSpore JIT 配置提供了定量依据。同时，通过揭示不同捕获策略的适用性边界与运行时性能瓶颈，本文还为编译器和运行时系统的优化提供了实证参考。

本文的主要贡献如下：

（1）构建面向 Ascend NPU 的 MindSpore JIT 多粒度表征基准。 MindJITBench 在算子、子图和完整模型三个粒度建立统一的配对评测协议，系统评估不同图捕获策略与优化等级下的执行兼容性、图捕获能力、稳态性能及累积性能收益。

（2）揭示 MindSpore JIT 的适用性边界与运行时性能机制。 结合执行状态、MindIR 分析及 CPU/NPU 性能剖析，刻画不同 JIT 策略的图捕获差异，并从设备任务执行与衔接、图调用准备及结果处理等方面揭示不同配置下性能收益和性能下降的来源。

（3）刻画 MindSpore JIT 在有限执行预算下的累积性能收益。 通过联合分析首次调用成本与稳态执行收益，量化不同 JIT 配置的成本摊销条件，进一步刻画不同执行预算下的累计性能及最优配置的适用区间，为实际工作负载的 JIT 配置选择提供定量指导。

## 2 Background and Motivation

### 2.1 PyNative and JIT Execution

MindSpore 采用 Python 作为前端接口，并通过 C++ 运行时完成算子推导、内存准备与设备任务提交。在 PyNative 模式下，Python 程序按照其执行路径逐算子发起张量运算。一次典型的算子调用涉及 Python 接口处理、输出形状与数据类型推导、设备内存分配以及设备任务下发。

为减少主机端算子下发开销，MindSpore 的 PyNative 运行时采用由 PyTask、FrontendTask、DeviceTask 和 LaunchTask 组成的多级流水线，使不同算子的前端处理、属性推导、内存准备和任务下发能够异步推进。当运行时能够提前构造输出对象时，Python 可以继续发起后续算子调用；当输出信息尚未确定且后续操作依赖这些信息时，则需要等待相应处理阶段完成。尽管流水线机制能够重叠不同算子的主机端工作，但逐算子执行仍需重复处理算子调用及相关运行时任务。对于细粒度算子密集的工作负载，这些开销可能限制设备任务的供给速度，并导致设备执行过程中出现空闲间隙。

如图 1 所示，与 PyNative 逐算子调用不同，JIT 将捕获区域内的张量运算及其依赖关系组织为可复用的计算图。在复用编译产物时，可以通过图级调用触发计算图执行，而不必逐一发起其中的张量运算。这种执行方式能够减少重复的主机端处理，并为编译器进行跨算子优化提供机会。

![PyNative 与 JIT 的调度路径](figs/PyNative-JIT-dispatch.svg)

**图 1　PyNative 逐算子调度与 JIT 图级调度。** (a) PyNative 对每个算子执行推导、内存分配和任务提交。(b) 复用编译图时，主机仍需准备输入、调度计算图和处理输出。

图运行时仍需根据编译后的计算图组织算子执行与设备任务提交。此外，JIT 引入了首次图捕获与编译成本，以及图调用准备、复用条件检查、运行时调度和结果处理等持续性开销。只有当减少的主机端开销和设备端优化收益足以抵消这些额外运行时开销时，JIT 才能获得稳态性能提升。

### 2.2 Graph Capture, Optimization, and Reuse

MindSpore 2.8.0 提供 AST、Bytecode 和 Trace 三种 JIT 图捕获方式，分别从 Python 抽象语法树、运行时字节码和实际执行轨迹构建计算图。不同捕获方式在程序分析机制和可处理程序结构方面存在差异。AST 通过解析 Python 函数的抽象语法树，结合输入信息构建计算图。Bytecode 在程序运行期间分析 Python 字节码及其执行状态，将可捕获的计算区域转换为计算图。在允许部分捕获的情况下，未能转换为计算图的程序部分可以回退至 Python 执行，从而形成动态图与编译图相结合的执行方式。Trace 通过追踪 Python 程序的实际执行过程，记录其中的张量运算及其依赖关系，并据此构建计算图。其捕获过程依赖于实际执行路径及运行条件。

MindSpore 允许通过 `fullgraph` 参数约束 AST 和 Bytecode 的图捕获行为。如果为False，jit会尽可能地尝试兼容函数中的所有Python语法。如果为True，即当启用完整图捕获要求时，无法满足捕获条件的程序将执行失败；否则，框架可以通过回退机制支持更多程序结构。Trace 不提供相同的完整图捕获约束机制。完成图捕获后，计算区域被表示为 MindIR，编译器可以进一步开展类型与形状推导、表达式简化、冗余计算消除以及面向目标设备的算子选择和融合等优化。MindSpore JIT 提供 O0 和 O1 两种编译优化等级。其中，O0 保留保证功能所需的优化，而 O1 进一步启用常用编译优化和自动算子融合。捕获方式决定编译器能够处理的计算区域，优化等级则影响该区域内的编译变换与最终执行计划。JIT 的首次调用需要建立图表示、完成编译并准备运行时执行所需的资源。当后续调用满足已有编译产物的复用条件时，框架可以复用相应产物，从而避免重复捕获与编译。然而，编译产物的复用并不消除图调用过程中的持续性运行时开销。

### 2.3 Motivation

MindSpore JIT 为减少主机端调度开销和实施跨算子优化提供了机会。然而，其实际收益受到图捕获能力、运行时执行成本以及编译开销等多方面因素的共同影响。

Graph capture does not guarantee execution speedup. 不同图捕获方式所支持的程序结构及捕获边界存在差异。即使工作负载能够在 JIT 配置下成功执行，部分计算也可能未进入可优化的计算图。另一方面，即使整个目标计算区域均被成功捕获，对于单算子或计算规模较小的工作负载，有限的跨算子优化机会和主机端开销节省也可能不足以抵消图调用所引入的额外成本。因此，执行兼容性、图捕获能力与实际性能需要分别进行评估。

Execution speedup depends on both host and device behavior. JIT 的性能收益不仅取决于计算图结构是否发生变化，还取决于编译后的图如何组织运行时执行。减少主机端调度开销可能缩短设备任务之间的空闲间隙。相反，即使编译优化通过算子融合减少了设备任务数量，额外的图运行时开销或设备端执行行为的变化仍可能限制端到端性能收益。因此，仅通过图结构或编译优化等级难以判断 JIT 的实际执行性能。

Steady-state speedup does not guarantee cumulative performance benefits. JIT 通过复用编译产物获得的稳态性能收益，需要经过多次执行才能摊销额外的首次调用开销。对于具有相同稳态加速比的工作负载，其绝对单次时间节省和首次调用成本可能存在显著差异，从而导致不同的回本条件。进一步地，具有较高稳态性能的 JIT 配置也可能因首次调用成本较高，在有限执行次数下不如其他配置或 PyNative。

**动机示例（Motivating Example）。** 固定 O1，在 910B1 主实验中选取三个前向程序。先检查默认执行是否意味着整图捕获，再考察整图能否带来加速，最后把比较窗口从稳态扩展到整个任务。

| 问题 | 代表实例 | 实验观察 |
|---|---|---|
| 能执行就能整图捕获吗？ | GQA · Bytecode | 默认模式完成 100 次调用，启用严格整图约束后，首次前向在遍历键值组时失败。 |
| 整图捕获就能加速吗？ | AlexNet · AST | 严格整图检查通过。无插桩稳态延迟却从 1.254 ms 增至 1.963 ms，加速比为 0.639×。 |
| 稳态加速能让短任务更快吗？ | ResNet-50 · AST | 稳态延迟由 27.579 ms 降至 11.226 ms，但首次多用 3.496 s。实测 100 次累计耗时由 12.203 s 增至 14.070 s。 |

对 ResNet-50，每步节省约 16.353 ms，首次多付出的时间约需 214 次后续调用才能抵消。若只报告 2.457× 的稳态加速比，就会对 100 次调用的任务作出相反的配置选择。[主实验计时](metrics.csv) · [严格整图记录](capture-cases.csv)

这些因素表明，MindSpore JIT 的适用性不能仅通过图捕获成功率或稳态加速比衡量，而需要结合工作负载特征、捕获策略、编译优化等级和预期执行次数进行综合评估。这也构成了 MindJITBench 开展适用性、稳态性能和累积性能收益三个维度表征研究的主要动机。

## 3 Methodology

### 3.1 Benchmark Overview

MindJITBench 是一个面向 Ascend NPU 上 MindSpore JIT 的多粒度评测基准，旨在系统性地评估不同工作负载和 JIT 配置下的适用性、执行性能以及累积性能收益。MindJITBench 从三个计算粒度组织工作负载。

- **Operator-level** 涵盖 13 类常用算子，包括逐元素运算、归约、矩阵计算及数据操作等，用于评估基本计算单元在 JIT 执行下的性能表现。
- **Subgraph-level** 涵盖 13 个具有代表性的神经网络子图，包括残差连接、注意力机制、门控结构以及多分支计算等，用于评估跨算子优化和图级调度带来的性能影响。
- **Model-level** 包含来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外评估 Qwen3-0.6B，以考察 JIT 在完整神经网络模型上的适用性和执行性能。

用 $w$ 表示由计算结构、输入规格和模型状态确定的实例，以 $p$ 表示 PyNative。记六种 JIT 配置的集合为 $`\mathcal{J}`$，包含基线的完整配置集合为 $`\mathcal{C}`$。

```math
\begin{aligned}
\mathcal{J} &= \lbrace\mathrm{AST},\mathrm{Bytecode},\mathrm{Trace}\rbrace
              \times \lbrace\mathrm{O0},\mathrm{O1}\rbrace, \\[2pt]
\mathcal{C} &= \lbrace p\rbrace \cup \mathcal{J}.
\end{aligned}
\qquad (1)
```

对于每个工作负载，MindJITBench 在 PyNative 和六种 JIT 配置下分别进行评测。如图 2 所示，MindJITBench 通过统一的工作负载与执行协议，从三个相互关联的维度开展评估：通过执行状态与图捕获检查评估 Applicability，通过端到端计时及 CPU/NPU 性能剖析评估 Performance，并结合首次调用成本和稳态性能评估 Profitability。

![MindJITBench 评估协议](figs/Overview_MindJITBench.svg)

**图 2　MindJITBench 概述。统一的评估协议能够系统地表征 JIT 在不同工作负载粒度和执行配置下的适用性、性能和累计收益。**

### 3.2 Applicability Evaluation

MindJITBench 从执行兼容性和计算图捕获能力两个方面评估不同 JIT 策略的适用性。

**执行兼容性。** 对实例集合 $`\mathcal{W}`$，记在配置 $`c\in\mathcal{C}`$ 下完成全部 100 次同步前向的实例集合为 $`\mathcal{W}_c`$。执行覆盖率为

```math
C(c)=\frac{\lvert\mathcal{W}_c\rvert}{\lvert\mathcal{W}\rvert}.
\qquad (2)
```

**图捕获。** 图捕获检查独立于默认模式下的性能测量。对 AST 和 Bytecode，设置 `fullgraph=True`，在同一 JIT 实例上依次执行原输入和两组换值输入。三次前向均成功且完成设备同步时，记为通过严格整图检查。该判据涵盖编译与执行，失败时需结合日志区分前端拒绝与运行时异常。

Trace 采用单次前向 MindIR 审计。通过 `save_graphs=2` 保存首次前向的 `validate` 阶段图，从 `Return` 沿值依赖反向追踪，排除 `Depend` 的排序操作数和 `UpdateState` 的控制依赖。若图中仅有一个子图、无 `PyExecute` 或 `PyInterpret` 回退节点，且所有顶层输入都在返回值的依赖路径上，则记为通过。未生成验证图的实例单列。该审计仅检查所测路径的结构，无法保证所有分支都已捕获或输出数值等价。

### 3.3 Performance Evaluation

记 $`t_{w,c,i}`$ 为第 $i$ 次同步前向的端到端延迟。首次调用延迟 $`F_{w,c}`$ 包含该次计算及按需触发的初始化、捕获与编译等工作。为降低过渡阶段和偶发长尾的影响，将第 21 至 100 次调用的延迟按升序排列，记第 $j$ 个顺序统计量为 $`u_{w,c,(j)}`$。去掉两端各 20 个观测后，取中间 40 个的算术均值作为稳态延迟 $`L_{w,c}`$。

```math
\begin{aligned}
F_{w,c} &= t_{w,c,1}, \\[2pt]
L_{w,c} &= \frac{1}{40}\sum_{j=21}^{60} u_{w,c,(j)}.
\end{aligned}
\qquad (3)
```

对成功配对的实例，定义稳态加速比及其在非空集合 $A$ 上的几何平均值

```math
\begin{aligned}
S_{w,c} &= \frac{L_{w,p}}{L_{w,c}}, \\[2pt]
G_c(A) &= \exp\left(\frac{1}{\lvert A\rvert}\sum_{w\in A}\ln S_{w,c}\right).
\end{aligned}
\qquad (4)
```

加速比 $`S_{w,c}`$ 大于 1 表示加速，等于 1 表示持平，小于 1 表示减速。每个实例权重相同。比较范围决定集合 $A$ 的取法。

- 单配置统计只要求当前配置与基线均成功，取 $`A=\mathcal{W}_p\cap\mathcal{W}_c`$。
- 跨配置比较要求全部七种配置均成功，取 $`A=\bigcap_{c\in\mathcal{C}}\mathcal{W}_c`$。

在实测窗口 $`1 \le N \le 100`$ 内，累计耗时包含过渡步与长尾。累计加速比在相同总调用数 $N$ 下配对计算。

```math
\begin{aligned}
T_{w,c}(N) &= \sum_{i=1}^{N} t_{w,c,i}, \\[2pt]
R_{w,c}(N) &= \frac{T_{w,p}(N)}{T_{w,c}(N)}.
\end{aligned}
\qquad (5)
```

### 3.4 Performance Characterization

结合 MindIR 的算子和数据依赖，以及独立采集的 CPU/NPU 时间线，我们以首末设备任务为界分解 Profiler 步时。设步区间为 $`[a,b]`$，其中设备任务区间的并集为 $U$，首任务启动于 $s$，末任务结束于 $e$。记 $`\lvert U\rvert`$ 为并集时长，重叠任务仅计一次。

```math
\begin{gathered}
\begin{aligned}
T_{\mathrm{pre}} &= s-a, & T_{\mathrm{dev}} &= \lvert U\rvert, \\[2pt]
T_{\mathrm{gap}} &= e-s-\lvert U\rvert, & T_{\mathrm{post}} &= b-e.
\end{aligned}
\\[4pt]
T_{\mathrm{e2e}}=b-a=T_{\mathrm{pre}}+T_{\mathrm{dev}}+T_{\mathrm{gap}}+T_{\mathrm{post}}.
\end{gathered}
\qquad (6)
```

![设备活动区间与步时分解](figs/E2E-Latency-Breakdown.svg)

**图 3　端到端步时分解。** 首任务前、设备活动、任务间隙与末任务后四部分互不重叠。间隙只表示没有观测到设备任务的时间，可能同时发生主机处理或等待。对嵌套的 CPU 事件按重叠区间取并集。

### 3.5 Profitability Evaluation

**回本条件。** 对成功配对的 JIT 配置，定义首次额外成本 $`H_{w,c}`$ 和每次稳态节省 $`D_{w,c}`$，二者采用相同时间单位。

```math
\begin{aligned}
H_{w,c} &= F_{w,c}-F_{w,p}, \\[2pt]
D_{w,c} &= L_{w,p}-L_{w,c}.
\end{aligned}
\qquad (7)
```

若输入规格不变、编译产物持续复用，并以稳态延迟近似后续调用，则总计 $N$ 次调用的预计耗时和累计加速比为

```math
\begin{aligned}
\widehat{T}_{w,c}(N) &= F_{w,c}+(N-1)L_{w,c}, \\[2pt]
\widehat{R}_{w,c}(N) &= \frac{\widehat{T}_{w,p}(N)}{\widehat{T}_{w,c}(N)}.
\end{aligned}
\qquad (8)
```

对给定的实例与配置，简记 $`H=H_{w,c}`$、$`D=D_{w,c}`$。回本所需的后续调用数 $`K_{w,c}`$ 是满足 $`H-kD\le 0`$ 的最小非负整数 $k$。若无解则记为无穷大。

```math
K_{w,c} =
\begin{cases}
0, & H\le 0, \\[2pt]
\lceil H/D\rceil, & H>0,\quad D>0, \\[2pt]
+\infty, & H>0,\quad D\le 0.
\end{cases}
\qquad (9)
```

$K$ 仅计首次之后的调用，首次持平或领先对应的总调用数为 $`1+K`$。本文成功配对的首次额外成本均为正。

**预算下的配置选择。** 对正整数预算 $N$，在成功集合 $`\mathcal{C}_w=\lbrace c\in\mathcal{C}\mid w\in\mathcal{W}_c\rbrace`$ 中选择预计累计耗时最短的配置，允许并列。

```math
c_w^{*}(N)\in
\arg\min_{c\in\mathcal{C}_w}\;
\widehat{T}_{w,c}(N).
\qquad (10)
```

式（5）用于实测窗口内的比较。式（8）至（10）用于估计不同预算下的收益与配置切换点，超过 100 次的部分属于外推。

## 4 Evaluation

### 4.1 工作负载

**表 1　主性能实验的实例与配置。** 每个实例分别测试 PyNative 和六种 JIT 配置。

| 粒度 | 实例 | JIT 组合 | 覆盖范围 |
|---|---:|---:|---|
| 算子 | 182 | 1,092 | 13 类，每类 14 个输入规模 |
| 子图 | 13 | 78 | 残差、门控、注意力、嵌入与多分支计算 |
| 模型 | 69 | 414 | TorchBench 45 个、Hugging Face 15 个、TIMM 8 个及 Qwen3-0.6B |
| 合计 | 264 | 1,584 | 加上 264 个 PyNative 基线，共 1,848 条配置记录 |

MindJITBench 包含 264 个工作负载实例。每类算子分别取 14 个输入规模，覆盖从 1 到 8,192 的所有二次幂。表 2 给出规模参数与实际张量形状的对应关系。[逐实例附表](Performance-appendix.md)列出各实例的 PyNative 延迟及六种 JIT 配置的稳态加速比。

**表 2　算子输入规格。** 规模参数 $`n\in\lbrace 2^k\mid k=0,1,\ldots,13\rbrace`$。同一参数对不同算子代表不同的输入维度。

| 算子 | 张量形状与参数 |
|---|---|
| ReLU、NonZero、TopK | 输入 $[n]$，TopK 取 $\min(16,n)$ |
| ReduceSum、LayerNorm、Softmax | 输入 $[32,n]$，沿末维归约或归一化 |
| MatMul | $[128,n]$ 与 $[n,128]$ |
| BatchMatMul | $[4,64,n]$ 与 $[4,n,64]$ |
| Conv2D | 输入 $[1,16,1,n]$，卷积核 $[32,16,1,3]$ |
| Gather | 数据和索引均为 $[n,16]$，沿第 0 维取值 |
| Transpose、Reshape | $[n,16]\rightarrow[16,n]$ |
| Split | $[2,n]$ 沿第 0 维切分，每份长度为 1 |

子图包括 ResNet block、GEGLU、GQA、MQA、Falcon、CBAM、DARTS、Embedding mixer、Fan-out、MoE branches、NASNet cell、SENet block 和 SwiGLU，保留多算子之间的实际数据依赖。GQA、MQA 与 Falcon 使用 4×128×256 输入，CBAM 与 DARTS 使用 4×32×28×28 特征图。MoE branches 的四个专家接收固定分配的 48、24、16 与 8 个 token。

完整模型包括来自 TorchBench [2]、Hugging Face 和 TIMM 的 68 个标准模型，以及 Qwen3-0.6B，涵盖视觉分类、语音识别、语言建模、多模态学习和图像生成等任务。各模型采用基准适配器指定的默认批量和输入规格。

### 4.2 实验平台

实验在 Ascend 910B NPU 上进行，软件环境为 MindSpore 2.8.0、CANN 8.3.RC1、Python 3.11.14 和 NumPy 1.26.4。以 PyNative 为基线，分别测试 AST、Bytecode 和 Trace 在 O0、O1 下的六种 JIT 配置。各配置在独立进程中使用相同输入规格和随机种子。主实验设置 `fullgraph=False`，每次前向后同步设备。延迟、加速比与回本次数均由[无插桩计时](all-metrics.csv)计算。

图捕获按第 3.2 节独立检查。使用 MindSpore Profiler 采集 CPU/NPU 时间线，按式（6）分解步时，并结合设备任务数和主机事件的持续时间定位开销。

### 4.3 执行覆盖与图捕获

#### 4.3.1 默认执行与严格整图

![三个粒度下各策略的执行覆盖](figs/coverage.svg)

**图 4　默认模式的执行覆盖率 $C(c)$。** 

264 个 PyNative 基线全部完成。1,584 个 JIT 组合中，1,548 个完成（97.73%），36 个失败，其中 32 个来自模型，4 个来自子图。每档 AST、Bytecode 和 Trace 分别完成 68、57 和 66 个模型，56 个模型完成全部七种配置。子图失败均来自 Trace，两档下的失败位置一致。

**Embedding mixer 的查表权重未通过签名检查。** 该子图分别执行词元、位置、分段和领域四路查表，再将结果投影至共同的隐藏维度。两档优化级别的失败 IR 均指向[第一路查表](../../experiments/subgraph/embedding_mixer/source_model.py#L58)。失败节点的前两个输入分别是词元索引和形状为 2,048 × 128 的查表权重。异常栈从 `_jit_trace_end` 进入 `GetNewInputsBySignatures`，报告第 2 个实参（编号 1）的类型为 `Tensor[Float16]`。在所测实现中，`Embedding` 将权重标记为可写参数（`RW_WRITE`），而该路径收到的是普通张量，未满足写入所需的引用类型约束。故障发生在构图结束时的权重签名处理阶段。AST 和 Bytecode 的默认模式均能执行相同输入。

**MoE branches 的首次调用与缓存调用传入了不同数量的实参。** [前向函数](../../experiments/subgraph/moe_routed/source_model.py#L64)接收五个顶层参数。专家输入以及门控、上投影和下投影权重分别组成四个普通元组，第五个参数是合并投影矩阵。首次构图后，Trace 的 `_get_args_for_run` 过滤掉未标记为可变的四个元组，仅传入合并投影矩阵。固定输入再次命中缓存时，`_jit_trace_begin` 直接将原始五个参数传给 `run_graph`。执行器尝试将第二个实参写入长度为 1 的参数列表，触发 `ProcessVmArgInner` 的越界检查。两档日志均报告 `i:1 output of range:1`。越界检查发生在执行器绑定实参时，尚未进入专家分支的设备计算。

![严格整图与前向 MindIR 审计](figs/capture.svg)

**图 5　严格整图检查与 Trace 前向 MindIR 审计。** (a) AST 与 Bytecode 的严格整图通过率。(b) Trace 的前向审计通过率。[分层统计](capture-overview.csv) · [算子与子图严格执行记录](capture-cases.csv) · [模型逐项结果](model-capture.csv)

**严格整图约束对不同粒度的影响。** 图 4 统计默认模式下完成 100 次前向的比例，图 5(a) 检查选定入口在严格约束下能否执行。每档 95 个实例中，AST 通过 94 个，Bytecode 通过 66 个。两者均通过全部 13 个算子。13 个子图在默认模式下均能运行，严格模式下 AST 全部通过，Bytecode 全部在首次前向停止。两档下各子图的异常类别和最内层用户代码行一致。

**表 3　Bytecode 严格捕获停止位置的源码分类。**

| Bytecode 停止捕获的位置 | 涉及的子图 | 日志指向的表达式 |
|---|---|---|
| 分组循环 | GQA | `enumerate(zip(k_groups, v_groups))` |
| 卷积及其外层调用 | ResNet block、CBAM、DARTS、NASNet、SENet | 捷径卷积、卷积接激活、双路卷积后相加 |
| 线性投影及其输入处理 | GEGLU、SwiGLU、Fan-out、Embedding mixer、MoE branches | 门控投影、分支投影、查表接投影、专家门控投影 |
| 归一化与缩放 | Falcon、MQA | `layer_norm`、包含 `np.sqrt(HEAD_DIM)` 的缩放表达式 |

[GQA](../../experiments/subgraph/gqa/source_model.py#L66) 将四个查询头分配给两组键和值。尽管分组数固定，Bytecode 在遍历键值对的外层循环报告 `Trace loop control flow failed`。其余 12 例报告 `Unsupported function`。例如，[ResNet block](../../experiments/subgraph/resnet_block/source_model.py#L52) 的失败位置是捷径分支调用 `conv2d` 的语句，而单独测试的 Conv2D 在两档下均可整图捕获。[SENet](../../experiments/subgraph/senet_block/source_model.py#L54) 同样在捷径卷积处停止，[NASNet](../../experiments/subgraph/nasnet_cell/source_model.py#L56) 则停在首个分支的卷积与 ReLU 组合处。[SwiGLU](../../experiments/subgraph/swiglu/source_model.py#L49) 的异常定位到门控投影与 SiLU 的嵌套调用，早于门控乘法。单个算子可捕获，并不保证前端可以连续处理包含该算子的函数调用链。[逐例失败位置](failure-evidence.csv) · [日志与源码核查](Failure-notes.md)

**模型层的差异来自哪些入口？** AST 在默认与严格模式下均通过 68/69 个模型。唯一未通过的 BioGPT 在严格模式下报告 `getattr` 的输入不满足常量要求。Bytecode 在默认模式下完成 57/69 个模型，在严格模式下通过 53/69 个。新增的 4 个失败入口是 BartForConditionalGeneration、bart-base、bart-large-cnn 和 Qwen3-0.6B。前三者均停在 [BART 前向中的日志调用](../../experiments/model/benchmark_models/huggingface/seq2seq_models.py#L256)，Qwen3-0.6B 则定位到[模型调用入口](../../experiments/workloads.py#L49)。

Bytecode 的 16 个未通过模型中，7 个报告 `Unsupported function`，包括上述 4 个入口和 3 个 [T5 入口](../../experiments/model/benchmark_models/huggingface/seq2seq_models.py#L153)。Phi-4-mini-instruct 和 BioGPT 报告数据依赖的条件控制流不受支持。其余 7 个模型中，5 个报告数据复制错误，2 个报告设备流同步失败。

#### 4.3.2 Trace 单次前向 MindIR 审计

Trace 与严格整图实验采用相同的 95 个实例。所有算子均直接将算子函数传给 JIT。每档有 92 个实例生成验证图，其中 82 个通过审计，10 个缺少部分输入到返回值的显式值依赖。[算子审计](trace-ops1024.csv) · [子图审计](trace-mindir.csv) · [模型审计](model-capture.csv)

**表 4　Trace 单次前向 MindIR 审计结果。** O0 与 O1 的逐例判定一致，每档分别计数。

| 粒度 | 纳入数 | 通过 | 值依赖不完整 | 未生成验证图 |
|---|---:|---:|---:|---:|
| 算子 | 13 | 11 | 2 | 0 |
| 子图 | 13 | 6 | 6 | 1 |
| 模型 | 69 | 65 | 2 | 2 |
| 合计 | 95 | 82 | 10 | 3 |

**算子出现在图中，是否意味着其结果参与了返回值计算？** 13 个算子均完成 Trace 前向并生成验证图，但 Transpose 和 Split 未通过值依赖检查。以 Transpose 为例，输入形状为 $[1024,16]$。验证图中，`TransposeExtView` 读取该输入，`Return` 则返回 `Depend` 的结果。其值操作数是形状为 $[16,1024]$ 的张量常量，视图操作通过 `UpdateState` 连接到排序操作数。Split 也呈现相同结构，值操作数为两个张量组成的常量元组。排除排序依赖后，两者均无法从返回值追踪到输入。

**单次前向与连续执行的结果并不重合。** 69 个模型中，Phi-4-mini-instruct 与 BioGPT 均在首次前向报告涉及 `Int64` 的异常，未生成验证图。其余 67 个模型中，DistilBertForMaskedLM 通过了单次前向审计，却在默认模式的 100 次计时中[两档均超时](../../experiments/data/20261208_114721_746682/huggingface/DistilBertForMaskedLM/failures.csv)。反过来，T5ForConditionalGeneration 和 Qwen3-0.6B 均完成默认计时，但未通过值依赖检查。因此，65 个通过审计的模型中有 64 个也完成了默认计时。

两个未通过值依赖检查的模型都将词元编号作为第一个输入。T5ForConditionalGeneration 的验证图声明了编码器和解码器两组输入，但从返回值反向仅能追踪到解码器输入。Qwen3-0.6B 的验证图中，注意力掩码位于返回值的依赖路径上，使用词元编号的 `Embedding` 节点仅通过排序依赖与返回值相连。两档均出现相同现象。

**子图可能只保留部分输入的值依赖。** GQA、MQA、Falcon、CBAM、SENet 和 MoE branches 均有部分前向实参未出现在返回值的依赖路径上。以 MQA 为例，残差输入仍能到达输出，但查询和键投影权重对应的 `arg1`、`arg2` 不可达。仅检查首个输入会漏掉这类情况。MoE branches 仅保留合并投影矩阵 `arg4`，其余四组输入出现在图中作为常量。Embedding mixer 在签名处理阶段失败，无法检查返回路径。

#### 4.3.3 通过捕获检查的模型能否加速？

将各模型的捕获判定与同配置的默认模式计时[逐项配对](capture-overview.csv)，以稳态加速比 $`S_{w,c}`$ 大于 1 为加速判据。在每档优化级别下，AST 通过严格整图检查的 68 个模型中有 39 个获得稳态加速，Bytecode 为 27/53。Trace 同时通过前向审计并完成计时的 64 个模型中，仅 14 个获得稳态加速。各分母取对应检查与计时成功集合的交集。这里的加速比反映默认配置的性能，不能据此推断打开严格约束会使程序变快或变慢。

### 4.4 稳态执行性能

#### 4.4.1 全量结果与输入规模

**表 5　各配置的稳态收益。** 每格为稳态加速比 $`S_{w,c}`$ 大于 1 的实例数与计划实例数之比，括号内为配置 $c$ 在成功配对集合 $A$ 上的几何平均加速比 $`G_c(A)`$。失败项仅计入计划数。[复算数据](all-summary.csv)

| 配置 $c$ | 算子 | 子图 | 模型 |
|---|---:|---:|---:|
| AST-O0 | 0/182（0.104×） | 0/13（0.207×） | 39/69（1.221×） |
| AST-O1 | 0/182（0.104×） | 0/13（0.206×） | 39/69（1.222×） |
| Bytecode-O0 | 0/182（0.152×） | 0/13（0.134×） | 27/69（1.016×） |
| Bytecode-O1 | 0/182（0.152×） | 0/13（0.134×） | 27/69（1.005×） |
| Trace-O0 | 0/182（0.016×） | 0/13（0.014×） | 15/69（0.345×） |
| Trace-O1 | 0/182（0.016×） | 0/13（0.014×） | 15/69（0.347×） |

![各算子 14 个规模的稳态加速比](figs/operator-sizes.svg)

**图 6　13 类算子的输入规模 $n$ 与稳态加速比 $`S_{w,c}`$。** 每条曲线包含 14 个实测点，横轴按二次幂排列，纵轴为对数刻度。虚线为 O0，实线为 O1。[182 个算子实例](Performance-appendix.md#operators-182)

从 1 到 8,192，1,092 个算子组合中最高加速比为 0.407×。即使在各算子最有利的输入规模和配置下，也没有观察到快于 PyNative 的组合。

**输入规模与加速比并非单调关系。** 对每类算子分别找出 Trace 加速比最低的规模，13 类算子在 O0 和 O1 下的最低点位置逐一相同。按表 2 将规模换算为第一个输入张量的元素数后，11 类算子的最低点都出现在 512 个元素处，另外两类为 Conv2D（256）与 NonZero（2,048）。这一规律仅描述已测离散点，尚不能据此确定运行时存在固定阈值。

13 个子图的 74 个成功组合中，最高为 0.854×。在完整模型上，39/69 个入口至少有一种配置加速，其余 30 个在已完成的配置中均未加速。[子图明细](Performance-appendix.md#subgraphs-13) · [模型明细](Performance-appendix.md#models-69)

**表 6　共同成功集合 $A$ 上的几何平均加速比 $`G_c(A)`$（×）。**

| 层级 | 实例数 | AST-O0 | AST-O1 | Bytecode-O0 | Bytecode-O1 | Trace-O0 | Trace-O1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 算子 | 182 | 0.104 | 0.104 | 0.152 | 0.152 | 0.016 | 0.016 |
| 子图 | 11 | 0.208 | 0.206 | 0.158 | 0.158 | 0.014 | 0.014 |
| 标准模型 | 55 | 1.229 | 1.220 | 1.028 | 1.016 | 0.352 | 0.353 |
| 模型（含 Qwen3） | 56 | 1.246 | 1.246 | 1.017 | 1.006 | 0.365 | 0.368 |

![三个共同成功集合上的经验累积分布](figs/cdf-common.svg)

**图 7　稳态加速比 $`S_{w,c}`$ 的经验累积分布。** 横轴为对数刻度，纵轴为加速比不超过横坐标的实例比例。竖线对应 1×。模型面板包含 Qwen3。

对 56 个共同成功模型进一步按加速配置数分类，6、4、2、0 个配置加速的模型分别为 13、15、5、23 个。因此，多数模型并未在所有前端下呈现相同收益。AST-O1、Bytecode-O1 和 Trace-O1 在该集合上分别为 33/56、27/56 与 14/56 个模型加速，Trace-O1 的几何平均仅 0.368×。

#### 4.4.2 代表实例与共同成功模型的对照

![39 个工作负载的稳态加速比](figs/steady.svg)

**图 8　代表实例相对 PyNative 的稳态加速比 $`S_{w,c}`$。** 算子取规模 1,024。算子和子图采用对数纵轴，模型采用线性纵轴，虚线表示 1×，叉号表示执行失败。

**表 7　56 个共同成功模型与 13 个代表模型的稳态表现。** 分别以两组模型为集合 $A$，计算 $`G_c(A)`$。 [共同集合](common-models.csv) · [代表实例](level-summary.csv)

| 配置 $c$ | 共同模型中加速数 | 共同模型几何平均 | 代表模型中加速数 | 代表模型几何平均 |
|---|---:|---:|---:|---:|
| AST-O0 | 33/56 | 1.246× | 12/13 | 1.963× |
| AST-O1 | 33/56 | 1.246× | 12/13 | 1.912× |
| Bytecode-O0 | 27/56 | 1.017× | 11/13 | 1.432× |
| Bytecode-O1 | 27/56 | 1.006× | 11/13 | 1.409× |
| Trace-O0 | 14/56 | 0.365× | 10/13 | 0.972× |
| Trace-O1 | 14/56 | 0.368× | 10/13 | 0.981× |

13 个代表模型中有 10 个在全部配置下加速，直接用该集合估计整体加速比例会高估收益。以 Trace-O1 为例，代表集合中 10/13 个模型加速，而共同集合中只有 14/56 个。

#### 4.4.3 端到端延迟分解

![间隙缩短与图调用开销的两种情形](figs/E2E-breakdown-Example.svg)

**图 9　图调用开销与任务间隙的关系示意。** (a) 任务衔接改善带来净收益。(b) 调用开销抵消间隙缩短带来的节省。图中区间长度为示意值。

**表 8　子图在 O1 下的代表步分解（ms）。** 各时间分量的定义见式（6），步号对应原始时间线中的 `ProfilerStep#`。

| 子图 | 配置 $c$ | 步号 | $`T_{\mathrm{e2e}}`$ | $`T_{\mathrm{pre}}`$ | $`T_{\mathrm{dev}}`$ | $`T_{\mathrm{gap}}`$ | $`T_{\mathrm{post}}`$ |
|---|---|---:|---:|---:|---:|---:|---:|
| MQA | AST | 5 | 2.022 | 1.034 | 0.108 | 0.702 | 0.177 |
| MQA | Bytecode | 4 | 1.006 | 0.092 | 0.112 | 0.724 | 0.077 |
| CBAM Block | AST | 11 | 2.135 | 1.119 | 0.192 | 0.649 | 0.174 |
| CBAM Block | Bytecode | 6 | 7.729 | 0.237 | 0.150 | 6.949 | 0.393 |
| ResNet Block | PyNative | 7 | 0.352 | 0.080 | 0.087 | 0.123 | 0.061 |
| ResNet Block | Trace | 2 | 40.510 | 19.065 | 0.088 | 0.328 | 21.029 |

**Bytecode 的图调用次数随子图变化。** MQA 的 AST-O1 和 Bytecode-O1 各执行 26 个设备任务，两者的步时差为 1.016 ms，其中 0.942 ms 来自首任务之前。Bytecode-O1 的 10 步均记录到一次 `PIJitGuard`、31 次 `PyNativeFrontendTask`，未记录到 `PIJitRunGraph`。其前端任务数与 PyNative 相同。

CBAM Block 的 Bytecode-O1 每步则出现 17 次 `PIJitGuard` 和 6 次 `PIJitRunGraph`。代表步中，6 次图调用覆盖 6.309 ms。尽管设备任务从 AST-O1 的 30 个降至 27 个，设备执行时间也减少了 0.042 ms，任务间隙却增加了 6.300 ms。10 步内，Bytecode-O1 的间隙均处于 6.811–7.523 ms，AST-O1 仅为 0.618–0.877 ms。多次图调用与逐算子任务交替出现时，减少设备工作量不足以抵消任务衔接的开销。

**ResNet 与 Speech Transformer 的任务间隙缩短。**

![三个完整模型七种配置的稳态代表步分解](figs/profile6-models.svg)

**图 10　完整模型稳态代表步的时间组成。** $p$ 表示 PyNative。柱顶为插桩步时 $`T_{\mathrm{e2e}}`$（ms），三个面板分别使用独立纵轴。设备任务并集与任务间隙在实际执行中交替出现，堆叠高度表示各自的累计时间。[代表步与原始文件索引](profile6-selected.csv) · [全部步骤](profile6-steps.csv) · [复算](analyze_profile6.py) · [绘图](plot_profile6.py)

从 PyNative 切换到 AST-O1，ResNet-50 的代表步缩短 23.634 ms。任务间隙从 34.239 ms 降至 7.292 ms，设备执行时间从 5.994 ms 降至 4.931 ms，而首任务前的时间从 0.123 ms 增至 4.420 ms。任务间隙的缩减足以覆盖新增的执行准备时间。ResNet-152 也呈现这一特征，任务间隙从 104.147 ms 降至 26.665 ms。

两个模型的任务序列提供了进一步的解释。ResNet-50 的 PyNative 每步包含 53 次 `BNInfer`，每次之后紧接 4 个 `TensorMove`。六种 JIT 配置均未出现这 212 个搬运任务，其余任务的类型计数保持一致，每步任务数从 545 减至 333。ResNet-152 中，相同模式对应 155 次 `BNInfer` 和 620 个 `TensorMove`，每步任务数从 1,599 减至 979。两个模型的 PyNative 代表步中，搬运任务自身的时长之和分别仅为 0.813 和 2.727 ms。

Speech Transformer 提供了相反的任务数量变化。AST-O1 的任务数从 123 增至 129，设备执行时间从 1.029 ms 变为 1.028 ms，任务间隙却从 12.729 ms 缩至 4.495 ms，主实验仍获得 2.120× 加速。对三个模型逐一检查，六种 JIT 配置各 10 步中的最大任务间隙总量均低于该模型 PyNative 的最小值。**这三个模型共有的收益来源是设备任务衔接更紧密，任务数下降并非必要条件。**

#### 4.4.4 整图捕获成功后，哪些开销仍会抵消收益？

BERT、DCGAN 和 AlexNet 均通过 AST 与 Bytecode 的严格整图实验，三者也均通过 Trace 前向 MindIR 审计。然而，三个模型在主实验中分别只有四种、两种和零种配置获得加速。图 11 比较这三个模型在 910B2 上的执行时间线。对每个模型，六种 JIT 配置在全部稳态步中的设备任务类型及各类型计数均相同。这使我们可以在任务构成一致的条件下比较不同前端的执行开销。

![BERT、DCGAN 和 AlexNet 的稳态代表步分解](figs/profile3-models.svg)

**图 11　不同捕获方式下的稳态步时分解。** 图例与图 10 相同，各面板使用独立纵轴。柱顶标注插桩步时 $`T_{\mathrm{e2e}}`$（ms）。[代表步](profile3-selected.csv) · [全部步骤](profile3-steps.csv) · [时间线与源码核验](Profile3-notes.md)

**BERT 的任务间隙缩短，但 Trace 在末任务后仍有三次张量转换。** 与 PyNative 相比，三种 JIT 前端每步均增加 13 个 `Transpose`，任务数从 264 增至 277。AST-O1 的任务间隙从 23.592 ms 降至 7.495 ms，足以抵消首任务前新增的 2.403 ms 和设备执行增加的 0.466 ms。Bytecode-O1 和 Trace-O1 也将间隙分别缩至 9.126 和 8.700 ms。AST-O1、Bytecode-O1 和 Trace-O1 的步时分别为 15.669、19.825 和 85.583 ms。

差异主要出现在 Trace-O1 的最后一个设备任务结束之后。该区间长达 68.112 ms，其中三个 `Asnumpy` 事件覆盖 64.642 ms，占 94.9%。第一次转换在末任务完成前已经开始，这里仅计入它与该区间重叠的部分。10 个稳态步中，末任务后的时间均为 67.652–69.399 ms，其中 `Asnumpy` 覆盖 64.299–65.997 ms。即使只考虑这部分转换时间，也已超过 PyNative 的完整步时。

**DCGAN 的 AST 与 Bytecode 差距集中在首任务前。** PyNative 每步执行四次 `BNInfer`，每次紧随四次 `TensorMove`。六种 JIT 配置均省去这 16 个任务。AST-O1 和 Bytecode-O1 的设备执行时间分别为 1.023 和 1.016 ms，任务间隙分别为 0.074 和 0.090 ms，两者的代表步却相差 1.128 ms。其中 1.111 ms 来自首任务前的时间差。Bytecode-O1 的两次 `PIJitGuard` 在该区间覆盖 1.108 ms，10 步的覆盖时间均在 1.085–1.503 ms。对于设备执行仅约 1 ms 的模型，图复用前的条件检查已与设备计算耗时相当。

这一对照解释了同批次中 Bytecode 相对 AST 的额外时间。相对 PyNative，Bytecode-O1 在 910B2 插桩代表步中更快（3.090 对 3.619 ms），在 910B1 无插桩主实验中却更慢（3.070 对 2.373 ms）。两次测量的设备和插桩条件同时变化，无法仅凭守卫事件判定相对 PyNative 的排名为何改变。

**AlexNet 可节省的任务间隙很小。** PyNative 与全部 JIT 配置每步均执行 33 个设备任务。与 PyNative 相比，AST-O1 将任务间隙从 0.732 ms 缩至 0.575 ms，设备执行仅缩短 0.013 ms，首任务前却从 0.131 ms 增至 0.838 ms。Bytecode-O1 与 Trace-O1 的首任务前时间分别达到 0.987 和 3.349 ms。六种 JIT 配置共 60 步的最短准备时间为 0.838 ms，仍高于 PyNative 10 步的最大值 0.379 ms。即使能够整图执行，有限的任务衔接收益也难以抵消每次调用的准备成本。

### 4.5 首次调用成本、回本与预算相关的收益

#### 4.5.1 全量回本条件与首次成本

**实测 100 次仍未获得累计收益。** 按式（5）累加每次同步调用耗时得到 $`T_{w,c}(100)`$。1,548 个成功 JIT 组合的实测累计加速比 $`R_{w,c}(100)`$ 均低于 1×，最高为 0.997×。其中 1,166 个算子和子图组合首次与稳态延迟均高于 PyNative。382 个成功模型组合中，220 个同样无有限回本点，另 162 个的稳态单次节省 $`D_{w,c}`$ 为正，按式（9）预计需 113–27,781 次后续调用。按模型取各自最小的有限 $K$，39 个可回本模型的中位数为 294 次。

**表 9　69 个模型的首次额外成本与预计回本次数。** 首次额外成本 $`H_{w,c}`$ 的中位数取该配置所有成功模型，回本次数 $`K_{w,c}`$ 的统计仅含有限值。后续调用数不含首次。[模型成本汇总](model-costs.csv) · [逐配置数据](all-metrics.csv)

| 配置 $c$ | 成功数 | $`H_{w,c}`$ 中位数（s） | 有限回本数 | $`K_{w,c}`$ 中位数 | $`K_{w,c}`$ 范围 |
|---|---:|---:|---:|---:|---:|
| AST-O0 | 68 | 2.398 | 39 | 328 | 126–27,781 |
| AST-O1 | 68 | 2.468 | 39 | 306 | 113–13,885 |
| Bytecode-O0 | 57 | 5.116 | 27 | 958 | 576–6,956 |
| Bytecode-O1 | 57 | 4.774 | 27 | 956 | 534–17,818 |
| Trace-O0 | 66 | 4.644 | 15 | 749 | 181–14,401 |
| Trace-O1 | 66 | 4.785 | 15 | 810 | 181–4,695 |

以下固定同一组 13 个代表模型展示首次与稳态延迟如何共同影响回本条件和预算选择。

![13 个模型的首次调用延迟](figs/first-call.svg)

**图 12　PyNative 与六种 JIT 配置的首次调用延迟 $`F_{w,c}`$（s）。**

13 个模型的 PyNative 首次调用耗时为 0.505–9.795 s，JIT 首次调用耗时为 1.124–33.564 s。即便固定模型，额外开销也随配置显著变化。以 ResNet-152 为例，Bytecode-O0 比 PyNative 多耗时 24.016 s，Trace-O0 多耗时 8.737 s。两者每次稳态调用分别节省 21.165 和 48.334 ms，预计需要 1,135 和 181 次后续调用才能持平。

![13 个模型在六种 JIT 配置下的预计后续回本次数](figs/break-even.svg)

**图 13　收回首次额外成本所需的后续调用数 $`K_{w,c}`$。** 纵轴采用对数刻度，叉号表示成功执行但无有限回本点。

**表 10　13 个代表模型预计盈亏平衡所需的后续调用数 $`K_{w,c}`$。**

| 模型 | AST-O0 | AST-O1 | Bytecode-O0 | Bytecode-O1 | Trace-O0 | Trace-O1 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 233 | 265 | 796 | 845 | 14401 | 4695 |
| ResNet-50 | 210 | 214 | 662 | 789 | 363 | 387 |
| ResNet-152 | 304 | 304 | 1135 | 1088 | 181 | 181 |
| ResNeXt-50 | 212 | 232 | 707 | 868 | 278 | 277 |
| RegNet | 217 | 244 | 893 | 869 | 749 | 682 |
| EfficientNet | 266 | 254 | 1392 | 1610 | 419 | 409 |
| DenseNet | 248 | 267 | 958 | 1028 | 980 | 851 |
| MobileNetV2 | 235 | 231 | 851 | 885 | 713 | 810 |
| Speech Transformer | 302 | 294 | 1447 | 1116 | 1218 | 876 |
| Multimodal CLIP | 350 | 411 | 1268 | 956 | 2910 | 1945 |
| BERT | 186 | 169 | 690 | 711 | ∞ | ∞ |
| DCGAN | 1542 | 594 | ∞ | ∞ | ∞ | ∞ |
| AlexNet | ∞ | ∞ | ∞ | ∞ | ∞ | ∞ |

13 个模型的 78 个 JIT 组合中，66 个具有有限回本点，所需后续调用数为 169–14,401。其余 12 个组合的首次及稳态延迟均高于 PyNative，表中以 ∞ 标记。BERT 的 AST-O1 首次多耗时 2.661 s，稳态每次节省 15.757 ms，预计在首次之后再调用 169 次即可持平。DCGAN 的 AST-O1 首次仅多耗时 0.405 s，但稳态每次只节省 0.682 ms，需再调用 594 次。

**首次额外成本更低的模型，可能需要更多次调用才能回本。** 在 Trace-O0 下，ResNet-18 的首次额外成本为 2.318 s，约为 ResNet-152 的四分之一。但 ResNet-18 的稳态延迟仅从 10.531 ms 降至 10.370 ms，每次节省 0.161 ms。因此，ResNet-18 的回本阈值达到 14,401 次，约为 ResNet-152 的 80 倍。

#### 4.5.2 首次调用中的编译开销

Bytecode 的首次延迟对优化级别的响应在两个子图上尤为显著。ResNet Block 从 O0 的 19.675 s 降至 O1 的 8.863 s，CBAM Block 从 44.110 s 降至 9.845 s。放大这两个子图的首次调用时间线，主导长延迟的是嵌套在 `PIJitCapture` 内的 `GeCompileGraph`。下表列出同一采集窗口内的步时和 GE 编译区间并集，单位为秒。

**表 11　Bytecode 首步与 GE 编译时间（s）。** 步时为插桩测得的 $`T_{\mathrm{e2e}}`$，首次延迟 $`F_{w,c}`$ 取自无插桩主实验。

| Bytecode 子图 | O0 步时 | O0 GE 编译 | O1 步时 | O1 GE 编译 |
|---|---:|---:|---:|---:|
| ResNet Block | 31.292 | 30.205 | 10.613 | 9.604 |
| CBAM Block | 56.222 | 54.488 | 11.714 | 9.951 |
| MQA | 0.949 | 未观测到 | 1.029 | 未观测到 |

ResNet Block 的采集步时在两档之间相差 20.679 s，其中 GE 编译区间相差 20.601 s。CBAM Block 的两个差值分别为 44.508 s 和 44.537 s。两例中，GE 编译时间的变化均接近整步变化。MQA 同样进入 `PIJitCapture`，但两档均未出现对应的 GE 编译事件，首次调用也没有同量级的开销。

完整模型还存在与 PyNative 共有的首次开销。ResNet-50 的 PyNative 首步为 11.015 s，其中 `AscendCL@opCompile` 覆盖 10.044 s。AST-O1 首步为 14.678 s，框架编译器事件占 5.548 s，随后首次执行中的 `opCompile` 占 8.794 s。ResNet-152 的 AST-O1 编译器事件进一步增至 12.332 s，内部的 `AbstractAnalyze` 从 ResNet-50 的 3.012 s 增至 7.311 s。图分析与首次算子编译共同影响首次延迟。

**首次算子编译在时间线中的位置也随模型变化。** BERT 的 AST-O1 首步为 14.268 s，首个设备任务启动前已出现 3.997 s 的框架编译和 9.549 s 的 `opCompile`。Bytecode-O1 的 `PIJitCapture` 在首任务前覆盖 10.623 s，首步达到 19.523 s。相比之下，DCGAN 的 AST-O1 在 1.347 s 时便启动首个任务，9.714 s 的 `opCompile` 全部位于首末任务之间。其 PyNative 在同一区间也有 10.003 s 的 `opCompile`。AlexNet 的七种配置均未观测到该事件，AST-O1 和 Bytecode-O1 的首次步时分别为 1.695 和 2.523 s，其中框架编译和字节码捕获分别覆盖 1.390 和 2.248 s。

#### 4.5.3 稳态最快与最早回本

**12 个存在有限回本点的模型中，5 个的稳态最快配置与最早回本配置不同。** ResNet-18 和 ResNet-50 的 AST-O1 稳态更快，AST-O0 却更早回本。EfficientNet、MobileNetV2 和 Speech Transformer 呈现相反的次序。以 EfficientNet 为例，AST-O1 首次执行比 AST-O0 少耗时 264 ms，稳态每次调用却多耗时 0.364 ms。前者在 254 次后续调用后即可回本，后者需要 266 次。

#### 4.5.4 调用预算与累计性能

![13 个模型的累计时间预测曲线](figs/total-time.svg)

**图 14　总调用次数 $N$ 下七种配置的预计累计耗时 $`\widehat{T}_{w,c}(N)`$（s）。**

![按四种总调用次数比较最佳 JIT 与 PyNative](figs/budget-speedups.svg)

**图 15　预算 $N$ 下的最佳 JIT 预计累计加速比。** 对每个模型取六种 JIT 配置中最大的 $`\widehat{R}_{w,c}(N)`$。 [各预算的配置与预测值](budget-speedups.csv)

**总调用预算为 250、500、1,000 和 3,000 次时，分别有 8、11、12 和 12 个模型预计可获得累计收益。** BERT 在 250 次时已达到 1.086×。DCGAN 虽然有两种配置稳态加速，但在 500 次时最佳 JIT 的累计加速比仍为 0.994×，到 1,000 次时才达到 1.025×。AlexNet 在 3,000 次时仍只有 0.614×。其所有 JIT 配置的首次成本和稳态延迟均高于 PyNative，延长调用序列无法逆转这一关系。

#### 4.5.5 最优配置的适用区间

![随总调用预算变化的最优配置](figs/configuration-ranges.svg)

**图 16　预计累计耗时最短的配置 $`c_w^*(N)`$ 及其适用区间。** 横轴为总调用次数 $N$（对数刻度），标注值为对应配置开始领先的总调用次数。[区间数据](configuration-ranges.csv)

**最早回本的 JIT 配置可以在较长的调用区间内保持领先。** 在 ResNet-18 上，AST-O0 从总调用数 234 起领先，直到 12,105 次才被 AST-O1 超过。ResNet-50 上的同向切换发生在 1,828 次。MobileNetV2、Speech Transformer 和 EfficientNet 则分别在 344、503 和 727 次由 AST-O1 转为 AST-O0。其余 7 个可回本模型超过 PyNative 后均由同一配置持续领先。其中，BERT 与 DCGAN 的 AST-O1 分别从第 170 和第 595 次总调用起领先。AlexNet 在所有正整数预算下均由 PyNative 领先。

## 5 讨论

**配置选择的适用范围。** 先根据目标程序检查默认执行和捕获边界，再用同一输入规格下的首次与稳态延迟估计给定预算的累计成本。对输入规格频繁改变的服务，应按可连续复用的调用段计算预算。把不同特化图的调用次数直接相加可能低估重复编译成本。

**稳态估计的敏感性。** 作为对照，用第 2–100 步的算术均值同时替换 PyNative 和 JIT 的稳态估计。1,548 个成功配对中有 [6 个组合](steady-sensitivity.csv)改变了相对 1× 的位置，其中 4 个算子组合由减速转为加速，2 个模型组合分别向相反方向变化。算子均减速的结论限于式（3）的稳态定义。实测 100 次累计耗时直接来自逐步求和，不受该选择影响。

**预测与测量的边界。** 以实测 100 次总时间为分母，式（8）在全部成功 JIT 组合上的绝对相对误差中位数为 0.50%，第 95 百分位为 8.37%。这是使用同一序列估计参数后的窗口内检查。所有有限回本点均在测量窗口外，仍需独立长序列验证。每组目前只有一次独立进程测量，接近 1× 的差异与相邻配置的切换点可能受运行波动影响。时间线来自两个设备批次，事件重叠能够定位开销，具体优化的因果贡献仍需同设备消融。

## 6 相关工作

### 6.1 深度学习编译与图捕获

TVM 在图和算子层实施优化以适配不同硬件后端，Ansor 进一步通过搜索生成高性能张量程序 [9, 10]。这类工作研究给定计算表示以后，如何将其映射为高效的执行计划。从 Python 程序到这一表示，还需要确定哪些计算可以进入图。PyTorch 2 通过 TorchDynamo 分析 Python 字节码并捕获 FX 图，再由 TorchInductor 等后端继续编译 [3]。MindSpore 提供多种捕获前端和可独立设置的优化级别 [1]。本文固定后端与设备，在同一前向上比较前端选择和优化级别，因而可以分别观察这两个配置维度与执行覆盖、稳态加速之间的关系。

### 6.2 昇腾架构与框架性能

AIbench 通过微基准表征昇腾处理器的矩阵计算、向量计算和数据传输能力 [6]。Wang 等从算子、模型和优化技术等层次评估 MindSpore 在 Ascend 上的表现，Zhu 等比较同一平台上 MindSpore 与 PyTorch 的算子和模型性能 [7, 8]。这些工作表明，设备能力与框架组织共同决定应用性能。Hermes 进一步将运行时剖析和分层瓶颈分析用于昇腾训练作业 [4]。本文关注固定输入的推理前向，将框架和硬件保持一致，以每个用例自身的 PyNative 执行为基线。这样可以在相同的模型、输入和计时边界下，直接计算切换 JIT 配置多支付的首次时间，以及后续每一次调用可以节省的时间。

### 6.3 分层基准与有限任务成本

Deep500 将深度学习评测分为算子、网络处理、训练和分布式训练等层次，提供模块化、可复现的基准基础设施 [5]。TorchBench 通过代表性模型扩大框架 API 覆盖，支持在真实的调用组合中发现性能回归 [2]。MindJITBench 将其中与推理相关的测量组织为算子、子图和模型三个粒度，并让每个入口使用同一套配对计时协议。单算子与子图提供局部程序的执行尺度，完整模型保留应用入口和实际组合关系。本文进一步用首次额外成本与稳态单次节省估计回本阈值，并在同一调用预算下比较多个前端和优化级别。

## 7 结论

MindJITBench 在 Ascend 910B 上比较了 264 个实例的 1,584 个 JIT 组合。默认模式下 1,548 个组合完成执行，算子与子图的 1,166 个成功组合均出现稳态减速。在相同的 95 个实例上，AST 和 Bytecode 每档分别有 94 和 66 个通过严格整图检查，Trace 每档有 82 个通过独立的前向 MindIR 审计。在 56 个共同成功模型上，AST、Bytecode 和 Trace 每档分别加速 33、27 和 14 个模型。

对三个子图与六个完整模型的剖析表明，设备任务间隙缩短能否转化为稳态加速，取决于每次图调用的准备和结果处理成本。DCGAN 的 Bytecode 守卫检查耗时与设备执行相当，AlexNet 的准备开销超过节省的任务间隙，BERT 的 Trace 在图返回后反复进行张量转换。通过图捕获检查仍可能出现端到端减速。

模型层 162 个组合取得稳态加速，但实测 100 次时均未收回首次额外成本，预计需要 113–27,781 次后续调用。13 个代表模型中，10 个在全部配置下加速，BERT 和 DCGAN 的收益取决于捕获方式，AlexNet 在所有配置下均减速。66 个可回本组合需要 169 至 14,401 次后续调用，另有 12 个组合无有限回本点。即使存在可回本配置，12 个模型中仍有 5 个的稳态最快配置与最早回本配置不同。给定预期调用次数，联合比较首次与稳态延迟可以判断何时采用 JIT，以及何时保留 PyNative。

[逐实例附表](Performance-appendix.md) · [全部配对数据](all-metrics.csv) · [代表实例](metrics.csv) · [图表复算脚本](build_figures.py)

## 参考文献

1. MindSpore. *mindspore.jit*. MindSpore 2.8.0 API Documentation. [原文](https://www.mindspore.cn/docs/en/r2.8.0/api_python/mindspore/mindspore.jit.html)
2. Y. Hao et al. *TorchBench: Benchmarking PyTorch with High API Surface Coverage*. arXiv:2304.14226, 2023. [原文](https://arxiv.org/abs/2304.14226)
3. J. Ansel et al. *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*. ASPLOS, 2024. [原文](https://docs.pytorch.org/assets/pytorch2-2.pdf)
4. Y. Zhou et al. *Accelerating Model Training on Ascend Chips: An Industrial System for Profiling, Analysis and Optimization*. USENIX ATC, 2025. [原文](https://www.usenix.org/conference/atc25/presentation/zhou)
5. T. Ben-Nun et al. *A Modular Benchmarking Infrastructure for High-Performance and Reproducible Deep Learning*. IPDPS, 2019. [原文](https://arxiv.org/abs/1901.10183)
6. Y. Xiao and Z. Wang. *AIbench: A Tool for Benchmarking Huawei Ascend AI Processors*. CCF Transactions on High Performance Computing, 6, 115–129, 2024. [原文](https://link.springer.com/article/10.1007/s42514-024-00187-x)
7. B. Wang et al. *Analysis of Performance and Optimization in MindSpore on Ascend NPUs*. ICPADS, 2023, pp. 1701–1708.
8. Z. Zhu et al. *Performance Evaluation of MindSpore and PyTorch Based on Ascend NPU*. ICPADS, 2023, pp. 1826–1832.
9. T. Chen et al. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*. OSDI, 2018, pp. 578–594.
10. L. Zheng et al. *Ansor: Generating High-Performance Tensor Programs for Deep Learning*. OSDI, 2020, pp. 863–879.
