# Ascend NPU 上 MindSpore JIT 的性能与适用性研究

*Characterizing the Performance and Applicability of MindSpore JIT on Ascend NPUs*

## 摘要

深度学习框架通过即时编译（JIT）将动态图程序转换为可复用的计算图。对推理任务而言，选择 JIT 配置需要回答三个问题：前端能否捕获目标计算，图执行能否缩短单次前向延迟，以及在任务结束前能否收回首次调用的额外成本。本文提出 MindJITBench，在 Ascend 910 NPU 上以 PyNative 为基线，比较 MindSpore 的 AST、Bytecode 和 Trace 三种捕获策略及 O0、O1 两种优化等级。基准包含 249 个实例，覆盖 12 类算子、12 个子图和 69 个模型。

实验发现，Python 程序的模块边界会显著影响 Bytecode 的整图捕获能力。在 Bytecode 的两种优化等级下，均有 53/69 个模型通过严格整图检查，12 个子图却全部失败。在 O1 下保持入口和计算代码不变，仅将共享辅助模块加入允许内联的范围，便有 9 个子图通过检查。

CPU/NPU 时间线表明，JIT 可通过缩短设备任务间隙降低端到端延迟，但图调用准备和结果处理也可能抵消这一收益。全部 1,076 个成功执行的算子与子图 JIT 组合均出现稳态减速。69 个模型中有 39 个获得稳态加速，AST 在 O0 和 O1 下均加速了这 39 个模型。

实测 100 次调用后，所有完成计时的 JIT 组合的累计耗时仍高于各自的 PyNative 基线。根据首次与稳态延迟估计，获得稳态加速的 162 个模型与配置组合需在首次之后再调用 113–27,781 次才能回本。39 个获益模型中，有 9 个的稳态最快配置与预计最早回本配置不同。

**关键词**　性能表征，MindSpore，即时编译，昇腾 NPU

## 1 Introduction

深度学习框架通常提供动态图（eager execution）接口，使开发者能够以 Python 表达控制流、构造网络并逐算子执行。动态图的灵活性降低了模型开发与调试成本，但也意味着运行时需要反复处理算子参数、推导输出属性、准备内存并提交设备任务。在细粒度算子密集的程序中，主机端工作可能限制加速器接收计算任务的速度，而逐算子执行也限制了编译器观察跨算子依赖的范围。即时编译（Just-in-Time Compilation，JIT）通过在运行时捕获计算区域、形成中间表示并生成可复用的执行计划，使编译器能够分析跨算子依赖、融合计算或消除中间数据移动，并使运行时能够优化原本分散的算子下发过程，从而为提升程序执行效率提供了机会 [1, 3, 9, 10]。

然而，将动态图转换为 JIT 编译执行并不必然带来性能改善。首先，前端需要从程序中捕获可编译的计算区域，Python 控制流、函数调用链、容器对象和数据依赖行为等都可能影响捕获边界。在允许部分捕获或回退的情况下，未捕获的部分仍以逐算子形式下发。其次，即使编译产物能够被成功复用，图级优化与运行时调度所减少的开销也必须足以抵消图调用引入的数据准备、执行调度及结果处理等额外开销，才能获得稳态加速。最后，首次调用通常包含图捕获、编译和运行时资源准备等额外开销。即使 JIT 能够提供稳态加速，其收益也可能不足以在有限的执行次数内抵消首次成本。因此，同一工作负载在不同执行预算下可能适合不同的执行配置。

昇腾 NPU 及其 CANN 软件栈为研究上述问题提供了具体的系统环境。MindSpore 支持 PyNative 动态执行模式，并允许开发者通过 JIT 接口选择 AST、Bytecode 和 Trace 三种图捕获策略，以及 O0 和 O1 两种编译优化等级 [1]。已有针对 Ascend NPU 的研究通过微基准测量昇腾处理器的矩阵运算、向量运算与数据传输能力 [6]，或从算子、模型及优化策略等层次评估 MindSpore 的执行性能，以及比较同一平台上 MindSpore 与 PyTorch 的性能表现 [7, 8]。这些研究为理解 Ascend NPU 的硬件能力和软件栈性能提供了重要基础。然而，现有研究尚缺乏针对 MindSpore 不同 JIT 捕获策略与优化等级的系统性表征，尤其缺乏对图捕获能力、稳态执行性能以及首次成本摊销之间关系的深入分析。因此，有必要针对不同工作负载和编译策略开展系统性研究，以明确图捕获在何种情况下能够转化为执行加速，以及稳态加速在何种条件下能够产生累积性能收益。

为此，本文构建 MindJITBench，一个面向 Ascend NPU 上 MindSpore JIT 的多粒度表征基准，包含 249 个输入实例，涵盖 12 类算子、12 个子图和 69 个模型。以 MindSpore 的 PyNative 执行模式为基线，MindJITBench 对 AST、Bytecode 和 Trace 三种图捕获策略在 O0 和 O1 两种优化等级下的执行表现进行系统性评估。具体而言，本文围绕以下三个相互关联的维度开展研究。

- **Applicability** 评估不同 JIT 策略下工作负载的执行兼容性与计算图捕获能力，刻画不同捕获策略的适用性及捕获边界。

- **Performance** 评估不同图捕获策略和优化等级下，从单个算子到完整神经网络模型的稳态执行性能，并结合 MindIR 分析与 CPU/NPU 性能剖析，揭示不同 JIT 配置产生性能提升或下降的运行时机制。

- **Profitability** 联合考虑首次调用的额外开销与稳态执行过程中的时间节省，确定 JIT 相较于 PyNative 达到盈亏平衡所需的执行次数，并评估不同执行预算下的累积性能收益及配置选择。

我们的评估揭示了执行兼容性与图捕获能力之间的差异。69 个模型均能在 PyNative 下执行。AST、Bytecode 和 Trace 在 O0 和 O1 下每档分别完成 68、57 和 66 个模型的计时。启用严格整图约束后，AST 仍有 68 个模型通过，Bytecode 则有 4 个在默认模式下能够执行的模型未能通过。Trace 不支持相同的严格整图约束。通过单次前向 MindIR 审计，我们发现 67 个生成验证图的模型中有 2 个未保留全部顶层输入到返回值的显式值依赖。

除图捕获之外，不同工作负载粒度、图捕获策略和优化等级下的稳态性能同样存在显著差异。在六种 JIT 配置各自的成功集合上，算子级和子图级工作负载的几何平均加速比分别处于 0.018–0.158× 和 0.014–0.217×。在能够于全部六种 JIT 配置下成功执行的 56 个模型上，AST 在 O0 和 O1 下的几何平均加速比均为 1.246×，Bytecode 分别为 1.017× 和 1.006×，Trace 分别为 0.365× 和 0.368×。进一步的 MindIR 与 CPU/NPU 性能剖析表明，JIT 的性能收益不仅与设备端计算优化有关，也受到主机端调度与设备任务衔接效率的影响。设备任务间隙的缩短能够带来稳态性能收益，而图调用前后的数据准备、守卫检查及结果处理等持续性开销则可能抵消这些收益。因此，成功的图捕获或更高的编译优化等级均不能保证稳态性能提升。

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

MindSpore JIT 为减少主机端调度开销和实施跨算子优化提供了机会，但成功的图捕获并不必然带来稳态性能提升，而稳态性能提升也不一定能够转化为累积性能收益。如图 2 所示，我们固定编译优化等级为 O1，通过三个代表性工作负载说明评估 MindSpore JIT 实际收益时需要考虑的关键问题。

Graph capture does not guarantee execution speedup. 如图 2(a) 所示，AlexNet 在 AST 下通过了严格整图捕获检查，但其默认 JIT 配置下的稳态延迟为 1.963 ms，高于 PyNative 的 1.254 ms，加速比仅为 0.639×。这一现象表明，即使计算区域能够被完整捕获，跨算子优化和主机端开销节省也可能不足以抵消图调用引入的额外成本。此外，不同捕获方式在支持的程序结构与捕获边界上存在差异。因此，需要分别评估 JIT 的执行兼容性、图捕获能力及实际执行性能。

Execution speedup depends on both host and device behavior. 在 CBAM Block 中，从 AST 切换到 Bytecode 后，设备任务从 30 个减少到 27 个，稳态延迟却从 1.499 ms 增至 5.772 ms。CPU/NPU 时间线显示，Bytecode 在逐算子执行期间多次调用计算图，设备任务之间出现较长的空闲间隙。仅凭设备任务数量难以判断端到端性能，还需要考察主机如何组织和下发这些任务。[前向计时](all-metrics.csv) · [CPU/NPU 时间线](profile6-selected.csv)

Steady-state speedup does not guarantee cumulative performance benefits. 如图 2(c) 所示，ResNet-50 在 AST 下的稳态延迟从 PyNative 的 27.579 ms 降至 11.226 ms，实现了 2.457× 的加速。然而，JIT 引入了 3.496 s 的额外首次调用开销，预计需要在首次调用之后再执行 214 次才能摊销该成本。在实测的 100 次调用中，AST 的累计耗时为 14.070 s，仍高于 PyNative 的 12.203 s。因此，仅依据稳态加速比难以判断 JIT 在实际任务中的收益，还需要联合考虑首次调用成本、稳态延迟和预期执行次数。[前向计时](all-metrics.csv)

上述实例表明，MindSpore JIT 的实际收益受到图捕获能力、运行时执行效率以及首次调用成本的共同影响。这 motivates MindJITBench 从 Applicability、Performance 和 Profitability 三个相互关联的维度开展系统性表征。

## 3 Methodology

### 3.1 Benchmark Overview

MindJITBench 是一个面向 Ascend NPU 上 MindSpore JIT 的多粒度评测基准，旨在系统性地评估不同工作负载和 JIT 配置下的适用性、执行性能以及累积性能收益。MindJITBench 从三个计算粒度组织工作负载。

- **Operator-level** 涵盖 12 类常用算子，包括逐元素运算、归约、矩阵计算及数据操作等，用于评估基本计算单元在 JIT 执行下的性能表现。
- **Subgraph-level** 涵盖 12 个神经网络子图，包括残差连接、注意力机制、门控结构以及多分支计算等，用于评估跨算子优化和图级调度带来的性能影响。
- **Model-level** 包含 69 个模型，用于考察 JIT 在完整神经网络前向执行中的适用性和性能。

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

Trace 采用单次前向 MindIR 审计。通过 `save_graphs=2` 保存首次前向的 `validate` 阶段图，从 `Return` 沿值依赖反向追踪，排除 `Depend` 的排序操作数和 `UpdateState` 的控制依赖。若图中仅有一个子图、无 `PyExecute` 或 `PyInterpret` 回退节点，且所有顶层输入都在返回值的依赖路径上，则记为通过。未生成验证图的实例单列。

### 3.3 Performance Evaluation

**首次与稳态延迟。** 记 $`t_{w,c,i}`$ 为实例 $w$ 在配置 $c$ 下第 $i$ 次同步前向的端到端延迟。首次调用延迟 $`F_{w,c}`$ 取第 1 次的测量值，包含本次计算及按需触发的初始化、图捕获和编译等开销。为降低预热和偶发长尾的影响，将第 21 至 100 次调用的延迟按升序排列，去掉两端各 20 个观测值，取中间 40 个的算术均值作为稳态延迟 $`L_{w,c}`$。

**稳态加速比。** 对同一实例，用 PyNative 的稳态延迟 $`L_{w,p}`$ 除以 JIT 配置 $c$ 的稳态延迟 $`L_{w,c}`$，得到稳态加速比 $`S_{w,c}`$。该比值大于 1 表示加速，等于 1 表示持平，小于 1 表示减速。对实例集合 $A$，取各实例稳态加速比的等权几何平均值，记为 $`G_c(A)`$。

**累计加速比。** 在实测窗口 $`1 \le N \le 100`$ 内，累计耗时包含前 $N$ 次调用的全部开销，包括首次调用、过渡步和长尾延迟。在相同调用次数下计算 PyNative 与 JIT 的累计耗时之比。

```math
\begin{aligned}
T_{w,c}(N) &= \sum_{i=1}^{N} t_{w,c,i}, \\[2pt]
R_{w,c}(N) &= \frac{T_{w,p}(N)}{T_{w,c}(N)}.
\end{aligned}
\qquad (3)
```

### 3.4 Performance Characterization

我们通过 MindIR 检查算子及其数据依赖，并以首末设备任务为界划分 CPU/NPU 时间线，定位图调用、设备执行和结果处理开销。设步区间为 $`[a,b]`$，其中设备任务区间的并集为 $U$，首任务启动于 $s$，末任务结束于 $e$。记 $`\lvert U\rvert`$ 为并集时长，重叠任务仅计一次。

```math
\begin{gathered}
\begin{aligned}
T_{\mathrm{pre}} &= s-a, & T_{\mathrm{dev}} &= \lvert U\rvert, \\[2pt]
T_{\mathrm{gap}} &= e-s-\lvert U\rvert, & T_{\mathrm{post}} &= b-e.
\end{aligned}
\\[4pt]
T_{\mathrm{e2e}}=b-a=T_{\mathrm{pre}}+T_{\mathrm{dev}}+T_{\mathrm{gap}}+T_{\mathrm{post}}.
\end{gathered}
\qquad (4)
```

![设备活动区间与步时分解](figs/E2E-Latency-Breakdown.svg)

**图 3　CPU/NPU 时间线分解。** 首任务前、设备活动、任务间隙与末任务后四部分互不重叠。间隙只表示没有观测到设备任务的时间，可能同时发生主机处理或等待。对嵌套的 CPU 事件按重叠区间取并集。

### 3.5 Profitability Evaluation

**回本条件。** 对成功配对的 JIT 配置，定义首次额外成本 $`H_{w,c}`$ 和每次稳态节省 $`D_{w,c}`$，二者采用相同时间单位。

```math
\begin{aligned}
H_{w,c} &= F_{w,c}-F_{w,p}, \\[2pt]
D_{w,c} &= L_{w,p}-L_{w,c}.
\end{aligned}
\qquad (5)
```

若输入规格不变、编译产物持续复用，并以稳态延迟近似后续调用，则总计 $N$ 次调用的预计耗时和累计加速比为

```math
\begin{aligned}
\widehat{T}_{w,c}(N) &= F_{w,c}+(N-1)L_{w,c}, \\[2pt]
\widehat{R}_{w,c}(N) &= \frac{\widehat{T}_{w,p}(N)}{\widehat{T}_{w,c}(N)}.
\end{aligned}
\qquad (6)
```

对给定的实例与配置，简记 $`H=H_{w,c}`$、$`D=D_{w,c}`$。回本所需的后续调用数 $`K_{w,c}`$ 是满足 $`H-kD\le 0`$ 的最小非负整数 $k$。若无解则记为无穷大。

```math
K_{w,c} =
\begin{cases}
0, & H\le 0, \\[2pt]
\lceil H/D\rceil, & H>0,\quad D>0, \\[2pt]
+\infty, & H>0,\quad D\le 0.
\end{cases}
\qquad (7)
```

$K$ 仅计首次之后的调用，首次持平或领先对应的总调用数为 $`1+K`$。本文成功配对的首次额外成本均为正。

**预算下的配置选择。** 对正整数预算 $N$，在成功集合 $`\mathcal{C}_w=\lbrace c\in\mathcal{C}\mid w\in\mathcal{W}_c\rbrace`$ 中选择预计累计耗时最短的配置，允许并列。

```math
c_w^{*}(N)\in
\arg\min_{c\in\mathcal{C}_w}\;
\widehat{T}_{w,c}(N).
\qquad (8)
```

式（3）用于实测窗口内的比较。式（6）至（8）用于估计不同预算下的收益与配置切换点，超过 100 次的部分属于外推。

## 4 Evaluation

### 4.1 Experimental Setup

#### 4.1.1 Workloads

MindJITBench 按计算类型和数据依赖结构选取 12 类算子和 12 个子图，与 69 个完整模型共构成 249 个工作负载实例。每类算子分别取 14 个输入规模，覆盖从 1 到 8,192 的所有二次幂，表 1 给出了工作负载实例数及 JIT 配置，表 2 给出规模参数与实际张量形状的对应关系。[逐实例附表](Performance-appendix.md)列出各实例的 PyNative 延迟及六种 JIT 配置的稳态加速比。

**表 1　工作负载实例与配置。** 每个实例分别测试 PyNative 和六种 JIT 配置。

| 粒度 | 实例 | JIT 组合 | 覆盖范围 |
|---|---:|---:|---|
| 算子 | 168 | 1,008 | 12 类，每类 14 个输入规模 |
| 子图 | 12 | 72 | 残差、门控、注意力、嵌入与多分支计算 |
| 模型 | 69 | 414 | TorchBench 45 个、Hugging Face 15 个、TIMM 8 个及 Qwen3-0.6B |
| 合计 | 249 | 1,494 | 加上 249 个 PyNative 基线，共 1,743 条配置记录 |

**表 2　算子输入规格。** 规模参数 $`n\in\lbrace 2^k\mid k=0,1,\ldots,13\rbrace`$。同一参数对不同算子代表不同的输入维度。

| 算子 | 张量形状与参数 |
|---|---|
| ReLU、NonZero、TopK | 输入 $[n]$，TopK 取 $\min(16,n)$ |
| ReduceSum、LayerNorm、Softmax | 输入 $[32,n]$，沿末维归约或归一化 |
| MatMul | $[128,n]$ 与 $[n,128]$ |
| Conv2D | 输入 $[1,16,1,n]$，卷积核 $[32,16,1,3]$ |
| Gather | 数据和索引均为 $[n,16]$，沿第 0 维取值 |
| Transpose、Reshape | $[n,16]\rightarrow[16,n]$ |
| Split | $[2,n]$ 沿第 0 维切分，每份长度为 1 |

子图包括 ResNet block、GQA、MQA、Falcon、CBAM、DARTS、Embedding mixer、Fan-out、MoE branches、NASNet cell、SENet block 和 SwiGLU，保留多算子之间的实际数据依赖。GQA、MQA 与 Falcon 使用 4×128×256 输入，CBAM 与 DARTS 使用 4×32×28×28 特征图。MoE branches 的四个专家接收固定分配的 48、24、16 与 8 个 token。

69 个模型包括 TorchBench [2]、Hugging Face 和 TIMM 中的模型及 Qwen3-0.6B，涵盖视觉分类、语音识别、语言建模、多模态学习和图像生成等任务。各模型采用基准适配器指定的默认批量和输入规格。

#### 4.1.2 Platforms

实验在 Ascend 910B NPU 上进行，软件环境为 MindSpore 2.8.0、CANN 8.3.RC1、Python 3.11.14 和 NumPy 1.26.4。以 PyNative 为基线，分别测试 AST、Bytecode 和 Trace 在 O0、O1 下的六种 JIT 配置。各配置在独立进程中使用相同输入规格和随机种子。性能测试设置 `fullgraph=False`，每次前向后同步设备，记录连续 100 次调用的[端到端延迟](all-metrics.csv)。

图捕获按第 3.2 节独立检查。使用 MindSpore Profiler 采集 CPU/NPU 时间线，按式（4）计算各阶段的时间占比，并结合设备任务序列和主机事件定位开销。图 9、图 10 和表 7 采用 10 个稳态步中按时长升序排列的第 5 步展示各阶段组成。

### 4.2 Applicability

#### 4.2.1 Execution Compatibility

![三个粒度下各策略的执行覆盖](figs/coverage.svg)

**图 4　默认模式的执行覆盖率 $C(c)$。** 数值为完成 100 次同步前向的实例数与测试实例数之比。

在默认模式下，249 个工作负载实例均能在 PyNative 上完成计时，1,494 个 JIT 组合中有 1,458 个完成（97.59%）。如图 4 所示，三种捕获前端均能执行全部 168 个算子实例，而子图和模型级工作负载的执行覆盖率分别为 94.44% 和 92.27%。对于同一捕获前端，O0 和 O1 下未完成计时的工作负载集合完全一致。

模型执行失败主要集中在 Bytecode。 在每个优化等级下，AST、Bytecode 和 Trace 分别完成 68、57 和 66 个模型的计时。69 个模型中，56 个能够在全部六种 JIT 配置下执行，12 个仅能在部分配置下执行，BioGPT 在全部配置下均未完成计时。Bytecode 占模型失败组合的 75%（24/32），涉及的 12 个模型均在加载 Python 局部变量时报告异常。[失败记录](execution-failures.csv)

Trace 的子图执行失败分别发生在构图和缓存图复用阶段。 在 12 个子图中，AST 和 Bytecode 均完成全部计时，Trace 完成 10 个。Embedding mixer 在构图结束时未通过权重签名检查，而 MoE branches 能够完成首次前向，却在后续复用缓存图时因运行时实参与图参数不匹配而失败。这表明 JIT 的执行兼容性不仅受到图构建阶段的限制，还受到编译产物复用阶段的影响。[调用阶段与图参数证据](failure-evidence.csv)

#### 4.2.2 Graph Capture Capability

![严格整图与前向 MindIR 审计](figs/capture.svg)

**图 5　不同前端的图捕获能力。** (a) AST 与 Bytecode 的严格整图检查。(b) Trace 的单次前向 MindIR 审计。每档包含规模为 1,024 的 12 个算子实例、12 个子图和 69 个模型。[逐项结果](capture-selected.csv)

Bytecode 在子图上的严格整图通过率低于算子和模型。 如图 5(a) 所示，在 O0 和 O1 下，AST 和 Bytecode 分别通过 92/93 和 65/93 个实例的严格整图检查。其中，AST 通过全部 12 个算子、12 个子图以及 68 个模型的检查，而 Bytecode 虽然通过全部 12 个算子和 53 个模型的检查，却在全部 12 个子图的首次前向中停止捕获。

**表 3　Bytecode 严格整图检查的 JIT 入口与通过数。** O0 与 O1 结果一致。[入口构造](../../experiments/workloads.py) · [模型适配器](../../experiments/model/benchmark_models/torchbench/fullgraph_capture/infer_adapter.py)

| 工作负载 | 传给 JIT 的入口 | 每档通过数 |
|---|---|---:|
| 算子 | 直接传入算子函数 | 12/12 |
| 子图 | Python 函数 `workload`，向子图函数传入数据和权重 | 0/12 |
| 标准模型 | 绑定到模型实例的 `Cell.construct` 方法 | 53/68 |
| Qwen3-0.6B | 调用模型实例的 Python 函数 `forward` | 0/1 |

为分析这一差异，我们进一步检查不同工作负载的 JIT 入口及其函数调用关系。如表 3 所示，标准模型从绑定的 construct 方法进入，而子图通过独立的 Python 函数调用共享辅助模块。以 [ResNet block](../../experiments/subgraph/resnet_block/source_model.py#L51) 为例，`workload` 调用残差块函数，后者再通过独立模块 [graph_ops](../../experiments/subgraph/graph_ops.py) 中的 `conv2d` 调用框架卷积接口。Bytecode 将入口函数所属的顶层模块纳入允许内联的范围，但该规则并不自动涵盖独立导入的 graph_ops。图中断日志显示，12 个子图中有 10 个在首次调用该模块中的辅助函数时停止捕获。

扩大模块内联范围能够消除部分整图捕获障碍。 为验证上述模块边界的影响，我们在 Bytecode-O1 下开展控制实验，保持 JIT 入口、计算源码、输入及严格整图约束不变，仅调整前端内部的 allowed_inline_modules 设置，使其允许内联 graph_ops。如表 4 所示，原先在共享卷积或线性投影函数处停止捕获的 9 个子图均通过严格整图检查。

**表 4　Bytecode-O1 对模块内联范围的敏感性。** 按原配置下首次停止捕获的位置分组。[对照脚本](check_bytecode_boundary.py) · [逐项记录](bytecode-boundary.csv)

| 首次停止捕获的位置 | 原配置通过数 | 允许内联 `graph_ops` 后的通过数 |
|---|---:|---:|
| 共享卷积函数 `conv2d` | 0/5 | 5/5 |
| 共享投影函数 `linear` | 0/4 | 4/4 |
| 共享归一化函数 `layer_norm` | 0/1 | 0/1 |
| MQA 的注意力缩放、GQA 的分组循环 | 0/2 | 0/2 |
| 合计 | 0/12 | 9/12 |

其余三个子图仍存在其他捕获限制。其中，Falcon 越过共享归一化函数后，与 MQA 一样在注意力缩放涉及的 np.sqrt 处停止捕获，而 GQA 仍在分组循环处停止。上述结果表明，Bytecode 的整图捕获能力不仅与目标计算有关，还受到 Python 程序模块边界及前端内联策略的影响。

部分 Trace 验证图存在显式输入值依赖不完整的现象。 按照第 3.2 节的 MindIR 审计方法，如图 5(b) 所示，在每个优化等级下，Trace 分别有 10/12 个算子、5/12 个子图和 65/69 个模型通过审计。在全部 93 个实例中，10 个实例的部分顶层输入无法从返回值沿显式值依赖反向追踪到达，另有 3 个实例未生成验证图。以 T5ForConditionalGeneration 为例，其验证图包含编码器和解码器两组输入，但从返回值沿显式值依赖反向追踪仅能到达解码器输入。类似地，Qwen3-0.6B 中使用词元编号的 Embedding 节点仅通过排序依赖与返回值相连，而未出现在显式值依赖路径上。[分层统计](capture-overview.csv)

在通过各自捕获检查且完成默认模式计时的模型中，AST、Bytecode 和 Trace 在每个优化等级下分别仅有 39/68、27/53 和 14/64 个获得稳态加速。下一节将结合端到端延迟测量与 CPU/NPU 时间线，进一步分析不同 JIT 配置产生稳态加速或减速的原因。

### 4.3 Performance

#### 4.3.1 Performance across Workload Granularities

稳态加速仅出现在模型级工作负载中。在成功执行的 1,458 个 JIT 组合中，全部 1,008 个算子组合和 68 个子图组合均出现稳态减速。相比之下，382 个成功执行的模型组合中有 162 个获得加速，涉及 69 个模型中的 39 个。其中，AST 在 O0 和 O1 下均加速了这 39 个模型。

![三个粒度共同成功集合的稳态加速比经验累积分布](figs/cdf-common.svg)

**图 6　稳态加速比 $`S_{w,c}`$ 的经验累积分布。** 每个面板仅包含六种 JIT 配置均完成计时的实例。横轴采用对数刻度，曲线在 1× 处的纵坐标为未获得加速的实例比例。[逐实例结果](Performance-appendix.md)

图 6 显示，同一前端的 O0 和 O1 曲线大体重合，三个前端的曲线却明显分离。在 56 个共同成功模型上，每档 AST、Bytecode 和 Trace 分别加速 33、27 和 14 个模型。只有 13 个模型在六种配置下均获得加速，另有 20 个模型仅在部分配置下加速，23 个模型始终较慢。

**表 5　共同成功集合上的几何平均加速比（×）。** 前端之间在相同实例上比较。[各配置成功集合与共同集合统计](all-summary.csv)

| 层级 | 实例数 | AST-O0 | AST-O1 | Bytecode-O0 | Bytecode-O1 | Trace-O0 | Trace-O1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 算子 | 168 | 0.106 | 0.106 | 0.158 | 0.157 | 0.018 | 0.018 |
| 子图 | 10 | 0.221 | 0.219 | 0.171 | 0.171 | 0.014 | 0.014 |
| 模型 | 56 | 1.246 | 1.246 | 1.017 | 1.006 | 0.365 | 0.368 |

切换捕获前端带来的稳态延迟差异大于切换优化等级。 对每个模型，我们固定优化等级，计算三个前端中最长与最短稳态延迟之比。该比值在 O0 和 O1 下的中位数分别为 2.72 和 2.75。固定前端比较 O0 和 O1 时，即使对每个模型取三个前端中最大的档间延迟比，其中位数也仅为 1.04。将比较限定于 AST 和 Bytecode 后，仍有 50/56 个模型在两档下的前端间差异均大于档间差异。

优化等级对最优执行方式的选择同样影响有限。56 个共同成功模型中，54 个模型在 O0 和 O1 下的最快 JIT 前端一致，其余两个模型的所有 JIT 配置均慢于 PyNative。分别在两个优化等级下将 PyNative 纳入比较后，全部 56 个模型的最快执行方式均保持不变。其中，AST 在 32 个模型上取得最低稳态延迟，PyNative 在 23 个模型上最快，Trace 仅在 ResNet-152 上最快。[逐实例计时](all-metrics.csv) · [配对数据](optimization-pairs.csv) · [复算脚本](analyze_optimization.py)

![各算子 14 个规模的稳态加速比](figs/operator-sizes.svg)

**图 7　12 类算子的输入规模 $n$ 与稳态加速比。** 每条曲线包含 14 个实测点，横轴按二次幂排列，纵轴为对数刻度。虚线为 O0，实线为 O1。[168 个算子实例](Performance-appendix.md#operators-168)

单算子的稳态减速贯穿全部测试规模。如图 7 所示，在 1 至 8,192 的规模范围内，算子的最高加速比仅为 0.407×。Trace 的性能还呈现跨算子重复出现的局部低谷。按表 2 将规模换算为第一个输入张量的元素数，12 类算子中有 10 类在 512 个元素处取得最低加速比，其余两类为 Conv2D（256）与 NonZero（2,048）。两档的最低点位置逐一相同。即使将多个算子组合为子图，68 个成功组合的最高加速比也仅为 0.854×。

#### 4.3.2 Paired Comparison of O0 and O1

提高优化等级并不普遍带来稳态性能改善。 固定工作负载与捕获前端，以 O0 的稳态延迟为基准，共得到 729 对 O0/O1 结果，包括 504 对算子、34 对子图和 191 对模型。其中，564 对（77.4%）的稳态延迟变化幅度不超过 5%，76 对降低超过 5%，89 对增加超过 5%。在全部 729 对结果中，切换优化等级均未改变 JIT 相对于 PyNative 的加速或减速方向。

![同一模型和前端从 O0 切换至 O1 的稳态延迟变化](figs/optimization-pairs.svg)

**图 8　191 对模型与前端组合的稳态延迟变化率。** 每个点对应一个模型在该前端下的一对测量，负值表示 O1 更快。右侧按变化率统计配对数，阴影所示的 ±5% 仅用于描述变化幅度。[全部配对](optimization-pairs.csv)

如图 8 所示，191 对模型结果中有 156 对（81.7%）的延迟变化在 ±5% 以内，12 对降低超过 5%，23 对增加超过 5%。根据 MindSpore 2.8.0 的 JIT 接口说明 [1]，O1 在 `ms_backend` 上启用常用优化和自动算子融合。为考察融合在不同模型上如何改变执行路径，我们固定 AST 前端，比较 Qwen3-0.6B 和 ResNet-50。两者在 O0 下均已快于 PyNative，但切换至 O1 后，前者的稳态延迟进一步降低了 32.3%，后者仅降低了 0.4%。

优化等级对稳态性能的影响还随捕获前端而变化。在 56 个共同成功模型中，25 个模型至少有一个前端的稳态延迟变化幅度超过 5%。其中，DCGAN、ResNeSt 和 Multimodal CLIP 在不同前端下同时出现超过 5% 的性能改善与退化。例如，从 O0 切换至 O1 后，ResNeSt 在 AST 下的稳态延迟降低了 8.3%，在 Bytecode 下却增加了 8.6%。这一结果表明，即使工作负载保持不变，优化等级的性能收益仍可能因捕获前端而异。

**表 6　AST 下优化等级对后端图和设备任务的影响。** GraphKernel 节点数取自 `graph_build` 阶段，设备任务数在各自的稳态步中保持不变。[稳态延迟](all-metrics.csv) · [IR 节点与设备任务统计](optimization-ops.csv)

| 模型 | 优化等级 | 后端 GraphKernel 节点数 | 每步设备任务数 | 稳态延迟（ms） |
|---|---|---:|---:|---:|
| Qwen3-0.6B | O0 | 0 | 1,866 | 37.987 |
| Qwen3-0.6B | O1 | 372 | 931 | 25.712 |
| ResNet-50 | O0 | 0 | 333 | 11.272 |
| ResNet-50 | O1 | 0 | 333 | 11.226 |

Qwen3 的门控前馈层展示了从图变换到设备执行的对应关系。两档的 `validate` 图中均有 28 处 SiLU 的输出直接参与逐元素乘法。O0 的后端图保留了这 28 对独立节点，O1 将其合并为 28 个 `GraphKernel_SiLU_Mul_fusion` 节点，设备时间线中每步也恰好出现 28 个同名任务。归一化路径上，O0 中的 113 个独立 `Rsqrt` 节点在 O1 中也不再单独出现，取而代之的是 113 个 `GraphKernel_Div_Add_Rsqrt_Mul_Cast_Mul_split` 节点。两档每步的矩阵乘任务均为 197 个，FlashAttentionScore 均为 28 个。可见，设备任务数近乎减半的同时，主要矩阵乘和注意力任务的数量保持不变。

设备任务的减少同时伴随着设备活动时间和任务间隙的缩短。从 O0 切换至 O1 后，Qwen3 的设备活动时间与任务间隙总时长的中位数分别降低了 40.1% 和 34.7%。在各自的 10 个稳态步中，O1 下这两项指标的最大值均低于 O0 下对应的最小值。这表明，该模型在 O1 下的性能改善同时伴随着设备执行和任务衔接开销的下降。

ResNet-50 在两档的后端图中均保留了 53 个卷积、53 个 `BNInfer` 和 49 个 ReLU 节点。两档均未出现 GraphKernel 节点，设备任务的类型和数量也相同。这两个案例说明，O1 的融合收益与模型中可匹配的算子组合有关。Qwen3 在多个网络层中重复匹配了融合模式，ResNet-50 则未出现进一步的任务合并。

设备任务构成保持不变时，优化等级仍可能影响端到端延迟。Vision Transformer 在 Bytecode 下的稳态延迟从 O0 的 4.643 ms 增至 O1 的 5.309 ms，增幅为 14.3%。两档下每步均执行 97 个设备任务，并记录一次 PIJitRunGraph 调用，设备任务类型和数量保持一致。设备活动时间和任务间隙总时长的中位数分别仅增加 0.7% 和 2.0%。这些结果表明，仅凭设备任务的类型、数量及执行时间，难以充分解释优化等级之间的端到端性能差异。[ViT 逐步调度记录](optimization-regression.csv)

上述结果表明，设备任务数量的减少既非获得稳态加速的必要条件，也非充分条件。任务之间的衔接效率以及主机端的任务组织方式同样影响端到端性能。

#### 4.3.3 Device Task Scheduling and End-to-End Latency

Qwen3 的设备任务数和稳态延迟随优化等级同时下降。切换捕获前端时，两者却可能向相反方向变化。表 7 对比了两个子图从 AST 切换至 Bytecode 后的变化。

**表 7　O1 下子图的稳态延迟与任务调度特征。** 首任务前与任务间隙两列分别给出对应阶段在时间线中的占比。`PIJitRunGraph` 仅适用于 Bytecode，表中用“—”表示不适用。[稳态延迟](all-metrics.csv) · [调度事件](profile6-selected.csv)

| 子图 | 前端 | 稳态延迟（ms） | 设备任务数 | 每步图调用数（`PIJitRunGraph`） | 首任务前 | 任务间隙 |
|---|---|---:|---:|---:|---:|---:|
| MQA | AST | 1.411 | 26 | — | 51.1% | 34.7% |
| MQA | Bytecode | 0.524 | 26 | 0 | 9.2% | 72.0% |
| CBAM Block | AST | 1.499 | 30 | — | 52.4% | 30.4% |
| CBAM Block | Bytecode | 5.772 | 27 | 6 | 3.1% | 89.9% |

MQA 和 CBAM Block 均未通过 Bytecode 严格整图检查，但在默认模式下呈现出不同的执行路径。MQA 在 Bytecode 下的 10 个稳态步中均未出现 `PIJitRunGraph` 事件，每步的 31 次前端任务与 PyNative 一致。从 AST 切换到 Bytecode 后，设备任务数保持在 26 个，任务间隙总时长仅增加 3.1%，而首任务前的准备耗时降低了 91.1%。相对于 AST，MQA 的稳态延迟降低了 62.8%。

局部图调用与逐算子执行交替出现时，任务间隙可能大幅增加。 CBAM Block 在 Bytecode 下每步有 6 次图调用与逐算子任务交替出现。与 AST 相比，设备任务从 30 个减至 27 个，设备活动时间缩短了 22.0%，但任务间隙总时长增至原来的 10.7 倍，占时间线的 89.9%。最终，Bytecode 的稳态延迟达到 AST 的 3.85 倍。

![ResNet 与 Speech Transformer 的调度特征和稳态加速比](figs/profile6-models.svg)

**图 9　O1 下三个模型的时间线组成与稳态加速比。** 条形按各阶段在时间线中的占比绘制，右侧数值为相对 PyNative 的稳态加速比。[分阶段事件](profile6-selected.csv) · [稳态加速比](all-metrics.csv)

设备任务间隙的缩短可以在任务数量未减少的情况下带来稳态加速。 如图 9 所示，从 PyNative 切换到 AST-O1 后，ResNet-50 和 ResNet-152 分别省去了 212 和 620 个紧随 BNInfer 的 TensorMove 任务，获得 2.457× 和 1.899× 加速。相比之下，Speech Transformer 的设备任务数从 123 个增加至 129 个，设备活动时间变化不足 0.1%，任务间隙总时长却缩短了 64.7%，稳态加速比达到 2.120×。对三个模型逐一检查，AST-O1 在 10 个稳态步中的最大任务间隙总时长均低于 PyNative 的最小值。[逐步调度记录](profile6-steps.csv)

#### 4.3.4 Runtime Overheads Limiting JIT Speedup

首任务前的准备开销会影响不同前端的性能排名。 在第 4.3.1 节的 56 个共同成功模型中，仅 ResNet-152 在 Trace 下取得最低稳态延迟。图 9 显示，AST-O1 在 ResNet-50 上快于 Trace-O1，在 ResNet-152 上却慢于 Trace-O1。对每个模型，两个前端的设备任务类型和数量完全相同。以 AST-O1 为基准，Trace-O1 在 ResNet-50 上的首任务前耗时增加了 57.5%，在 ResNet-152 上却缩短了 70.7%。在 ResNet-152 上，两个前端的设备活动时间和任务间隙总时长相差均不足 3%，而 AST 的首任务前区间有 83.2% 被 `PrepareStoreData` 事件占用。

图调用前后的开销还可能抵消设备端的收益。BERT 和 AlexNet 均通过三种前端各自的捕获检查。对每个模型，三种前端在 O1 下的设备任务类型和计数均相同，但图 10 显示，两个模型的主要开销出现在图执行的不同阶段。

![BERT 和 AlexNet 的时间线组成及稳态加速比](figs/profile3-models.svg)

**图 10　O1 下 BERT 和 AlexNet 的时间线组成与稳态加速比。** 图例与图 9 相同。[分阶段事件](profile3-selected.csv) · [稳态加速比](all-metrics.csv)

首任务前的运行时准备开销限制了 AlexNet 的稳态性能。 PyNative 与三个 JIT 前端每步均执行 33 个设备任务。从 PyNative 切换到 AST-O1 后，设备活动时间和任务间隙均有所缩短，但首任务前的准备耗时增至原来的 6.4 倍，新增开销超过了前两项节省的时间。该阶段占比由 8.0% 升至 38.4%，稳态延迟从 1.254 ms 增至 1.963 ms。Bytecode-O1 和 Trace-O1 的首任务前占比分别为 43.3% 和 51.9%，也均慢于 PyNative。

BERT 在 Trace 下的主要开销出现在最后一个设备任务之后。 与 PyNative 相比，三种 JIT 前端均将 BERT 的任务间隙总时长缩短了 60% 以上。AST-O1 和 Bytecode-O1 分别获得 2.513× 和 1.876× 加速，而 Trace-O1 的加速比仅为 0.326×。在 Trace 的时间线中，末任务后的处理占 79.6%，其中三个 Asnumpy 事件覆盖该区间的 94.9%。因此，Trace 下的性能退化主要集中于设备执行结束后的结果处理阶段。

MindSpore JIT 的稳态性能收益来自后端图优化与运行时任务组织两个方面。前者通过算子融合等图变换减少设备端工作量，后者通过改变任务下发与衔接方式缩短设备任务间隙。然而，图调用前后的运行时准备与结果处理也可能抵消这些收益。对于获得稳态加速的配置，下一节将进一步分析其单次时间节省能否在有限调用次数内摊销首次调用成本。

### 4.4 Profitability

#### 4.4.1 First-invocation Cost

优化等级对首次调用和稳态执行的影响可以相差很大。如表 8 所示，从 Bytecode-O0 切换到 Bytecode-O1 后，ResNet Block 和 CBAM Block 的首次调用延迟分别降低了 55.0% 和 77.7%，稳态延迟变化幅度却均不足 4%。

**表 8　Bytecode 的首次调用延迟与 GE 编译占比。** GE 编译占比为首次前向时间线中 `GeCompileGraph` 事件区间并集所占的比例。[首次延迟](all-metrics.csv) · [编译事件](profile6-selected.csv)

| 子图 | O0 首次延迟（s） | O1 首次延迟（s） | O0 GE 编译占比 | O1 GE 编译占比 |
|---|---:|---:|---:|---:|
| ResNet Block | 19.675 | 8.863 | 96.5% | 90.5% |
| CBAM Block | 44.110 | 9.845 | 96.9% | 84.9% |

两个子图的首次调用都以嵌套在 `PIJitCapture` 内的 GE 编译为主。切换至 O1 后，GE 编译区间明显缩短，而稳态复用时无需重复这一过程。因此，稳态延迟接近的配置仍可能具有不同的成本摊销条件。

完整模型的首次调用还包含 PyNative 和 JIT 共有的算子编译开销。以 ResNet-50 为例，PyNative 与 AST-O1 的首次调用延迟分别为 9.452 s 和 12.948 s。两条时间线中都出现了 `AscendCL@opCompile`，分别覆盖首次调用区间的 91.2% 和 59.9%。AST-O1 还需进行框架图编译，该阶段占 37.8%。因此，评价 JIT 需要额外摊销的成本时，应扣除同一工作负载的 PyNative 首次延迟，得到式（5）中的首次额外成本。

#### 4.4.2 Break-even Analysis

**实测 100 次仍未获得累计收益。** 按式（3）累加每次同步调用耗时得到 $`T_{w,c}(100)`$。1,458 个成功 JIT 组合的实测累计加速比 $`R_{w,c}(100)`$ 均低于 1×，最高为 0.997×。其中 1,076 个算子和子图组合首次与稳态延迟均高于 PyNative。382 个成功模型组合中，220 个同样无有限回本点，另 162 个的稳态单次节省 $`D_{w,c}`$ 为正，按式（7）预计需 113–27,781 次后续调用。按模型取各自最小的有限 $K$，39 个可回本模型的中位数为 294 次。

**表 9　69 个模型的首次额外成本与预计回本次数。** 首次额外成本 $`H_{w,c}`$ 的中位数取该配置所有成功模型，回本次数 $`K_{w,c}`$ 的统计仅含有限值。后续调用数不含首次。[模型成本汇总](model-costs.csv) · [逐配置数据](all-metrics.csv)

| 配置 $c$ | 成功数 | $`H_{w,c}`$ 中位数（s） | 有限回本数 | $`K_{w,c}`$ 中位数 | $`K_{w,c}`$ 范围 |
|---|---:|---:|---:|---:|---:|
| AST-O0 | 68 | 2.398 | 39 | 328 | 126–27,781 |
| AST-O1 | 68 | 2.468 | 39 | 306 | 113–13,885 |
| Bytecode-O0 | 57 | 5.116 | 27 | 958 | 576–6,956 |
| Bytecode-O1 | 57 | 4.774 | 27 | 956 | 534–17,818 |
| Trace-O0 | 66 | 4.644 | 15 | 749 | 181–14,401 |
| Trace-O1 | 66 | 4.785 | 15 | 810 | 181–4,695 |

69 个模型的 PyNative 首次调用延迟为 0.135–13.248 s，382 个成功 JIT 组合的首次调用延迟为 0.386–341.369 s。为便于逐项比较，图 11–15 展示同一组 12 个模型。本节的预算分析覆盖全部 69 个模型。

![12 个模型的首次调用延迟](figs/first-call.svg)

**图 11　PyNative 与六种 JIT 配置的首次调用延迟 $`F_{w,c}`$（s）。**

即便固定模型，额外开销也随配置显著变化。以 ResNet-152 为例，Bytecode-O0 比 PyNative 多耗时 24.016 s，Trace-O0 多耗时 8.737 s。两者每次稳态调用分别节省 21.165 和 48.334 ms，预计需要 1,135 和 181 次后续调用才能持平。

![12 个模型在六种 JIT 配置下的预计后续回本次数](figs/break-even.svg)

**图 12　收回首次额外成本所需的后续调用数 $`K_{w,c}`$。** 纵轴采用对数刻度，叉号表示成功执行但无有限回本点。

BERT 的 AST-O1 首次多耗时 2.661 s，稳态每次节省 15.757 ms，预计在首次之后再调用 169 次即可持平。DCGAN 的 AST-O1 首次仅多耗时 0.405 s，但稳态每次只节省 0.682 ms，需再调用 594 次。

**首次额外成本更低的模型，可能需要更多次调用才能回本。** 在 Trace-O0 下，ResNet-18 的首次额外成本为 2.318 s，约为 ResNet-152 的四分之一。但 ResNet-18 的稳态延迟仅从 10.531 ms 降至 10.370 ms，每次节省 0.161 ms。因此，ResNet-18 的回本阈值达到 14,401 次，约为 ResNet-152 的 80 倍。

#### 4.4.3 Budget-aware Configuration Selection

**39 个可回本模型中，9 个的稳态最快配置与最早回本配置不同。** 对每个模型，在完成计时的 JIT 配置中比较稳态延迟和预计回本次数。若多个配置同时最早回本，只要稳态最快配置在其中，就视为一致。9 个次序不同的模型均在 AST 的两个优化级别之间发生切换。[69 个模型的预算分析](model-budgets.csv) · [复算脚本](analyze_population.py)

以 EfficientNet 为例，AST-O1 首次执行比 AST-O0 少耗时 264 ms，稳态每次调用却多耗时 0.364 ms。前者在 254 次后续调用后即可回本，后者需要 266 次。

![12 个模型的累计时间预测曲线](figs/total-time.svg)

**图 13　总调用次数 $N$ 下七种配置的预计累计耗时 $`\widehat{T}_{w,c}(N)`$（s）。**

![按四种总调用次数比较最佳 JIT 与 PyNative](figs/budget-speedups.svg)

**图 14　预算 $N$ 下的最佳 JIT 预计累计加速比。** 对图中每个模型取六种 JIT 配置中最大的 $`\widehat{R}_{w,c}(N)`$。 [各预算的配置与预测值](budget-speedups.csv)

**总调用预算为 250、500、1,000 和 3,000 次时，69 个模型中分别有 15、27、33 和 36 个预计可获得累计收益。** 对每个预算，若至少一种成功计时的 JIT 配置预计累计耗时低于 PyNative，则计入该模型。 BERT 在 250 次时已达到 1.086×。DCGAN 虽然有两种配置稳态加速，但在 500 次时最佳 JIT 的累计加速比仍为 0.994×，到 1,000 次时才达到 1.025×。AlexNet 在 3,000 次时仍只有 0.614×。其所有 JIT 配置的首次成本和稳态延迟均高于 PyNative，延长调用序列无法逆转这一关系。

![随总调用预算变化的最优配置](figs/configuration-ranges.svg)

**图 15　预计累计耗时最短的配置 $`c_w^*(N)`$ 及其适用区间。** 按 JIT 首次领先的调用次数升序排列，始终由 PyNative 领先的模型列在末尾。横轴为总调用次数 $N$（对数刻度），标注值为对应配置开始领先的总调用次数。[区间数据](configuration-ranges.csv)

**调用预算也会改变 JIT 配置之间的排序。** 39 个可回本模型中，30 个在首次超过 PyNative 后由同一配置持续领先，另 9 个在更长的调用预算下再次切换配置。在 ResNet-18 上，AST-O0 从总调用数 234 起领先，直到 12,105 次才被 AST-O1 超过。ResNet-50 上的同向切换发生在 1,828 次。MobileNetV2、Speech Transformer 和 EfficientNet 则分别在 344、503 和 727 次由 AST-O1 转为 AST-O0。BERT 与 DCGAN 的 AST-O1 分别从第 170 和第 595 次总调用起领先。AlexNet 在所有正整数预算下均由 PyNative 领先。

## 5 讨论

## 6 相关工作

### 6.1 深度学习编译与图捕获

TVM 在图和算子层实施优化以适配不同硬件后端，Ansor 进一步通过搜索生成高性能张量程序 [9, 10]。这类工作研究给定计算表示以后，如何将其映射为高效的执行计划。从 Python 程序到这一表示，还需要确定哪些计算可以进入图。PyTorch 2 通过 TorchDynamo 分析 Python 字节码并捕获 FX 图，再由 TorchInductor 等后端继续编译 [3]。MindSpore 提供多种捕获前端和可独立设置的优化级别 [1]。本文固定后端与设备，在同一前向上比较前端选择和优化级别，因而可以分别观察这两个配置维度与执行覆盖、稳态加速之间的关系。

### 6.2 昇腾架构与框架性能

AIbench 通过微基准表征昇腾处理器的矩阵计算、向量计算和数据传输能力 [6]。Wang 等从算子、模型和优化技术等层次评估 MindSpore 在 Ascend 上的表现，Zhu 等比较同一平台上 MindSpore 与 PyTorch 的算子和模型性能 [7, 8]。这些工作表明，设备能力与框架组织共同决定应用性能。Hermes 进一步将运行时剖析和分层瓶颈分析用于昇腾训练作业 [4]。本文关注固定输入的推理前向，将框架和硬件保持一致，以每个用例自身的 PyNative 执行为基线。这样可以在相同的模型、输入和计时边界下，直接计算切换 JIT 配置多支付的首次时间，以及后续每一次调用可以节省的时间。

### 6.3 分层基准与有限任务成本

Deep500 将深度学习评测分为算子、网络处理、训练和分布式训练等层次，提供模块化、可复现的基准基础设施 [5]。TorchBench 通过代表性模型扩大框架 API 覆盖，支持在真实的调用组合中发现性能回归 [2]。MindJITBench 将其中与推理相关的测量组织为算子、子图和模型三个粒度，并让每个入口使用同一套配对计时协议。单算子与子图提供局部程序的执行尺度，完整模型保留应用入口和实际组合关系。本文进一步用首次额外成本与稳态单次节省估计回本阈值，并在同一调用预算下比较多个前端和优化级别。

## 7 结论

MindJITBench 在 Ascend 910B 上比较了 249 个实例的 1,494 个 JIT 组合。默认模式下 1,458 个组合完成执行，算子与子图的 1,076 个成功组合均出现稳态减速。在相同的 93 个实例上，AST 和 Bytecode 每档分别有 92 和 65 个通过严格整图检查，Trace 每档有 80 个通过独立的前向 MindIR 审计。在 56 个共同成功模型上，AST、Bytecode 和 Trace 每档分别加速 33、27 和 14 个模型。

MindIR 和 CPU/NPU 时间线揭示了两种稳态收益来源。Qwen3 的门控和归一化计算在 O1 下发生融合，设备任务数量接近减半。Speech Transformer 则在设备任务增加的情况下通过缩短任务间隙获得加速。图调用前后的额外开销限制了这些收益，典型表现包括 AlexNet 的调用准备和 BERT 在 Trace 下的结果转换。

69 个模型的 382 个成功 JIT 组合中，162 个取得稳态加速，但实测 100 次调用时均未收回首次额外成本。按首次与稳态延迟估计，这些组合需要 113–27,781 次后续调用才能回本。39 个模型至少有一种配置可回本，其中 9 个模型的稳态最快配置与最早回本配置不同。因此，选择执行配置时需要结合预期调用次数，同时考虑首次成本和每次调用节省的时间。

[逐实例附表](Performance-appendix.md) · [全部配对数据](all-metrics.csv) · [模型预算分析](model-budgets.csv) · [图表复算脚本](build_figures.py)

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
