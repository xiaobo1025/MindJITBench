# Ascend NPU 上 MindSpore JIT 的性能与适用性研究

*Characterizing the Performance and Applicability of MindSpore JIT on Ascend NPUs*

## 摘要

即时编译（Just-in-Time Compilation，JIT）能够通过图捕获（Graph Capture）和编译优化提升深度学习模型的执行效率。然而，成功完成图捕获并不意味着一定能够获得稳态性能提升，而即使获得了性能提升，其收益也未必足以在有限的执行次数内抵消首次调用所产生的额外开销。目前，现有针对昇腾 NPU 的评估工作主要聚焦于硬件特性和工作负载性能，而深度学习编译器相关研究则主要面向其他框架和硬件平台，对于 MindSpore JIT 中上述相互关联的问题，尚缺乏充分的研究。因此，有必要针对不同工作负载和编译策略开展系统性评估，以明确图捕获在何种情况下能够转化为执行加速，以及这种加速在何种情况下能够带来累积性能收益。

为此，我们提出了 MindJITBench，一个面向昇腾 NPU 上 MindSpore JIT 的基准测试套件，包含 * 个输入实例，涵盖 13 类算子、13 个代表性子图，以及来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外对 Qwen3-0.6B 进行了评估。以 MindSpore 的 PyNative 执行模式作为基线，我们在两种编译优化等级（O0 和 O1）下对三种图捕获策略（AST、Bytecode 和 Trace）进行了评估。MindJITBench 从Applicability、Performance、Profitability三个相互补充的维度开展评估。

在 234 个 JIT 组合中，230 个完成执行。算子与子图的 152 个成功组合均慢于 PyNative。13 个模型中，10 个在全部配置下加速，BERT 仅在 AST 和 Bytecode 下加速，DCGAN 仅在 AST 下加速，AlexNet 在全部配置下减速。Trace-O1 在其中 10 个模型上获得加速，但在全部 13 个模型上的几何平均加速比仅为 0.981×。在 56 个共同成功模型上，AST、Bytecode 和 Trace 每档分别加速 33、27 和 14 个模型。两档优化级别下，AST 均能整图捕获全部 39 个负载，Bytecode 均能捕获全部算子和模型，却在 13 个子图上全部失败。

我们的评估揭示了不同 JIT 策略在执行兼容性和图捕获能力方面存在显著差异。虽然全部 68 个标准模型均能够在 PyNative 模式下成功执行，但 AST、Bytecode 和 Trace 分别能够成功执行 */68、*/68 和 */68 个模型。在严格的完整计算图捕获要求下，AST 和 Bytecode 分别成功捕获了 */68 和 */68 个模型。对于 Trace，由于其不支持相同的严格完整计算图验证机制，我们转而通过单次前向传播的 IR 审计来评估其图捕获能力，其中 */68 个模型通过了审计。这些结果突显了不同策略在工作负载兼容性和图捕获方面的局限性。

除图捕获之外，不同工作负载、捕获策略和优化等级下的稳态性能也存在显著差异。相较于 PyNative，在所评估的各项配置下，算子级和子图级工作负载的几何平均加速比分别仅为 0.10× 和 0.15×。为确保不同 JIT 策略之间比较的公平性，我们进一步在能够于全部六种 JIT 配置下成功执行的 55 个共同模型上，对这六种 JIT 配置进行了评估。在 O0/O1 优化等级下，AST 的几何平均加速比分别为 ×/×，Bytecode 为 ×/×，Trace 为 ×/×。通过分析生成的 MindIR 计算图和 CPU/NPU 执行性能剖析结果，我们将这些性能差异与计算图结构的变化、主机端调度开销以及设备端执行行为联系起来。这些发现表明，无论是成功的图捕获，还是更高的优化等级，都无法保证性能得到提升。

即使 JIT 能够带来显著的稳态加速，其额外的首次调用开销仍可能延迟累积性能收益的实现。例如，Qwen3-0.6B 在 AST-O1 配置下实现了 3.81× 的稳态加速比，但产生了约 47.6 秒的额外首次调用开销，需要后续执行约 560 次才能达到与 PyNative 相比的盈亏平衡点。这种差异强调了在评估 JIT 编译的实际收益时，同时考虑稳态性能和执行生命周期开销的重要性。

我们的研究结果表明，成功的图捕获并不能保证执行加速，而稳态加速也不一定能够带来累积性能收益。MindJITBench 为评估不同工作负载和 JIT 策略下的图捕获能力、执行性能以及开销摊销提供了系统性的基础，并为根据工作负载特征和预期执行次数选择 JIT 配置提供了定量指导。通过揭示不同策略所具有的图捕获局限性和执行瓶颈，MindJITBench 还为编译器和运行时系统的优化提供了实证参考。

**关键词**　性能表征，MindSpore，即时编译，昇腾 NPU

## 1 Introduction

深度学习框架通常提供动态图（eager execution）接口，使开发者能够以 Python 表达控制流、构造网络并逐算子执行。动态图的灵活性降低了模型开发与调试成本，但也意味着运行时需要反复处理算子参数、推导输出属性、准备内存并提交设备任务。在细粒度算子密集的程序中，主机端工作可能限制加速器接收计算任务的速度，而逐算子执行也限制了编译器观察跨算子依赖的范围。即时编译（Just-in-Time Compilation，JIT）通过在运行时捕获计算区域、形成中间表示并生成可复用的执行计划，使编译器能够分析跨算子依赖、融合计算或消除中间数据移动，并使运行时能够优化原本分散的算子下发过程，从而为提升程序执行效率提供了机会 [1, 3, 9, 10]。

然而，将动态图转换为JIT编译执行并不必然带来性能改善。首先，前端需要从程序中捕获可编译的计算区域，Python 控制流、函数调用链、容器对象和数据依赖行为等都可能影响捕获边界。在允许部分捕获或回退的情况下，未捕获的部分仍以逐算子形式下发。其次，即使编译产物能够被成功复用，图级优化与运行时调度所减少的开销也必须足以抵消图调用引入的数据准备、执行调度及结果处理等额外开销，才能获得稳态加速。最后，首次调用通常包含图捕获、编译和运行时资源准备等额外开销。即使 JIT 能够提供稳态加速，其收益也可能不足以在有限的执行次数内抵消首次成本。因此，同一工作负载在不同执行预算下可能适合不同的执行配置。

昇腾 NPU 及其 CANN 软件栈为研究上述问题提供了具体的系统环境。MindSpore 支持 PyNative 动态执行模式，并允许开发者通过 JIT 接口选择 AST、Bytecode 和 Trace 三种图捕获策略，以及 O0 和 O1 两种编译优化等级 [1]。已有针对 Ascend NPU 的研究通过微基准测量昇腾处理器的矩阵运算、向量运算与数据传输能力 [6]，或从算子、模型及优化策略等层次评估 MindSpore 的执行性能，以及比较同一平台上 MindSpore 与 PyTorch 的性能表现 [7, 8]。这些研究为理解 Ascend NPU 的硬件能力和软件栈性能提供了重要基础。然而，现有研究尚缺乏针对 MindSpore 不同 JIT 捕获策略与优化等级的系统性表征，尤其缺乏对图捕获能力、稳态执行性能以及首次成本摊销之间关系的深入分析。因此，有必要针对不同工作负载和编译策略开展系统性研究，以明确图捕获在何种情况下能够转化为执行加速，以及稳态加速在何种条件下能够产生累积性能收益。

为此，本文构建 MindJITBench，一个面向 Ascend NPU 上 MindSpore JIT 的多粒度表征基准，包含 [N] 个输入实例，涵盖 13 类算子、13 个代表性子图以及来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外对 Qwen3-0.6B 进行了评估。以 MindSpore 的 PyNative 执行模式为基线，MindJITBench 对 AST、Bytecode 和 Trace 三种图捕获策略在 O0 和 O1 两种优化等级下的执行表现进行系统性评估。具体而言，本文围绕以下三个相互关联的维度开展研究。#Applicability. 评估不同 JIT 策略下工作负载的执行兼容性与计算图捕获能力，刻画不同捕获策略的适用性及捕获边界。#Performance. 评估不同图捕获策略和优化等级下，从单个算子到完整神经网络模型的稳态执行性能，并结合 MindIR 分析与 CPU/NPU 性能剖析，揭示不同 JIT 配置产生性能提升或下降的运行时机制。#Profitability. 联合考虑首次调用的额外开销与稳态执行过程中的时间节省，确定 JIT 相较于 PyNative 达到盈亏平衡所需的执行次数，并评估不同执行预算下的累积性能收益及配置选择。

我们的评估揭示了不同 JIT 策略在执行兼容性和图捕获能力方面的差异。虽然全部 68 个标准模型均能够在 PyNative 模式下成功执行，但 AST、Bytecode 和 Trace 分别能够成功执行 [A]/68、[B]/68 和 [C]/68 个模型。在严格的整图捕获要求下，AST 和 Bytecode 分别成功捕获 [D]/68 和 [E]/68 个模型。对于 Trace，由于其不支持相同的严格整图捕获验证机制，我们通过单次前向传播的 MindIR 审计进一步考察其计算图捕获情况，其中 [F]/68 个模型满足所设定的审计条件。这些结果突显了不同策略在工作负载兼容性和图捕获方面的局限性。

除图捕获之外，不同工作负载粒度、图捕获策略和优化等级下的稳态性能同样存在显著差异。在所评估的六种 JIT 配置下，算子级和子图级工作负载的几何平均加速比分别处于 [范围] 和 [范围]。在能够于全部六种 JIT 配置下成功执行的 55 个共同标准模型上，AST 在 O0/O1 优化等级下的几何平均加速比分别为 [×]/[×]，Bytecode 为 [×]/[×]，Trace 为 [×]/[×]。进一步的 MindIR 与 CPU/NPU 性能剖析表明，JIT 的性能收益不仅与设备端计算优化有关，也受到主机端调度与设备任务衔接效率的影响。设备任务间隙的缩短能够带来稳态性能收益，而图调用前后的数据准备、守卫检查及结果处理等持续性开销则可能抵消这些收益。因此，成功的图捕获或更高的编译优化等级均不能保证稳态性能提升。

即使 JIT 能够带来显著的稳态加速，其额外的首次调用开销仍可能延迟累积性能收益的实现。例如，Qwen3-0.6B 在 AST-O1 配置下实现了 [×] 的稳态加速比，但相较于 PyNative 产生了约 [H] 秒的额外首次调用开销，预计需要 [K] 次后续执行才能摊销首次成本。进一步的评估表明，首次成本与稳态收益之间的权衡也会影响不同 JIT 配置在有限执行预算下的相对性能，使得稳态性能最优的配置未必能够最早实现累积收益。这些发现强调了在评价 JIT 的实际收益时，同时考虑稳态执行性能和任务生命周期成本的重要性。

我们的研究结果表明，成功的图捕获并不能保证执行加速，而稳态加速也不一定能够带来累积性能收益。MindJITBench 建立了从图捕获适用性、稳态执行性能到累积性能收益的统一表征体系，为评估不同工作负载和 JIT 策略下的图捕获能力、执行性能以及开销摊销提供了系统性的基础，并为根据工作负载特征和预期执行次数选择 MindSpore JIT 配置提供了定量依据。同时，通过揭示不同捕获策略的适用性边界与运行时性能瓶颈，本文还为编译器和运行时系统的优化提供了实证参考。

本文的主要贡献如下：

（1）构建面向 Ascend NPU 的 MindSpore JIT 多粒度表征基准。 MindJITBench 在算子、子图和完整模型三个粒度建立统一的配对评测协议，系统评估不同图捕获策略与优化等级下的执行兼容性、图捕获能力、稳态性能及累积性能收益。

（2）揭示 MindSpore JIT 的适用性边界与运行时性能机制。 结合执行状态、MindIR 分析及 CPU/NPU 性能剖析，刻画不同 JIT 策略的图捕获差异，并从设备任务执行与衔接、图调用准备及结果处理等方面揭示不同配置下性能收益和性能下降的来源。

（3）刻画 MindSpore JIT 在有限执行预算下的累积性能收益。 通过联合分析首次调用成本与稳态执行收益，量化不同 JIT 配置的成本摊销条件，进一步刻画不同执行预算下的累计性能及最优配置的适用区间，为实际工作负载的 JIT 配置选择提供定量指导。

## 2 Background and Motivation

### 2.1 PyNative and JIT Execution

MindSpore 采用 Python 作为前端接口，并通过 C++ 运行时完成算子推导、内存准备与设备任务提交。在 PyNative 模式下，Python 程序按照其执行路径逐算子发起张量运算。一次典型的算子调用涉及 Python 接口处理、输出形状与数据类型推导、设备内存分配以及设备任务下发。

为减少主机端算子下发开销，MindSpore 的 PyNative 运行时采用由 PyTask、FrontendTask、DeviceTask 和 LaunchTask 组成的多级流水线，使不同算子的前端处理、属性推导、内存准备和任务下发能够异步推进。当运行时能够提前构造输出对象时，Python 可以继续发起后续算子调用；当输出信息尚未确定且后续操作依赖这些信息时，则需要等待相应处理阶段完成。尽管流水线机制能够重叠不同算子的主机端工作，但逐算子执行仍需重复处理算子调用及相关运行时任务。对于细粒度算子密集的工作负载，这些开销可能限制设备任务的供给速度，并导致设备执行过程中出现空闲间隙。 

如图 1 （PyNative-JIT-dispatch.svg）所示，与 PyNative 逐算子调用不同，JIT 将捕获区域内的张量运算及其依赖关系组织为可复用的计算图。在复用编译产物时，Python 可以通过图级调用触发计算图执行，而不必逐一发起其中的张量运算。这种执行方式能够减少重复的主机端处理，并为编译器进行跨算子优化提供机会。

**图 1　PyNative 中运ops级调度与 MindSpore JIT 在 Ascend NPU 上进行图级调度的比较。 (a) PyNative 会重复执行主机端运算符推理、内存分配和任务提交。(b) JIT 捕获并编译一个计算区域以供后续重用，从而在保持图级执行开销的同时，减少重复的运算符级调度。**

图运行时仍需根据编译后的计算图组织算子执行与设备任务提交。此外，JIT 引入了首次图捕获与编译成本，以及图调用准备、复用条件检查、运行时调度和结果处理等持续性开销。只有当减少的主机端开销和设备端优化收益足以抵消这些额外运行时开销时，JIT 才能获得稳态性能提升。

### 2.2 Graph Capture, Optimization, and Reuse

MindSpore 2.8.0 提供 AST、Bytecode 和 Trace 三种 JIT 图捕获方式，分别从 Python 抽象语法树、运行时字节码和实际执行轨迹构建计算图。不同捕获方式在程序分析机制和可处理程序结构方面存在差异。AST通过解析 Python 函数的抽象语法树，结合输入信息构建计算图。其捕获能力受到图编译器所支持的 Python 语法和程序语义的约束。Bytecode在程序运行期间分析 Python 字节码及其执行状态，将可捕获的计算区域转换为计算图。在允许部分捕获的情况下，未能转换为计算图的程序部分可以回退至 Python 执行，从而形成动态图与编译图相结合的执行方式。Trace通过追踪 Python 程序的实际执行过程，记录其中的张量运算及其依赖关系，并据此构建计算图。其捕获过程依赖于实际执行路径及运行条件。

MindSpore 允许通过 fullgraph 参数约束 AST 和 Bytecode 的图捕获行为。当启用完整图捕获要求时，无法满足捕获条件的程序将执行失败；否则，框架可以通过回退机制支持更多程序结构。Trace 不提供相同的完整图捕获约束机制。 

完成图捕获后，计算区域被表示为 MindIR，编译器可以进一步开展类型与形状推导、表达式简化、冗余计算消除以及面向目标设备的算子选择和融合等优化。MindSpore JIT 提供 O0 和 O1 两种编译优化等级。其中，O0 保留保证功能所需的优化，而 O1 进一步启用常用编译优化和自动算子融合。捕获方式决定编译器能够处理的计算区域，优化等级则影响该区域内的编译变换与最终执行计划。 

JIT 的首次调用需要建立图表示、完成编译并准备运行时执行所需的资源。当后续调用满足已有编译产物的复用条件时，框架可以复用相应产物，从而避免重复捕获与编译。然而，编译产物的复用并不消除图调用过程中的持续性运行时开销。当输入或程序执行条件发生变化且不再满足复用要求时，还可能触发新的捕获或编译。

### 2.3 Motivation

MindSpore JIT 为减少主机端调度开销和实施跨算子优化提供了机会。然而，其实际收益受到图捕获能力、运行时执行成本以及编译开销等多方面因素的共同影响。

Graph capture does not guarantee execution speedup. 不同图捕获方式所支持的程序结构及捕获边界存在差异。即使工作负载能够在 JIT 配置下成功执行，部分计算也可能未进入可优化的计算图。另一方面，即使整个目标计算区域均被成功捕获，对于单算子或计算规模较小的工作负载，有限的跨算子优化机会和主机端开销节省也可能不足以抵消图调用所引入的额外成本。因此，执行兼容性、图捕获能力与实际性能需要分别进行评估。

Execution speedup depends on both host and device behavior. JIT 的性能收益不仅取决于计算图结构是否发生变化，还取决于编译后的图如何组织运行时执行。减少主机端调度开销可能缩短设备任务之间的空闲间隙。相反，即使编译优化通过算子融合减少了设备任务数量，额外的图运行时开销或设备端执行行为的变化仍可能限制端到端性能收益。因此，仅通过图结构或编译优化等级难以判断 JIT 的实际执行性能。

Steady-state speedup does not guarantee cumulative performance benefits. JIT 通过复用编译产物获得的稳态性能收益，需要经过多次执行才能摊销额外的首次调用开销。对于具有相同稳态加速比的工作负载，其绝对单次时间节省和首次调用成本可能存在显著差异，从而导致不同的回本条件。进一步地，具有较高稳态性能的 JIT 配置也可能因首次调用成本较高，在有限执行次数下不如其他配置或 PyNative。

这些因素表明，MindSpore JIT 的适用性不能仅通过图捕获成功率或稳态加速比衡量，而需要结合工作负载特征、捕获策略、编译优化等级和预期执行次数进行综合评估。这也构成了 MindJITBench 开展适用性、稳态性能和累积性能收益三个维度表征研究的主要动机。

## 3 Methodology

### 3.1 Benchmark Overview

MindJITBench 是一个面向 Ascend NPU 上 MindSpore JIT 的多粒度评测基准，旨在系统性地评估不同工作负载和 JIT 配置下的适用性、执行性能以及累积性能收益。MindJITBench 从三个计算粒度组织工作负载：Operator-level. 涵盖 13 类常用算子，包括逐元素运算、归约、矩阵计算及数据操作等，用于评估基本计算单元在 JIT 执行下的性能表现。Subgraph-level. 涵盖 13 个具有代表性的神经网络子图，包括残差连接、注意力机制、门控结构以及多分支计算等，用于评估跨算子优化和图级调度带来的性能影响。Model-level. 包含来自 TorchBench、Hugging Face 和 TIMM 的 68 个标准模型，并额外评估 Qwen3-0.6B，以考察 JIT 在完整神经网络模型上的适用性和执行性能。

以工作负载实例 \(w\) 表示具有特定计算结构、输入规格和模型状态的测试用例。MindJITBench 以 PyNative 作为执行基线，并通过组合三种图捕获策略与两种编译优化等级构建 JIT 配置集合：
\[
\mathcal{J}=
\{\mathrm{AST},\mathrm{Bytecode},\mathrm{Trace}\}
\times
\{\mathrm{O0},\mathrm{O1}\}.
\]

对于每个工作负载，MindJITBench 在 PyNative 和六种 JIT 配置下分别进行评测。不同配置使用相同的工作负载构造方式、输入规格、模型状态及随机种子，并在独立进程中执行，以减少不同配置之间的运行时状态和编译缓存干扰。

如图 2 （Overview_MindJITBench.svg）所示，MindJITBench 通过统一的工作负载与执行协议，从三个相互关联的维度开展评估：通过执行状态与图捕获检查评估 Applicability，通过端到端计时及 CPU/NPU 性能剖析评估 Performance，并结合首次调用成本和稳态性能评估 Profitability。

**图 2　MindJITBench 概述。统一的评估协议能够系统地表征 JIT 在不同工作负载粒度和执行配置下的适用性、性能和盈利能力。**

### 3.2 Applicability Evaluation

MindJITBench 从执行兼容性和计算图捕获能力两个方面评估不同 JIT 策略的适用性。

Execution Compatibility. 对于每个工作负载，我们首先在 PyNative 和不同 JIT 配置下执行相同的前向计算，并记录其执行状态。若工作负载能够完成规定的执行过程且未发生运行时异常，则认为该工作负载在相应配置下执行成功。

对于给定的工作负载集合 \(\mathcal W\)，配置 \(c\) 的执行覆盖率定义为：
\[
C(c)=
\frac{|\mathcal W_c^{\mathrm{success}}|}
{|\mathcal W|},
\]

其中，\(\mathcal W_c^{\mathrm{success}}\) 表示能够在配置 \(c\) 下成功执行的工作负载集合。

Graph Capture Capability. 执行成功并不意味着目标计算能够被完整捕获。因此，对于 AST 和 Bytecode，我们进一步通过设置 fullgraph=True 评估其完整计算图捕获能力。在这一约束下，若工作负载能够成功执行，则认为其在所测试条件下满足完整图捕获要求。

对于 Trace，由于其不支持相同的完整图捕获约束机制，我们利用 MindSpore 的图保存功能获取单次前向传播过程中生成的 MindIR，并结合原始前向计算过程，检查张量运算及其依赖关系在所生成计算图中的体现，以进一步评估 Trace 的图捕获情况。

由于两种检查机制具有不同的判定依据，本文分别报告 AST 和 Bytecode 的严格完整图捕获结果，以及 Trace 的 MindIR 审计结果。

### 3.3 Performance Evaluation

为统一不同执行配置之间的性能比较，MindJITBench 对每个工作负载分别在 PyNative 和各 JIT 配置下连续执行 100 次前向计算，并记录每次调用的端到端执行延迟。

令 \(t_{w,c,i}\) 表示工作负载 \(w\) 在配置 \(c\) 下第 \(i\) 次调用的执行延迟。

First-invocation Latency. 首次调用延迟定义为：
\[
T_{w,c}^{\mathrm{first}}=t_{w,c,1}.
\]

对于 JIT 配置，首次调用延迟不仅包括计算本身的执行时间，还可能包含图捕获、编译优化及运行时资源准备等额外开销。PyNative 的首次调用同样可能涉及运行时初始化及算子相关准备工作。

Steady-state Latency. 在首次调用完成后，通过对后续执行步的延迟取算术平均值，估计相应配置的稳态执行延迟：
\[
T_{w,c}^{\mathrm{steady}}
=
\frac{1}{99}
\sum_{i=2}^{100}t_{w,c,i}.
\]

以 PyNative 的稳态延迟作为基准，定义 JIT 配置 \(c\) 的稳态加速比：
\[
S_{w,c}^{\mathrm{steady}}
=
\frac{T_{w,\mathrm{PyNative}}^{\mathrm{steady}}}
{T_{w,c}^{\mathrm{steady}}}.
\]

当 \(S_{w,c}^{\mathrm{steady}}>1\) 时，表示 JIT 获得稳态加速；反之，则表示 JIT 产生性能下降。

对于多个工作负载的整体性能，我们使用几何平均加速比进行统计：
\[
S_c^{\mathrm{GM}}
=
\left(
\prod_{w\in\mathcal W'}
S_{w,c}^{\mathrm{steady}}
\right)^{1/|\mathcal W'|},
\]

其中，\(\mathcal W'\) 表示参与性能比较的有效工作负载集合。为保证不同 JIT 配置之间的比较具有一致的工作负载基础，在进行跨配置性能比较时，我们使用能够在相应配置下共同成功执行的工作负载集合。

Cumulative Execution Time. 除首次调用延迟和稳态性能外，MindJITBench 还保留每次调用的实际延迟，以获得前 \(N\) 次执行的累计耗时：
\[
T_{w,c}^{\mathrm{cum}}(N)
=
\sum_{i=1}^{N}t_{w,c,i},
\qquad 1\leq N\leq100.
\]

该指标用于衡量在有限执行次数下不同配置的实际性能表现，并为后续 JIT 开销摊销分析提供依据。

### 3.4 Performance Characterization

仅通过端到端执行延迟难以解释不同 JIT 配置之间产生性能差异的原因。因此，MindJITBench 结合 MindIR 分析和 CPU/NPU 性能剖析，从计算图结构、设备执行行为及主机端运行时开销等方面开展进一步的性能表征。

MindIR Analysis. 我们获取不同 JIT 配置下生成的 MindIR，分析计算图中的算子组织方式、数据依赖及编译优化前后的结构变化，以考察算子融合、冗余计算消除等编译变换与执行性能之间的关系。

CPU/NPU Profiling. 为进一步分析 JIT 对实际执行过程的影响，我们采集 PyNative 和不同 JIT 配置下的 CPU/NPU 执行时间线。

如图 3 （E2E-Latency-Breakdown.svg）所示，将一次完整执行划分为四个时间组成部分：
- \(T_{\mathrm{pre}}\)：从本次调用开始到首个设备任务开始的时间。
- \(T_{\mathrm{dev}}\)：设备任务实际活动时间，即所记录设备任务执行区间的并集长度。
- \(T_{\mathrm{gap}}\)：首个与最后一个设备任务之间未被设备任务覆盖的时间。
- \(T_{\mathrm{post}}\)：从最后一个设备任务结束到本次调用完成的时间。
因此，端到端执行延迟可以表示为：
\[
T_{\mathrm{e2e}}=
T_{\mathrm{pre}}+
T_{\mathrm{dev}}+
T_{\mathrm{gap}}+
T_{\mathrm{post}}.
\]

如图3所示（E2E-Latency-Breakdown.svg）

通过比较不同配置下各时间组成部分的变化，并结合相应的 CPU 运行时事件，我们能够进一步分析性能差异与设备端计算、任务间隙、图调用准备及结果处理等因素之间的关系。

### 3.5 Performance Characterization

JIT 的实际性能收益不仅取决于稳态执行性能，还受到首次调用成本及工作负载执行次数的影响。为评估 JIT 在不同执行生命周期下的适用性，MindJITBench 进一步分析首次额外成本的摊销条件和累计性能收益。

Break-even Point. 对于工作负载 \(w\)，定义 JIT 配置 \(c\) 相较于 PyNative 的额外首次调用成本：
\[
\Delta T_{w,c}^{\mathrm{first}}
=
T_{w,c}^{\mathrm{first}}
-
T_{w,\mathrm{PyNative}}^{\mathrm{first}}.
\]

定义 JIT 在每次稳态执行中相较于 PyNative 所节省的时间：
\[
\Delta T_{w,c}^{\mathrm{steady}}
=
T_{w,\mathrm{PyNative}}^{\mathrm{steady}}
-
T_{w,c}^{\mathrm{steady}}.
\]

当 JIT 存在额外首次调用开销且能够获得稳态性能提升时，抵消其额外首次调用成本所需的后续执行次数可以估计为：
\[
N_{w,c}^{\mathrm{BE}}
=
\left\lceil
\frac{\Delta T_{w,c}^{\mathrm{first}}}
{\Delta T_{w,c}^{\mathrm{steady}}}
\right\rceil.
\]

其中，\(N_{w,c}^{\mathrm{BE}}\) 表示首次调用之后达到盈亏平衡所需的执行次数。当 JIT 存在额外首次调用开销且无法获得稳态加速时，则不存在有限的盈亏平衡点。

Cumulative Speedup. 为评估不同执行次数下 JIT 的累积性能收益，在编译产物能够持续复用且后续执行成本保持稳定的条件下，我们将执行 \(N\) 次的累计耗时估计为：
\[
\widehat T_{w,c}^{\mathrm{cum}}(N)
=
T_{w,c}^{\mathrm{first}}
+
(N-1)T_{w,c}^{\mathrm{steady}}.
\]

基于上述累计耗时模型，定义 JIT 相较于 PyNative 的累计加速比：
\[
S_{w,c}^{\mathrm{cum}}(N)
=
\frac{
\widehat T_{w,\mathrm{PyNative}}^{\mathrm{cum}}(N)
}{
\widehat T_{w,c}^{\mathrm{cum}}(N)
}.
\]

该指标能够反映不同执行预算下，首次调用成本和稳态性能对整体性能收益的共同影响。

进一步地，对于给定的工作负载和预期执行次数 \(N\)，在能够成功执行的配置集合 \(\mathcal C_w\) 中，包含 PyNative 基线在内的最优执行配置定义为：
\[
c_w^*(N)
=
\arg\min_{c\in\mathcal C_w}
\widehat T_{w,c}^{\mathrm{cum}}(N).
\]

通过比较不同 JIT 配置与 PyNative 在不同执行预算下的累计耗时，MindJITBench 能够刻画各执行配置具有性能优势的适用区间，并为实际工作负载的 JIT 配置选择提供定量参考。对于已测量的执行次数范围，我们进一步结合实际累计耗时考察上述估计模型的适用性。

## 4 Evaluation

### 4.1 Eeperiment Setup

# 工作负载。

表 2　主实验规模与用途。每个工作负载分别运行 PyNative 和六种 JIT 配置。

层级	工作负载数量	JIT 组合	描述
算子	182	1,092	13 类算子，各 14 个规模参数
子图	13	78	残差、门控、注意力、嵌入、多分支与专家计算等结构
模型	69	414	45 个 TorchBench 条目、15 个 Hugging Face 条目、8 个 TIMM 条目及 1 个 Qwen3 模型
合计	264	1584	加入 348 个 PyNative 基线后共  个配置实验

算子涵盖逐元素运算、归约、矩阵计算、访存与选择等操作，算子实例按各自输入构造器设置规模参数，覆盖 2^0至 2^13 的 14 个值。

子图包括 ResNet block、GEGLU、GQA、MQA、Falcon、CBAM、DARTS、Embedding mixer、Fan-out、MoE branches、NASNet cell、SENet block 和 SwiGLU，保留多算子之间的实际数据依赖。GQA、MQA 与 Falcon 使用 4×128×256 输入，CBAM 与 DARTS 使用 4×32×28×28 特征图。MoE branches 的四个专家接收固定分配的 48、24、16 与 8 个 token。

模型入口包含视觉分类、语音、语言模型、多模态和生成模型等现有基准条目。TorchBench 的代表性模型构建思想见 [2]。不同模型采用基准适配器给定的默认批量及输入。
[分组数据](model-coverage.csv)

# 实验平台。
主实验环境为 Ascend 910B1、MindSpore 2.8.0、CANN 8.3.RC1、Python 3.11.14、NumPy 1.26.4。主性能实验采用 `PYNATIVE_MODE`、`ms_backend`、`dynamic=0` 和 `fullgraph=False`。

# 实验方法。
每个用例运行 PyNative 及六个 JIT 配置，各配置在独立进程中执行，运行器种子为 0。对于Ast和Bytecode，支持'fullgraph'，在fullgraph=true下，验证Ast和Bytecode是否能够整图捕获。对于trace，由于官方明确不支持'fullgraph'，故采用MindIR进行审计，以验证是否支持整图捕获。

# 指标。
Latency：采集100次，记录每次执行端到端延迟，首次延迟即第一次执行延迟，稳态延迟取除首次之外的平均值。MindIR：基于MindSpore 'save_graphs'采集工作负载执行过程中捕获到的MindIR，用于分析捕获阶段的IR情况。Profiling matrics：基于MindSpore profiler进行profiling，得到执行过程timeline trace。

## 5 实验结果

# 5.1 实验结果一：执行覆盖与图捕获

### 5.1.1 默认执行与严格整图

![三个粒度下各策略的执行覆盖](coverage.svg)

**图 2　主性能实验的执行覆盖。** 两档优化级别下各策略的成功集合相同。

x 个 PyNative 基线全部完成。在 x 个 JIT 组合中，x 个完成（x%），x 个失败；其中 x 个失败来自完整模型、x 个来自子图。所有 x 个算子组合均完成。模型层不同捕获前端的执行覆盖差异明显：AST 完成 x/69，Bytecode 完成 x/69，Trace 完成 x/69。x 个模型完成全部六种 JIT 配置和 PyNative。模型层失败集中于部分语言模型（例如 T5 系列、Phi-4-mini-instruct、BioGPT）及视觉、推荐等条目，但异常类型不能仅凭完成状态判定。Trace 未完成的x个子图在 O0 和 O1 下分别呈现相同的异常。**Embedding mixer 在首次构图时失败，MoE branches 则在调用已缓存的图时失败。** 两者分别涉及算子签名和运行时实参绑定。

**Embedding mixer 的查表权重未通过签名检查。** 该子图分别执行词元、位置、分段和领域四路查表，再将结果投影至共同的隐藏维度。两档优化级别的失败 IR 均指向[第一路查表](../../experiments/subgraph/embedding_mixer/source_model.py#L58)。失败节点的前两个输入分别是词元索引和形状为 2,048 × 128 的查表权重。异常栈从 `_jit_trace_end` 进入 `GetNewInputsBySignatures`，报告第 2 个实参（编号 1）的类型为 `Tensor[Float16]`。在所测实现中，`Embedding` 将权重标记为可写参数（`RW_WRITE`），而该路径收到的是普通张量，未满足写入所需的引用类型约束。故障发生在构图结束时的权重签名处理阶段。AST 和 Bytecode 的默认模式均能执行相同输入，现有证据不支持将其归因于设备缺少 FP16 查表能力。

**MoE branches 的首次调用与缓存调用传入了不同数量的实参。** [前向函数](../../experiments/subgraph/moe_routed/source_model.py#L64)接收五个顶层参数。专家输入以及门控、上投影和下投影权重分别组成四个普通元组，第五个参数是合并投影矩阵。首次构图后，Trace 的 `_get_args_for_run` 过滤掉未标记为可变的四个元组，仅传入合并投影矩阵。固定输入再次命中缓存时，`_jit_trace_begin` 直接将原始五个参数传给 `run_graph`。执行器尝试将第二个实参写入长度为 1 的参数列表，触发 `ProcessVmArgInner` 的越界检查。两档日志均报告 `i:1 output of range:1`。越界检查发生在执行器绑定实参时，尚未进入专家分支的设备计算。

![严格整图运行](capture.svg)

**图 3　整图捕获与 Trace 图复用。** (a) AST 与 Bytecode 在各层级的整图捕获成功数。O0 和 O1 的计数一致，图中按单档展示。[逐例记录](capture-cases.csv) · [分配置统计](capture-summary.csv)

**观察 1　AST 与 Bytecode 的整图捕获差异集中在子图。** 在 O0 和 O1 下，AST 每档均成功捕获全部 39 个用例，Bytecode 每档捕获 26 个。两者均覆盖全部 13 个算子和 13 个完整模型。13 个子图在 Bytecode 默认模式下均能执行，启用 `fullgraph=True` 后则全部在第一次前向时停止捕获，均未生成最终执行 IR。各子图在两档下报告的异常类别和最内层用户代码行完全相同。

| Bytecode 停止捕获的位置 | 涉及的子图 | 日志指向的表达式 |
|---|---|---|
| 分组循环 | GQA | `enumerate(zip(k_groups, v_groups))` |
| 卷积及其外层调用 | ResNet block、CBAM、DARTS、NASNet、SENet | 捷径卷积、卷积接激活、双路卷积后相加 |
| 线性投影及其输入处理 | GEGLU、SwiGLU、Fan-out、Embedding mixer、MoE branches | 门控投影、分支投影、查表接投影、专家门控投影 |
| 归一化与缩放 | Falcon、MQA | `layer_norm`、包含 `np.sqrt(HEAD_DIM)` 的缩放表达式 |

表 7　Bytecode 严格捕获停止位置的源码分类。

位置类别	涉及子图	异常定位
分组遍历	GQA	enumerate(zip(…)) 的外层循环
卷积及复合调用	ResNet block、CBAM、DARTS、NASNet、SENet	捷径卷积或多路卷积与激活组合
线性投影与输入处理	GEGLU、SwiGLU、Fan-out、Embedding mixer、MoE branches	门控、查表及专家投影路径
归一化与缩放	Falcon、MQA	layer_norm 或包含 NumPy 平方根的缩放表达式

[GQA](../../experiments/subgraph/gqa/source_model.py#L66) 将四个查询头分配给两组键和值。尽管分组数固定，Bytecode 在遍历键值对的外层循环报告 `Trace loop control flow failed`。其余 12 例报告 `Unsupported function`。例如，[ResNet block](../../experiments/subgraph/resnet_block/source_model.py#L52) 的失败位置是捷径分支调用 `conv2d` 的语句，而单独测试的 Conv2D 在两档下均可整图捕获。[SENet](../../experiments/subgraph/senet_block/source_model.py#L54) 同样在捷径卷积处停止，[NASNet](../../experiments/subgraph/nasnet_cell/source_model.py#L56) 则停在首个分支的卷积与 ReLU 组合处。[SwiGLU](../../experiments/subgraph/swiglu/source_model.py#L49) 的异常定位到门控投影与 SiLU 的嵌套调用，早于门控乘法。单个算子可捕获，并不保证前端可以连续处理包含该算子的函数调用链。对一行内包含多个调用的表达式，异常栈只能定位到语句，无法据此判定某个底层算子不受支持。[逐例失败位置](failure-evidence.csv) · [日志与源码核查](Failure-notes.md)

### 5.1.2 Trace 的IR审计

由于trace不支持'fullgraph'，故采用'save_graphs'采集trace执行过程中的MindIR，通过计算图审计的方式验证trace的整图捕获能力。

Trace 在默认固定输入协议中有两个子图异常，其日志在 O0 与 O1 下具有一致的失败特征。Embedding mixer：构图结束阶段的权重签名错误。 该负载执行词元、位置、分段和领域四路查表，然后投影至共同隐藏维度。两档失败 IR 指向第一路 Embedding 调用，相关权重形状为 
2048×128。异常由 _jit_trace_end 进入 GetNewInputsBySignatures；所测实现将权重标记为 RW_WRITE，而此路径提供的是普通 FP16 Tensor，不满足相应引用类型约束。异常发生在图签名处理阶段。AST 和 Bytecode 的默认模式均完成相同输入。

MoE branches：构图与缓存执行的参数绑定不一致。 该子图接收四个普通元组（专家输入与三组权重）及一个合并投影矩阵。源码检查表明，首次构图后所测 _get_args_for_run 路径过滤了未标记为可变的四个元组；而固定输入再次命中缓存时，_jit_trace_begin 将原始顶层实参传入图执行器。两档日志均在 ProcessVmArgInner 中触发长度为 1 的参数列表越界检查。独立换值实验的类型推断 IR 及最终执行 IR 进一步显示，四组专家输入出现在图中作为常量，仅合并投影矩阵保留为图参数。

## 5.2 实验结果二：稳态执行性能

### 5.2.1 

表 8　全量稳态收益。括号中为各配置成功集合的几何平均加速比。

配置	算子加速/计划	子图加速/计划	模型加速/计划
AST-O0	0/266（0.107×）	0/13（0.207×）	39/69（1.221×）
AST-O1	0/266（0.107×）	0/13（0.206×）	39/69（1.222×）
Bytecode-O0	0/266（0.154×）	0/13（0.134×）	27/69（1.016×）
Bytecode-O1	0/266（0.155×）	0/13（0.134×）	27/69（1.005×）
Trace-O0	0/266（0.017×）	0/13（0.014×）	15/69（0.345×）
Trace-O1	0/266（0.017×）	0/13（0.014×）	15/69（0.347×）

表 8 的分母包含失败组合，加速比几何平均仅使用该配置的成功集合；表 9 进一步采用所有配置共同完成的集合消除不同条件几何平均之间的样本差异。模型层 69 个入口中，有 39 个至少存在一种成功且稳态加速的配置，其余 30 个没有观测到任何加速的成功配置（包括存在未完成配置的情形）；这些结果并不证明失败配置在修复后必然无法加速。

表 9　共同完成所有七种配置的工作负载上的几何平均加速比（×）。

层级	共同集合	AST-O0	AST-O1	Bytecode-O0	Bytecode-O1	Trace-O0	Trace-O1
算子	266	0.107	0.107	0.154	0.155	0.017	0.017
子图	11	0.208	0.206	0.158	0.158	0.014	0.014
模型	56	1.246	1.246	1.017	1.006	0.365	0.368

![39 个工作负载的稳态加速比](steady.svg)

**图 4　相对 PyNative 的稳态加速比。** 算子和子图采用对数纵轴，模型采用线性纵轴，虚线表示 1×，叉号表示执行失败。

**表 2　六种配置共同成功的用例上的稳态加速比几何平均（×）。**

| 层次 | 共同用例数 | AST-O0 | AST-O1 | Bytecode-O0 | Bytecode-O1 | Trace-O0 | Trace-O1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 算子 | 13 | 0.101 | 0.100 | 0.144 | 0.146 | 0.018 | 0.018 |
| 子图 | 11 | 0.208 | 0.206 | 0.158 | 0.158 | 0.014 | 0.014 |
| 完整模型 | x | x | x | x | x | x | x |

[分层统计](level-summary.csv) · [逐例结果](metrics.csv)

图 2(CDF.png)　各配置在三类共同成功集合上的稳态加速比分布。 横轴采用对数刻度，竖虚线为 1× 基线。CDF 表示加速比不大于横坐标对应数值的用例比例；模型与子图的失败用例不进入此条件分布。

不同粒度间出现了明确的性能分化：全部 1,596 个单算子 JIT 组合与 74 个成功子图组合的稳态延迟均高于各自 PyNative 基线；模型层则存在一批幅度较大的加速结果。对 56 个共同成功模型进一步按加速配置数分类，6、4、2、0 个配置加速的模型分别为 13、15、5、23 个。因此，多数模型并未在所有前端下呈现相同收益。AST-O1、Bytecode-O1 和 Trace-O1 在该集合上分别为 33/56、27/56 与 14/56 个模型加速，Trace-O1 的几何平均仅 0.368×。

### 5.2.2. 共同成功模型上的对照

**表 3　56 个共同成功模型与 13 个入选模型的稳态表现。** [统计数据](common-models.csv)

| 配置 | 共同模型中加速数 | 共同模型几何平均 | 代表模型中加速数 | 代表模型几何平均 |
|---|---:|---:|---:|---:|
| AST-O0 | 33/56 | 1.246× | 12/13 | 1.963× |
| AST-O1 | 33/56 | 1.246× | 12/13 | 1.912× |
| Bytecode-O0 | 27/56 | 1.017× | 11/13 | 1.432× |
| Bytecode-O1 | 27/56 | 1.006× | 11/13 | 1.409× |
| Trace-O0 | 14/56 | 0.365× | 10/13 | 0.972× |
| Trace-O1 | 14/56 | 0.368× | 10/13 | 0.981× |

### 5.2.3 E2E Latency Breakdown

示意图如下（E2E-breakdown-Example.svg）

下表将 O1 代表步按设备任务的时间边界分解，单位为 ms。步号对应原始时间线中的 `ProfilerStep#`。

| 子图 | 配置 | 步号 | 步时 | 首任务前 | 设备任务并集 | 任务间隙 | 末任务后 |
|---|---|---:|---:|---:|---:|---:|---:|
| MQA | AST | 5 | 2.022 | 1.034 | 0.108 | 0.702 | 0.177 |
| MQA | Bytecode | 4 | 1.006 | 0.092 | 0.112 | 0.724 | 0.077 |
| CBAM Block | AST | 11 | 2.135 | 1.119 | 0.192 | 0.649 | 0.174 |
| CBAM Block | Bytecode | 6 | 7.729 | 0.237 | 0.150 | 6.949 | 0.393 |
| ResNet Block | PyNative | 7 | 0.352 | 0.080 | 0.087 | 0.123 | 0.061 |
| ResNet Block | Trace | 2 | 40.510 | 19.065 | 0.088 | 0.328 | 21.029 |

**Bytecode 的图调用次数随子图变化。** MQA 的 AST-O1 和 Bytecode-O1 各执行 26 个设备任务，两者的步时差为 1.016 ms，其中 0.942 ms 来自首任务之前。Bytecode-O1 的 10 步均记录到一次 `PIJitGuard`、31 次 `PyNativeFrontendTask`，未记录到 `PIJitRunGraph`。其前端任务数与 PyNative 相同。

CBAM Block 的 Bytecode-O1 每步则出现 17 次 `PIJitGuard` 和 6 次 `PIJitRunGraph`。代表步中，6 次图调用覆盖 6.309 ms。尽管设备任务从 AST-O1 的 30 个降至 27 个，设备执行时间也减少了 0.042 ms，任务间隙却增加了 6.300 ms。10 步内，Bytecode-O1 的间隙均处于 6.811–7.523 ms，AST-O1 仅为 0.618–0.877 ms。多次图调用与逐算子任务交替出现时，减少设备工作量不足以抵消任务衔接的开销。

ResNet 与 Speech Transformer 的任务间隙缩短

![三个完整模型七种配置的稳态代表步分解](profile6-models.svg)

**图 10　完整模型稳态代表步的时间组成。** PN 表示 PyNative。柱顶为采集步时，三个面板分别使用独立纵轴。设备任务并集与任务间隙在实际执行中交替出现，堆叠高度表示各自的累计时间。[代表步与原始文件索引](profile6-selected.csv) · [全部步骤](profile6-steps.csv) · [复算](analyze_profile6.py) · [绘图](plot_profile6.py)

从 PyNative 切换到 AST-O1，ResNet-50 的代表步缩短 23.634 ms。任务间隙从 34.239 ms 降至 7.292 ms，设备执行时间从 5.994 ms 降至 4.931 ms，而首任务前的时间从 0.123 ms 增至 4.420 ms。任务间隙的缩减足以覆盖新增的执行准备时间。ResNet-152 也呈现这一特征，任务间隙从 104.147 ms 降至 26.665 ms。

两个模型的任务序列提供了进一步的解释。ResNet-50 的 PyNative 每步包含 53 次 `BNInfer`，每次之后紧接 4 个 `TensorMove`。六种 JIT 配置均未出现这 212 个搬运任务，其余任务的类型计数保持一致，每步任务数从 545 减至 333。ResNet-152 中，相同模式对应 155 次 `BNInfer` 和 620 个 `TensorMove`，每步任务数从 1,599 减至 979。两个模型的 PyNative 代表步中，搬运任务自身的时长之和分别仅为 0.813 和 2.727 ms。

Speech Transformer 提供了相反的任务数量变化。AST-O1 的任务数从 123 增至 129，设备执行时间从 1.029 ms 变为 1.028 ms，任务间隙却从 12.729 ms 缩至 4.495 ms，主实验仍获得 2.120× 加速。对三个模型逐一检查，六种 JIT 配置各 10 步中的最大任务间隙总量均低于该模型 PyNative 的最小值。**这三个模型共有的收益来源是设备任务衔接更紧密，任务数下降并非必要条件。**

### 5.2.4 整图捕获成功后，哪些开销仍会抵消收益？

BERT、DCGAN 和 AlexNet 均通过 AST 与 Bytecode 的严格整图实验，Trace 也能复用首次构建的图。然而，三个模型在主实验中分别只有四种、两种和零种配置获得加速。图 11 比较这三个模型在 910B2 上的执行时间线。对每个模型，六种 JIT 配置在全部稳态步中的设备任务类型及各类型计数均相同。这使我们可以在任务构成一致的条件下比较不同前端的执行开销。

![BERT、DCGAN 和 AlexNet 的稳态代表步分解](profile3-models.svg)

**图 11　不同捕获方式下的稳态步时分解。** 图例与图 10 相同，各面板使用独立纵轴。柱顶标注插桩步时（ms）。[代表步](profile3-selected.csv) · [全部步骤](profile3-steps.csv) · [时间线与源码核验](Profile3-notes.md)

**BERT 的任务间隙缩短，但 Trace 在末任务后仍有三次张量转换。** 与 PyNative 相比，三种 JIT 前端每步均增加 13 个 `Transpose`，任务数从 264 增至 277。AST-O1 的任务间隙从 23.592 ms 降至 7.495 ms，足以抵消首任务前新增的 2.403 ms 和设备执行增加的 0.466 ms。Bytecode-O1 和 Trace-O1 也将间隙分别缩至 9.126 和 8.700 ms。AST-O1、Bytecode-O1 和 Trace-O1 的步时分别为 15.669、19.825 和 85.583 ms。

差异主要出现在 Trace-O1 的最后一个设备任务结束之后。该区间长达 68.112 ms，其中三个 `Asnumpy` 事件覆盖 64.642 ms，占 94.9%。第一次转换在末任务完成前已经开始，这里仅计入它与该区间重叠的部分。10 个稳态步中，末任务后的时间均为 67.652–69.399 ms，其中 `Asnumpy` 覆盖 64.299–65.997 ms。即使只考虑这部分转换时间，也已超过 PyNative 的完整步时。

**DCGAN 的 AST 与 Bytecode 差距集中在首任务前。** PyNative 每步执行四次 `BNInfer`，每次紧随四次 `TensorMove`。六种 JIT 配置均省去这 16 个任务。AST-O1 和 Bytecode-O1 的设备执行时间分别为 1.023 和 1.016 ms，任务间隙分别为 0.074 和 0.090 ms，两者的代表步却相差 1.128 ms。其中 1.111 ms 来自首任务前的时间差。Bytecode-O1 的两次 `PIJitGuard` 在该区间覆盖 1.108 ms，10 步的覆盖时间均在 1.085–1.503 ms。对于设备执行仅约 1 ms 的模型，图复用前的条件检查已与设备计算耗时相当。

这一对照解释了同批次中 Bytecode 相对 AST 的额外时间。相对 PyNative，Bytecode-O1 在 910B2 插桩代表步中更快（3.090 对 3.619 ms），在 910B1 无插桩主实验中却更慢（3.070 对 2.373 ms）。两次测量的设备和插桩条件同时变化，无法仅凭守卫事件判定相对 PyNative 的排名为何改变。

**AlexNet 可节省的任务间隙很小。** PyNative 与全部 JIT 配置每步均执行 33 个设备任务。与 PyNative 相比，AST-O1 将任务间隙从 0.732 ms 缩至 0.575 ms，设备执行仅缩短 0.013 ms，首任务前却从 0.131 ms 增至 0.838 ms。Bytecode-O1 与 Trace-O1 的首任务前时间分别达到 0.987 和 3.349 ms。六种 JIT 配置共 60 步的最短准备时间为 0.838 ms，仍高于 PyNative 10 步的最大值 0.379 ms。即使能够整图执行，有限的任务衔接收益也难以抵消每次调用的准备成本。

## 5.3 实验结果三：首次调用成本、回本与预算相关的收益

### 5.3.1 首次调用与稳态节省

![13 个模型的首次调用延迟](first-call.svg)

**图 5　PyNative 与六种 JIT 配置的首次调用延迟。**

13 个模型的 PyNative 首次调用耗时为 0.505–9.795 s，JIT 首次调用耗时为 1.124–33.564 s。即便固定模型，额外开销也随配置显著变化。以 ResNet-152 为例，Bytecode-O0 比 PyNative 多耗时 24.016 s，Trace-O0 多耗时 8.737 s。两者每次稳态调用分别节省 21.165 和 48.334 ms，预计需要 1,135 和 181 次后续调用才能持平。

![13 个模型在六种 JIT 配置下的预计后续回本次数](break-even.svg)

**图 6　收回首次额外成本所需的后续调用数。** 纵轴采用对数刻度，叉号表示成功执行但无有限回本点。

**表 4　预计盈亏平衡所需的后续调用数 $K$。**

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

**观察 5　首次额外成本更低的模型，可能需要更多次调用才能回本。** 在 Trace-O0 下，ResNet-18 的首次额外成本为 2.318 s，约为 ResNet-152 的四分之一。但 ResNet-18 的稳态延迟仅从 10.531 ms 降至 10.370 ms，每次节省 0.161 ms。因此，ResNet-18 的回本阈值达到 14,401 次，约为 ResNet-152 的 80 倍。算子与子图的 152 个成功组合均有正的首次额外成本且稳态延迟上升，因而无有限回本点。

### 5.3.1 首次Compile开销

Bytecode 的首次延迟对优化级别的响应在两个子图上尤为显著。ResNet Block 从 O0 的 19.675 s 降至 O1 的 8.863 s，CBAM Block 从 44.110 s 降至 9.845 s。放大这两个子图的首次调用时间线，主导长延迟的是嵌套在 `PIJitCapture` 内的 `GeCompileGraph`。下表列出同一采集窗口内的步时和 GE 编译区间并集，单位为秒。

| Bytecode 子图 | O0 步时 | O0 GE 编译 | O1 步时 | O1 GE 编译 |
|---|---:|---:|---:|---:|
| ResNet Block | 31.292 | 30.205 | 10.613 | 9.604 |
| CBAM Block | 56.222 | 54.488 | 11.714 | 9.951 |
| MQA | 0.949 | 未观测到 | 1.029 | 未观测到 |

ResNet Block 的采集步时在两档之间相差 20.679 s，其中 GE 编译区间相差 20.601 s。CBAM Block 的两个差值分别为 44.508 s 和 44.537 s。两例中，GE 编译时间的变化均接近整步变化。MQA 同样进入 `PIJitCapture`，但两档均未出现对应的 GE 编译事件，首次调用也没有同量级的开销。

完整模型还存在与 PyNative 共有的首次开销。ResNet-50 的 PyNative 首步为 11.015 s，其中 `AscendCL@opCompile` 覆盖 10.044 s。AST-O1 首步为 14.678 s，框架编译器事件占 5.548 s，随后首次执行中的 `opCompile` 占 8.794 s。ResNet-152 的 AST-O1 编译器事件进一步增至 12.332 s，内部的 `AbstractAnalyze` 从 ResNet-50 的 3.012 s 增至 7.311 s。图分析与首次算子编译共同影响首次延迟。

**首次算子编译在时间线中的位置也随模型变化。** BERT 的 AST-O1 首步为 14.268 s，首个设备任务启动前已出现 3.997 s 的框架编译和 9.549 s 的 `opCompile`。Bytecode-O1 的 `PIJitCapture` 在首任务前覆盖 10.623 s，首步达到 19.523 s。相比之下，DCGAN 的 AST-O1 在 1.347 s 时便启动首个任务，9.714 s 的 `opCompile` 全部位于首末任务之间。其 PyNative 在同一区间也有 10.003 s 的 `opCompile`。AlexNet 的七种配置均未观测到该事件，AST-O1 和 Bytecode-O1 的首次步时分别为 1.695 和 2.523 s，其中框架编译和字节码捕获分别覆盖 1.390 和 2.248 s。

### 5.3.2 稳态最快与最早回本

**观察 6　12 个存在有限回本点的模型中，5 个的稳态最快配置与最早回本配置不同。** ResNet-18 和 ResNet-50 的 AST-O1 稳态更快，AST-O0 却更早回本。EfficientNet、MobileNetV2 和 Speech Transformer 呈现相反的次序。以 EfficientNet 为例，AST-O1 首次执行比 AST-O0 少耗时 264 ms，稳态每次调用却多耗时 0.364 ms。前者在 254 次后续调用后即可回本，后者需要 266 次。

### 5.3.3 调用预算与累计性能

![13 个模型的累计时间预测曲线](total-time.svg)

**图 7　不同总调用次数下七种配置的预计累计耗时。**

![按四种总调用次数比较最佳 JIT 与 PyNative](budget-speedups.svg)

**图 8　PyNative 预计累计耗时与同一预算下最快 JIT 预计累计耗时之比。** [各预算的配置与预测值](budget-speedups.csv)

**观察 7　总调用预算为 250、500、1,000 和 3,000 次时，分别有 8、11、12 和 12 个模型预计可获得累计收益。** BERT 在 250 次时已达到 1.086×。DCGAN 虽然有两种配置稳态加速，但在 500 次时最佳 JIT 的累计加速比仍为 0.994×，到 1,000 次时才达到 1.025×。AlexNet 在 3,000 次时仍只有 0.614×。其所有 JIT 配置的首次成本和稳态延迟均高于 PyNative，延长调用序列无法逆转这一关系。

### 5.3.4 最优配置的适用区间

![随总调用预算变化的最优配置](configuration-ranges.svg)

**图 9　预计累计耗时最短的配置及其适用区间。** 横轴为对数刻度，标注值为对应配置开始领先的总调用次数。[区间数据](configuration-ranges.csv)

**观察 8　最早回本的 JIT 配置可以在较长的调用区间内保持领先。** 在 ResNet-18 上，AST-O0 从总调用数 234 起领先，直到 12,105 次才被 AST-O1 超过。ResNet-50 上的同向切换发生在 1,828 次。MobileNetV2、Speech Transformer 和 EfficientNet 则分别在 344、503 和 727 次由 AST-O1 转为 AST-O0。其余 7 个可回本模型超过 PyNative 后均由同一配置持续领先。其中，BERT 与 DCGAN 的 AST-O1 分别从第 170 和第 595 次总调用起领先。AlexNet 在所有正整数预算下均由 PyNative 领先。

## 6 讨论
/todo

## 10 相关工作

### 10.1 深度学习编译与图捕获

TVM 在图和算子层实施优化以适配不同硬件后端，Ansor 进一步通过搜索生成高性能张量程序 [9, 10]。这类工作研究给定计算表示以后，如何将其映射为高效的执行计划。从 Python 程序到这一表示，还需要确定哪些计算可以进入图。PyTorch 2 通过 TorchDynamo 分析 Python 字节码并捕获 FX 图，再由 TorchInductor 等后端继续编译 [3]。MindSpore 提供多种捕获前端和可独立设置的优化级别 [1]。本文固定后端与设备，在同一前向上比较前端选择和优化级别，因而可以分别观察这两个配置维度与执行覆盖、稳态加速之间的关系。

### 10.2 昇腾架构与框架性能

AIbench 通过微基准表征昇腾处理器的矩阵计算、向量计算和数据传输能力 [6]。Wang 等从算子、模型和优化技术等层次评估 MindSpore 在 Ascend 上的表现，Zhu 等比较同一平台上 MindSpore 与 PyTorch 的算子和模型性能 [7, 8]。这些工作表明，设备能力与框架组织共同决定应用性能。Hermes 进一步将运行时剖析和分层瓶颈分析用于昇腾训练作业 [4]。本文关注固定输入的推理前向，将框架和硬件保持一致，以每个用例自身的 PyNative 执行为基线。这样可以在相同的模型、输入和计时边界下，直接计算切换 JIT 配置多支付的首次时间，以及后续每一次调用可以节省的时间。

### 10.3 分层基准与有限任务成本

Deep500 将深度学习评测分为算子、网络处理、训练和分布式训练等层次，提供模块化、可复现的基准基础设施 [5]。TorchBench 通过代表性模型扩大框架 API 覆盖，支持在真实的调用组合中发现性能回归 [2]。MindJITBench 将其中与推理相关的测量组织为算子、子图和模型三个粒度，并让每个入口使用同一套配对计时协议。单算子与子图提供局部程序的执行尺度，完整模型保留应用入口和实际组合关系。本文进一步用首次额外成本与稳态单次节省估计回本阈值，并在同一调用预算下比较多个前端和优化级别。

## 11 结论

MindJITBench 在 Ascend 910B 上比较了 x 个负载的 x 个 JIT 组合。默认模式下 x 个组合完成执行，其中算子与子图的 x个成功组合均出现稳态减速。每档 AST 和 Bytecode 均能整图捕获全部 13 个算子和 13 个模型，在 13 个子图上的成功数分别为 13 和 0。在 56 个共同成功模型上，两档优化级别下均分别有 33、27 和 14 个模型从 AST、Bytecode 和 Trace 获得加速。

对三个子图与六个完整模型的剖析表明，设备任务间隙缩短能否转化为稳态加速，取决于每次图调用的准备和结果处理成本。DCGAN 的 Bytecode 守卫检查耗时与设备执行相当，AlexNet 的准备开销超过节省的任务间隙，BERT 的 Trace 在图返回后反复进行张量转换。整图捕获与缓存复用均不足以保证加速。

13 个代表模型中，10 个在全部配置下加速，BERT 和 DCGAN 的收益取决于捕获方式，AlexNet 在所有配置下均减速。66 个可回本组合需要 169 至 14,401 次后续调用，另有 12 个组合无有限回本点。即使存在可回本配置，12 个模型中仍有 5 个的稳态最快配置与最早回本配置不同。给定预期调用次数，联合比较首次与稳态延迟可以判断何时采用 JIT，以及何时保留 PyNative。

[配对数据](metrics.csv) · [图表复算脚本](build_figures.py)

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
