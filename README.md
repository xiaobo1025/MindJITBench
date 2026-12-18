# MindJITBench

**[阅读中文论文《Ascend NPU 上 MindSpore JIT 的性能与适用性研究》](TPDS-paper/representative/MindJITBench-zh.md)**

[实验方法](experiments/README.md) · [代表案例数据](TPDS-paper/representative/metrics.csv) · [完整配对结果](experiments/data/20261208_114721_746682/paired_metrics.csv) · [研究进度](TPDS-paper/representative/Research-roadmap.md)

MindJITBench 在 Ascend NPU 上比较 MindSpore 的 PyNative 与六种 JIT 配置。论文围绕三个问题展开。哪些负载能完成执行？稳定运行后能快多少？考虑首次调用成本，需要复用多少次才能回本？

## 性能结果

主实验覆盖 348 个工作负载实例，每个实例测试 7 种配置。正文从算子、子图和完整模型各选 13 个案例，分析 234 个 JIT 配置与负载的组合，其中 230 个完成测试。

![39 个代表案例的稳态加速比，按算子、子图和模型分组](TPDS-paper/representative/steady.svg)

- **算子和子图**的 152 个成功组合均慢于 PyNative。
- **完整模型**中有 10 个在全部六种配置下加速，BERT、DCGAN、AlexNet 分别有 4、2、0 种配置加速。[56 个共同成功模型的统计](TPDS-paper/representative/common-models.csv)给出了更广范围的对照。
- **回本次数**根据首次额外开销与稳态单次节省估算。13 个代表模型的 78 个组合中，66 个预计需要在首次之后再调用 169 至 14,401 次，其余 12 个无有限回本点。每组实测 100 次，超出实测窗口的部分属于预测。

当前严格整图分析覆盖 39 个负载，Trace 重放覆盖 29 个，时间线剖析覆盖其中 9 个。[新增 9 个负载的实验说明](experiments/README.md#本轮增量实验)

| 想了解的问题 | 图表与数据 |
| --- | --- |
| 哪些配置完成了测试？ | [执行覆盖](TPDS-paper/representative/coverage.svg) |
| 哪些用例通过整图或重放验证？ | [整图与重放](TPDS-paper/representative/capture.svg) · [逐例核验](TPDS-paper/representative/capture-cases.csv) |
| 首次开销和稳态差异出现在哪些阶段？ | [时间线核验](TPDS-paper/representative/Profile6-notes.md) · [模型分解图](TPDS-paper/representative/profile6-models.svg) · [代表步](TPDS-paper/representative/profile6-selected.csv) |
| 首次执行耗时多少？ | [首次调用延迟](TPDS-paper/representative/first-call.svg) |
| 首次成本何时能收回？ | [回本次数](TPDS-paper/representative/break-even.svg) · [累计时间预测](TPDS-paper/representative/total-time.svg) |
| 给定调用次数，哪种配置预计最快？ | [预算加速比](TPDS-paper/representative/budget-speedups.svg) · [配置选择区间](TPDS-paper/representative/configuration-ranges.svg) |

## 离线复算

在仓库根目录执行以下命令。复算只需 Python、NumPy 与 Matplotlib，无需 NPU 或 MindSpore。

```bash
python3 -m pip install numpy matplotlib
python3 experiments/analyze.py experiments/data/20261208_114721_746682
python3 TPDS-paper/representative/build_figures.py
python3 TPDS-paper/representative/analyze_fullgraph.py --plot-only
python3 TPDS-paper/representative/plot_profile6.py
python3 TPDS-paper/representative/analyze_profile3.py --plot-only
```

第一条 Python 脚本命令从逐步计时重建完整配对表，第二条重建论文图 2、4–9 和代表案例统计，最后三条从导出数据重建图 3、10 和 11。图 1 由 GitHub 直接渲染论文中的 Mermaid 代码。

中文工作稿第 8 节结合 3 个子图和 6 个模型的 63 个首次调用与 630 个稳态步分析耗时差异。[910B1 原始剖析数据](experiments/profiling/20261217_145527_357860/)对应首轮六个负载。[910B2 原始剖析数据](experiments/profiling/20261218_133502_286365/)、[时间线核验](TPDS-paper/representative/Profile3-notes.md)与[图 11](TPDS-paper/representative/profile3-models.svg)覆盖 BERT、DCGAN、AlexNet。

这两个批次分别作为一次性快照收录。后续新增的 profiling 批次及已有快照的本地变动默认不提交，只有明确要求时才更新。
