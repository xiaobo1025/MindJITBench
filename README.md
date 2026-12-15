# MindJITBench

**[阅读中文论文《Ascend NPU 上 MindSpore JIT 的性能与适用性研究》](TPDS-paper/representative/MindJITBench-zh.md)**

[实验方法](experiments/README.md) · [代表案例数据](TPDS-paper/representative/metrics.csv) · [完整配对结果](experiments/data/20261208_114721_746682/paired_metrics.csv) · [研究进度](TPDS-paper/representative/Research-roadmap.md)

MindJITBench 在 Ascend NPU 上比较 MindSpore 的 PyNative 与六种 JIT 配置。论文围绕三个问题展开。哪些负载能完成执行？稳定运行后能快多少？考虑首次调用成本，需要复用多少次才能回本？

## 性能结果

主实验覆盖 348 个工作负载实例，每个实例测试 7 种配置。正文从算子、子图和完整模型各选 6 个案例，分析 108 个 JIT 配置与负载的组合，其中 104 个完成测试。

![18 个代表案例的稳态加速比，按算子、子图和模型分组](TPDS-paper/representative/steady.svg)

- **算子和子图**的 68 个成功组合均慢于 PyNative。
- **完整模型**的 6 个案例选自所有 JIT 配置均有稳态收益的模型。其结果仅描述这类模型。[56 个共同成功模型的统计](TPDS-paper/representative/common-models.csv)给出了更广范围的对照。
- **回本次数**根据首次额外开销与稳态单次节省估算。六个模型预计需要在首次之后再调用 181 至 2,910 次。每组实测 100 次，超出实测窗口的部分属于预测。

| 想了解的问题 | 图表与数据 |
| --- | --- |
| 哪些配置完成了测试？ | [执行覆盖](TPDS-paper/representative/coverage.svg) |
| 前 100 次的时间花在哪里？ | [实测耗时组成](TPDS-paper/representative/phase-cost.svg) |
| 首次成本何时能收回？ | [回本次数](TPDS-paper/representative/break-even.svg) · [累计时间预测](TPDS-paper/representative/total-time.svg) |
| 给定调用次数，哪种配置预计最快？ | [预算加速比](TPDS-paper/representative/budget-speedups.svg) · [配置选择区间](TPDS-paper/representative/configuration-ranges.svg) |

## 离线复算

在仓库根目录执行以下命令。复算只需 Python、NumPy 与 Matplotlib，无需 NPU 或 MindSpore。

```bash
python3 -m pip install numpy matplotlib
python3 experiments/analyze.py experiments/data/20261208_114721_746682
python3 TPDS-paper/representative/build_figures.py
```

第一条 Python 脚本命令从逐步计时重建完整配对表，第二条重建论文图 2–8 和代表案例统计。图 1 由 GitHub 直接渲染论文中的 Mermaid 代码。

当前为中文工作稿，重点是性能测量与观察。机制分析留待后续验证。仓库保留主批次计时、失败记录和分析脚本，历史归档、模型权重、设备日志、原始 profiling 和 IR 文件留在本地。
