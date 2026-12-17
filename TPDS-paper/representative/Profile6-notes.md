# 六个负载的 CPU/NPU 时间线核验

[论文第 8 节](MindJITBench-zh.md#8-性能剖析首次开销与稳态收益的来源) · [代表步索引](profile6-selected.csv) · [全部 462 步](profile6-steps.csv) · [图 11](profile6-models.svg)

主性能批次为 `20261208_114721_746682`。独立剖析批次为 `experiments/profiling/20261217_145527_357860/`，Ascend 910B1、MindSpore 2.8.0，`fullgraph=False`。本批次未单独采集 IR 或重复无插桩计时。

## 在 Chrome 中复核

在代表步索引中筛选 `case`、`config`、`stage`。将批次目录与 `trace` 列的相对路径拼接，在 `chrome://tracing/` 用 Load 打开文件，搜索 `Python::PythonObserved::ProfilerStep#` 和 `step` 列的编号。选择完整的 X 事件，查看其持续时间和同一时间范围内的其他线程。步号是采集器的编号。

| 观测 | 文件对应的负载和配置 | 步号 | 检索事件 |
|---|---|---:|---|
| 后端编译 | cbam_block / bytecode_O0、bytecode_O1 / cold | 0 | PIJitCapture、GeCompileGraph |
| 首次公共开销 | resnet50 / eager、ast_O1 / cold | 0 | opCompile、AbstractAnalyze |
| 多次图调用 | cbam_block / bytecode_O1 / steady | 6 | PIJitGuard、PIJitRunGraph |
| 两组步时 | resnet_block / trace_O1 / steady | 2、7 | Asnumpy、RunGraph |
| 首任务前的准备 | resnet152 / ast_O1、trace_O1 / steady | 10 | DataPrepareActor、PrepareStoreData |

## 统计口径

- `main_ms` 来自 [metrics.csv](metrics.csv)。`wall_ms` 为所选步持续时间。首次取 #0，稳态选第 5 小的真实步，时长相同则步号小者在前。`min_ms/median_ms/max_ms` 描述对应文件的全部步。ResNet Block 两档 Trace、CBAM Block 的 Trace-O0 共 3 组的下中位步时偏离统计中位数超过 10%。
- `pre_ms/device_ms/gap_ms/post_ms` 为四个互斥分量。`kernel_types` 为窗口内任务类型计数。`move_ms` 仅累加 TensorMove 时长。`bn_four_moves` 统计按开始时间排序后紧跟四个 TensorMove 的 BNInfer 次数。
- `outside` 标记 CSV 步号匹配但完全落在窗外的任务数。CBAM Block 的 Bytecode-O0 首步有一个任务在窗口结束约 0.239 ms 后开始，已排除。全部窗口的设备任务并集均与 `step_trace_time.csv` 的 Computing 一致。
- 每份文件的 `csv_tasks` 与 `op_statistic.csv` 的 `op_count` 均一致。`top_op` 按该文件算子总时长选取。`api_stream_sync` 和 `api_opcompile_ms` 来自整份 `api_statistic.csv`。全部步的 `opcompile_ms` 之和与对应文件汇总的差小于 0.001 ms。文件汇总不能直接作为稳态单步数值。
- 其他事件前缀见[脚本中的 EVENTS](analyze_profile6.py)。`*_count` 为与窗口相交的事件数，`*_ms` 为同类事件在窗口内的覆盖时长。`store_before_first_ms` 只取 PrepareStoreData 在首任务前的部分。零值表示没有记录到对应标签或时长为零。

在仓库根目录用以下命令从本地原始数据复算。仅重绘图 11 时可直接运行第二行。

```bash
python TPDS-paper/representative/analyze_profile6.py
python TPDS-paper/representative/plot_profile6.py
```
