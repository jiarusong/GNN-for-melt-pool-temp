# 有限元输入、功率映射与温度重建

[English](README.en.md) · [项目首页](../../README.md) · [上一级](../README.md)

## 1. 核对算例与节点

按[运行指南](../README.md)准备 210 和 401。`data/fem/<id>` 应包含一个 K 文件、出生表、节点坐标、求解指标、温度批次和相对清单。[case_node_index_utils.py](case_node_index_utils.py) 与 [export_nodes.py](export_nodes.py) 负责坐标和顺序映射。算例 210 对应 40,418 个节点，401 对应 25,608 个节点。

## 2. 从 CPU 示例生成单层和整例时间表

先运行代码指南第 4 节中的示例。下方读取第 2 层两步优化结果，整例时间表中其余各层保留基线功率。

```bash
nodes=out/example/power/nodes.csv
python code/FEM/schedule.py --case-dir data/fem/210 --nodes "$nodes" --out out/full
python code/FEM/schedule.py --case-dir data/fem/210 --nodes "$nodes" --restart-layer 2 --out out/layer2
python code/FEM/restart.py --case-dir data/fem/210 --schedule-csv out/layer2/optimized_power_schedule.csv --output-dir out/prepared --prepare-only
```

[schedule.py](schedule.py) 要求 FEM5 同算例。按 0.5 mm 层厚追踪打印高度，逐层匹配开光点。时间容差 0.0001 s，坐标容差 0.00001 mm。未选层保留原功率，关光点归零。检查输出表的 `power_q_in` 与摘要 JSON。

[restart.py](restart.py) 默认选取不晚于层起点的最近快照。上一层功率改变后，需要重新确认初温。目录 `prepared` 中不同排序的温度数组不能直接互换。

## 3. GPU 复算示例

以下为需另行配置 CUDA 的命令，未在本次 CPU 检查中执行。先检查 [gamma2.py](gamma2.py) 和 [solve.py](solve.py) 的依赖、稳定步长及输出空间。`0.001` s 为示例值，程序可能因超过稳定步长而终止。

```bash
python code/FEM/restart.py --case-dir data/fem/210 --prepared-dir out/prepared --output-dir out/replay --dt-mode runtime_critical
python code/FEM/solve.py --case-dir data/fem/210 --power-curve-csv out/full/optimized_power_schedule.csv --dt-s 0.001 --snapshot-every-n-steps 100 --output-dir out/solve
python code/FEM/snapshots.py --case-dir data/fem/210 --temp-batch-dir out/solve/rerun_temp_batches --rerun-dir out/solve --output-dir out/temperature
```

整例按时间步中点线性插值，单层重启动按最近功率采样点对齐。默认功率为吸收量，传入入射量时确认 `--incident`。快照由 [snapshot_io.py](snapshot_io.py) 分批写入，以 `node_xyz` 顺序保存。积分步长和保存间隔要分别记录。

## 4. 后处理

[temperature.py](temperature.py) 按原始查询时刻匹配快照，默认采用阈值高斯加权。[snapshots.py](snapshots.py) 以保存时刻采样轨迹，默认采用顶层局部 RBF 插值。比较前统一时间轴和平均定义。[tracks.py](tracks.py) 分割连续轨迹，[smooth.py](smooth.py) 在段内过滤异常并平滑。[random_power.py](random_power.py) 提供随机功率输入。

## 5. 复算前逐项核对

| 对象 | 算例 210 第 2 层示例 | 出现偏差时 |
|---|---|---|
| `out/full/optimized_power_schedule.csv` | 6,752 行，保留整条时间轴 | 检查是否遗漏关光行 |
| `out/layer2/optimized_power_schedule.csv` | 678 行，612 行开光，66 行关光 | 核对层号、坐标和时间排序 |
| `optimized_power_schedule_summary.json` | 层起点约 67.272355 s，终点约 135.861790 s | 核对起止时间和基准吸收功率 |
| `out/prepared/` | 67.272 s 快照，准备起步 664 | 查 `node_temp_batches.json` 和时间列 |

在运行目录中检查开关光、功率范围和基准量。功率表采样间隔约 0.101314 s，求解步长另行确定。

```python
import numpy as np
import pandas as pd
p = pd.read_csv("out/layer2/optimized_power_schedule.csv")
active = p.laser_state > 0.5
assert len(p) == 678 and active.sum() == 612
assert p.loc[active, "power_q_in"].between(150, 260).all()
assert (p.loc[active == False, "power_q_in"] == 0).all()
assert np.allclose(p.power_factor, p.power_q_in / 200)
assert np.allclose(p.laser_power_w * 0.4, p.power_q_in)
```

保留同次运行的网格版本、节点映射、功率表和摘要。`prepared_restart_temperature_batch_order.npy`、`prepared_restart_temperature_k_order.npy` 和 `prepared_restart_temperature_solver_order.npy` 的节点排列不同。若上游层重新计算，需重新核对初温。
