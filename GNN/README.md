# Edge GNN 训练、评估与反演

[English](README.en.md) · [项目首页](../../README.md) · [上一级](../README.md)

先进入[示例工作目录](../README.md)。所有命令指定独立输出。训练可用 CUDA，附加 `--cpu` 可强制使用 CPU。

## 1. 数据与网络

[graphs.py](graphs.py) 读取每层 NPZ 并检查列顺序、尺寸、边界和输入有限性。[model.py](model.py) 将源节点、目标节点和边属性拼接，经过多层感知机计算消息，按接收节点求均值，再通过残差更新和层归一化得到新的节点状态。输出头为每个轨迹点预测一个温度。`--model mlp` 可关闭图消息传递做对照。

## 2. 训练与测试

```bash
python code/GNN/workflow.py train --source fem5 --epochs 300 --out out/fem5
python code/GNN/workflow.py evaluate --checkpoint out/fem5/best.pt --out out/test
python code/GNN/workflow.py evaluate --checkpoint out/fem5/best.pt --source fem6 --split all --out out/external
```

- [workflow.py](workflow.py) 默认以算例为单位打乱分组，种子 42，训练、验证、测试约为 70%、15%、15%。`--split layer` 允许同一算例跨组。外部评估用 `--split all`，单独记录来源。
- 训练组估计连续特征和有效标签的均值及标准差。段类别和两个边标记保留原值。损失为标准化温度的均方误差。按验证 RMSE 保存最优模型。
- 默认 `--hidden 128 --depth 4 --batch-size 8 --lr 0.001 --patience 40`。`--demo` 使用前五个算例的前两层。训练写出 `best.pt`、`config.json` 和 `history.csv`。
- 默认使用八维输入。加入 `--history` 启用第九列。`--drop x y` 删除平面坐标。`--edges is_causal_path` 或 `--edges is_local_geometry` 只保留指定边。比较时保持数据划分一致。

## 3. 反演和绘图

```bash
python code/GNN/workflow.py optimize --checkpoint out/fem5/best.pt --case 210 --target 1700 --steps 600 --out out/power
python code/GNN/plot.py --nodes out/power/nodes.csv --case 210 --layer 2 --output out/layer2.png
```

冻结模型，保留 `q_smooth_i`。Adam 以默认学习率 0.05 更新逐点参数，使用 sigmoid 将吸收功率限制在 150–260 W。主损失为预测与目标之差除以 100 K 后的均方值。`--smooth` 和 `--change` 分别惩罚相邻功率变化及偏离初始功率，两项默认均为零。

省略层号时，各层独立优化。使用历史温度的模型必须指定 `--layer`，历史温度在该次优化中固定。另见[归档闭环实验](../../results/04_case_optimization/README.md)。

## 4. 输出解读

`nodes.csv` 保存逐点输入和预测，`layers.csv` 汇总各层误差。`metrics.json` 的 `baseline` 比较初始预测与标签。优化的 `loss.csv` 记录每次更新前的目标函数。用 [plot.py](plot.py) 画指定层，或把优化表交给 [FEM 功率对齐](../FEM/README.md)。

## 5. 参数与计算范围

| 参数 | 默认值 | 影响 |
|---|---|---|
| `--split`, `--seed` | `case`, 42 | 按算例分组再打乱。按层划分时同一零件可能跨组 |
| `--batch-size` | 8 | 单位是图。每张图节点数不同，显存不足时可减小此值 |
| `--hidden`, `--depth` | 128, 4 | 隐向量宽度与消息传递层数，都会影响权重形状 |
| `--epochs`, `--patience` | 300, 40 | 训练轮数上限和提前停止的等待轮数 |
| `train --lr` | 0.001 | AdamW 初始学习率。验证误差停滞时减半 |
| `optimize --lr`, `--steps` | 0.05, 600 | 只更新逐点功率参数，每层单独计步 |
| `--target`, `--q-min`, `--q-max` | 1700, 150, 260 | 温度为 K，吸收功率为 W，0 ≤ 下限 < 上限 |

权重衰减为 0.00001。调度器的等待轮数为 `max(5, patience // 4)`。`--demo` 按字符串排序选前五个算例，只取层号不超过 2 的图。`best.pt` 只含模型状态与配置，精确续训还需优化器状态。

## 6. 反演目标函数

设 `D = q_max − q_min`，`q0` 为初始吸收功率，`T` 为模型预测温度。每项按本层的点或相邻点对取平均。

```text
q = q_min + D × sigmoid(z)
L_temp   = mean(((T − target) / 100)²)
L_smooth = mean(((q[i+1] − q[i]) / D)²)
L_change = mean(((q − clip(q0, q_min, q_max)) / D)²)
L = L_temp + smooth × L_smooth + change × L_change
```

`smooth` 惩罚相邻行的功率跳变。函数未按轨迹段重置，也没有除以时间差。若要限制物理变化率，需另按实际时间间隔检查。训练和评估采用有效标签掩码，反演的目标误差覆盖全部点。`loss.csv` 记录更新前的损失，`nodes.csv` 使用最后一次更新后的参数。

`rmse_k` 对照原始标签。`before_rmse_to_target_k` 和 `after_rmse_to_target_k` 对照控制目标。汇总多层误差时，用全部平方误差之和除以相应点数后开方。

## 7. 最小消融设计

以下命令在 `$WORK` 中执行。固定来源、划分和训练预算，每次改变一个因素。完整对比时同时去掉各组的 `--demo`，延长训练，核对 `config.json` 中的 `samples.test`，对每份权重分别执行测试。

```bash
python code/GNN/workflow.py train --demo --cpu --epochs 1 --out out/base8
python code/GNN/workflow.py train --demo --cpu --epochs 1 --history --out out/history9
python code/GNN/workflow.py train --demo --cpu --epochs 1 --model mlp --out out/mlp8
python code/GNN/workflow.py evaluate --checkpoint out/base8/best.pt --cpu --out out/base8_test
```
