# CPU 检查与故障定位

[English](README.en.md) · [项目首页](../../README.md) · [上一级](../README.md)

先完成[工作目录准备](../README.md)。从生成的 `$WORK` 内执行。脚本使用 Python 断言，运行时保留断言功能。

| 程序 | 检查内容 | 预期结果 |
|---|---|---|
| [check.py](check.py) | 分层图形状、时间、节点映射、快照往返、功率回写 | 262 和 552 张图，210 与 401 分别映射 40,418 和 25,608 个 FEM 节点 |
| [models.py](models.py) | SHA-256、最佳轮次、模型结构、参数有限性 | 需要另备旧版 7 份权重及索引 |
| [results.py](results.py) | 逐点功率差、目标误差、RMSE、功率表对齐 | 需另备旧汇总包中的优化和复算表 |
| [demo.py](demo.py) | 小样本训练、测试、210 第 2 层两步优化、准备重启动 | 612 个开光点，678 行功率表，输出 `restart/` |

## 常见问题

- 找不到清单时，核对执行的是工作副本里的脚本。读取器由 `__file__` 推导根目录，仅切换终端路径无法改变读取位置。
- 找不到快照时，检查 `node_temp_batches.json` 内的路径是否能从算例目录解析。工作目录示例使用本地原始批次。
- 输出目录冲突时换一个 `--out`。检查程序通过只说明文件和处理步骤满足上述条件，模型性能需另看独立测试集。

## 先确认测试需要什么

当前硬盘可以运行 `check.py` 和 `demo.py`。另两个脚本分别读取 `result/models/index.csv` 和 `result/optimization/top20/summary.csv`。本包未附这两个输入，现有 `results/` 收录的是另一组历史实验，直接重命名无法满足测试条件。

## 按异常定位

| 消息或现象 | 检查顺序 |
|---|---|
| `Feature order changed` | 对照清单和 NPZ 列名，排除八维导出和网格节点图 |
| `No graphs in this selection` | 确认来源、算例、层号和所选划分有交集 |
| `Missing power feature` | 选择保留 `q_smooth_i` 的权重 |
| `Graph and FEM trajectory disagree` | 核对 FEM5、开光点数、时间和坐标，再确认层厚 |
| `FileExistsError` | 指定全新的输出目录 |
| `KeyError: state` | 检查是否误用含 `model_state` 的旧模型，见[加载方法](../../results/01_training_evaluation/README.md) |
