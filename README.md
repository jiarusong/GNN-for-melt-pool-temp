# 环境配置与可复现示例

[English](README.en.md) · [项目首页](../README.md)

[模型与训练](GNN/README.md) · [热求解与重启动](FEM/README.md) · [检查范围和故障排查](tests/README.md)

## 1. 确定需要的文件

| 任务 | 所需内容 | 计算条件 |
|---|---|---|
| 复核历史误差 | `results/03_layer_optimization` | Python 标准库，见[首页](../README.md) |
| 查看图和标签 | `data/input_features` | NumPy |
| 训练、评估和功率优化 | `code/GNN` 和对应来源的图 | CPU 或 CUDA，按[依赖文件](requirements.txt)安装 |
| 完整 CPU 示例 | 两套图、第二批 210 和 401 的网格、指标与温度场 | 能创建符号链接的 macOS 或 Linux 环境 |
| 运行热求解 | 完整算例、功率表、求解器环境 | NVIDIA GPU、Numba 和与 CUDA 匹配的 CuPy |

## 2. 配置环境

以下命令从项目根目录开始，使用独立 Python 环境。示例核对环境为 Python 3.13。若目录名不同，修改第一行。依赖文件记录最低版本，建议保存本机版本以便复查。

```bash
cd /Volumes/Untitled/GNN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python -c "import numpy, pandas, torch, scipy, matplotlib; print(torch.__version__, torch.cuda.is_available())"
```

## 3. 在临时目录准备输入

在同一个终端按顺序执行。脚本以自身文件位置推导项目根目录，直接切换终端路径无法改变其查找规则。下方复制程序，用链接指向图和原始数据，并为重启动写出使用相对路径的快照清单。仅做 GNN 训练时，可省去从 `for case` 到 `PY` 之前的整个循环，并跳过包含 FEM 的测试。


```bash
export WORK="$(mktemp -d)"
echo "$WORK"
python - <<'PY'
from pathlib import Path
import json, shutil
root = Path.cwd()
import os
work = Path(os.environ["WORK"])
shutil.copytree(root / "code", work / "code")
(work / "data").mkdir()
(work / "data/edge").symlink_to(root / "data/input_features", target_is_directory=True)
(work / "out").mkdir()
for case in ["210", "401"]:
    dst = work / "data/fem" / case
    dst.mkdir(parents=True)
    src = root / "data/data3/batch2_MeltpoolT"
    raw = root / "data/data3/batch2_rawdata" / case / "gamma2_random_power"
    for f in (src / "_case_views" / case).iterdir():
        if not f.name.startswith(".") and f.name != "temp_temp_batches":
            (dst / f.name).symlink_to(f, target_is_directory=f.is_dir())
    avg = src / case / "meltpool_average_temperature/meltpool_average_temperature.csv"
    (dst / avg.name).symlink_to(avg)
    batches = raw / "temp_temp_batches"
    (dst / batches.name).symlink_to(batches, target_is_directory=True)
    files = sorted("temp_temp_batches/" + f.name for f in batches.glob("batch_*.csv"))
    assert files and all((dst / f).is_file() for f in files)
    (dst / "node_temp_batches.json").write_text(json.dumps({"batch_files": files}))
PY
cd "$WORK"
```


`WORK` 是新临时目录。数据链接仍指向硬盘，请只向 `out/` 写入计算结果。请在关闭环境前把需长期保留的输出复制到独立实验目录。重启终端后可用第一段输出的绝对路径找回工作目录，临时目录可能被系统清理。

## 4. 验证输入，生成第 2 层功率表，再试算第 5 层


```bash
python code/tests/check.py
python code/tests/demo.py --out out/example
python code/GNN/workflow.py optimize --checkpoint out/example/model/best.pt --cpu --case 210 --layer 5 --steps 6 --target 1800 --out out/check5
python code/GNN/plot.py --nodes out/check5/nodes.csv --case 210 --layer 5 --output out/check5/layer5.png
```


- `check.py` 应报告 262 和 552 张图，210 和 401 的映射节点数分别为 40,418 和 25,608。`demo.py` 最终显示 `PASS`，本次示例读取 67.272 s 的快照。
- `out/example/model` 保存单轮模型，`test` 保存评估，`power` 有 612 个开光点，`curve` 有 678 行时间表，`restart` 保存重启动准备文件。第 5 层有 638 点，输出另存 `out/check5`。
- 第 5 层示例使用刚训练的小模型。历史 6 步实验使用另一份权重。比较两次运行应先核对模型、特征顺序和标准化参数。

## 5. 如何继续

在当前 `WORK` 中执行 [GNN 训练](GNN/README.md) 或 [FEM 准备](FEM/README.md)。`models.py` 与 `results.py` 依赖另一个历史归档，本版可按[历史模型加载示例](../results/01_training_evaluation/README.md)和[闭环逐点复核](../results/04_case_optimization/README.md)验证所附文件。
