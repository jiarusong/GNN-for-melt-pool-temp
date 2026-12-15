# Environment and reproducible example

[简体中文](README.md) · [Project home](../README.en.md)

[Training](GNN/README.en.md) · [Thermal simulation and restart](FEM/README.en.md) · [Tests and troubleshooting](tests/README.en.md)

## 1. Choose the inputs

| Task | Required inputs | Compute |
|---|---|---|
| Verify historical errors | `results/03_layer_optimization` | Python standard library, see [home](../README.en.md) |
| Inspect graphs and labels | `data/input_features` | NumPy |
| Train, evaluate and optimize | `code/GNN` and source graphs | CPU or CUDA with [dependencies](requirements.txt) |
| Full CPU example | Both graph sets plus batch 2 meshes, metrics and fields for 210 and 401 | macOS or Linux with symlinks |
| Thermal solve | Full case, power schedule and solver environment | NVIDIA GPU, Numba and CUDA-compatible CuPy |

## 2. Set up an environment

Start at the project root in an isolated environment. The example was checked on Python 3.13. Adjust the first line for other locations. The dependency file gives minimum versions. Save installed versions for reproduction.

```bash
cd /Volumes/Untitled/GNN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python -c "import numpy, pandas, torch, scipy, matplotlib; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Prepare inputs in a temporary directory

Run the blocks in order in one shell. Scripts derive their root from their own file location. The setup copies the code, links input graphs and source data, and writes relative snapshot manifests for restart. For GNN-only work, omit the entire `for case` loop before `PY` and skip FEM-dependent tests.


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


`WORK` is a fresh temporary directory. The data links reference the original disk. Direct outputs to `out/` and copy any results worth retaining to a separate permanent location. The printed absolute path identifies the workspace if the shell closes. Temporary files may be cleaned by the system.

## 4. Check inputs, generate a layer 2 schedule and try layer 5


```bash
python code/tests/check.py
python code/tests/demo.py --out out/example
python code/GNN/workflow.py optimize --checkpoint out/example/model/best.pt --cpu --case 210 --layer 5 --steps 6 --target 1800 --out out/check5
python code/GNN/plot.py --nodes out/check5/nodes.csv --case 210 --layer 5 --output out/check5/layer5.png
```


- `check.py` should report 262 and 552 graphs and 40,418 and 25,608 mapped nodes for 210 and 401. `demo.py` ends with `PASS`. The reference run selected the 67.272 s snapshot.
- `out/example/model` stores the one-epoch model. `test` holds evaluation, `power` has 612 laser-on points, `curve` has 678 schedule rows and `restart` contains prepared inputs. Layer 5 has 638 points under `out/check5`.
- The layer 5 example uses the newly trained small model. The archived six-step run used another checkpoint. Verify model, feature order and normalization before comparing.

## 5. Next steps

Continue in `WORK` with [training](GNN/README.en.md) or [FEM preparation](FEM/README.en.md). The legacy `models.py` and `results.py` checks require a separate archive. Use the [historical loader](../results/01_training_evaluation/README.en.md) and [closed-loop verification](../results/04_case_optimization/README.en.md) for the included files.
