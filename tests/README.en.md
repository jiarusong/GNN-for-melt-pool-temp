# CPU checks and troubleshooting

[简体中文](README.md) · [Project home](../../README.en.md) · [Parent guide](../README.en.md)

Complete the [workspace setup](../README.en.md) first. Run from `$WORK` with Python assertions enabled.

| Script | Coverage | Expected result |
|---|---|---|
| [check.py](check.py) | Shapes, times, node maps, snapshot round trip and power projection | 262 and 552 graphs. Cases 210 and 401 map 40,418 and 25,608 FEM nodes |
| [models.py](models.py) | SHA-256, best epoch, architecture and parameter finiteness | Requires the separate 7-checkpoint bundle |
| [results.py](results.py) | Power deltas, target errors, RMSE and schedule alignment | Requires the separate summary bundle |
| [demo.py](demo.py) | Small training run, test, two updates for 210 layer 2 and restart preparation | 612 laser-on points, 678 schedule rows and `restart/` |

## Troubleshooting

- If the manifest is missing, check that you ran the copied script. The reader infers the root from `__file__`. Changing the shell directory alone does not change it.
- If snapshots are missing, resolve the paths in `node_temp_batches.json` from the case directory. The example uses local source batches.
- If the output directory exists, supply a new `--out`. Passing these checks confirms the listed file and processing conditions. Assess model quality on a held-out test set.

## Match tests to available files

This disk supports `check.py` and `demo.py`. The other scripts expect `result/models/index.csv` and `result/optimization/top20/summary.csv`. These inputs are absent. The included `results/` holds a different collection. Renaming it would not supply the required inputs.

## Diagnose errors

| Message or symptom | Suggested checks |
|---|---|
| `Feature order changed` | Match manifest and NPZ feature names. Check for eight-feature exports or mesh graphs |
| `No graphs in this selection` | Check source, case, layer and split intersection |
| `Missing power feature` | Select a checkpoint trained with `q_smooth_i` |
| `Graph and FEM trajectory disagree` | Check FEM5, sample count, times, positions and spacing |
| `FileExistsError` | Choose a fresh output directory |
| `KeyError: state` | Check for legacy `model_state`. See the [loader](../../results/01_training_evaluation/README.en.md) |
