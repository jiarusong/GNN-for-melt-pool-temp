# Edge GNN training, evaluation and inverse design

[简体中文](README.md) · [Project home](../../README.en.md) · [Parent guide](../README.en.md)

Use the [example workspace](../README.en.md) and a fresh output directory for every command. Training can use CUDA. Append `--cpu` to force CPU execution.

## 1. Data and network

[graphs.py](graphs.py) validates column order, shapes, index bounds and finite inputs. [model.py](model.py) concatenates sender, receiver and edge features to compute messages with an MLP. It averages incoming messages, applies a residual update and layer normalization, and predicts a temperature per point. Use `--model mlp` for a control without message passing.

## 2. Training and testing

```bash
python code/GNN/workflow.py train --source fem5 --epochs 300 --out out/fem5
python code/GNN/workflow.py evaluate --checkpoint out/fem5/best.pt --out out/test
python code/GNN/workflow.py evaluate --checkpoint out/fem5/best.pt --source fem6 --split all --out out/external
```

- [workflow.py](workflow.py) shuffles cases with seed 42 and uses approximately 70%, 15% and 15% for training, validation and testing. `--split layer` can place layers of one case in multiple groups. Record the source when using `--split all` for external evaluation.
- Estimate means and standard deviations from training inputs and valid targets. Segment codes and edge flags stay unchanged. Minimize standardized temperature MSE and select by validation RMSE.
- Defaults are `--hidden 128 --depth 4 --batch-size 8 --lr 0.001 --patience 40`. `--demo` takes the first two layers of five cases. Training writes `best.pt`, `config.json` and `history.csv`.
- Eight features are active by default. Use `--history` for the ninth and `--drop x y` to omit planar coordinates. Select an edge family with `--edges is_causal_path` or `--edges is_local_geometry`. Keep the split fixed for comparisons.

## 3. Inverse design and plotting

```bash
python code/GNN/workflow.py optimize --checkpoint out/fem5/best.pt --case 210 --target 1700 --steps 600 --out out/power
python code/GNN/plot.py --nodes out/power/nodes.csv --case 210 --layer 2 --output out/layer2.png
```

Freeze the model and retain `q_smooth_i`. Adam updates point parameters at a default rate of 0.05. A sigmoid bounds absorbed power to 150–260 W. The primary loss averages squared prediction residuals scaled by 100 K. `--smooth` penalizes adjacent differences and `--change` penalizes departures from initial power. Both default to zero.

Omitting the layer optimizes layers independently. Models using thermal history require `--layer` and hold history fixed during optimization. See the separate [historical closed-loop experiments](../../results/04_case_optimization/README.en.md).

## 4. Outputs

`nodes.csv` holds point inputs and predictions. `layers.csv` summarizes layer errors. The `baseline` in `metrics.json` compares initial predictions with labels. Optimization logs the objective before each update in `loss.csv`. Use [plot.py](plot.py) for layer plots or pass optimized rows to [FEM schedule alignment](../FEM/README.en.md).

## 5. Parameter effects and scope

| Option | Default | Effect |
|---|---|---|
| `--split`, `--seed` | `case`, 42 | Shuffle cases as groups. Layer splits can distribute one part across groups |
| `--batch-size` | 8 | Counts graphs. Sizes vary. Reduce this under memory pressure |
| `--hidden`, `--depth` | 128, 4 | Hidden width and depth. Both affect weight shapes |
| `--epochs`, `--patience` | 300, 40 | Maximum epochs and early stopping patience |
| `train --lr` | 0.001 | Initial AdamW rate, halved on a validation plateau |
| `optimize --lr`, `--steps` | 0.05, 600 | Updates power parameters only. The budget applies to each layer |
| `--target`, `--q-min`, `--q-max` | 1700, 150, 260 | Temperature in K, absorbed power in W, 0 ≤ minimum < maximum |

Weight decay is 0.00001. Scheduler patience is `max(5, patience // 4)`. Demo mode selects the first five case names in lexical order and layers up to 2. The checkpoint contains model state and configuration. Exact training resumption would also require optimizer state.

## 6. Inverse design objective

Let `D = q_max − q_min`, `q0` be initial absorbed power and `T` be predicted temperature. Each term averages over points or adjacent pairs in the current layer.

```text
q = q_min + D × sigmoid(z)
L_temp   = mean(((T − target) / 100)²)
L_smooth = mean(((q[i+1] − q[i]) / D)²)
L_change = mean(((q − clip(q0, q_min, q_max)) / D)²)
L = L_temp + smooth × L_smooth + change × L_change
```

The smoothness term penalizes consecutive row differences without resetting at segment boundaries or dividing by elapsed time. Check physical slew rates separately. Training and evaluation use valid labels. Optimization targets every point. The loss log precedes each update and the node table uses the final updated parameters.

`rmse_k` compares predictions with labels. `before_rmse_to_target_k` and `after_rmse_to_target_k` compare with the setpoint. Pool squared residuals across layers, divide by the relevant point count and take the square root.

## 7. Minimal ablation design

Run in `$WORK`. Keep the source, split and budget fixed and vary one factor. For full comparisons remove `--demo` from every run, train longer, match `samples.test` in each `config.json` and evaluate every checkpoint.

```bash
python code/GNN/workflow.py train --demo --cpu --epochs 1 --out out/base8
python code/GNN/workflow.py train --demo --cpu --epochs 1 --history --out out/history9
python code/GNN/workflow.py train --demo --cpu --epochs 1 --model mlp --out out/mlp8
python code/GNN/workflow.py evaluate --checkpoint out/base8/best.pt --cpu --out out/base8_test
```
