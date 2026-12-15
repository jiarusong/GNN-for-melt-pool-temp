# FEM inputs, power mapping and temperature reconstruction

[简体中文](README.md) · [Project home](../../README.en.md) · [Parent guide](../README.en.md)

## 1. Verify cases and nodes

Follow the [workspace guide](../README.en.md) for 210 and 401. Each `data/fem/<id>` contains a K deck, activation table, node coordinates, metrics, temperature batches and a relative manifest. [case_node_index_utils.py](case_node_index_utils.py) and [export_nodes.py](export_nodes.py) handle coordinate and order mapping. Cases 210 and 401 have 40,418 and 25,608 nodes respectively.

## 2. Generate layer and full schedules from the CPU example

Run section 4 of the code guide first. These commands reuse the two-update layer 2 example. All other layers keep baseline power in the full schedule.

```bash
nodes=out/example/power/nodes.csv
python code/FEM/schedule.py --case-dir data/fem/210 --nodes "$nodes" --out out/full
python code/FEM/schedule.py --case-dir data/fem/210 --nodes "$nodes" --restart-layer 2 --out out/layer2
python code/FEM/restart.py --case-dir data/fem/210 --schedule-csv out/layer2/optimized_power_schedule.csv --output-dir out/prepared --prepare-only
```

[schedule.py](schedule.py) requires matching FEM5 cases. It tracks build height at a 0.5 mm layer spacing and matches laser-on points within 0.0001 s and 0.00001 mm. Unselected layers keep baseline power and laser-off rows receive zero. Check `power_q_in` and the schedule summary JSON.

[restart.py](restart.py) selects the latest snapshot at or before layer start. Recheck the initial field if earlier power changes. Temperature arrays in `prepared` use distinct orderings and must be matched to their intended consumers.

## 3. GPU rerun examples

These CUDA commands were outside the CPU check. Inspect the dependencies of [gamma2.py](gamma2.py) and [solve.py](solve.py), the stability limit and output space first. The example step of `0.001` s may exceed the solver limit.

```bash
python code/FEM/restart.py --case-dir data/fem/210 --prepared-dir out/prepared --output-dir out/replay --dt-mode runtime_critical
python code/FEM/solve.py --case-dir data/fem/210 --power-curve-csv out/full/optimized_power_schedule.csv --dt-s 0.001 --snapshot-every-n-steps 100 --output-dir out/solve
python code/FEM/snapshots.py --case-dir data/fem/210 --temp-batch-dir out/solve/rerun_temp_batches --rerun-dir out/solve --output-dir out/temperature
```

Full runs interpolate power at step midpoints. Layer restarts map to the nearest power sample. Absorbed power is the default. Check `--incident` when passing incident power. [snapshot_io.py](snapshot_io.py) writes snapshot batches in `node_xyz` order. Record integration steps and output intervals separately.

## 4. Postprocessing

[temperature.py](temperature.py) matches original query times to snapshots and defaults to thresholded Gaussian weighting. [snapshots.py](snapshots.py) samples at saved times and defaults to local top-layer RBF interpolation. Align timestamps and averaging methods before comparing. [tracks.py](tracks.py) segments trajectories, [smooth.py](smooth.py) filters outliers and smooths within each segment, and [random_power.py](random_power.py) generates randomized power inputs.

## 5. Checks before solving

| Check | Case 210 layer 2 reference | If it differs |
|---|---|---|
| `out/full/optimized_power_schedule.csv` | 6,752 rows on the full timeline | Check for missing laser-off rows |
| `out/layer2/optimized_power_schedule.csv` | 678 rows, 612 on and 66 off | Check layer assignment, positions and order |
| `optimized_power_schedule_summary.json` | Begins near 67.272355 s and ends near 135.861790 s | Check interval and reference power |
| `out/prepared/` | Snapshot 67.272 s, starting step 664 | Inspect `node_temp_batches.json` and time columns |

Check laser state, bounds and reference power in the workspace. The schedule interval is about 0.101314 s. Choose the solver step independently.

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

Keep the matching mesh revision, mapping, schedule and summary together. The batch, K and solver variants of `prepared_restart_temperature_*_order.npy` use different node orderings. Revisit the initial field after rerunning earlier layers.
