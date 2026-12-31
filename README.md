# Fluxion: Learned Fluxes and Exact Forcing for Conservative Shallow-Water Rollouts on Unstructured Meshes

Code, trained weights and test data for the paper (anonymous submission).

Fluxion splits each time step the way a finite-volume solver does. A network on the solver's mesh predicts the flux through
every face as a gated correction to a diffusive-wave velocity; a conservative update then moves the water in substeps and adds
the known inflow as an exact source. Interior volume is conserved exactly, depths stay non-negative, and the total volume follows
the known forcing. Each model rolls out a whole flood autoregressively from a single state.

This repository contains our model, its training and its evaluation only. It contains no numerical solver and no baseline code.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch >= 2.4, numpy, scipy
```

All scripts run from the repository root. A GPU is recommended; everything also runs on the CPU (slowly). `--compiled` (field
datasets) runs the transport substep through `torch.compile` (same expression, faster on a GPU; needs a C compiler).

## Contents

| Path | What it is |
|---|---|
| `fluxion/core/` | shared network pieces: geometry-aware window-attention trunk (`swin_mesh.py`), face message passing (`mgn.py`), the flux network base with exact inflow and learned outlet (`flux_swin.py`), mesh utilities |
| `fluxion/lab/` | Toce laboratory flume (fixed 8,826-cell mesh, 1 s step): model, input features, data loader, rollout and metrics, trainer |
| `fluxion/field/` | DikeBreach-Mesh, DikeBreach-Grid and Guadalupe (per-run meshes, 1 h / 30 min / 240 s steps): model, data loader, rollout and metrics, trainer, converters of the public DikeBreach data |
| `configs/` | training recipes (one JSON per dataset and stage) and the Toce split |
| `scripts/` | `train_*.py`, `evaluate_*.py`, `pack_dikebreach_test.py` |
| `weights/` | released models, three seeds per dataset |
| `testdata/dikebreach/` | DikeBreach-Mesh and DikeBreach-Grid test sets in our run-file format, with a sha256 manifest |

## Weights

| Dataset | Files | Network step | Transport substeps |
|---|---|---|---|
| Toce | `weights/toce_s{0,1,2}.pt` | 1 s | 32 |
| DikeBreach-Mesh | `weights/dikebreach_mesh_s{0,1,2}.pt` | 1 h | 3600 |
| DikeBreach-Grid | `weights/dikebreach_grid_s{0,1,2}.pt` | 30 min | 1800 |
| Guadalupe | `weights/guadalupe_s{0,1,2}.pt` | 240 s | 2400 |

Every file holds the learned parameters, the normalisation statistics and the model configuration. Mesh-dependent tensors are
rebuilt from the mesh of each run at load time.

## Data

**DikeBreach-Mesh and DikeBreach-Grid** are public datasets of Bentivoglio et al.:
- DikeBreach-Mesh: *Multi-scale hydraulic graph neural networks for flood modelling*, NHESS 2025, Zenodo record
  [13326595](https://zenodo.org/records/13326595), CC BY 4.0.
- DikeBreach-Grid: *Rapid spatio-temporal flood modelling via hydraulics-based graph neural networks*, HESS 2023, Zenodo record
  [7764418](https://zenodo.org/records/7764418), CC BY 4.0.

Their test sets are included in `testdata/dikebreach/` after conversion to our run-file format (format in
`fluxion/field/data.py`): quadrilaterals and squares are split into two triangles that carry the parent cell's state; the Grid
velocities are stored in the orientation of the mesh geometry. `testdata/dikebreach/manifest.json` lists the split of every run
and its sha256. To rebuild the files from the raw Zenodo archives:

```bash
python -m fluxion.field.convert_mswe_gnn <raw_datasets_mesh folder> <out folder>
python -m fluxion.field.convert_swe_gnn  <raw folder> <out folder>
```

**Toce and Guadalupe** are simulations produced by third parties and cannot be redistributed by us; they are available from
their owners on request. The weights are released, and the expected file formats are documented in `fluxion/lab/data.py` and
`fluxion/field/data.py`, so the evaluation and training scripts run unchanged on the original files.

## Reproducing the test results

```bash
# DikeBreach-Mesh (test, 20 runs; mean depth MAE over the 2 h frames)
python scripts/evaluate_field.py --dataset dikebreach_mesh --weights weights/dikebreach_mesh_s0.pt weights/dikebreach_mesh_s1.pt \
    weights/dikebreach_mesh_s2.pt --data-dir testdata/dikebreach/dikebreach_mesh --split test --out results/mesh_test.json --device cuda --compiled

# DikeBreach-Grid (test / random breach / large grid; mean depth MAE over the whole hours)
python scripts/evaluate_field.py --dataset dikebreach_grid --weights weights/dikebreach_grid_s0.pt weights/dikebreach_grid_s1.pt \
    weights/dikebreach_grid_s2.pt --data-dir testdata/dikebreach/dikebreach_grid --split all --out results/grid_test.json --device cuda --compiled

# Toce (needs the Toce runs, inflow files and mesh; RMSE over the 163-step rollout from t = 16 s)
python scripts/evaluate_toce.py --weights weights/toce_s0.pt --data-dir <runs> --inflow-dir <inflow files> --mesh-dir <mesh> \
    --splits configs/toce_splits.json --split test_main22 --out results/toce_s0_test.json --device cuda

# Guadalupe (needs the Guadalupe runs and the per-cell Manning / channel tables)
python scripts/evaluate_field.py --dataset guadalupe --weights weights/guadalupe_s0.pt --data-dir <runs> --split test \
    --out results/guadalupe_s0_test.json --device cuda --compiled
```

Expected values (as reported in the paper; mean over three seeds, per seed in brackets):

| Dataset | Split | Metric | Test error |
|---|---|---|---|
| Toce | test (22 runs) | depth RMSE, mm | 2.154 (2.149 / 2.129 / 2.185) |
| DikeBreach-Mesh | test (20 runs) | depth MAE, m | 0.0125 (0.0118 / 0.0138 / 0.0121) |
| DikeBreach-Grid | test (20 runs) | depth MAE, m | 0.0254 (0.0258 / 0.0244 / 0.0261) |
| DikeBreach-Grid | random breach (21 runs) | depth MAE, m | 0.0406 (0.0383 / 0.0422 / 0.0414) |
| DikeBreach-Grid | large grid (10 runs) | depth MAE, m | 0.0310 (0.0315 / 0.0304 / 0.0311) |
| Guadalupe | test (20 runs) | depth MAE, m | 0.00747 (0.00731 / 0.00780 / 0.00731) |

GPU rollouts are not bitwise deterministic across devices and library versions. Per run the differences are usually below
1e-6 m (DikeBreach, Guadalupe) or 1e-5 mm (Toce); a few long random-breach Grid runs differ by up to about 2 %. The
three-seed means agree with the table to the printed digits.

## Training

Each recipe is a chain of stages; every stage after the first warm-starts from the previous stage of the same seed. Early
stopping on the validation error with patience 15 keeps the best epoch; the stages that were trained without it (Toce stage 1,
DikeBreach stage a) set `patience` to 0 in their configs, and setting it to 15 applies the rule.

```bash
# Toce: 72 epochs from scratch (16 substeps), then an 18-epoch fine-tune at 32 substeps
python scripts/train_toce.py --config configs/toce_stage1.json --data-dir <runs> --inflow-dir <inflow files> --mesh-dir <mesh> \
    --splits configs/toce_splits.json --out runs/ --seed 0
python scripts/train_toce.py --config configs/toce_stage2_finetune32.json --data-dir <runs> --inflow-dir <inflow files> \
    --mesh-dir <mesh> --splits configs/toce_splits.json --out runs/ --seed 0 --init runs/toce_stage1_s0.pt

# DikeBreach-Mesh / DikeBreach-Grid: stages a -> b -> c
python scripts/train_field.py --chain dikebreach_mesh --data-dir <converted runs> --out runs/ --seed-index 0 --device cuda --compiled

# Guadalupe: stages 1 -> 2
python scripts/train_field.py --chain guadalupe --data-dir <runs> --out runs/ --seed-index 0 --device cuda --compiled
```

The training splits are fixed in `configs/toce_splits.json` and `fluxion/field/splits.py`. Training data are not distributed;
for DikeBreach they can be rebuilt from the Zenodo archives with the converters above. Retraining reproduces the recipes, not the
released weights bit for bit.

## License

Code: MIT (see `LICENSE`). DikeBreach test data: CC BY 4.0, from the datasets of Bentivoglio et al. cited above.
