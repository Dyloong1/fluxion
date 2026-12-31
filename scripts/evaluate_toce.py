"""Evaluate Fluxion weights on Toce runs: 163-step rollouts from the 16 s frame, metrics per run and their mean, written as JSON.

Example
  python scripts/evaluate_toce.py --weights weights/toce_s0.pt --data-dir D --inflow-dir I --mesh-dir M \
      --splits configs/toce_splits.json --split val --out results/toce_s0_val.json
Runs are given by a split name of the split file (``--split``) or as a comma-separated list (``--runs``).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluxion.lab.context import ToceContext                 # noqa: E402
from fluxion.lab.data import ToceRuns, load_splits, load_toce_mesh   # noqa: E402
from fluxion.lab.model import load_model                    # noqa: E402
from fluxion.lab.rollout import evaluate_runs, prepare_meta  # noqa: E402

METRICS = ("rmse_mean_mm", "false_wet_vol_w", "false_wet_vol_rel", "csi_end", "arme", "front_err_m", "vol_ratio_f150")


def evaluate(weights, data_dir, inflow_dir, mesh_dir, runs, inflow_files=None, device="cpu", mesh=None, log=print):
    """Returns {"per_run": {run: metrics}, "mean": {metric: mean over runs}, "runs": [...]}."""
    mesh = mesh if mesh is not None else load_toce_mesh(mesh_dir)
    model, stats, v_ref, cfg = load_model(weights, mesh, device)
    ds = ToceRuns(data_dir, inflow_dir, runs, mesh, stats=stats, inflow_files=inflow_files)
    ctx = ToceContext(ds, v_ref, device=device)
    meta = prepare_meta(mesh, device, cfg["win"])
    per = evaluate_runs(model, meta, ctx, ds, runs, log=log)
    return {"weights": str(weights), "runs": list(runs), "per_run": per,
            "mean": {k: float(np.mean([per[r][k] for r in runs])) for k in METRICS}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--inflow-dir", required=True)
    ap.add_argument("--mesh-dir", required=True)
    ap.add_argument("--splits", default=None, help="split JSON (run lists, inflow file names)")
    ap.add_argument("--split", default=None, help="split name in the split file, e.g. val, test, test_main22")
    ap.add_argument("--runs", default=None, help="comma-separated run names (instead of --split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    splits = load_splits(a.splits) if a.splits else {}
    assert (a.split is None) != (a.runs is None), "give exactly one of --split / --runs"
    runs = splits[a.split] if a.split else [r for r in a.runs.split(",") if r]
    res = evaluate(a.weights, a.data_dir, a.inflow_dir, a.mesh_dir, runs, splits.get("inflow_files"), a.device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"mean RMSE {res['mean']['rmse_mean_mm']:.3f} mm, fwv_w {res['mean']['false_wet_vol_w']:.4f} over {len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
