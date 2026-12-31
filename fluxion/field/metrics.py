"""Depth metrics of a rollout against the ground truth.

Every metric is over the triangles (the two halves of a split quadrilateral carry the parent's value). Frames: "all_h" = every
step 1..T-1, "even_h" = every second step from step 2 (DikeBreach-Mesh: every 2 h; DikeBreach-Grid: every whole hour). Headline
numbers: DikeBreach mean MAE over "even_h", Guadalupe mean MAE over "all_h".
"""
import time

import numpy as np
import torch

from .rollout import rollout

KEYS = ["mae_m", "rmse_m", "csi_0.05", "csi_0.3", "fwv"]


def metrics(pred, run):
    """MAE / RMSE (m), area-weighted RMSE, CSI at 5 cm and 30 cm, spurious-water volume fraction fwv (predicted volume on cells
    dry in the ground truth / ground-truth volume), and the end volume ratio."""
    hp = pred[..., 0] * run.hs; hg = run.state[: len(pred), :, 0] * run.hs
    a = run.area / run.area.sum()
    res = {}
    for name, idx in (("all_h", range(1, len(pred))), ("even_h", range(2, len(pred), 2))):
        idx = list(idx)
        e = hp[idx] - hg[idx]
        r = dict(mae_m=float(e.abs().mean()), rmse_m=float(e.pow(2).mean().sqrt()),
                 rmse_area_m=float((e.pow(2) * a).sum(1).mean().sqrt()))
        for th in (0.05, 0.3):
            p, g = hp[idx] > th, hg[idx] > th
            tp = (p & g).sum(1).float(); fp = (p & ~g).sum(1).float(); fn = (~p & g).sum(1).float()
            ok = (tp + fp + fn) > 0
            r[f"csi_{th}"] = float((tp[ok] / (tp + fp + fn)[ok]).mean())
        r["fwv"] = float(((hp[idx] * (hg[idx] <= 1e-3) * run.area).sum(1) / (hg[idx] * run.area).sum(1).clamp_min(1e-6)).mean())
        res[name] = r
    res["vol_ratio_end"] = float((hp[-1] * run.area).sum() / (hg[-1] * run.area).sum())
    return res


def evaluate(model, ids, make, T=None, log=print):
    """Roll out and score runs; make(rid) builds the FieldRun. Per-run metrics plus "_mean_even_h" and "_mean_all" means."""
    out = {}
    for rid in ids:
        run = make(rid)
        t0 = time.time(); pred = rollout(model, run, T)
        if run.state.is_cuda:
            torch.cuda.synchronize()
        m = metrics(pred, run); m["rollout_s"] = time.time() - t0
        out[str(rid)] = m
        log(f"  run {rid}: MAE even {m['even_h']['mae_m']:.4f} m, all {m['all_h']['mae_m']:.5f} m, CSI@0.05 {m['even_h']['csi_0.05']:.3f}, "
            f"V/Vgt end {m['vol_ratio_end']:.3f} ({m['rollout_s']:.1f} s)")
        del run, pred
    out["_mean_even_h"] = {k: float(np.mean([out[str(r)]["even_h"][k] for r in ids])) for k in KEYS}
    out["_mean_all"] = {k: float(np.mean([out[str(r)]["all_h"][k] for r in ids])) for k in KEYS}
    out["_mean_vol_ratio_end"] = float(np.mean([out[str(r)]["vol_ratio_end"] for r in ids]))
    return out


def headline(summary, dataset):
    """The paper's number of a split summary: mean MAE (m) on the dataset's frames."""
    from .data import DATASETS
    return summary["_mean_even_h" if DATASETS[dataset].metric == "even_h" else "_mean_all"]["mae_m"]
