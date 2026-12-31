"""Autoregressive rollout and scoring on the Toce flume.

Protocol: the only ground-truth input is the frame at ``T0`` (16 s); the model then runs ``STEPS`` = 163 steps of 1 s driven by the
known inflow hydrograph, feeding its own output back. Depths are clamped at 0 after every step. The isolated snap acts inside the
model step; the scored output is additionally snapped at 2 mm (depths below 2 mm set to 0).
"""
import numpy as np
import torch

from ..core.swin_mesh import SwinMesh
from .data import DRY, SNAP, STEPS, T0, WIN


def prepare_meta(mesh, device="cpu", win=WIN):
    """Window partitions and per-pair geometric features of the attention trunk (computed from the mesh)."""
    return SwinMesh.prepare_meta(mesh, win=win, device=device, geo=True)


@torch.no_grad()
def rollout_depth(model, meta, ctx, ds, run, t0=T0, steps=STEPS, snap=SNAP):
    """(steps + 1, N) predicted depth in m for frames t0 .. t0 + steps; frame t0 is the ground-truth start."""
    h_std = ds.stats["h_std"]
    state = torch.from_numpy(ds.norm[run][t0]).unsqueeze(0).to(ctx.device)
    out = [state[0, :, 0].cpu().numpy() * h_std]
    for k in range(steps):
        state = state + model(ctx.make_input(state, [run], [t0 + k]), meta)
        state[..., 0].clamp_(min=0.0)
        out.append(state[0, :, 0].cpu().numpy() * h_std)
    out = np.stack(out)
    if snap > 0:
        out[out < (snap / h_std) * h_std] = 0.0          # the 2 mm output snap, threshold expressed as in normalised units
    return out


# ---- metrics ---------------------------------------------------------------------------------------------------------------
def csi(h_pred, h_true, tau=0.05):
    """Critical success index of the flooded extent at depth threshold tau (m)."""
    p, t = h_pred > tau, h_true > tau
    hits = (p & t).sum()
    denom = hits + (p & ~t).sum() + (~p & t).sum()
    return float(hits / denom) if denom > 0 else 1.0


def arme(h_pred_t, h_true_t, area):
    """Average relative mass error over time."""
    v_true = (h_true_t * area).sum(axis=1)
    v_pred = (h_pred_t * area).sum(axis=1)
    ok = v_true > 0
    if not ok.any():
        return 0.0
    return float(np.mean(np.abs(v_pred[ok] - v_true[ok]) / v_true[ok]))


def front_position(h_t, x, thr=DRY):
    """Largest x of a wet cell per frame (the flume runs in +x); the domain's smallest x when nothing is wet."""
    out = np.full(h_t.shape[0], float(x.min()))
    for t in range(h_t.shape[0]):
        wet = h_t[t] > thr
        if wet.any():
            out[t] = float(x[wet].max())
    return out


def score(h_pred, gt, mesh, ok=None):
    """Metrics of one rollout. h_pred, gt: (steps + 1, N) depth in m (frame t0 included); ok: scored-frame mask.
      rmse_mean_mm       time mean of the per-frame RMSE of the depth over all cells (mm) -- the headline metric
      false_wet_vol_w    fwv_w: predicted volume on cells that are dry (<= 1 mm) in the ground truth, summed over frames, over the
                         ground-truth volume summed over the same frames
      false_wet_vol_rel  the same ratio per frame, averaged over frames
      csi_end            CSI at 5 cm of the last frame; arme: average relative mass error; front_err_m: mean |front position error|
      vol_ratio_f150     predicted / ground-truth volume at frame t0 + 150 (computed on all frames)"""
    vp = (np.maximum(h_pred, 0) * mesh.area).sum(1); vg = (gt * mesh.area).sum(1)
    if ok is not None and not np.all(ok):
        h_pred, gt = h_pred[ok], gt[ok]
    rmse_t = np.sqrt(((h_pred - gt) ** 2).mean(axis=1))
    dry_true = gt <= DRY
    vol_true = (gt * mesh.area).sum(axis=1)
    fwv = ((h_pred * dry_true) * mesh.area).sum(axis=1)
    return {
        "rmse_mean_mm": float(rmse_t.mean() * 1000),
        "csi_end": csi(h_pred[-1], gt[-1], 0.05),
        "arme": arme(h_pred, gt, mesh.area),
        "front_err_m": float(np.abs(front_position(h_pred, mesh.centroid[:, 0]) - front_position(gt, mesh.centroid[:, 0])).mean()),
        "false_wet_vol_rel": float((fwv[vol_true > 0] / vol_true[vol_true > 0]).mean()),
        "false_wet_vol_w": float(fwv[vol_true > 0].sum() / max(vol_true[vol_true > 0].sum(), 1e-30)),
        "vol_ratio_f150": float(vp[150] / max(vg[150], 1e-9)),
    }


def evaluate_runs(model, meta, ctx, ds, runs, log=print):
    """Roll out and score every run; returns {run: metrics}."""
    res = {}
    for run in runs:
        h = rollout_depth(model, meta, ctx, ds, run)
        res[run] = score(h, ds.ground_truth_depth(run), ds.mesh, ds.valid_frames(run))
        m = res[run]
        log(f"{run}: RMSE {m['rmse_mean_mm']:.3f} mm  fwv_w {m['false_wet_vol_w']:.4f}  CSI {m['csi_end']:.3f}  "
            f"V/Vgt f150 {m['vol_ratio_f150']:.3f}")
    return res
