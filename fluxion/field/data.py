"""Field-scale run files and the per-run tensors of the network.

Run file format (one compressed .npz per simulation; written by convert_mswe_gnn.py / convert_swe_gnn.py for the DikeBreach data;
Guadalupe users provide their own files in the same format):
  tris       (N, 3) int64     triangle node indices (counterclockwise); quadrilaterals / squares are split into two triangles that
                              carry the parent cell's state and bed level
  neighbors  (N, 3) int64     neighbour across the edge opposite node k: a 0-based cell index, or a boundary marker
                              -1 wall, -3 inflow, -4 outlet
  node_xy    (P, 2) float64   node coordinates (m)
  node_z     (P,)   float64   node bed level (m; stored, not read by the model)
  z          (N,)   float64   cell bed level (m)
  area       (N,)   float64   cell area (m^2)
  state      (T, N, 3) float32  depth h (m), unit discharges hu, hv (m^2/s) at the T output times, t = 0 first
  times      (T,)   float64   output times (s), uniform step
  Q          (T,)   float64   inflow discharge at the output times (m^3/s)
  q_step     (T,)   float64   optional: exact mean inflow over [t_k, t_k+1] (last entry repeated); without it the trapezoid
                              mean of Q is used
  owner      (N,)   int64     index of the parent cell of each triangle (stored, not read by the model)
  n_faces    ()     int64     number of parent cells (stored, not read by the model)
Guadalupe additionally needs, per mesh (not per run): manning_cell.npy (N,) float, the solver's Manning coefficient of every cell,
and the channel flag (N,) bool of the cells in the main channel (channel.npy, or the key "channel" of mesh.npz), both looked up
in the run folder and its parent unless given explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..core.flux_swin import flux_geometry
from ..core.mesh_utils import INFLOW, OUTLET, WALL, ToceMesh
from ..core.swin_mesh import SwinMesh


@dataclass(frozen=True)
class FieldDataset:
    """Physical constants and input scales of one dataset.
    step_s: network step (s). h_snap: isolated-cell snap depth, 2 x the data solver's drying depth. h_ref0: reference depth of the
    learned stop, the depth at which the ground truth's cell Courant number crosses one on the training runs. z_scale, dz_scale,
    q_scale, phase_steps: input scales of bed level, face bed step, discharge and step index. metric: the frames of the headline
    metric ("even_h": every second step; "all_h": every step). outlet: open boundary (free outfall) present."""
    name: str
    step_s: float
    h_snap: float
    h_ref0: float
    z_scale: float
    dz_scale: float
    q_scale: float
    phase_steps: float
    metric: str
    outlet: bool
    file_pattern: str


DATASETS = {
    "dikebreach_mesh": FieldDataset("dikebreach_mesh", 3600.0, 2e-4, 0.0279, 2.0, 0.5, 300.0, 96.0, "even_h", False, "run_{:03d}.npz"),
    "dikebreach_grid": FieldDataset("dikebreach_grid", 1800.0, 2e-4, 0.0261, 2.0, 0.5, 300.0, 96.0, "even_h", False, "run_{:05d}.npz"),
    "guadalupe": FieldDataset("guadalupe", 240.0, 0.02, 0.0100, 30.0, 5.0, 800.0, 360.0, "all_h", True, "{}.npz"),
}


def run_file(data_dir, dataset, rid):
    """Path of run `rid` (int for DikeBreach, scenario name for Guadalupe, with or without the "guad_" prefix)."""
    ds = DATASETS[dataset]
    if dataset == "guadalupe":
        rid = str(rid)
        rid = rid[len("guad_"):] if rid.startswith("guad_") else rid
        return Path(data_dir) / ds.file_pattern.format(rid)
    return Path(data_dir) / ds.file_pattern.format(int(rid))


def load_run(path):
    """A run file -> (ToceMesh on the triangles, dict with state (T, N, 3) float32, Q (T,), times (T,), q_step (T,) or None)."""
    d = np.load(path)
    tris, nb, xy = d["tris"], d["neighbors"], d["node_xy"]
    n = len(tris)
    centroid = xy[tris].mean(1)
    send, recv = [], []
    for i in range(n):
        for j in nb[i]:
            if j >= 0:
                send.append(i); recv.append(int(j))
    ei = np.array([send, recv], np.int64)
    dv = centroid[ei[1]] - centroid[ei[0]]
    z = d["z"]
    ea = np.concatenate([dv, np.linalg.norm(dv, axis=1, keepdims=True), (z[ei[1]] - z[ei[0]])[:, None]], 1).astype(np.float32)
    mesh = ToceMesh(n, len(xy), xy, d["node_z"], tris, nb, centroid, z, d["area"], ei, ea,
                    (nb == INFLOW).any(1), (nb == OUTLET).any(1), (nb == WALL).any(1))
    return mesh, dict(state=d["state"], Q=d["Q"], times=d["times"], q_step=d["q_step"] if "q_step" in d.files else None)


def guad_mesh_tables(run_dir, manning_path=None, channel_path=None):
    """Per-mesh Guadalupe tables: (Manning n per cell, channel flag per cell). channel_path: a .npy flag array or a .npz with the
    key "channel"."""
    run_dir = Path(run_dir)

    def find(name, given):
        if given is not None:
            return Path(given)
        for d in (run_dir, run_dir.parent):
            if (d / name).exists():
                return d / name
        return None
    mp = find("manning_cell.npy", manning_path)
    assert mp is not None, f"manning_cell.npy not found in {run_dir} or its parent (pass it explicitly)"
    n = np.load(mp).astype(np.float64)
    cp = find("channel.npy", channel_path)
    if cp is not None and cp.suffix == ".npz":
        ch = np.load(cp)["channel"].astype(bool)
    elif cp is not None:
        ch = np.load(cp).astype(bool)
    else:
        mz = find("mesh.npz", None)
        assert mz is not None, f"channel flag not found (channel.npy or mesh.npz['channel']) near {run_dir}"
        ch = np.load(mz)["channel"].astype(bool)
    return n, ch


class FieldRun:
    """One run on the device: normalised states, state-independent inputs, and the per-run geometry the network reads (meta).
    manning: None (learned global Manning n) or dict(cell=(N,) n per cell, channel=(N,) bool, chan_f=float): the face Manning
    coefficient is the mean of the two cells, divided by chan_f on faces between two channel cells."""

    def __init__(self, path, dataset, stats, v_ref, device, manning=None, mom_off=False):
        ds = DATASETS[dataset]
        self.ds = ds
        mesh, d = load_run(path)
        self.mesh = mesh
        hs, ms = stats["h_std"], stats["mom_std"]
        st = d["state"].astype(np.float32).copy()
        st[..., 0] /= hs; st[..., 1:] /= ms
        self.state = torch.from_numpy(st).to(device)                                # (T, N, 3)
        self.T = st.shape[0]
        g = flux_geometry(mesh, dz_scale=ds.dz_scale, inflow_width="length")
        self.W_in = g.pop("W_in")
        flux = {k: torch.from_numpy(v).to(device) for k, v in g.items()}
        flux["W_in"] = self.W_in
        if ds.outlet:
            assert g["l_out"].sum() > 0, "dataset with an open outlet, but the run has no outlet edge"
            flux["has_outlet"] = True
        if manning is not None:
            n = np.asarray(manning["cell"], np.float64)
            assert n.shape == (len(mesh.area),) and n.min() > 0, n.shape
            flux["n_face"] = torch.from_numpy((0.5 * (n[g["s"]] + n[g["r"]])).astype(np.float32)).to(device)
            cf = float(manning.get("chan_f", 1.0))
            if cf != 1.0:
                ch = np.asarray(manning["channel"], bool)
                assert ch.shape == (len(mesh.area),), ch.shape
                sel = torch.from_numpy(ch[g["s"]] & ch[g["r"]]).to(device)
                flux["n_face"] = torch.where(sel, flux["n_face"] / cf, flux["n_face"])
        win = 6.0 * float(np.sqrt(np.median(mesh.area)))                            # about 36 cells per attention window
        self.meta = SwinMesh.prepare_meta(mesh, win=win, device=device, geo=True)
        self.meta["flux"] = flux
        self.area = torch.from_numpy(mesh.area.astype(np.float32)).to(device)
        Q = d["Q"].astype(np.float64)
        qs = 0.5 * (Q[1:] + Q[:-1])                                                  # step mean: exact trapezoid volume
        if d.get("q_step") is not None:
            qs = d["q_step"][:-1].astype(np.float64)
        self.q_step = torch.from_numpy(np.append(qs, qs[-1]).astype(np.float32)).to(device)
        self.v_in = torch.from_numpy(np.concatenate([[0.0], np.cumsum(qs * ds.step_s)]).astype(np.float32)).to(device)
        zb = float(mesh.z[mesh.is_inflow].mean())
        static = np.stack([(mesh.z - zb) / ds.z_scale, mesh.area / np.median(mesh.area), mesh.is_inflow.astype(float)], 1)
        self.static = torch.from_numpy(static.astype(np.float32)).to(device)
        self.v_ref, self.hs, self.ms = v_ref, hs, ms
        self.mom_off = mom_off
        lw = torch.ones(len(mesh.area), 3, device=device)                            # loss weights (cell, channel)
        if mom_off:
            lw[:, 1:] = 0.0
        self.loss_w = lw

    def truncate(self, T):
        """Keep the first T frames (tests)."""
        self.state = self.state[:T]
        self.T = T
        return self

    def make_input(self, state, t):
        """Network input at step t for states (B, N, 3) of this run. Channels: h, hu, hv | bed level, cell area, inflow flag |
        discharge, inflow unit discharge (channel 7), volume entered, volume predicted, their ratio, step phase."""
        b, n, _ = state.shape
        ds = self.ds
        if self.mom_off:                                                            # depth is the only state
            state = torch.cat([state[..., :1], torch.zeros_like(state[..., 1:])], -1)
        q = self.q_step[t]
        vp = (state[..., 0].clamp_min(0) * self.hs * self.area).sum(1)
        vi = self.v_in[t].expand(b)
        glob = torch.stack([q.expand(b) / ds.q_scale, q.expand(b) / self.W_in / self.ms,
                            vi / self.v_ref, vp / self.v_ref, vp / (vi + 1.0), torch.full_like(vp, t / ds.phase_steps)], -1)
        return torch.cat([state, self.static.expand(b, -1, -1), glob.unsqueeze(1).expand(-1, n, -1)], -1)


def compute_stats(paths, step_s):
    """Normalisation statistics of a set of training runs: RMS of wet-cell depth and of wet-cell unit discharge, and the mean
    total inflow volume (the volume scale v_ref)."""
    h2, m2, nh, nm, vend = 0.0, 0.0, 0, 0, []
    for p in paths:
        _, d = load_run(p)
        s = d["state"].astype(np.float64); wet = s[..., 0] > 0
        h2 += (s[..., 0][wet] ** 2).sum(); nh += wet.sum()
        m2 += (s[..., 1:][wet] ** 2).sum(); nm += 2 * wet.sum()
        Q = d["Q"]; vend.append(float((0.5 * (Q[1:] + Q[:-1])).sum() * step_s))
    return dict(h_std=float(np.sqrt(h2 / nh)), mom_std=float(np.sqrt(m2 / nm))), float(np.mean(vend))


def make_run(data_dir, dataset, rid, stats, v_ref, device, model_cfg, mesh_tables=None):
    """FieldRun of run `rid` with the options of a model configuration (Manning source, momentum state)."""
    manning = None
    if model_cfg.get("manning", "learned") == "cell":
        assert mesh_tables is not None, "model uses the per-cell Manning table: pass mesh_tables"
        manning = dict(cell=mesh_tables[0], channel=mesh_tables[1], chan_f=model_cfg.get("chan_f", 1.0))
    return FieldRun(run_file(data_dir, dataset, rid), dataset, stats, v_ref, device, manning=manning,
                    mom_off=model_cfg.get("mom_state", "on") == "off")
