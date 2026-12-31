"""Fluxion for field-scale runs (one network for every mesh of a dataset; the mesh geometry comes with each run).

Network step (state at t -> state at t + step_s):
  * trunk: geo-aware window-attention SwinMesh on the cells; after every attention layer one zero-initialised residual
    message-passing step on the run's face graph (initial edge state from the five face-geometry features);
  * heads (zero-initialised last layers, so the untrained network is the transport prior): node head -> momentum update and the
    outlet coefficient; edge head -> face-velocity term and the gate between the momentum velocity and the diffusive wave
    (or, dv_mode "conv", a conveyance factor in (1/3, 3) on the diffusive wave); stop head -> per-cell stop strength and depth;
  * exact conservative level transport: M substeps; every face moves water only down the free surface and never more than would
    level the two surfaces in one substep; a donor's outflow is scaled by the learned stop and limited to the water it holds;
    the inflow enters as an exact volume source; an open outlet (if the run has one) drains a critical outflow;
  * optional depth-diffusion flux (c_d sqrt(g h_mean) (h_s - h_r), the dissipative part of a first-order Roe mass flux on a
    depth-reconstructed scheme), capped at equalising the two depths;
  * isolated-cell snap after the step (cells below h_snap with no neighbour at or above it are emptied), or, in "hold" mode,
    no snap and donors at or below hold_tol give nothing.
Training form of a substep: the face fluxes see the detached depth and only the conservative update is differentiated through
the substep chain (live_depth=True keeps the gradient through the depth inside the fluxes, for backpropagation through rollouts).
The substep is one function, run eagerly or compiled with torch.compile (compiled=True); both evaluate the same expression.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..core.flux_swin import G, FluxSwin, _mlp
from ..core.mgn import MPStep
from ..core.swin_mesh import SwinMesh

IN_DIM, HU_IN_CH = 12, 7
STOP_B0 = -3.0


def level_substep(h, src_dt_a, vfc, w_dw, z, L_dt, a3, area, s, r, zf, dist, inv_n, ss, sh, vmax: float, train: bool, htol: float):
    """One transport substep. h (B,N) m; src_dt_a inflow depth added per substep; vfc learned face velocity (fixed over the step);
    w_dw weight of the diffusive-wave velocity (recomputed every substep); ss / sh stop strength and depth (B,N); htol: donors at
    or below it give nothing (0: every donor that holds water can give)."""
    h = h + src_dt_a
    hd = h.detach() if train else h
    eta = hd + z
    es, er = eta[:, s], eta[:, r]
    hf = (torch.maximum(es, er) - zf).clamp_min(0.0)
    slope = (es - er) / dist
    vdw = (torch.sign(slope) * hf.clamp_min(1e-3).pow(2.0 / 3.0) * (hf > 0) * inv_n * torch.sqrt(slope.abs())).clamp(-vmax, vmax)
    v = vfc + w_dw * vdw
    F = L_dt * (torch.relu(v) * hd[:, s] - torch.relu(-v) * hd[:, r])
    deta = es - er
    sg = torch.sign(deta)
    F = sg * torch.minimum(torch.relu(F * sg), deta.abs() * a3)                # downhill only, at most levelling
    d = (1.0 - ss * (1.0 - torch.clamp(hd / sh, max=1.0))) * (hd > htol).to(hd.dtype)
    F = torch.where(F > 0, F * d[:, s], F * d[:, r])                           # learned stop on the donor
    out = torch.zeros_like(hd).index_add_(1, s, torch.relu(F))
    if train:
        out = out.detach()
    beta = torch.clamp(hd * area / out.clamp_min(1e-12), max=1.0)              # donor limiter: never more than the cell holds
    F = torch.where(F > 0, F * beta[:, s], F * beta[:, r])
    return (h - torch.zeros_like(h).index_add_(1, s, F) / area).clamp_min(0.0)


def level_substep_dd(h, src_dt_a, vfc, w_dw, z, L_dt, a3, area, s, r, zf, dist, inv_n, ss, sh, vmax: float, train: bool, htol: float,
                     cd: float, live: bool = False):
    """level_substep plus the depth-diffusion flux L dt cd sqrt(g (h_s + h_r) / 2) (h_s - h_r), capped at |h_s - h_r| a_pair / 3
    and added after the level cap (the only flux that may run against the free surface), before the stop and the limiter.
    live=True: the fluxes see the live depth (train must be False) and the square roots take arguments clamped at 1e-12, so a
    dry face has a zero, not a non-finite, derivative."""
    h = h + src_dt_a
    hd = h.detach() if train else h
    eta = hd + z
    es, er = eta[:, s], eta[:, r]
    hf = (torch.maximum(es, er) - zf).clamp_min(0.0)
    slope = (es - er) / dist
    sa = slope.abs().clamp_min(1e-12) if live else slope.abs()
    vdw = (torch.sign(slope) * hf.clamp_min(1e-3).pow(2.0 / 3.0) * (hf > 0) * inv_n * torch.sqrt(sa)).clamp(-vmax, vmax)
    v = vfc + w_dw * vdw
    hs, hr = hd[:, s], hd[:, r]
    F = L_dt * (torch.relu(v) * hs - torch.relu(-v) * hr)
    deta = es - er
    sg = torch.sign(deta)
    F = sg * torch.minimum(torch.relu(F * sg), deta.abs() * a3)
    dh = hs - hr                                                              # deeper -> shallower, bed not seen
    hm = (0.5 * (hs + hr)).clamp_min(1e-12) if live else 0.5 * (hs + hr)
    Fd = L_dt * cd * torch.sqrt(G * hm) * dh
    F = F + torch.sign(dh) * torch.minimum(Fd.abs(), dh.abs() * a3)
    d = (1.0 - ss * (1.0 - torch.clamp(hd / sh, max=1.0))) * (hd > htol).to(hd.dtype)
    F = torch.where(F > 0, F * d[:, s], F * d[:, r])
    out = torch.zeros_like(hd).index_add_(1, s, torch.relu(F))
    if train:
        out = out.detach()
    beta = torch.clamp(hd * area / out.clamp_min(1e-12), max=1.0)
    F = torch.where(F > 0, F * beta[:, s], F * beta[:, r])
    return (h - torch.zeros_like(h).index_add_(1, s, F) / area).clamp_min(0.0)


_COMPILED = {}


def _substep_fn(dd, compiled):
    fn = level_substep_dd if dd else level_substep
    if not compiled:
        return fn
    if dd not in _COMPILED:
        _COMPILED[dd] = torch.compile(fn, dynamic=True, fullgraph=True)
    return _COMPILED[dd]


class FieldFluxion(FluxSwin):
    """Fluxion with per-run geometry (meta["flux"], set at every call; never registered as buffers, so the state dict holds only
    learned parameters). Options (all recorded with the weights):
      substeps    transport substeps M per network step
      depth_diff  c_d of the depth-diffusion flux (0 = off)
      gate_b0     initial bias of the edge head's gate channel (None = 0, gate 0.5)
      thin        "snap" (isolated-cell snap at h_snap) | "hold" (no snap; donors at or below hold_tol give nothing)
      dv_mode     "add" (additive bounded face velocity, fixed over the step) | "conv" (conveyance factor on the diffusive wave)
      mom_state   "on" | "off" (depth is the only state: momentum inputs zero, gate 0, momentum outputs zero)
      live_depth  gradient through the depth inside the fluxes (only with depth_diff > 0)
      compiled    torch.compile the substep"""

    NEW = ("inter", "inter_enc", "inter_out", "stop_head")

    def __init__(self, stats, substeps, step_s, h_ref0, h_snap, hidden=96, local_layers=6, vmax=5.0, depth_diff=0.0, gate_b0=None,
                 thin="snap", hold_tol=0.01, dv_mode="add", mom_state="on", live_depth=False, compiled=False):
        nn.Module.__init__(self)
        assert thin in ("snap", "hold") and dv_mode in ("add", "conv") and mom_state in ("on", "off"), (thin, dv_mode, mom_state)
        assert not live_depth or depth_diff > 0, "live_depth is implemented in the depth-diffusion substep"
        self.trunk = SwinMesh(in_dim=IN_DIM, out_dim=1, hidden=hidden, local_layers=local_layers, geo_aware=True)
        self.h_std, self.mom_std = float(stats["h_std"]), float(stats["mom_std"])
        self.M, self.vmax, self.hu_in_ch = int(substeps), float(vmax), HU_IN_CH
        self.step_s = float(step_s)
        self.vel_eps, self.dyn_eta, self.dyn_h = 0.01, 0.1, 0.5
        self.log_n = nn.Parameter(torch.tensor(float(np.log(0.03))))           # learned global Manning n (unused with a cell table)
        self.edge_head = _mlp(2 * hidden + 5 + 3, hidden, 2)
        self.node_head = _mlp(hidden, hidden, 3)
        for head in (self.edge_head, self.node_head):
            nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)
        self.h_ref0, self.h_snap = float(h_ref0), float(h_snap)
        with torch.random.fork_rng(devices=[]):                                 # the trunk and heads keep their initialisation
            self.inter = nn.ModuleList(MPStep(hidden) for _ in range(local_layers))
            self.inter_enc = _mlp(5, hidden, hidden)
            self.inter_out = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(local_layers))
            for lin in self.inter_out:
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
            self.stop_head = nn.Sequential(nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 2))
            nn.init.zeros_(self.stop_head[-1].weight)
            with torch.no_grad():
                self.stop_head[-1].bias.copy_(torch.tensor([STOP_B0, 0.0]))
        self._stop_s = self._stop_h = None
        self.depth_diff = float(depth_diff)
        if gate_b0 is not None:                                                 # initial gate sigmoid(gate_b0)
            with torch.no_grad():
                self.edge_head[-1].bias[1] = float(gate_b0)
        self.snap_on = thin == "snap"
        self.hold_tol = float(hold_tol) if thin == "hold" else 0.0
        self.dv_mode = dv_mode
        self.mom_off = mom_state == "off"
        self.live_depth = bool(live_depth)
        self.compiled = bool(compiled)

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if n.split(".")[0] in self.NEW]

    def old_parameters(self):
        return [p for n, p in self.named_parameters() if n.split(".")[0] not in self.NEW]

    def embed(self, x, meta):
        """Window attention with one face message-passing step after every attention layer."""
        t = self.trunk; b = x.shape[0]; h = t.enc(x)
        ei = torch.stack([self.s, self.r])
        he = self.inter_enc(self.geo).unsqueeze(0).expand(b, -1, -1).contiguous()
        for i, layer in enumerate(t.layers):
            if i == len(t.layers) // 2:                                         # window-token (global) stage
                tok = torch.zeros(b, meta["n_win"], h.shape[-1], device=h.device, dtype=h.dtype)
                tok.index_add_(1, meta["wid"], h)
                tok = tok / meta["counts"].view(1, -1, 1)
                tok = t.win_tok_attn(tok, meta["tq"], meta["tk"])
                h = h + t.pool_proj(tok[:, meta["wid"]])
            qi, kj, geo = (meta["qi_r"], meta["kj_r"], meta.get("geo_r")) if i % 2 == 0 else \
                (meta["qi_s"], meta["kj_s"], meta.get("geo_s"))
            h = layer(h, qi, kj, geo)
            hn, he = self.inter[i](h, he, ei)
            h = h + self.inter_out[i](hn)
        return h

    def on_embed(self, e):
        """Learned stop: strength s = sigmoid(o0), depth h_ref = h_ref0 exp(clamp(o1, +-2)), per cell and step."""
        o = self.stop_head(e)
        self._stop_s = torch.sigmoid(o[..., 0])
        self._stop_h = self.h_ref0 * torch.exp(o[..., 1].clamp(-2.0, 2.0))

    def outlet_substep(self, h, kappa, dt):
        """Critical outfall kappa sqrt(g h) h l_out dt through the outlet edges, at most 90 % of the cell's water."""
        if self.live_depth:
            hd = h.clamp_min(0.0)
            q = kappa * torch.sqrt(G * hd.clamp_min(1e-12)) * hd * self.l_out * dt
            return h - torch.minimum(q, 0.9 * hd * self.area) / self.area
        hd = h.detach().clamp_min(0.0)
        q = kappa * torch.sqrt(G * hd) * hd * self.l_out * dt
        return h - torch.minimum(q, 0.9 * hd * self.area) / self.area

    def transport(self, h, v_fix, w_dw, src, kappa):
        dt = self.step_s / self.M; s, r = self.s, self.r
        args = (src * dt / self.area, v_fix.clamp(-self.vmax, self.vmax), w_dw, self.z, self.L * dt, self.a_pair / 3.0, self.area, s, r,
                torch.maximum(self.z[s], self.z[r]), self.dist, 1.0 / self.manning, self._stop_s, self._stop_h, float(self.vmax))
        dd = self.depth_diff > 0
        if dd:
            args = args + (torch.is_grad_enabled() and not self.live_depth, self.hold_tol, self.depth_diff, self.live_depth)
        else:
            args = args + (torch.is_grad_enabled(), self.hold_tol)
        fn = _substep_fn(dd, self.compiled)
        outlet = getattr(self, "has_outlet", False)
        for _ in range(self.M):
            h = fn(h, *args)
            if outlet:
                h = self.outlet_substep(h, kappa, dt)
        return h

    def forward(self, x, meta):
        self.has_outlet = False
        for k, v in meta["flux"].items():
            setattr(self, k, v)
        nf = meta["flux"].get("n_face")
        self.manning = torch.exp(self.log_n) if nf is None else nf
        out = super().forward(x, meta)
        if not self.snap_on:
            return out
        h0 = x[..., 0].clamp_min(0) * self.h_std                               # isolated-cell snap
        h1 = h0 + out[..., 0] * self.h_std
        deep = h1 >= self.h_snap
        nb = torch.zeros_like(h1).index_add_(1, self.r, deep[:, self.s].to(h1.dtype))
        h1 = h1 * (deep | (nb > 0))
        return torch.cat([((h1 - h0) / self.h_std).unsqueeze(-1), out[..., 1:]], -1)


MODEL_DEFAULTS = dict(substeps=120, depth_diff=0.0, gate_b0=None, thin="snap", dv_mode="add", mom_state="on", live_depth=False,
                      manning="learned", chan_f=1.0)


def model_config(cfg):
    """A complete model configuration (defaults filled in)."""
    out = dict(MODEL_DEFAULTS)
    out.update(cfg or {})
    unknown = set(out) - set(MODEL_DEFAULTS)
    assert not unknown, f"unknown model options {sorted(unknown)}"
    return out


def build_model(dataset, model_cfg, stats, compiled=False):
    """FieldFluxion for a dataset (its step and depth scales) and a model configuration."""
    from .data import DATASETS
    ds = DATASETS[dataset]
    c = model_config(model_cfg)
    return FieldFluxion(stats, substeps=c["substeps"], step_s=ds.step_s, h_ref0=ds.h_ref0, h_snap=ds.h_snap, depth_diff=c["depth_diff"],
                        gate_b0=c["gate_b0"], thin=c["thin"], dv_mode=c["dv_mode"], mom_state=c["mom_state"],
                        live_depth=c["live_depth"], compiled=compiled)
