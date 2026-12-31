"""Shared base of the Fluxion networks: learned face velocities on the solver mesh, exact conservative transport of the depth.

One network step:
  * the trunk (geometry-aware window attention on the mesh cells, ``swin_mesh.SwinMesh``) embeds every cell;
  * a node head predicts the momentum update; the known inflow discharge is imposed on the inflow cells;
  * an edge head predicts, per face, a bounded antisymmetric velocity correction and a symmetric gate g;
  * the learned face velocity is  v_fix = g * (face average of the updated cell velocities) + correction,  held over the step,
    and the remaining weight (1 - g) goes to a diffusive-wave (Manning) velocity that the transport recomputes from the free
    surface in every substep ("conv" mode: the first edge output is instead a symmetric conveyance factor in (1/3, 3) on the
    diffusive-wave weight, and the correction is off);
  * ``transport`` (implemented by each dataset adapter) moves the depth in M explicit upwind substeps with the known inflow as an
    exact source and a learned outlet coefficient; interior volume is conserved exactly.
forward(x, meta) -> normalised per-cell increment (B, N, 3) of (h, hu, hv).
"""
import numpy as np
import torch
import torch.nn as nn

from .mesh_utils import INFLOW, OUTLET, face_geometry
from .ops import ssqrt
from .swin_mesh import SwinMesh

G = 9.81
CONV_LOG_SPAN = float(np.log(3.0))        # conveyance factor range (1/3, 3) in "conv" mode


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def _boundary(mesh, marker):
    pairs = [(1, 2), (2, 0), (0, 1)]
    cells, L, nx = [], [], []
    for i in range(mesh.n_cells):
        for k, (a, b) in enumerate(pairs):
            if mesh.neighbors[i, k] == marker:
                pa, pb = mesh.node_xy[mesh.tris[i, a]], mesh.node_xy[mesh.tris[i, b]]
                d = pb - pa; l = float(np.hypot(*d)); n = np.array([d[1], -d[0]]) / l
                if np.dot(n, 0.5 * (pa + pb) - mesh.centroid[i]) < 0:
                    n = -n
                cells.append(i); L.append(l); nx.append(n[0])
    return np.array(cells, dtype=np.int64), np.array(L, dtype=float), np.array(nx, dtype=float)


def flux_geometry(mesh, dz_scale=0.05, inflow_width="nx"):
    """Mesh-dependent arrays of the transport head, as a dict of numpy arrays plus the float W_in (total inflow width).
    inflow_width "nx": W = sum(-n_x L) over the inflow faces (inflow from the left); "length": W = sum L (any orientation)."""
    s, r = mesh.edge_index
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(s, r))}
    rev = np.array([key[(int(b), int(a))] for a, b in zip(s, r)])
    normals, lengths = face_geometry(mesh)
    dist = mesh.edge_attr[:, 2]
    geo = np.stack([normals[:, 0], normals[:, 1], lengths / np.median(lengths), dist / np.median(dist),
                    mesh.edge_attr[:, 3] / dz_scale], -1)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    ci, Li, nxi = _boundary(mesh, INFLOW)
    w_in = np.zeros(mesh.n_cells); np.add.at(w_in, ci, -nxi * Li if inflow_width == "nx" else Li)
    W_in = float(w_in.sum())
    nin = np.zeros((mesh.n_cells, 2))
    pairs = [(1, 2), (2, 0), (0, 1)]
    for i in np.unique(ci):                              # inward unit normal of each inflow cell's boundary face(s)
        for k, (pa_, pb_) in enumerate(pairs):
            if mesh.neighbors[i, k] == INFLOW:
                pa, pb = mesh.node_xy[mesh.tris[i, pa_]], mesh.node_xy[mesh.tris[i, pb_]]
                d = pb - pa; n = np.array([d[1], -d[0]]) / np.hypot(*d)
                if np.dot(n, 0.5 * (pa + pb) - mesh.centroid[i]) > 0:
                    n = -n
                nin[i] += n * np.hypot(*d)
    nin /= np.maximum(np.linalg.norm(nin, axis=1, keepdims=True), 1e-12)
    co, Lo, _ = _boundary(mesh, OUTLET)
    l_out = np.zeros(mesh.n_cells); np.add.at(l_out, co, Lo)
    return dict(s=s.astype(np.int64), r=r.astype(np.int64), rev=rev.astype(np.int64), L=f32(lengths), geo=f32(geo),
                area=f32(mesh.area), z=f32(mesh.z), a_pair=f32(mesh.area[s] * mesh.area[r] / (mesh.area[s] + mesh.area[r])),
                w_in=f32(w_in / W_in), n_in=f32(nin), is_in=w_in > 0, l_out=f32(l_out), dist=f32(dist), W_in=W_in)


class FluxSwin(nn.Module):
    dv_mode = "add"                       # "add" | "conv" (see the module docstring)
    mom_off = False                       # True: depth is the only state (no momentum input, no momentum face velocity)

    def __init__(self, mesh, stats, in_dim, hidden=96, local_layers=6, substeps=16, vmax=2.5, hu_in_ch=8):
        """Fixed-mesh constructor (geometry as buffers). Adapters with per-run geometry set the same attributes themselves."""
        super().__init__()
        self.trunk = SwinMesh(in_dim=in_dim, out_dim=1, hidden=hidden, local_layers=local_layers, geo_aware=True)
        self.h_std, self.mom_std = float(stats["h_std"]), float(stats["mom_std"])
        self.M, self.vmax, self.hu_in_ch = substeps, vmax, hu_in_ch
        g = flux_geometry(mesh)
        self.W_in = g.pop("W_in")                           # total inflow width (m)
        for k, v in g.items():
            self.register_buffer(k, torch.from_numpy(v))
        self.edge_head = _mlp(2 * hidden + 5 + 3, hidden, 2)        # velocity correction, momentum / diffusive gate
        self.manning = 0.0162                               # Manning n of the diffusive-wave velocity
        self.step_s = 1.0                                   # physical length of one network step (s)
        self.vel_eps, self.dyn_eta, self.dyn_h = 1e-3, 0.01, 0.05   # velocity regularisation depth, edge-feature scales (m)
        self.node_head = _mlp(hidden, hidden, 3)            # d(hu), d(hv) normalised; outlet scalar
        for head in (self.edge_head, self.node_head):
            nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)

    def embed(self, x, meta):
        raise NotImplementedError

    def transport(self, h, v_fix, w_dw, src, kappa):
        raise NotImplementedError

    def on_embed(self, e):
        """Hook called once per step with the trunk embedding (learned stop heads)."""

    def inflow_momentum(self, m, hu_in):
        """Impose the known inflow unit discharge along the inward normal at the inflow cells (boundary data, not ground truth)."""
        imposed = hu_in.unsqueeze(-1) * self.n_in.unsqueeze(0)                # (B,N,2)
        return torch.where(self.is_in.view(1, -1, 1), imposed, m)

    def face_velocity_from_momentum(self, h0, m):
        eps = self.vel_eps
        vel = (h0.unsqueeze(-1) * m / (h0 * h0 + eps * eps).unsqueeze(-1)).clamp(-self.vmax, self.vmax)
        return 0.5 * ((vel[:, self.s] + vel[:, self.r]) * self.geo[:, :2]).sum(-1)

    def v_dw(self, h):
        """Diffusive-wave (Manning) face velocity from the current free-surface slope (positive s -> r)."""
        eta = h + self.z
        zf = torch.maximum(self.z[self.s], self.z[self.r])
        hf = (torch.maximum(eta[:, self.s], eta[:, self.r]) - zf).clamp_min(0.0)
        slope = (eta[:, self.s] - eta[:, self.r]) / self.dist
        v = torch.sign(slope) * hf.clamp_min(1e-3).pow(2.0 / 3.0) * (hf > 0) / self.manning * ssqrt(slope.abs())
        return v.clamp(-self.vmax, self.vmax)

    def _boundary_substep(self, h, src, kappa, dt):
        """Known inflow source, then the outlet (critical flow times kappa, at most 90 % of the cell's water)."""
        h = h + src * dt / self.area                                         # inflow
        q_out = kappa * ssqrt(G * h.clamp_min(0)) * h * self.l_out * dt
        return h - torch.minimum(q_out, 0.9 * h * self.area) / self.area     # outlet

    def inflow_rate(self, x):
        """Known inflow unit discharge (m^2/s) from its input channel, (B,1)."""
        return x[..., self.hu_in_ch].amax(1, keepdim=True).clamp_min(0) * self.mom_std

    def forward(self, x, meta):
        """Learned momentum, exact continuity (see the module docstring)."""
        if self.mom_off:                                                        # the trunk never sees the state's momentum
            x = torch.cat([x[..., :1], torch.zeros_like(x[..., 1:3]), x[..., 3:]], -1)
        e = self.embed(x, meta)
        self.on_embed(e)
        b = x.shape[0]
        h0 = x[..., 0].clamp_min(0) * self.h_std
        nh = self.node_head(e)
        m1 = (x[..., 1:3] + nh[..., :2]) * self.mom_std                       # updated momentum, physical
        hu_in = self.inflow_rate(x)
        m1 = self.inflow_momentum(m1, hu_in)
        un = self.face_velocity_from_momentum(h0, m1)                       # (B,E), antisymmetric
        eta = h0 + self.z
        dyn = torch.stack([(eta[:, self.r] - eta[:, self.s]) / self.dyn_eta, h0[:, self.s] / self.dyn_h, h0[:, self.r] / self.dyn_h], -1)
        raw = self.edge_head(torch.cat([e[:, self.s], e[:, self.r], self.geo.expand(b, -1, -1), dyn], -1))
        dv = 0.5 * torch.tanh(0.5 * (raw[..., 0] - raw[:, self.rev, 0]))      # |correction| < 0.5 m/s, antisymmetric
        g = torch.sigmoid(0.5 * (raw[..., 1] + raw[:, self.rev, 1]))           # symmetric gate, 0.5 at init
        if self.mom_off:                                                       # no momentum velocity
            g = torch.zeros_like(g)
        w_dw = 1 - g
        if self.dv_mode == "conv":
            # f = 3 ** tanh(.), in (1/3, 3), 1 at init: it scales the diffusive-wave velocity recomputed every substep from the
            # current slope, so the learned change follows the free surface over a long step and never drives flow against the
            # level gradient; the additive correction is off.
            f = torch.exp(CONV_LOG_SPAN * torch.tanh(0.5 * (raw[..., 0] + raw[:, self.rev, 0])))
            dv = torch.zeros_like(dv)
            w_dw = w_dw * f
        v_fix = g * un + dv                                                    # held over the step
        src = hu_in * self.W_in * self.w_in                                    # exact inflow volume rate per cell (m^3/s)
        kappa = 2.0 * torch.sigmoid(nh[..., 2])                                # outlet: kappa x critical outflow
        h1 = self.transport(h0, v_fix, w_dw, src, kappa)
        dh = (h1 - h0) / self.h_std
        return torch.cat([dh.unsqueeze(-1), torch.zeros_like(nh[..., :2]) if self.mom_off else nh[..., :2]], -1)
