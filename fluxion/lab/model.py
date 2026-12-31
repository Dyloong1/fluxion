"""Fluxion on the Toce flume: one network step maps the state at t to the state at t + 1 s.

Pipeline of a step (input x: the 14 channels of ``context.ToceContext``):
  1. trunk: geometry-aware window attention on the mesh cells (``core.swin_mesh``), six layers with a pooled global window-token
     stage in the middle; after every attention layer a residual message-passing step on the finite-volume face graph
     (zero-initialised output projection);
  2. heads: per cell the momentum update and an outlet coefficient; per cell a learned stop (strength s, depth scale h_ref) for
     thin donors; per face a bounded antisymmetric velocity correction and a symmetric gate;
  3. face velocity: gate x (face average of the updated cell velocities) + correction, plus (1 - gate) x a diffusive-wave (Manning)
     velocity recomputed from the free surface in every substep;
  4. conservative transport of the depth in M explicit upwind substeps per step: exact inflow volume from the known hydrograph,
     learned outlet drain, levelling cap on the diffusive part, learned stop on thin donors, donor limiter (no cell gives more water
     than it holds). Interior volume is conserved exactly and depths stay non-negative;
  5. isolated snap: depths below 2 mm are removed only where no face neighbour holds 2 mm or more.
The output is the normalised increment (B, N, 3) of (h, hu, hv).

All mesh-derived tensors (face indices, lengths, normals, bed, areas, boundary weights) are buffers rebuilt from the mesh;
released weights hold only the learned parameters (see ``load_model``).
"""
import torch
import torch.nn as nn

from ..core.flux_swin import FluxSwin, _mlp
from ..core.mgn import MPStep

SNAP_DEPTH = 0.002                        # isolated snap threshold (m)
MESH_BUFFERS = ("s", "r", "rev", "L", "geo", "area", "z", "a_pair", "w_in", "n_in", "is_in", "l_out", "dist", "ei")


class FluxionToce(FluxSwin):
    def __init__(self, mesh, stats, in_dim, hidden=96, local_layers=6, substeps=32, h_ref=0.005, stop_b0=-3.0, stop_gain=1.0):
        super().__init__(mesh, stats, in_dim, hidden=hidden, local_layers=local_layers, substeps=substeps)
        # face-graph message passing interleaved with the attention layers
        self.register_buffer("ei", torch.stack([self.s, self.r]))
        self.inter = nn.ModuleList(MPStep(hidden) for _ in range(local_layers))
        self.inter_enc = _mlp(self.geo.shape[1], hidden, hidden)
        self.inter_out = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(local_layers))
        for lin in self.inter_out:
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        # learned stop of thin donors: s = sigmoid(gain o0) (about 0.047 at init), h_ref exp(clamp(o1, -2, 2))
        self.stop_head = nn.Sequential(nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.stop_head[-1].weight)
        with torch.no_grad():
            self.stop_head[-1].bias.copy_(torch.tensor([stop_b0, 0.0]))
        self.h_ref, self.stop_gain = h_ref, stop_gain
        self.snap_depth = SNAP_DEPTH

    # ---- trunk --------------------------------------------------------------------------------------------------------
    def embed(self, x, meta):
        t = self.trunk; b = x.shape[0]; h = t.enc(x)
        he = self.inter_enc(self.geo).unsqueeze(0).expand(b, -1, -1).contiguous()     # face edge state
        for i, layer in enumerate(t.layers):
            if i == len(t.layers) // 2:                                                 # pooled global window-token stage
                tok = torch.zeros(b, meta["n_win"], h.shape[-1], device=h.device, dtype=h.dtype)
                tok.index_add_(1, meta["wid"], h)
                tok = tok / meta["counts"].view(1, -1, 1)
                tok = t.win_tok_attn(tok, meta["tq"], meta["tk"])
                h = h + t.pool_proj(tok[:, meta["wid"]])
            qi, kj, geo = (meta["qi_r"], meta["kj_r"], meta.get("geo_r")) if i % 2 == 0 else \
                (meta["qi_s"], meta["kj_s"], meta.get("geo_s"))
            h = layer(h, qi, kj, geo)                                                   # regular / shifted windows
            hn, he = self.inter[i](h, he, self.ei)                                      # face-graph message passing
            h = h + self.inter_out[i](hn)
        return h

    # ---- transport ----------------------------------------------------------------------------------------------------
    def apply_fluxes(self, F, h):
        """Face volumes F (B, E), positive s -> r, of one substep: learned stop on thin donors, donor limiter, conservative update."""
        s, r = self.s, self.r
        damp = 1.0 - self._stop_s * (1.0 - torch.clamp(h / self._stop_h, max=1.0))
        F = torch.where(F > 0, F * damp[:, s], F * damp[:, r])
        out = torch.zeros_like(h).index_add_(1, s, torch.relu(F))
        beta = torch.clamp(h * self.area / out.clamp_min(1e-12), max=1.0)
        F = torch.where(F > 0, F * beta[:, s], F * beta[:, r])
        net_out = torch.zeros_like(h).index_add_(1, s, F)
        return (h - net_out / self.area).clamp_min(0.0)                                # the clamp only guards round-off

    def transport(self, h, v_fix, w_dw, src, kappa):
        """M upwind substeps of dt = 1 / M s. h (B, N) m; v_fix (B, E) learned face velocity, held over the step; w_dw (B, E)
        weight of the diffusive-wave velocity, recomputed every substep; src (B, N) inflow m^3/s; kappa (B, N) outlet factor."""
        s, r = self.s, self.r
        dt = self.step_s / self.M
        for _ in range(self.M):
            h = self._boundary_substep(h, src, kappa, dt)                               # inflow source, outlet drain
            hs, hr = h[:, s], h[:, r]
            up = lambda v: self.L * dt * (torch.relu(v) * hs - torch.relu(-v) * hr)    # upwind face volume
            deta = (h + self.z)[:, s] - (h + self.z)[:, r]
            cap = deta.abs() * self.a_pair / 3.0                                        # never more than levels the two surfaces
            F_dw = up(w_dw * self.v_dw(h))
            F = up(v_fix.clamp(-self.vmax, self.vmax)) + torch.sign(F_dw) * torch.minimum(F_dw.abs(), cap)
            h = self.apply_fluxes(F, h)
        return h

    # ---- one step -----------------------------------------------------------------------------------------------------
    def forward(self, x, meta):
        e = self.embed(x, meta)
        o = self.stop_head(e)
        self._stop_s = torch.sigmoid(self.stop_gain * o[..., 0])                        # (B, N) stop strength
        self._stop_h = self.h_ref * torch.exp(o[..., 1].clamp(-2.0, 2.0))               # (B, N) depth scale (m)
        b = x.shape[0]
        h0 = x[..., 0].clamp_min(0) * self.h_std
        nh = self.node_head(e)
        m1 = (x[..., 1:3] + nh[..., :2]) * self.mom_std                                 # updated momentum (m^2/s)
        hu_in = self.inflow_rate(x)                                                     # known inflow unit discharge (B, 1)
        m1 = self.inflow_momentum(m1, hu_in)
        un = self.face_velocity_from_momentum(h0, m1)                                   # (B, E), antisymmetric
        eta = h0 + self.z
        dyn = torch.stack([(eta[:, self.r] - eta[:, self.s]) / self.dyn_eta,
                           h0[:, self.s] / self.dyn_h, h0[:, self.r] / self.dyn_h], -1)
        raw = self.edge_head(torch.cat([e[:, self.s], e[:, self.r], self.geo.expand(b, -1, -1), dyn], -1))
        dv = 0.5 * torch.tanh(0.5 * (raw[..., 0] - raw[:, self.rev, 0]))               # |correction| < 0.5 m/s, antisymmetric
        g = torch.sigmoid(0.5 * (raw[..., 1] + raw[:, self.rev, 1]))                    # symmetric gate, 0.5 at init
        w_dw = 1 - g
        v_fix = g * un + dv
        src = hu_in * self.W_in * self.w_in                                             # exact inflow volume rate per cell
        kappa = 2.0 * torch.sigmoid(nh[..., 2])                                         # outlet: kappa x critical outflow
        h1 = self.transport(h0, v_fix, w_dw, src, kappa)
        out = torch.cat([((h1 - h0) / self.h_std).unsqueeze(-1), nh[..., :2]], -1)
        return self.isolated_snap(x, out)

    def isolated_snap(self, x, out):
        """Zero depths below 2 mm on cells none of whose face neighbours holds 2 mm or more (films next to water survive)."""
        h0 = x[..., 0].clamp_min(0) * self.h_std
        h1 = h0 + out[..., 0] * self.h_std
        deep = h1 >= self.snap_depth
        nb = torch.zeros_like(h1).index_add_(1, self.r, deep[:, self.s].to(h1.dtype))
        h1 = h1 * (deep | (nb > 0))
        return torch.cat([((h1 - h0) / self.h_std).unsqueeze(-1), out[..., 1:]], -1)


def model_config(substeps=32, hidden=96, local_layers=6, h_ref=0.005, stop_b0=-3.0, stop_gain=1.0, in_dim=14, win=1.5):
    return dict(substeps=substeps, hidden=hidden, local_layers=local_layers, h_ref=h_ref, stop_b0=stop_b0, stop_gain=stop_gain,
                in_dim=in_dim, win=win)


def build_model(mesh, stats, cfg):
    return FluxionToce(mesh, stats, in_dim=cfg["in_dim"], hidden=cfg["hidden"], local_layers=cfg["local_layers"],
                       substeps=cfg["substeps"], h_ref=cfg["h_ref"], stop_b0=cfg["stop_b0"], stop_gain=cfg["stop_gain"])


def learned_state_dict(model):
    """State dict without the mesh-derived buffers (what a released weight file holds)."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k not in MESH_BUFFERS}


def save_weights(path, model, stats, v_ref, cfg, extra=None):
    torch.save({"model": learned_state_dict(model), "stats": {k: float(v) for k, v in stats.items()}, "v_ref": float(v_ref),
                "config": dict(cfg), **(extra or {})}, path)


def load_model(path, mesh, device="cpu", substeps=None):
    """Build the network on ``mesh`` and load a weight file strictly. The mesh-derived buffers come from the mesh; if the file
    also holds them, they must equal the rebuilt ones. ``substeps`` overrides the transport substep count of the file (used to
    start a fine-tune at another count; the parameters do not depend on it). Returns (model, stats, v_ref, cfg)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ck["config"])
    if substeps is not None:
        cfg["substeps"] = int(substeps)
    model = build_model(mesh, ck["stats"], cfg)
    built = model.state_dict()
    sd = dict(ck["model"])
    for k in MESH_BUFFERS:
        if k in sd:
            assert torch.equal(sd[k], built[k].cpu()), f"buffer {k} of {path} differs from the one rebuilt from the mesh"
        sd[k] = built[k]
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), dict(ck["stats"]), float(ck["v_ref"]), cfg
