"""Per-cell network input of one step.

Channels (14):
   0-2   state (h, hu, hv), normalised
   3-6   static features: bed elevation, cell area, inflow flag, outlet flag (standardised)
   7-8   inflow depth and inflow unit discharge, written on the inflow cells only (0 elsewhere)
   9     inflow depth, broadcast to every cell
  10-13  global mass channels, broadcast: [V_in(t) / V_ref, V(t) / V_ref, V(t) / (V_in(t) + 1e-3), t / 181]
         V_in is the cumulative known inflow (integral of the inflow unit discharge, 1 s steps), V the volume of the state the
         model stands on (its own prediction during a rollout), so the network sees its own mass drift. V_ref is the mean final V_in
         over the training runs, kept fixed for evaluation.
Only the known inflow and the current state enter; no ground truth beyond the start frame is used at inference.
"""
import numpy as np
import torch

IN_DIM = 14
HU_IN_CHANNEL = 8           # channel holding the inflow unit discharge (read by the model's exact inflow)


class ToceContext:
    def __init__(self, ds, v_ref=None, device="cpu"):
        self.ds = ds
        self.device = torch.device(device)
        m = ds.mesh
        self.static = torch.from_numpy(ds.static_norm).to(self.device)
        self.infl = torch.from_numpy(m.is_inflow.astype(np.float32)).to(self.device)
        self.hyd = {s: torch.from_numpy(ds.hyd[s].astype(np.float32)).to(self.device) for s in ds.hyd}
        self.area_m2 = torch.from_numpy(m.area.astype(np.float32)).to(self.device)
        self.h_std = float(ds.stats["h_std"])
        self.mom_std = float(ds.stats["mom_std"])
        self.vin = {s: torch.from_numpy(np.cumsum(hy[:, 1].astype(np.float64) * self.mom_std).astype(np.float32)).to(self.device)
                    for s, hy in ds.hyd.items()}
        self.v_ref = float(v_ref if v_ref is not None else np.mean([float(v[-1]) for v in self.vin.values()]))
        self.in_dim = IN_DIM

    def make_input(self, states, runs, ts):
        """states (B, N, 3) normalised; runs / ts: run name and frame index per batch item. Returns (B, N, 14)."""
        b, n, _ = states.shape
        hyd = torch.stack([self.hyd[s][t] for s, t in zip(runs, ts)])                     # (B, 2)
        st = self.static.unsqueeze(0).expand(b, -1, -1)
        local = hyd.unsqueeze(1) * self.infl.view(1, -1, 1)                                 # inflow cells only
        glob = hyd[:, :1].unsqueeze(1).expand(-1, n, -1)                                    # inflow depth, broadcast
        x = torch.cat([states, st, local, glob], dim=-1)
        vp = (states[..., 0].clamp(min=0.0) * self.h_std * self.area_m2).sum(1)            # (B,) m^3
        vi = torch.stack([self.vin[s][t] for s, t in zip(runs, ts)])                        # (B,)
        ph = torch.tensor([t / 181.0 for t in ts], device=states.device, dtype=states.dtype)
        g = torch.stack([vi / self.v_ref, vp / self.v_ref, vp / (vi + 1e-3), ph], dim=-1)  # (B, 4)
        return torch.cat([x, g.unsqueeze(1).expand(-1, n, -1)], dim=-1)
