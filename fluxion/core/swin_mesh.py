"""SwinMesh: Swin-style windowed attention on an unstructured mesh.

The Swin analogy, faithfully transplanted to a cell cloud:
  - windows  = spatial buckets of ~target_sz cells (precomputed from centroids)
  - shifted windows = same bucketing with origin offset by half a window
  - layers alternate regular/shifted window attention (cross-window mixing)
  - a hierarchical stage pools each window to a token, runs attention among
    window tokens (global context), and broadcasts back
Attention inside variable-size windows is done with segment-softmax over
precomputed intra-window pair lists (no padding needed).
"""
import numpy as np
import torch
import torch.nn as nn

from .mgn import mlp
from .registry import register_model


def build_windows(centroid: np.ndarray, win: float, shift: bool):
    origin = centroid.min(0) - (win / 2 if shift else 0.0)
    keys = np.floor((centroid - origin) / win).astype(np.int64)
    _, wid = np.unique(keys[:, 0] * 100000 + keys[:, 1], return_inverse=True)
    return wid  # (N,) window id per cell


def build_pairs(wid: np.ndarray):
    """All intra-window (i, j) pairs, plus the window id of each pair."""
    order = np.argsort(wid)
    sorted_w = wid[order]
    bounds = np.flatnonzero(np.diff(sorted_w)) + 1
    groups = np.split(order, bounds)
    qi, kj = [], []
    for g in groups:
        gg = np.array(np.meshgrid(g, g)).reshape(2, -1)
        qi.append(gg[0]); kj.append(gg[1])
    return (torch.from_numpy(np.concatenate(qi)),
            torch.from_numpy(np.concatenate(kj)))


def pair_geometry(mesh, qi, kj):
    """Per-pair geometric features: dx, dy, dist, dz(bed), fv_adjacent flag.

    This is the mesh-awareness the plain windowed attention lacks: relative
    position, bed-elevation difference (water shouldn't attend uphill freely)
    and true finite-volume adjacency (attention across levees/walls between
    non-adjacent cells can then be learned away).
    """
    qi_np, kj_np = qi.numpy(), kj.numpy()
    d = mesh.centroid[kj_np] - mesh.centroid[qi_np]
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    dz = (mesh.z[kj_np] - mesh.z[qi_np])[:, None]
    adj = set(zip(mesh.edge_index[0].tolist(), mesh.edge_index[1].tolist()))
    is_adj = np.array([(a, b) in adj for a, b in zip(qi_np, kj_np)],
                      dtype=np.float32)[:, None]
    g = np.concatenate([d, dist, dz, is_adj], axis=1).astype(np.float32)
    g[:, :4] /= (np.abs(g[:, :4]).std(0, keepdims=True) + 1e-8)
    return torch.from_numpy(g)


class WindowAttention(nn.Module):
    def __init__(self, hidden, heads=4, geo_dim=0):
        super().__init__()
        self.h, self.d = heads, hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.LayerNorm(hidden), mlp(hidden, hidden, hidden * 2))
        self.geo_bias = (nn.Sequential(nn.Linear(geo_dim, 32), nn.SiLU(),
                                       nn.Linear(32, heads))
                         if geo_dim else None)

    def forward(self, x, qi, kj, geo=None):
        # x: (B, N, H); qi/kj: (P,) intra-window pair indices; geo: (P, geo_dim)
        b, n, _ = x.shape
        z = self.norm(x)
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        q = q.view(b, n, self.h, self.d); k = k.view(b, n, self.h, self.d)
        v = v.view(b, n, self.h, self.d)
        score = (q[:, qi] * k[:, kj]).sum(-1) / self.d ** 0.5     # (B, P, h)
        if self.geo_bias is not None and geo is not None:
            score = score + self.geo_bias(geo).unsqueeze(0)       # (1, P, h)
        m = torch.full((b, n, self.h), -1e30, device=x.device, dtype=score.dtype)
        m = m.scatter_reduce(1, qi.view(1, -1, 1).expand(b, -1, self.h), score,
                             reduce="amax", include_self=True)
        ex = torch.exp(score - m.gather(1, qi.view(1, -1, 1).expand(b, -1, self.h)))
        den = torch.zeros(b, n, self.h, device=x.device, dtype=ex.dtype)
        den.index_add_(1, qi, ex)
        w = ex / den.gather(1, qi.view(1, -1, 1).expand(b, -1, self.h)).clamp_min(1e-30)
        out = torch.zeros(b, n, self.h, self.d, device=x.device, dtype=v.dtype)
        out.index_add_(1, qi, w.unsqueeze(-1) * v[:, kj])
        x = x + self.proj(out.reshape(b, n, -1))
        return x + self.ffn(x)


@register_model("swin_mesh")
class SwinMesh(nn.Module):
    """forward(x, meta) with meta prepared by prepare_meta(mesh, win).

    geo_aware=True adds per-pair geometric attention biases (dx, dy, dist,
    bed dz, fv-adjacency) — the mesh-awareness upgrade."""

    def __init__(self, in_dim=10, out_dim=3, hidden=96, local_layers=6,
                 heads=4, geo_aware=False, **_):
        super().__init__()
        self.geo_aware = geo_aware
        gd = 5 if geo_aware else 0
        self.enc = mlp(in_dim, hidden, hidden)
        self.layers = nn.ModuleList(WindowAttention(hidden, heads, geo_dim=gd)
                                    for _ in range(local_layers))
        self.win_tok_attn = WindowAttention(hidden, heads)
        self.pool_proj = nn.Linear(hidden, hidden)
        self.dec = mlp(hidden, out_dim, hidden)

    @staticmethod
    def prepare_meta(mesh, win=4.0, device="cpu", geo=False, tok_radius=None,
                     keep_cpu=False):
        """tok_radius (m): restrict the window-token attention to windows whose
        centroids lie within this radius (locality by construction; enables
        exact patch/tiled/full agreement up to halo truncation). keep_cpu:
        stash numpy copies under meta["_cpu"]."""
        c = mesh.centroid
        wid_r = build_windows(c, win, False)
        wid_s = build_windows(c, win, True)
        qi_r, kj_r = build_pairs(wid_r)
        qi_s, kj_s = build_pairs(wid_s)
        nw = int(wid_r.max()) + 1
        wc = np.zeros((nw, 2)); np.add.at(wc, wid_r, c)
        wc /= np.bincount(wid_r, minlength=nw)[:, None]
        if tok_radius is None:
            tq, tk = build_pairs(np.zeros(nw, dtype=np.int64))
        else:
            d = np.linalg.norm(wc[:, None, :] - wc[None, :, :], axis=-1)
            a, b = np.nonzero(d <= tok_radius)
            tq, tk = torch.from_numpy(a.astype(np.int64)), torch.from_numpy(b.astype(np.int64))
        meta = dict(qi_r=qi_r.to(device), kj_r=kj_r.to(device),
                    qi_s=qi_s.to(device), kj_s=kj_s.to(device),
                    wid=torch.from_numpy(wid_r).to(device), n_win=nw,
                    tq=tq.to(device), tk=tk.to(device),
                    counts=torch.from_numpy(
                        np.bincount(wid_r, minlength=nw).astype(np.float32)).to(device),
                    geo_r=None, geo_s=None)
        geo_r = geo_s = None
        if geo:
            geo_r = pair_geometry(mesh, qi_r, kj_r); geo_s = pair_geometry(mesh, qi_s, kj_s)
            meta["geo_r"] = geo_r.to(device); meta["geo_s"] = geo_s.to(device)
        if keep_cpu:
            meta["_cpu"] = dict(qi_r=qi_r.numpy(), kj_r=kj_r.numpy(), qi_s=qi_s.numpy(),
                                kj_s=kj_s.numpy(), wid_r=wid_r, wid_s=wid_s, wcent=wc,
                                tq=tq.numpy(), tk=tk.numpy(), tok_radius=tok_radius, win=win,
                                geo_r=None if geo_r is None else geo_r.numpy(),
                                geo_s=None if geo_s is None else geo_s.numpy())
        return meta

    def forward(self, x, meta):
        b = x.shape[0]
        h = self.enc(x)
        for i, layer in enumerate(self.layers):
            if i == len(self.layers) // 2:          # hierarchical global stage
                tok = torch.zeros(b, meta["n_win"], h.shape[-1], device=h.device,
                                  dtype=h.dtype)
                tok.index_add_(1, meta["wid"], h)
                tok = tok / meta["counts"].view(1, -1, 1)
                tok = self.win_tok_attn(tok, meta["tq"], meta["tk"])
                h = h + self.pool_proj(tok[:, meta["wid"]])
            if i % 2 == 0:
                qi, kj, geo = meta["qi_r"], meta["kj_r"], meta.get("geo_r")
            else:
                qi, kj, geo = meta["qi_s"], meta["kj_s"], meta.get("geo_s")
            h = layer(h, qi, kj, geo)
        return self.dec(h)
