"""Converter for DikeBreach-Grid: the dike-breach simulations on regular grids released with SWE-GNN (Bentivoglio et al., "Rapid
spatio-temporal flood modelling via hydraulics-based graph neural networks", HESS 2023; data on Zenodo, record 7764418, licence
CC BY 4.0).

Raw layout (the extracted `raw_datasets` folder): DEM/DEM_<seed>.txt (x y z per cell, row-major from the lower-left corner,
100 m squares), WD/, VX/, VY/ <seed>.txt (one row per 30 min output, one column per cell: depth m, velocity components m/s).
Seeds 1-80 and 500-519: 64 x 64, 48 h, breach in a corner cell; 10000-10020: 64 x 64, 48 h, breach at a random boundary cell;
15001-15010: 128 x 128, 120 h. The breach cell is the only wet cell at t = 0 and receives a constant 50 m^3/s.

Each seed becomes one run file (format: fluxion/field/data.py): every square is split into two triangles carrying the square's
state and bed level; boundary edges are walls, the breach square's boundary edges inflow edges (closed domain, no outlet); node bed
level = mean of the adjacent squares; the volume budget (volume growth = 50 m^3/s x time) is checked per run.

Velocity orientation: the published files are the simulation mirrored in the diagonal. The WD / VX / VY columns are ordered by
the simulation's (x, y) cell coordinates, column k = ix * n + iy, while the published DEM is the transposed simulation grid, so
column k holds the simulation cell (x = i, y = j) at the published coordinates (x = j, y = i). Depth and bed agree index by
index, but the velocity vector must be mirrored with the geometry: in the published (= mesh) coordinates the x component is the
VY file and the y component is the VX file. convert_run reads them that way (reading u = VX, v = VY exchanges hu and hv).

Usage: python -m fluxion.field.convert_swe_gnn <raw_datasets> <out_dir> [seeds ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..core.mesh_utils import INFLOW, WALL
from .convert_mswe_gnn import neighbors

DX, STEP_S, Q_BREACH = 100.0, 1800.0, 50.0


def convert_run(raw, seed):
    raw = Path(raw)
    dem = np.loadtxt(raw / "DEM" / f"DEM_{seed}.txt")
    n = int(round(np.sqrt(len(dem))))
    k = np.arange(n * n)
    assert np.allclose(dem[:, 0], (k % n + 0.5) * DX) and np.allclose(dem[:, 1], (k // n + 0.5) * DX), "row-major 100 m squares"
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    node_xy = np.stack([i.ravel() * DX, j.ravel() * DX], 1).astype(np.float64)
    nid = lambda a, b: b * (n + 1) + a
    ci, cj = k % n, k // n
    a, b, c, d = nid(ci, cj), nid(ci + 1, cj), nid(ci + 1, cj + 1), nid(ci, cj + 1)
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int64)    # counterclockwise
    owner = np.concatenate([k, k]).astype(np.int64)
    z_cell = dem[:, 2]
    acc, cnt = np.zeros(len(node_xy)), np.zeros(len(node_xy))
    for v in (a, b, c, d):
        np.add.at(acc, v, z_cell); np.add.at(cnt, v, 1)
    node_z = acc / cnt
    p = node_xy[tris]
    area = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    assert np.allclose(area, 0.5 * DX * DX)
    nb = neighbors(tris)
    h = np.loadtxt(raw / "WD" / f"WD_{seed}.txt")
    u, v = np.loadtxt(raw / "VY" / f"VY_{seed}.txt"), np.loadtxt(raw / "VX" / f"VX_{seed}.txt")   # mirrored geometry (docstring)
    assert h.shape == u.shape == v.shape and h.shape[1] == n * n
    wet0 = np.nonzero(h[0] > 0)[0]
    assert len(wet0) == 1, f"seed {seed}: expected one wet (breach) cell at t = 0, got {len(wet0)}"
    breach = int(wet0[0])
    for t in np.nonzero(owner == breach)[0]:
        nb[t][nb[t] == WALL] = INFLOW
    assert (nb == INFLOW).any(), f"seed {seed}: the breach cell {breach} is not on the boundary"
    times = np.arange(len(h)) * STEP_S
    vol = h.sum(1) * DX * DX
    gap = np.abs(vol - vol[0] - Q_BREACH * times).max() / (Q_BREACH * times[-1])
    assert gap < 0.01, f"seed {seed}: volume budget off by {gap:.3%}"
    state = np.stack([h, h * u, h * v], -1)[:, owner].astype(np.float32)               # (T, 2 n^2, 3)
    return dict(node_xy=node_xy, node_z=node_z, tris=tris, neighbors=nb, owner=owner, area=area, z=z_cell[owner],
                times=times, state=state, Q=np.full(len(h), Q_BREACH), breach_face=np.int64(breach), n_faces=np.int64(n * n)), gap


def main(raw, out, seeds=None):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in sorted(int(p.stem.split("_")[1]) for p in (raw / "WD").glob("WD_*.txt")):
        if seeds and seed not in seeds:
            continue
        r, gap = convert_run(raw, seed)
        np.savez_compressed(out / f"run_{seed:05d}.npz", **r)
        print(f"seed {seed}: {r['n_faces']} squares, {r['state'].shape[0]} frames, breach {int(r['breach_face'])}, "
              f"volume budget {gap:.2e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]] or None)
