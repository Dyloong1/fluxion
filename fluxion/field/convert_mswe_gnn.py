"""Converter for DikeBreach-Mesh: the dike-breach simulations on unstructured meshes released with mSWE-GNN
(Bentivoglio et al., "Multi-scale hydraulic graph neural networks for flood modelling", NHESS 2025; data on Zenodo, record
13326595, licence CC BY 4.0).

Raw layout (the extracted `raw_datasets_mesh` folder): Simulations/output_<k>_map.nc (Delft3D-FM UGRID map files, hourly frames
0..96 h) and Hydrograph/Hydrograph_<k>.txt (time s, breach discharge m^3/s, hourly).
Each map file becomes one run file (format: fluxion/field/data.py):
  * polygons (quadrilaterals and triangles) are fan-split into triangles that carry the parent cell's state and bed level, so an
    area-weighted average maps back exactly; neighbours are recomputed on the triangles; boundary edges are walls, the boundary
    edges of the breach cell are inflow edges (the dike rings are closed: no outlet);
  * cell bed level = the flow-element bed level (mesh2d_flowelem_bl); state (h, hu, hv) from the water depth and the cell-centre
    velocity; Q(t) from the run's hydrograph.

Usage: python -m fluxion.field.convert_mswe_gnn <raw_datasets_mesh> <out_dir> [run ids ...]   (needs netCDF4)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from ..core.mesh_utils import INFLOW, WALL


def _split_polygons(face_nodes):
    tris, owner = [], []
    for i, f in enumerate(face_nodes):
        f = [int(v) for v in f if v >= 0]
        for k in range(1, len(f) - 1):                       # fan triangulation (the cells are convex)
            tris.append((f[0], f[k], f[k + 1])); owner.append(i)
    return np.array(tris, np.int64), np.array(owner, np.int64)


def neighbors(tris):
    """Cell across the edge opposite node k (edge k joins nodes (1, 2), (2, 0), (0, 1)); WALL where there is none."""
    pairs = [(1, 2), (2, 0), (0, 1)]
    first, nb = {}, np.full(tris.shape, WALL, np.int64)
    for i, t in enumerate(tris):
        for k, (a, b) in enumerate(pairs):
            key = (min(t[a], t[b]), max(t[a], t[b]))
            if key in first:
                j, kj = first.pop(key); nb[i, k] = j; nb[j, kj] = i
            else:
                first[key] = (i, k)
    return nb


def convert_run(nc_path, hydro_path):
    import netCDF4
    d = netCDF4.Dataset(nc_path)
    fn = np.ma.filled(d["mesh2d_face_nodes"][:], -1).astype(np.int64)
    start = int(getattr(d["mesh2d_face_nodes"], "start_index", 0))
    fn = np.where(fn >= 0, fn - start, -1)
    node_xy = np.stack([np.ma.filled(d["mesh2d_node_x"][:]), np.ma.filled(d["mesh2d_node_y"][:])], 1).astype(np.float64)
    node_z = np.ma.filled(d["mesh2d_node_z"][:], np.nan).astype(np.float64)
    tris, owner = _split_polygons(fn)
    p = node_xy[tris]
    signed = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    assert (signed > 0).all(), "faces are expected counterclockwise"
    nb = neighbors(tris)
    h = np.asarray(d["mesh2d_waterdepth"][:], np.float64)
    u, v = np.asarray(d["mesh2d_ucx"][:], np.float64), np.asarray(d["mesh2d_ucy"][:], np.float64)
    wet0 = np.nonzero(h[0] > 0)[0]
    assert len(wet0) == 1, f"expected one wet (breach) cell at t = 0, got {len(wet0)}"
    breach = wet0[0]
    for i in np.nonzero(owner == breach)[0]:
        nb[i][nb[i] == WALL] = INFLOW
    assert (nb == INFLOW).any(), "the breach cell has no boundary edge"
    state = np.stack([h, h * u, h * v], -1)[:, owner].astype(np.float32)          # (T, n_tris, 3)
    q = np.loadtxt(hydro_path)
    t = np.asarray(d["time"][:], np.float64)
    assert np.allclose(q[:, 0], t), "hydrograph and map output share the hourly time axis"
    return dict(node_xy=node_xy, node_z=node_z, tris=tris, neighbors=nb, owner=owner, area=signed,
                z=np.asarray(d["mesh2d_flowelem_bl"][:], np.float64)[owner], times=t, state=state,
                Q=q[:, 1].astype(np.float64), breach_face=np.int64(breach), n_faces=np.int64(len(fn)))


def main(raw, out, ids=None):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for nc in sorted((raw / "Simulations").glob("output_*_map.nc"), key=lambda p: int(re.findall(r"_(\d+)_map", p.name)[0])):
        k = re.findall(r"_(\d+)_map", nc.name)[0]
        if ids and int(k) not in ids:
            continue
        r = convert_run(nc, raw / "Hydrograph" / f"Hydrograph_{k}.txt")
        np.savez_compressed(out / f"run_{int(k):03d}.npz", **r)
        print(f"run {k}: {r['n_faces']} cells -> {len(r['tris'])} triangles, {r['state'].shape[0]} frames, "
              f"Q peak {r['Q'].max():.0f} m3/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]] or None)
