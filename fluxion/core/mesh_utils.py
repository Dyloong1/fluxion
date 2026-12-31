"""Mesh loading and derived artifacts for the Toce PIHM meshes.

Provides: node/element arrays, cell centroids/areas/bed elevation, a static
bidirectional edge list from FV cell adjacency, boundary cell masks from the
neighbor markers (-1 wall, -3 inflow, -4 outlet), per-edge geometric features,
and cross-resolution barycentric interpolation operators.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np
from scipy.spatial import cKDTree

MESH_DIR = Path(os.environ.get("FLUXION_MESH_DIR", "data/toce/mesh"))  # Toce PIHM mesh files (not distributed)
WALL, INFLOW, OUTLET = -1, -3, -4


@dataclass
class ToceMesh:
    n_cells: int
    n_nodes: int
    node_xy: np.ndarray        # (n_nodes, 2)
    node_z: np.ndarray         # (n_nodes,)  bed elevation (zmax column)
    tris: np.ndarray           # (n_cells, 3) 0-based node indices
    neighbors: np.ndarray      # (n_cells, 3) 0-based cell index or boundary marker (<0 kept as-is)
    centroid: np.ndarray       # (n_cells, 2)
    z: np.ndarray              # (n_cells,)  centroid bed elevation
    area: np.ndarray           # (n_cells,)
    edge_index: np.ndarray     # (2, n_edges) directed both ways, cell graph
    edge_attr: np.ndarray      # (n_edges, 4) dx, dy, dist, dz (receiver - sender)
    is_inflow: np.ndarray      # (n_cells,) bool: cell has an inflow boundary edge
    is_outlet: np.ndarray      # (n_cells,) bool
    is_wall: np.ndarray        # (n_cells,) bool


def mesh_path(cells: int) -> Path:
    return MESH_DIR / f"mesh3_N{cells}_TOCE.mesh"


def load_mesh(cells: int, mesh_dir=None) -> ToceMesh:
    path = (Path(mesh_dir) / mesh_path(cells).name) if mesh_dir is not None else mesh_path(cells)
    lines = [l.split() for l in path.read_text().splitlines() if l.strip()]
    n_cells, n_nodes = int(lines[0][0]), int(lines[0][1])
    elem = np.array([r[:7] for r in lines[1:1 + n_cells]], dtype=np.int64)
    node = np.array([r[:5] for r in lines[1 + n_cells:1 + n_cells + n_nodes]], dtype=np.float64)
    assert np.array_equal(elem[:, 0], np.arange(1, n_cells + 1))
    assert np.array_equal(node[:, 0].astype(np.int64), np.arange(1, n_nodes + 1))

    tris = elem[:, 1:4] - 1
    nbrs = elem[:, 4:7].copy()
    nbrs[nbrs > 0] -= 1                      # to 0-based cell ids; markers (<=0) untouched
    node_xy = node[:, 1:3]
    node_z = node[:, 4]                      # zmax = bed elevation (zmin is datum 0)

    centroid = node_xy[tris].mean(axis=1)
    z = node_z[tris].mean(axis=1)
    p = node_xy[tris]
    area = 0.5 * np.abs(
        (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    )

    send, recv = [], []
    is_b = {WALL: np.zeros(n_cells, bool), INFLOW: np.zeros(n_cells, bool),
            OUTLET: np.zeros(n_cells, bool)}
    for i in range(n_cells):
        for nb in nbrs[i]:
            if nb >= 0:
                send.append(i); recv.append(int(nb))
            elif nb in is_b:
                is_b[nb][i] = True
    edge_index = np.array([send, recv], dtype=np.int64)
    d = centroid[edge_index[1]] - centroid[edge_index[0]]
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    dz = (z[edge_index[1]] - z[edge_index[0]])[:, None]
    edge_attr = np.concatenate([d, dist, dz], axis=1).astype(np.float32)

    return ToceMesh(n_cells, n_nodes, node_xy, node_z, tris, nbrs, centroid, z,
                    area, edge_index, edge_attr,
                    is_b[INFLOW], is_b[OUTLET], is_b[WALL])


def static_node_features(mesh: ToceMesh) -> np.ndarray:
    """(n_cells, 4): bed elevation z, cell area, inflow flag, outlet flag."""
    return np.stack([
        mesh.z, mesh.area,
        mesh.is_inflow.astype(np.float64), mesh.is_outlet.astype(np.float64),
    ], axis=1).astype(np.float32)


def barycentric_interp(src: ToceMesh, dst: ToceMesh):
    """Sparse operator mapping cell values on src mesh -> dst centroids.

    For each dst centroid, find the containing src triangle of the *node*
    triangulation and use barycentric weights on nodal values obtained by
    averaging incident-cell values; falls back to inverse-distance over the 3
    nearest src centroids for points outside. Returns a function f(values)->
    interpolated (works on (..., n_src) trailing-dim arrays via matmul).

    Simpler robust variant used here: inverse-distance weighting over k=3
    nearest src *centroids* (adequate baseline floor; exact barycentric can be
    swapped in later without touching callers).
    """
    tree = cKDTree(src.centroid)
    dist, idx = tree.query(dst.centroid, k=3)
    w = 1.0 / np.maximum(dist, 1e-12)
    w /= w.sum(axis=1, keepdims=True)

    def apply(values: np.ndarray) -> np.ndarray:
        # values: (n_src,) or (T, n_src) or (T, n_src, C)
        v = np.asarray(values)
        if v.ndim == 1:
            return (v[idx] * w).sum(axis=1)
        if v.ndim == 2:
            return np.einsum("tkj,kj->tk", v[:, idx], w)
        return np.einsum("tkjc,kj->tkc", v[:, idx], w)

    return apply


def conservative_restrict(fine: ToceMesh, coarse: ToceMesh):
    """Fine-cell state -> coarse-cell state, area-weighted (task-resolution IC -> 2432 base).

    Each fine cell is assigned to the coarse triangle containing its centroid (nearest
    coarse centroid if none does); a coarse value is the area-weighted mean of its fine
    cells. Coarse cells that receive no fine centroid take inverse-distance weights over
    the 3 nearest fine centroids. Returns apply(u) for u of shape (n_fine,) or
    (n_fine, C); with volume_channel set (default 0 = h), all channels are rescaled so the
    total volume sum(A_c h_c) equals sum(A_f h_f) exactly. Zero-preserving: an all-dry
    neighbourhood stays exactly 0.
    """
    from scipy import sparse

    tree = cKDTree(coarse.centroid)
    _, cand = tree.query(fine.centroid, k=min(12, coarse.n_cells))
    p = fine.centroid
    owner = cand[:, 0].copy()                       # fallback: nearest coarse centroid
    found = np.zeros(fine.n_cells, bool)
    for j in range(cand.shape[1]):
        tri = coarse.node_xy[coarse.tris[cand[:, j]]]        # (n_f, 3, 2)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        l1 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / det
        l2 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / det
        inside = (l1 >= -1e-12) & (l2 >= -1e-12) & (1 - l1 - l2 >= -1e-12) & ~found
        owner[inside] = cand[inside, j]
        found |= inside
    w = sparse.csr_matrix((fine.area, (owner, np.arange(fine.n_cells))),
                          shape=(coarse.n_cells, fine.n_cells))
    tot = np.asarray(w.sum(axis=1)).ravel()
    empty = np.where(tot == 0)[0]
    if len(empty):
        dist, idx = cKDTree(fine.centroid).query(coarse.centroid[empty], k=3)
        iw = 1.0 / np.maximum(dist, 1e-12)
        iw /= iw.sum(axis=1, keepdims=True)
        w = w + sparse.csr_matrix((iw.ravel(), (np.repeat(empty, 3), idx.ravel())),
                                  shape=w.shape)
        tot = np.asarray(w.sum(axis=1)).ravel()
    R = sparse.diags(1.0 / tot) @ w                 # rows sum to 1

    def apply(u: np.ndarray, volume_channel: int | None = 0) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        out = R @ u
        if volume_channel is not None:
            h_f = u if u.ndim == 1 else u[:, volume_channel]
            h_c = out if out.ndim == 1 else out[:, volume_channel]
            v_c = float(coarse.area @ h_c)
            if v_c > 0:
                out = out * (float(fine.area @ h_f) / v_c)
        return out

    apply.n_unowned = len(empty)
    apply.n_fallback = int((~found).sum())
    return apply


def read_ibc(path: str | Path):
    """Parse an .ibc file -> dict {var: (t, values)} for first h/hu/hv blocks."""
    out = {}
    lines = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    i = 1
    while i < len(lines):
        tok = lines[i]
        if tok[0] in ("h", "hu", "hv") and len(tok) == 3:
            n = int(tok[2])
            blk = np.array(lines[i + 1:i + 1 + n], dtype=np.float64)
            out.setdefault(tok[0], (blk[:, 0], blk[:, 1]))
            i += 1 + n
        else:
            i += 1
    return out


def face_geometry(mesh: "ToceMesh"):
    """Exact shared-face geometry for each directed cell-adjacency edge.

    Returns (normal, length): normal (E, 2) unit vector pointing from sender
    cell into receiver cell, length (E,) of the shared triangle edge [m].
    Built from the actual shared nodes of the two triangles (not the centroid
    chord approximation used in edge_attr).
    """
    tris = mesh.tris
    send, recv = mesh.edge_index
    normals = np.zeros((send.shape[0], 2))
    lengths = np.zeros(send.shape[0])
    tri_sets = [set(t) for t in tris]
    for e, (i, j) in enumerate(zip(send, recv)):
        shared = tri_sets[i] & tri_sets[j]
        assert len(shared) == 2, f"edge {e}: cells {i},{j} share {len(shared)} nodes"
        a, b = (mesh.node_xy[n] for n in shared)
        t = b - a
        L = np.linalg.norm(t)
        n = np.array([t[1], -t[0]]) / L          # perpendicular to the face
        d = mesh.centroid[j] - mesh.centroid[i]
        if np.dot(n, d) < 0:
            n = -n                                # orient sender -> receiver
        normals[e] = n
        lengths[e] = L
    return normals, lengths


RESOLUTIONS = (2432, 4485, 8826, 17402, 34822)


def parse_run_path(dat_path: Path):
    """Extract (config, scenario, cells, order) from a converted-layout .dat path."""
    parts = dat_path.parts
    m = re.match(r"(\d+)cells_(first|second)_order", "")
    cells = order = scenario = config = None
    for p in parts:
        m = re.match(r"^(\d+)cells_(first|second)_order$", p)
        if m:
            cells, order = int(m.group(1)), m.group(2)
        if p.startswith(("01_", "02_", "03_")):
            config = p
    parent = dat_path.parent.name
    if re.match(r"^\d+cells_", parent):        # config 01: scenario is grandparent
        scenario = dat_path.parent.parent.name
    else:
        scenario = parent
    return config, scenario, cells, order
