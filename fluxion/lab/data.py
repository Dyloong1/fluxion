"""Toce flume data: mesh, inflow hydrographs and per-run depth / momentum fields.

The Toce data are not distributed with this code; bring your own copy in the layout below. Every path is passed explicitly.

Mesh (``mesh_dir``)
    ``mesh3_N8826_TOCE.mesh``, the triangular finite-volume mesh in PIHM text format, read by
    ``fluxion.core.mesh_utils.load_mesh``: a header line ``n_cells n_nodes``, then one line per cell
    ``id n1 n2 n3 nb1 nb2 nb3`` (1-based node ids; neighbour cell ids, or the boundary markers -1 wall, -3 inflow, -4 outlet),
    then one line per node ``id x y zmin zmax`` (zmax is the bed elevation).

Inflow hydrographs (``inflow_dir``)
    One ``.ibc`` text file per run, ``<run>.ibc`` unless the split file maps the run to another file name. After one header
    line the file holds blocks ``h <tag> <n>`` / ``hu <tag> <n>`` followed by ``n`` lines ``t value`` (time in s; inflow depth in m,
    inflow unit discharge in m^2/s). Only the first ``h`` and ``hu`` blocks are used.

Fields (``data_dir``)
    One ``<run>.npz`` per run with
      ``fields``  float32 (T, N, 3): depth h (m), unit discharges hu, hv (m^2/s) on the N mesh cells;
      ``times``   float (T,): output time stamps (s). Frame 0 is the dry state at 0 s, frame 1 a copy at 0.01 s, frame j >= 2 is
                  at j - 1 s. The 1 s training intervals are taken from these stamps (an interval whose stamps are not 1 s apart
                  is never used as a training target, nor scored).
    Training runs have T = 182 (0..180 s). A rollout starts from the single frame ``T0`` = 17 (16 s) and runs ``STEPS`` = 163 steps
    of 1 s to frame 180.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import mesh_utils
from ..core.mesh_utils import read_ibc, static_node_features

T0, STEPS = 17, 163          # start frame index (16 s) and number of autoregressive 1 s steps
SNAP = 0.002                 # dry snap (m) applied to every scored prediction
WIN = 1.5                    # attention window size (m)
DRY = 1e-3                   # wet / dry threshold (m)
MESH_CELLS = 8826


def load_toce_mesh(mesh_dir, cells: int = MESH_CELLS):
    """Read ``<mesh_dir>/mesh3_N<cells>_TOCE.mesh`` (``mesh_dir`` may also be the file itself)."""
    p = Path(mesh_dir)
    if p.is_file():
        assert p.name == mesh_utils.mesh_path(cells).name, f"expected mesh3_N{cells}_TOCE.mesh, got {p.name}"
        p = p.parent
    return mesh_utils.load_mesh(cells, mesh_dir=p)


def load_splits(path):
    """Split file (JSON): run lists ``train`` / ``val`` / ``test`` / ``test_main22`` and optional ``inflow_files``
    {run: file name in the inflow directory}."""
    return json.loads(Path(path).read_text())


def nominal_times(n: int) -> np.ndarray:
    """Frame times of a run with n frames: 0 s, 0.01 s, then j - 1 s for frame j >= 2. The inflow is sampled on these times,
    never on the stored stamps (those are ground-truth metadata)."""
    return np.concatenate([[0.0, 0.01], np.arange(1, n - 1, dtype=float)])


def compute_norm_stats(fields_list) -> dict:
    """Wet-cell (h > 1 mm) mean / std of the depth and of both momentum channels over all frames of the given runs."""
    h_all, mom_all = [], []
    for f in fields_list:
        wet = f[:, :, 0] > DRY
        h_all.append(f[:, :, 0][wet])
        mom_all.append(f[:, :, 1:][wet])
    h = np.concatenate(h_all)
    mom = np.concatenate(mom_all, axis=0)
    return {"h_mean": float(h.mean()), "h_std": float(h.std() + 1e-8),
            "mom_mean": float(mom.mean()), "mom_std": float(mom.std() + 1e-8)}


def normalize(fields: np.ndarray, s: dict) -> np.ndarray:
    """Scale (h, hu, hv) by (h_std, mom_std, mom_std); no shift, so a dry cell stays exactly 0."""
    out = fields.copy()
    out[..., 0] = (out[..., 0] - 0.0) / s["h_std"]
    out[..., 1:] = out[..., 1:] / s["mom_std"]
    return out


class ToceRuns:
    """The normalised fields, inflow channels and time stamps of a list of runs.

    Attributes
      norm[run]    (T, N, 3) float32 normalised state
      hyd[run]     (T, 2) inflow depth / h_std and inflow unit discharge / mom_std at the frame times
      times[run]   (T,) stored time stamps
      samples      list of (run, t), t = 0 .. T - 2: training starts (windows over intervals that are not 1 s long are
                   filtered out per epoch, see ``broken_intervals``)
      static_norm  (N, 4) standardised static features: bed elevation, cell area, inflow flag, outlet flag
      stats        normalisation statistics (computed from these runs unless given)
    """

    def __init__(self, data_dir, inflow_dir, runs, mesh, stats: dict | None = None, inflow_files: dict | None = None):
        self.mesh = mesh
        self.runs = list(runs)
        self.data_dir = Path(data_dir)
        inflow_files = inflow_files or {}
        raw = {r: np.load(Path(data_dir) / f"{r}.npz") for r in self.runs}
        fields = {r: z["fields"] for r, z in raw.items()}
        for r, f in fields.items():
            assert f.ndim == 3 and f.shape[1:] == (mesh.n_cells, 3), f"{r}: fields shape {f.shape}"
        self.stats = stats or compute_norm_stats(list(fields.values()))
        self.norm, self.hyd, self.times, self.samples = {}, {}, {}, []
        for r in self.runs:
            self.norm[r] = normalize(fields[r], self.stats)
            self.times[r] = np.asarray(raw[r]["times"])
            ibc = read_ibc(Path(inflow_dir) / inflow_files.get(r, f"{r}.ibc"))
            t_run = nominal_times(self.times[r].shape[0])
            h_in = np.interp(t_run, *ibc["h"])
            hu_in = np.interp(t_run, *ibc["hu"])
            self.hyd[r] = np.stack([h_in / self.stats["h_std"], hu_in / self.stats["mom_std"]], axis=1)
            self.samples += [(r, t) for t in range(fields[r].shape[0] - 1)]
        del fields, raw
        st = static_node_features(mesh).copy()
        st[:, 0] = (st[:, 0] - st[:, 0].mean()) / (st[:, 0].std() + 1e-8)
        st[:, 1] = st[:, 1] / (st[:, 1].mean() + 1e-8)
        self.static_norm = st

    def n_frames(self, run) -> int:
        return self.norm[run].shape[0]

    def broken_intervals(self) -> dict:
        """Per run: bad[t] is True when frames t -> t+1 are not 1 s apart (never a training target)."""
        bad = {}
        for r in self.runs:
            tm = self.times[r]
            b = np.zeros(len(tm), dtype=bool)
            b[:-1] = np.abs(np.diff(tm) - 1.0) > 0.1
            bad[r] = b
        return bad

    def valid_frames(self, run, t0: int = T0, steps: int = STEPS) -> np.ndarray:
        """(steps + 1,) mask of the scored frames: frame t0 + j counts when it lies 1 s after the previous frame."""
        times = self.times[run][t0:t0 + steps + 1]
        ok = np.ones(len(times), dtype=bool)
        ok[1:] = np.abs(np.diff(times) - 1.0) <= 0.1
        return ok

    def ground_truth_depth(self, run, t0: int = T0, steps: int = STEPS) -> np.ndarray:
        """(steps + 1, N) stored depth in m of frames t0 .. t0 + steps (read from the run file)."""
        return np.load(self.data_dir / f"{run}.npz")["fields"][t0:t0 + steps + 1, :, 0]
