"""Pack the DikeBreach TEST runs (converted run files) into a release data folder with a sha256 manifest.

    python scripts/pack_dikebreach_test.py --mesh-dir <converted DikeBreach-Mesh runs> --grid-dir <converted DikeBreach-Grid runs> \
        --out release_data/dikebreach

Output: <out>/dikebreach_mesh/run_XXX.npz (test), <out>/dikebreach_grid/run_XXXXX.npz (test, test_breach, test_big),
<out>/manifest.json (split lists, size and sha256 of every file, source and licence). The files are copied byte for byte. The Grid
runs must come from a conversion with the corrected velocity orientation (fluxion/field/convert_swe_gnn.py); the packer checks it
on every Grid run (the x momentum must follow the x pressure-gradient direction more often than the y one).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fluxion.field.data import run_file  # noqa: E402
from fluxion.field.splits import SPLITS, TEST_SPLITS  # noqa: E402

SOURCES = {
    "dikebreach_mesh": "Bentivoglio et al., Multi-scale hydraulic graph neural networks for flood modelling, NHESS 2025; "
                       "Zenodo record 13326595; CC BY 4.0. Converted with fluxion/field/convert_mswe_gnn.py.",
    "dikebreach_grid": "Bentivoglio et al., Rapid spatio-temporal flood modelling via hydraulics-based graph neural networks, "
                       "HESS 2023; Zenodo record 7764418; CC BY 4.0. Converted with fluxion/field/convert_swe_gnn.py.",
}


def orientation_ok(path):
    """Corrected orientation: the unit discharge correlates with minus the free-surface gradient along the same axis.
    The gradient is taken on the parent grid squares (the run's triangles come in two halves)."""
    d = np.load(path)
    st, z, own = d["state"].astype(np.float64), d["z"], d["owner"]
    n = int(round(np.sqrt(int(d["n_faces"]))))
    first = np.zeros(n * n, np.int64); first[own[::-1]] = np.arange(len(own))[::-1]
    eta = (st[:, first, 0] + z[first]).reshape(-1, n, n)              # (T, y, x): row-major from the lower-left corner
    hu, hv = st[:, first, 1].reshape(-1, n, n), st[:, first, 2].reshape(-1, n, n)
    gy, gx = np.gradient(eta, axis=(1, 2))
    wet = st[:, first, 0].reshape(-1, n, n) > 0.05
    same = np.nansum(-gx[wet] * hu[wet]) + np.nansum(-gy[wet] * hv[wet])
    swap = np.nansum(-gx[wet] * hv[wet]) + np.nansum(-gy[wet] * hu[wet])
    return bool(same > swap), float(same), float(swap)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-dir", required=True)
    ap.add_argument("--grid-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    man = {"format": "fluxion/field/data.py run files", "datasets": {}}
    for ds, src in (("dikebreach_mesh", a.mesh_dir), ("dikebreach_grid", a.grid_dir)):
        dst = out / ds; dst.mkdir(parents=True, exist_ok=True)
        files, total = {}, 0
        for sp in TEST_SPLITS[ds]:
            for rid in SPLITS[ds][sp]:
                p = run_file(src, ds, rid)
                if ds == "dikebreach_grid":
                    ok, s1, s2 = orientation_ok(p)
                    assert ok, f"{p}: velocity components look exchanged ({s1:.3g} vs {s2:.3g})"
                q = dst / p.name
                shutil.copyfile(p, q)
                files[p.name] = dict(split=sp, run=rid, bytes=q.stat().st_size, sha256=sha(q))
                total += q.stat().st_size
        man["datasets"][ds] = dict(source=SOURCES[ds], splits={sp: SPLITS[ds][sp] for sp in TEST_SPLITS[ds]}, files=files,
                                   n_files=len(files), total_bytes=total)
        print(f"{ds}: {len(files)} files, {total / 2 ** 20:.1f} MiB -> {dst}")
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
