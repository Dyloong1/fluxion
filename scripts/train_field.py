"""Train the field-scale Fluxion models from the stage configurations.

    python scripts/train_field.py --chain dikebreach_mesh --data-dir <run files> --out <dir> --seed-index 0 [--device cuda] [--compiled]
    python scripts/train_field.py --config configs/guadalupe_stage_1.json --config configs/guadalupe_stage_2.json --data-dir ...

A chain runs its stage files in order (DikeBreach a -> b -> c, Guadalupe 1 -> 2); every stage after the first warm-starts from
the previous stage's weights of the same seed. A finished stage (its summary exists) is skipped and an interrupted one resumes
from its per-epoch resume file, so rerunning the same command continues a chain. Seeds 0, 1, 2 are the three released seeds.
Guadalupe needs the per-cell Manning table and the channel flag (--manning / --channel, or found next to the run files).
--compiled runs the transport substep through torch.compile (same expression; recommended on a GPU).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fluxion.field.data import guad_mesh_tables  # noqa: E402
from fluxion.field.train import load_stage_config, run_stage  # noqa: E402

CHAINS = {"dikebreach_mesh": ["dikebreach_mesh_stage_a", "dikebreach_mesh_stage_b", "dikebreach_mesh_stage_c"],
          "dikebreach_grid": ["dikebreach_grid_stage_a", "dikebreach_grid_stage_b", "dikebreach_grid_stage_c"],
          "guadalupe": ["guadalupe_stage_1", "guadalupe_stage_2"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", choices=sorted(CHAINS))
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--data-dir", required=True, help="folder of the run files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-index", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--manning", default=None, help="Guadalupe: manning_cell.npy")
    ap.add_argument("--channel", default=None, help="Guadalupe: channel flag (.npy, or mesh.npz with key 'channel')")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: 2 training runs, 1 VAL run, 14 frames, 1 epoch")
    a = ap.parse_args()
    paths = [ROOT / "configs" / f"{n}.json" for n in CHAINS[a.chain]] if a.chain else [Path(p) for p in a.config]
    assert paths, "give --chain or --config"
    cfgs = [load_stage_config(p) for p in paths]
    tables = None
    if any(c["model"]["manning"] == "cell" for c in cfgs):
        tables = guad_mesh_tables(a.data_dir, a.manning, a.channel)
    dev = torch.device(a.device)
    for c in cfgs:
        run_stage(c, a.data_dir, a.out, a.seed_index, dev, compiled=a.compiled, guad_tables=tables, log=lambda s: print(s, flush=True),
                  smoke=a.smoke)


if __name__ == "__main__":
    main()
