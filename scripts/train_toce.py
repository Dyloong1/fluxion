"""Train Fluxion on the Toce flume from a JSON config (see fluxion/lab/train.py for the options).

  python scripts/train_toce.py --config configs/toce_stage1.json --data-dir D --inflow-dir I --mesh-dir M \
      --splits configs/toce_splits.json --out runs/ --seed 0
  python scripts/train_toce.py --config configs/toce_stage2_finetune32.json --data-dir D --inflow-dir I --mesh-dir M \
      --splits configs/toce_splits.json --out runs/ --seed 0 --init runs/toce_stage1_s0.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluxion.lab.train import main   # noqa: E402

if __name__ == "__main__":
    main()
