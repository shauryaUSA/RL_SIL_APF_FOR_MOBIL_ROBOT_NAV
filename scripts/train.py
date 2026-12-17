"""Train one agent.

    python scripts/train.py --config configs/ppo_sil_apf.yaml --seed 0
    python scripts/train.py --config configs/ppo.yaml --set total_steps=200000 ppo.lr=1e-4
"""
import argparse

import _bootstrap  # noqa: F401

from rlsilapf.config import load_config
from rlsilapf.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args()
    overrides = list(args.set) + ([f"seed={args.seed}"] if args.seed is not None else [])
    cfg = load_config(args.config, overrides)
    run_dir = train(cfg, args.run_dir)
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
