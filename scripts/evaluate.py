"""Evaluate a trained run (or the pure APF baseline) on the fixed evaluation suite.

    python scripts/evaluate.py --run runs/ppo_sil_apf_s0
    python scripts/evaluate.py --apf
"""
import argparse
import json

import _bootstrap  # noqa: F401

from rlsilapf.config import Config
from rlsilapf.evaluate import apf_policy, eval_suite, evaluate, load_run, rl_policy


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--apf", action="store_true")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-trap", type=int, default=50)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--out", default=None, help="optional json output path")
    args = ap.parse_args()
    suite = eval_suite(args.n_random, args.n_trap)
    if args.apf:
        res = evaluate(Config(), apf_policy, suite, wrap=False)
    else:
        cfg, net = load_run(args.run)
        res = evaluate(cfg, rl_policy(net, not args.stochastic), suite)
    res.pop("episodes")
    print(f"{'maps':8s} {'n':>4s} {'success':>8s} {'collision':>9s} {'timeout':>8s} {'path[m]':>8s} "
          f"{'time[s]':>8s} {'SPL':>6s}")
    for k, m in res.items():
        print(f"{k:8s} {m['n']:4d} {m['success_rate']:8.2f} {m['collision_rate']:9.2f} {m['timeout_rate']:8.2f} "
              f"{m['path_length']:8.2f} {m['time_s']:8.2f} {m['spl']:6.3f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
