"""Grid search over APF gains on TUNING maps (seeds >= 3,000,000), disjoint from the evaluation suite.

    python scripts/tune_apf.py --out results

Selects the gains with the highest success rate on the tuning maps (ties: fewer collisions,
then shorter mean path) and writes ``results/apf_tuning.json``. ``compare.py`` then evaluates
"APF (tuned)" with these gains on the standard held-out evaluation suite.
"""
import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import _bootstrap  # noqa: F401

from rlsilapf.config import Config
from rlsilapf.evaluate import apf_policy, eval_suite, evaluate, tuning_suite

GRID = {"eta": [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5], "rho0": [0.25, 0.5, 0.75, 1.0], "k_omega": [2.5, 5.0]}


def _run(args):
    params, n_random, n_trap = args
    cfg = Config()
    for k, v in params.items():
        setattr(cfg.apf, k, v)
    res = evaluate(cfg, apf_policy, tuning_suite(n_random, n_trap), wrap=False)
    res.pop("episodes")
    return params, res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-trap", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    suite = tuning_suite(args.n_random, args.n_trap)
    eval_seeds = {s for s, _ in eval_suite(500, 500)}
    assert not ({s for s, _ in suite} & eval_seeds), "tuning maps must be disjoint from evaluation maps"

    combos = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    with Pool(args.jobs) as pool:
        results = pool.map(_run, [(c, args.n_random, args.n_trap) for c in combos])

    def key(item):
        _, r = item
        return (r["all"]["success_rate"], -r["all"]["collision_rate"], -r["all"]["path_length"])

    results.sort(key=key, reverse=True)
    print(f"APF gain sweep on {len(suite)} tuning maps ({args.n_random} random + {args.n_trap} trap, "
          f"seeds >= 3,000,000; disjoint from eval)\n")
    print(f"{'eta':>5s} {'rho0':>5s} {'k_w':>4s} | {'succ_all':>8s} {'succ_rand':>9s} {'succ_trap':>9s} "
          f"{'coll_all':>8s} {'path':>6s}")
    for p, r in results:
        print(f"{p['eta']:5.2f} {p['rho0']:5.2f} {p['k_omega']:4.1f} | {r['all']['success_rate']:8.3f} "
              f"{r['random']['success_rate']:9.3f} {r['trap']['success_rate']:9.3f} "
              f"{r['all']['collision_rate']:8.3f} {r['all']['path_length']:6.2f}")
    best = results[0][0]
    default = {k: getattr(Config().apf, k) for k in GRID}
    print(f"\nselected (best success on tuning maps): {best}; defaults: {default}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "apf_tuning.json", "w") as f:
        json.dump({"selected": best, "default": default, "grid": GRID,
                   "tuning_suite": {"n_random": args.n_random, "n_trap": args.n_trap, "seed_offset": 3_000_000},
                   "selection_rule": "max success_rate (all tuning maps), then min collision_rate, then min path",
                   "results": [{"params": p, **{k: r[k] for k in ("all", "random", "trap")}} for p, r in results]},
                  f, indent=2)


if __name__ == "__main__":
    main()
