"""Evaluate every trained run + the APF baseline, aggregate over seeds, write table and plots.

    python scripts/compare.py --runs runs --out results
"""
import argparse
import json
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas_free_csv  # noqa: E402,F401  (tiny local csv reader, see below)

from rlsilapf.config import Config  # noqa: E402
from rlsilapf.evaluate import apf_policy, eval_suite, evaluate, load_run, rl_policy  # noqa: E402

ORDER = ["apf", "ppo", "ppo_sil", "ppo_apf", "ppo_sil_apf"]
LABEL = {"apf": "APF only", "ppo": "RL (PPO)", "ppo_sil": "RL+SIL", "ppo_apf": "RL+APF",
         "ppo_sil_apf": "RL+SIL+APF"}
COLOR = {"apf": "#7f7f7f", "ppo": "#1f77b4", "ppo_sil": "#2ca02c", "ppo_apf": "#ff7f0e", "ppo_sil_apf": "#d62728"}
METRICS = ["success_rate", "collision_rate", "timeout_rate", "path_length", "time_s", "spl"]


def _eval_run(args):
    run_dir, n_random, n_trap = args
    import torch

    torch.set_num_threads(1)
    cfg, net = load_run(run_dir)
    res = evaluate(cfg, rl_policy(net), eval_suite(n_random, n_trap))
    res.pop("episodes")
    return str(run_dir), res


def _eval_apf(n_random, n_trap):
    res = evaluate(Config(), apf_policy, eval_suite(n_random, n_trap), wrap=False)
    res.pop("episodes")
    return res


def aggregate(results_by_method):
    agg = {}
    for method, runs in results_by_method.items():
        agg[method] = {}
        for split in ("all", "random", "trap"):
            agg[method][split] = {}
            for m in METRICS:
                vals = np.array([r[split][m] for r in runs], dtype=float)
                agg[method][split][m] = (float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan"),
                                         float(np.nanstd(vals)) if np.isfinite(vals).any() else float("nan"),
                                         len(runs))
    return agg


def fmt(mu_sd, pct=False):
    mu, sd, n = mu_sd
    if not np.isfinite(mu):
        return "-"
    if pct:
        return f"{100 * mu:.1f}" + (f" ± {100 * sd:.1f}" if n > 1 else "")
    return f"{mu:.2f}" + (f" ± {sd:.2f}" if n > 1 else "")


def markdown_table(agg, split):
    head = "| Method | seeds | Success % | Collision % | Timeout % | Path length [m] | Time [s] | SPL |\n"
    head += "|---|---|---|---|---|---|---|---|\n"
    rows = []
    for m in ORDER:
        if m not in agg:
            continue
        a = agg[m][split]
        rows.append(f"| {LABEL[m]} | {a['success_rate'][2]} | {fmt(a['success_rate'], True)} | "
                    f"{fmt(a['collision_rate'], True)} | {fmt(a['timeout_rate'], True)} | "
                    f"{fmt(a['path_length'])} | {fmt(a['time_s'])} | {fmt(a['spl'])} |")
    return head + "\n".join(rows) + "\n"


def plot_bars(agg, path):
    methods = [m for m in ORDER if m in agg]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (metric, title) in zip(axes, [("success_rate", "Success rate"), ("collision_rate", "Collision rate"),
                                          ("timeout_rate", "Timeout rate")]):
        x = np.arange(3)
        w = 0.8 / len(methods)
        for k, m in enumerate(methods):
            mu = [agg[m][s][metric][0] for s in ("all", "random", "trap")]
            sd = [agg[m][s][metric][1] for s in ("all", "random", "trap")]
            ax.bar(x + (k - (len(methods) - 1) / 2) * w, mu, w, yerr=sd, capsize=2, color=COLOR[m], label=LABEL[m])
        ax.set_xticks(x, ["all maps", "random maps", "trap maps"])
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_curves(run_dirs_by_method, path, smooth=5):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for m in ORDER:
        if m not in run_dirs_by_method:
            continue
        for ax, col, title in zip(axes, ["success_rate", "success_random", "success_trap"],
                                  ["Training success (all maps)", "Training success (random maps)",
                                   "Training success (trap maps)"]):
            curves = []
            for rd in run_dirs_by_method[m]:
                d = pandas_free_csv.read(Path(rd) / "progress.csv")
                curves.append((d["global_step"], d[col]))
            n = min(len(c[0]) for c in curves)
            steps = curves[0][0][:n]
            ys = np.array([c[1][:n] for c in curves])
            ys = np.array([np.convolve(np.nan_to_num(y, nan=0.0), np.ones(smooth) / smooth, mode="same") for y in ys])
            mu, sd = ys.mean(0), ys.std(0)
            ax.plot(steps, mu, color=COLOR[m], label=LABEL[m])
            ax.fill_between(steps, mu - sd, mu + sd, color=COLOR[m], alpha=0.15)
            ax.set_title(title)
            ax.set_xlabel("environment steps")
            ax.set_ylim(0, 1.0)
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-trap", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run_dirs = defaultdict(list)
    for d in sorted(Path(args.runs).iterdir()):
        mt = re.match(r"(.+)_s(\d+)$", d.name)
        if mt and (d / "model.pt").exists():
            run_dirs[mt.group(1)].append(d)
    jobs = [(d, args.n_random, args.n_trap) for ds in run_dirs.values() for d in ds]
    with Pool(min(args.jobs, max(1, len(jobs)))) as pool:
        apf_async = pool.apply_async(_eval_apf, (args.n_random, args.n_trap))
        per_run = dict(pool.map(_eval_run, jobs))
        apf_res = apf_async.get()

    by_method = {"apf": [apf_res]}
    for m, ds in run_dirs.items():
        by_method[m] = [per_run[str(d)] for d in ds]
    agg = aggregate(by_method)
    with open(out / "results.json", "w") as f:
        json.dump({"aggregate": agg, "per_run": per_run, "apf": apf_res,
                   "suite": {"n_random": args.n_random, "n_trap": args.n_trap}}, f, indent=2)
    md = (f"Evaluation suite: {args.n_random} random maps + {args.n_trap} trap maps (fixed seeds), "
          f"deterministic policies; mean ± std over training seeds. Path length / time over successful episodes.\n\n")
    for split, title in [("all", "All maps"), ("random", "Random maps"), ("trap", "Trap (U-shape local-minimum) maps")]:
        md += f"### {title}\n\n" + markdown_table(agg, split) + "\n"
    (out / "results.md").write_text(md, encoding="utf-8")
    print(md)
    plot_bars(agg, out / "comparison.png")
    plot_curves(run_dirs, out / "learning_curves.png")
    print(f"wrote {out}/results.md, results.json, comparison.png, learning_curves.png")


if __name__ == "__main__":
    main()
