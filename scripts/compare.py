"""Evaluate every trained run + the APF baseline, aggregate over seeds, write table and plots.

    python scripts/compare.py --runs runs --out results
"""
import argparse
import json
import re
import shutil
import sys
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas_free_csv  # noqa: E402  (tiny local csv reader)

from rlsilapf.config import Config  # noqa: E402
from rlsilapf.evaluate import apf_policy, eval_suite, evaluate, load_run, random_policy, rl_policy  # noqa: E402

ORDER = ["random", "apf", "apf_tuned", "ppo", "ppo_sil", "ppo_apf", "ppo_sil_apf", "ppo_apf_residual", "ppo_sil_apf_residual"]
LABEL = {"random": "Random policy", "apf": "APF only (default gains)", "apf_tuned": "APF only (tuned gains)", "ppo": "RL (PPO)", "ppo_sil": "RL+SIL", "ppo_apf": "RL+APF",
         "ppo_sil_apf": "RL+SIL+APF", "ppo_apf_residual": "RL+APF (residual)",
         "ppo_sil_apf_residual": "RL+SIL+APF (residual)"}
COLOR = {"random": "#bcbd22", "apf": "#7f7f7f", "apf_tuned": "#17becf", "ppo": "#1f77b4", "ppo_sil": "#2ca02c", "ppo_apf": "#ff7f0e",
         "ppo_sil_apf": "#d62728", "ppo_apf_residual": "#9467bd", "ppo_sil_apf_residual": "#8c564b"}
EP_KEYS = ["seed", "map_type", "success", "collision", "timeout", "path_length", "steps", "return"]
METRICS = ["success_rate", "collision_rate", "timeout_rate", "path_length", "time_s", "spl"]


def _eval_run(args):
    run_dir, n_random, n_trap = args
    import torch

    torch.set_num_threads(1)
    cfg, net = load_run(run_dir)
    res = evaluate(cfg, rl_policy(net), eval_suite(n_random, n_trap))
    res["episodes"] = [{k: e[k] for k in EP_KEYS} for e in res["episodes"]]
    return str(run_dir), res


def _eval_baseline(name, n_random, n_trap, apf_gains=None):
    cfg = Config()
    for k, v in (apf_gains or {}).items():  # tuned APF gains (from scripts/tune_apf.py)
        setattr(cfg.apf, k, v)
    pol = random_policy(0) if name == "random" else apf_policy
    res = evaluate(cfg, pol, eval_suite(n_random, n_trap), wrap=False)
    res["episodes"] = [{k: e[k] for k in EP_KEYS} for e in res["episodes"]]
    return res


def aggregate(results_by_method):
    agg = {}
    for method, runs in results_by_method.items():
        agg[method] = {}
        for split in ("all", "random", "trap"):
            agg[method][split] = {}
            for m in METRICS:
                vals = np.array([r[split][m] for r in runs], dtype=float)
                fin = vals[np.isfinite(vals)]
                # sample standard deviation over training seeds (ddof=1); 0 if fewer than 2 values
                agg[method][split][m] = (float(fin.mean()) if len(fin) else float("nan"),
                                         float(fin.std(ddof=1)) if len(fin) > 1 else 0.0,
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
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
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
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(methods), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def trailing_mean(y, w):
    """Trailing moving average that ignores NaNs (no edge artefacts)."""
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def plot_curves(run_dirs_by_method, path, smooth=5):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for m in ORDER:
        if m not in run_dirs_by_method:
            continue
        for ax, col, title in zip(axes, ["success_rate", "success_random", "success_trap"],
                                  ["Training success, all maps (last 200 eps)", "Training success, random maps",
                                   "Training success, trap maps"]):
            curves = []
            for rd in run_dirs_by_method[m]:
                d = pandas_free_csv.read(Path(rd) / "progress.csv")
                curves.append((d["global_step"], d[col]))
            n = min(len(c[0]) for c in curves)
            steps = curves[0][0][:n]
            ys = np.array([c[1][:n] for c in curves])
            ys = np.array([trailing_mean(y, smooth) for y in ys])
            with warnings.catch_warnings():  # early iterations may have no trap episodes yet (all-NaN)
                warnings.simplefilter("ignore", RuntimeWarning)
                mu, sd = np.nanmean(ys, 0), np.nanstd(ys, 0, ddof=1)
            ax.plot(steps, mu, color=COLOR[m], label=LABEL[m])
            ax.fill_between(steps, mu - sd, mu + sd, color=COLOR[m], alpha=0.15)
            ax.set_title(title)
            ax.set_xlabel("environment steps")
            ax.set_ylim(0, 1.0)
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-trap", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--apf-tuning", default="results/apf_tuning.json", help="output of scripts/tune_apf.py")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run_dirs = defaultdict(list)
    for d in sorted(Path(args.runs).iterdir()):
        mt = re.match(r"(.+)_s(\d+)$", d.name)
        if mt and (d / "model.pt").exists():
            run_dirs[mt.group(1)].append(d)
    jobs = [(d, args.n_random, args.n_trap) for ds in run_dirs.values() for d in ds]
    baselines = {"random": None, "apf": None}
    tuning_file = Path(args.apf_tuning)
    if tuning_file.exists():
        baselines["apf_tuned"] = json.loads(tuning_file.read_text())["selected"]
        print(f"APF (tuned) gains from {tuning_file.as_posix()}: {baselines['apf_tuned']}")
    with Pool(min(args.jobs, max(1, len(jobs)))) as pool:
        base_async = {b: pool.apply_async(_eval_baseline, (b, args.n_random, args.n_trap, gains))
                      for b, gains in baselines.items()}
        per_run = dict(pool.map(_eval_run, jobs))
        base_res = {b: a.get() for b, a in base_async.items()}

    # raw per-episode outcomes for auditing
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    with open(logs / "eval_episodes.csv", "w", newline="") as f:
        f.write("run," + ",".join(EP_KEYS) + "\n")
        for name, res in [*base_res.items(), *((Path(k).name, v) for k, v in per_run.items())]:
            for e in res["episodes"]:
                f.write(name + "," + ",".join(str(round(e[k], 4) if isinstance(e[k], float) else e[k])
                                              for k in EP_KEYS) + "\n")
            res.pop("episodes")

    # copy training logs (progress.csv, stdout, config, summary) next to the results
    for ds in run_dirs.values():
        for d in ds:
            dst = logs / "train" / d.name
            dst.mkdir(parents=True, exist_ok=True)
            for fn in ("progress.csv", "config.yaml", "train_summary.json"):
                if (d / fn).exists():
                    shutil.copy(d / fn, dst / fn)
            stdout = Path(args.runs) / "logs" / f"{d.name}.log"
            if stdout.exists():
                shutil.copy(stdout, dst / "stdout.log")

    by_method = {b: [r] for b, r in base_res.items()}
    for m, ds in run_dirs.items():
        by_method[m] = [per_run[str(d)] for d in ds]
    agg = aggregate(by_method)
    with open(out / "results.json", "w") as f:
        json.dump({"aggregate": agg, "per_run": {Path(k).name: v for k, v in per_run.items()},
                   "baselines": base_res, "suite": {"n_random": args.n_random, "n_trap": args.n_trap}}, f, indent=2)
    n_seeds = {m: len(v) for m, v in by_method.items()}
    md = (f"Evaluation suite: {args.n_random} random maps + {args.n_trap} trap maps = "
          f"{args.n_random + args.n_trap} episodes per policy, held-out map seeds (identical for every method, "
          f"disjoint from training seeds); deterministic policies (random baseline: uniform actions, RNG seed 0). "
          f"Mean ± sample std (ddof=1) over training seeds (column `seeds`; APF and random do not depend on "
          f"training and have a single entry). \"APF only (default gains)\" uses the gains the RL+APF variants were "
          f"trained with; \"APF only (tuned gains)\" uses gains selected by `scripts/tune_apf.py` on separate "
          f"tuning maps (seeds >= 3,000,000), see `results/apf_tuning.json`. Path length and time are over successful episodes only. "
          f"Raw per-episode outcomes: `results/logs/eval_episodes.csv`.\n\n")
    assert all(n >= 1 for n in n_seeds.values())
    for split, title in [("all", "All maps"), ("random", "Random maps"), ("trap", "Trap (U-shape local-minimum) maps")]:
        md += f"### {title}\n\n" + markdown_table(agg, split) + "\n"
    (out / "results.md").write_text(md, encoding="utf-8")
    print(md)
    plot_bars(agg, out / "comparison.png")
    plot_curves(run_dirs, out / "learning_curves.png")
    print(f"wrote {out}/results.md, results.json, comparison.png, learning_curves.png")


if __name__ == "__main__":
    main()
