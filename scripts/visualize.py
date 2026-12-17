"""Plot trajectories of every method on the same maps, the APF field on a trap map, and optional GIFs.

    python scripts/visualize.py --runs runs --out results
    python scripts/visualize.py --runs runs --gif ppo_sil_apf --gif-map trap --gif-seed 1000500
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rlsilapf.apf import APF  # noqa: E402
from rlsilapf.config import Config  # noqa: E402
from rlsilapf.envs.nav_env import NavEnv, make_env  # noqa: E402
from rlsilapf.evaluate import EVAL_SEED_OFFSET, apf_policy, load_run, rl_policy, run_episode  # noqa: E402
from rlsilapf.viz import apf_field, draw_episode  # noqa: E402

ORDER = ["apf", "ppo", "ppo_sil", "ppo_apf", "ppo_sil_apf"]
LABEL = {"apf": "APF (default gains)", "ppo": "RL (PPO)", "ppo_sil": "RL+SIL", "ppo_apf": "RL+APF",
         "ppo_sil_apf": "RL+SIL+APF"}
OUTCOME = {(True, False): "success", (False, True): "collision", (False, False): "timeout"}


def policies(runs_dir: Path, seed: int):
    out = {"apf": (Config(), apf_policy, False)}
    for m in ORDER[1:]:
        d = runs_dir / f"{m}_s{seed}"
        if (d / "model.pt").exists():
            cfg, net = load_run(d)
            out[m] = (cfg, rl_policy(net), True)
    return out


def trajectory_grid(pols, maps, path):
    fig, axes = plt.subplots(len(maps), len(pols), figsize=(2.6 * len(pols), 2.6 * len(maps)), squeeze=False)
    for i, (seed, mode) in enumerate(maps):
        for j, (m, (cfg, pol, wrap)) in enumerate(pols.items()):
            env = make_env(cfg) if wrap else NavEnv(cfg.env, cfg.apf)
            ep = run_episode(env, pol, seed, mode)
            base = env.unwrapped
            ax = axes[i, j]
            draw_episode(ax, base.world, base.start, base.goal, ep["trajectory"], base.cfg.robot_radius,
                         color={"success": "tab:green", "collision": "tab:red", "timeout": "tab:purple"}[
                             OUTCOME[(ep["success"], ep["collision"])]])
            ax.set_title(f"{LABEL[m]}: {OUTCOME[(ep['success'], ep['collision'])]}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{mode} #{seed - EVAL_SEED_OFFSET}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def apf_local_minimum_figure(seed, path):
    env = NavEnv(Config().env)
    ep = run_episode(env, apf_policy, seed, "trap")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    apf_field(ax, env.world, env.goal, APF(), env.cfg.robot_radius)
    draw_episode(ax, env.world, env.start, env.goal, ep["trajectory"], env.cfg.robot_radius, color="tab:purple")
    ax.set_title("APF on a trap map: stuck in a local minimum", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def gif(cfg, pol, wrap, seed, mode, path, every=3, size=240):
    from PIL import Image

    env = make_env(cfg, render_mode="rgb_array") if wrap else NavEnv(cfg.env, cfg.apf, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed, options={"map_mode": mode})
    frames = [env.render()]
    t = 0
    while True:
        obs, _, term, trunc, _ = env.step(pol(obs, env))
        t += 1
        if t % every == 0 or term or trunc:
            frames.append(env.render())
        if term or trunc:
            break
    env.close()
    imgs = [Image.fromarray(f).resize((size, size)).convert("P", palette=Image.ADAPTIVE, colors=32) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the runs to visualise")
    ap.add_argument("--maps", nargs="*", default=["random:3", "random:7", "trap:0", "trap:4"],
                    help="mode:index into the evaluation suite")
    ap.add_argument("--gif", default=None, help="method to render as GIF (e.g. ppo_sil_apf or apf)")
    ap.add_argument("--gif-map", default="trap:0")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pols = policies(Path(args.runs), args.seed)

    def parse(s):
        mode, idx = s.split(":")
        return EVAL_SEED_OFFSET + (500 if mode == "trap" else 0) + int(idx), mode

    maps = [parse(s) for s in args.maps]
    trajectory_grid(pols, maps, out / "trajectories.png")
    trap_seed = next((s for s, m in maps if m == "trap"), EVAL_SEED_OFFSET + 500)
    apf_local_minimum_figure(trap_seed, out / "apf_local_minimum.png")
    print(f"wrote {out}/trajectories.png and apf_local_minimum.png")
    if args.gif:
        seed, mode = parse(args.gif_map)
        cfg, pol, wrap = pols[args.gif]
        gif(cfg, pol, wrap, seed, mode, out / f"rollout_{args.gif}_{mode}.gif")
        print(f"wrote {out}/rollout_{args.gif}_{mode}.gif")


if __name__ == "__main__":
    main()
