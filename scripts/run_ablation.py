"""Launch all RL ablations x seeds as parallel processes (one CPU thread each).

    python scripts/run_ablation.py --seeds 0 1 2 --jobs 12
    python scripts/run_ablation.py --configs ppo ppo_sil --seeds 0 --set total_steps=200000
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["ppo", "ppo_sil", "ppo_apf", "ppo_sil_apf", "ppo_apf_residual", "ppo_sil_apf_residual"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=DEFAULT)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    queue = [(c, s) for s in args.seeds for c in args.configs]
    running = []
    log_dir = ROOT / args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            c, s = queue.pop(0)
            cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / f"{c}.yaml"),
                   "--seed", str(s), "--set", f"out_dir={args.out_dir}", *args.set]
            log = open(log_dir / f"{c}_s{s}.log", "w")
            running.append((c, s, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
            print(f"started {c} seed {s}", flush=True)
        for item in list(running):
            c, s, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"finished {c} seed {s} (rc={p.returncode}) after {time.time() - t0:.0f}s", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
