"""Small hand-written mutation check for the test suite.

Each mutant is a single source edit that introduces a plausible bug. For every mutant
a temporary copy of the package + tests is made, the edit is applied, and pytest is run
(once with the current tests and, optionally, once with the tests of an older git
revision for comparison). A mutant is *killed* if pytest fails.

    python scripts/mutation_check.py --old-rev 43cff50 --workdir <tmp dir>
"""
import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DYN = "rlsilapf/envs/nav_env.py"

MUTANTS = [
    ("sil_return_ignores_gamma", "SIL buffer returns computed without discount", "rlsilapf/agents/sil.py",
     "run = rewards[t] + gamma * run", "run = rewards[t] + run"),
    ("eval_policy_stochastic", "rl_policy samples instead of using the mean by default", "rlsilapf/evaluate.py",
     "def rl_policy(net: ActorCritic, deterministic: bool = True)",
     "def rl_policy(net: ActorCritic, deterministic: bool = False)"),
    ("demo_steps_not_counted", "APF demo steps not counted in global_step", "rlsilapf/train.py",
     "global_step += demo_steps", "pass"),
    ("sil_priorities_not_updated", "SIL priorities never refreshed after an update", "rlsilapf/agents/ppo.py",
     "self.sil_buffer.update_priorities(idx, clipped.numpy())", "pass"),
    ("timeout_counts_as_success", "truncated episodes reported as success", DYN,
     "is_success=bool(reached and not collided)", "is_success=bool((reached or truncated) and not collided)"),
    ("success_despite_collision", "goal + collision in one step reported as success", DYN,
     "is_success=bool(reached and not collided)", "is_success=bool(reached)"),
    ("goal_checked_before_collision", "goal reward/termination takes precedence over collision", DYN,
     "        if collided:\n            reward -= c.collision_penalty\n            terminated = True\n"
     "        elif reached:\n            reward += c.success_reward\n            terminated = True",
     "        if reached:\n            reward += c.success_reward\n            terminated = True\n"
     "        elif collided:\n            reward -= c.collision_penalty\n            terminated = True"),
    ("random_min_dist_relaxed", "random maps accept start-goal distance >= 4 m instead of 6 m", DYN,
     "if np.linalg.norm(goal - start) >= c.min_start_goal_dist:", "if np.linalg.norm(goal - start) >= 4.0:"),
    ("trap_reachability_skipped", "trap maps returned without reachability check", DYN,
     "            if world.reachable(start, goal, c.robot_radius + 0.05):\n                return world, start, goal\n"
     "        raise RuntimeError(\"failed to generate a trap map\")",
     "            return world, start, goal\n        raise RuntimeError(\"failed to generate a trap map\")"),
    ("random_reachability_skipped", "random maps returned without reachability check", DYN,
     "            if world.reachable(start, goal, c.robot_radius + 0.05):\n                return world, start, goal\n"
     "        raise RuntimeError(\"failed to generate a solvable random map\")",
     "            return world, start, goal\n        raise RuntimeError(\"failed to generate a solvable random map\")"),
]


def prepare(work: Path, old_rev: str | None) -> None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for d in ("rlsilapf", "tests", "configs"):
        shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("__pycache__"))
    if old_rev:
        (work / "tests_old").mkdir()
        names = subprocess.run(["git", "ls-tree", "--name-only", old_rev, "tests/"], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.split()
        for n in names:
            content = subprocess.run(["git", "show", f"{old_rev}:{n}"], cwd=ROOT, check=True,
                                     capture_output=True).stdout
            (work / "tests_old" / Path(n).name).write_bytes(content)


def run_tests(work: Path, tests: str) -> bool:
    """Return True if the mutant is killed (pytest fails)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", tests],
                       cwd=work, capture_output=True, text=True)
    return r.returncode != 0


def check(args):
    i, (name, desc, path, old, new), base, old_rev = args
    work = base / f"m{i}"
    prepare(work, old_rev)
    f = work / path
    src = f.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"mutant {name}: pattern must occur exactly once"
    f.write_text(src.replace(old, new), encoding="utf-8")
    res = {"name": name, "desc": desc, "new": run_tests(work, "tests")}
    res["old"] = run_tests(work, "tests_old") if old_rev else None
    shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True, help="scratch directory for mutant copies")
    ap.add_argument("--old-rev", default=None, help="git revision whose tests are also run, for comparison")
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()
    base = Path(args.workdir)
    # sanity: the unmutated copy must pass with the current tests
    prepare(base / "clean", None)
    assert not run_tests(base / "clean", "tests"), "unmutated code fails the current tests"
    shutil.rmtree(base / "clean", ignore_errors=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(check, [(i, m, base, args.old_rev) for i, m in enumerate(MUTANTS)]))
    fmt = lambda k: "-" if k is None else ("KILLED" if k else "survived")  # noqa: E731
    print("unmutated code: all current tests pass")
    print(f"{'mutant':32s} {'old tests (' + (args.old_rev or '-') + ')':22s} {'current tests':14s}  description")
    for r in results:
        print(f"{r['name']:32s} {fmt(r['old']):22s} {fmt(r['new']):14s}  {r['desc']}")
    killed = sum(r["new"] for r in results)
    print(f"\ncurrent tests kill {killed}/{len(results)} mutants")
    if args.old_rev:
        print(f"old tests ({args.old_rev}) kill {sum(bool(r['old']) for r in results)}/{len(results)} mutants")


if __name__ == "__main__":
    main()
