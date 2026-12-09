"""Run the final-report experiments under the proposal's seed protocol.

Phases (run in order; each writes JSON to experiments/final_results/):

  audit     Validation seeds 2100-2149: original ("legacy") vs fixed landing
            check, for the reference policies and the graph A* planner.
  validate  Validation seeds 2100-2149: Monte Carlo control settings grid
            (discretization x epsilon x training regime x episodes, 3 training
            replications). Writes selected_config.json using a rule fixed in
            advance: highest mean validation completion over all three tiers.
  heldout   Held-out seeds 2200-2249 at easy/medium/hard for every method.
  ood       OOD seeds 2250-2299, medium tier, standard vs moving_heavy layout.
  weighted  Weighted A* (w = 1, 1.5, 2, 3, 5): w chosen on validation, all run on held-out.
  goal_distance  UCS vs greedy vs A* vs weighted A* with the goal 2-10 units away.

Usage:
    python -m scripts.run_final_experiments            # all phases
    python -m scripts.run_final_experiments --phase heldout
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import time
import tracemalloc

import numpy as np

from platformer.agents import HeuristicPolicy, RandomPolicy
from platformer.course_agents import MonteCarloControlPolicy, UCBPolicy
from platformer.env import PlatformerEnv
from platformer.search import PlatformSearchPolicy
from platformer.sim_search import SIM_SEARCH_METHODS, SimulatorSearchPolicy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "final_results"

TRAIN_SEEDS = list(range(2000, 2100))
VALIDATION_SEEDS = list(range(2100, 2150))
HELDOUT_SEEDS = list(range(2200, 2250))
OOD_SEEDS = list(range(2250, 2300))
TIERS = ("easy", "medium", "hard")

GRAPH_METHODS = (
    "bfs", "dfs", "ucs", "greedy", "astar",
    "value_iteration", "policy_iteration", "hill_climbing", "simulated_annealing",
)
SIM_EXPANSION_LIMIT = 8_000
MC_REPLICATIONS_HELDOUT = 5

# Validation grid for Monte Carlo control.
MC_FEATURES = ("coarse", "edge_threat")
MC_EPSILONS = (0.05, 0.1, 0.2)
MC_REGIMES = ("same_tier", "easy_trained")
MC_CHECKPOINTS = (100, 200, 400, 800, 1200)
MC_VALIDATION_REPS = (0, 1, 2)


# --------------------------------------------------------------------------- #
# Episode runner
# --------------------------------------------------------------------------- #
def run_episode(env: PlatformerEnv, policy, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    plan_time = 0.0
    planning: dict = {}
    if hasattr(policy, "prepare"):
        started = time.perf_counter()
        result = policy.prepare(env)
        plan_time = time.perf_counter() - started
        if result is not None and hasattr(result, "expanded"):
            planning["expanded"] = int(result.expanded)
            if hasattr(result, "simulator_steps"):
                planning["simulator_steps"] = int(result.simulator_steps)
                planning["solved_in_planner"] = bool(result.solved)
                planning["expansions_to_solution"] = result.expansions_to_solution
            if hasattr(result, "path"):
                planning["route_length"] = len(result.path)
    total_return, steps, stalls, max_progress = 0.0, 0, 0, 0.0
    info: dict = {}
    while True:
        previous_x = env.x
        action = policy.act(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        if hasattr(policy, "observe"):
            policy.observe(reward)
        total_return += reward
        steps += 1
        stalls += abs(env.x - previous_x) < 0.01
        max_progress = max(max_progress, info["progress_fraction"])
        if terminated or truncated:
            break
    outcome = "completed" if info["completed"] else (info["death_reason"] or "timeout")
    return {
        "seed": seed,
        "difficulty": env.difficulty,
        "layout_variant": env.layout_variant,
        "completed": bool(info["completed"]),
        "outcome": outcome,
        "return": float(total_return),
        "max_progress": float(max_progress),
        "gem_fraction": info["gems_collected"] / max(info["gems_available"], 1),
        "steps": steps,
        "stall_fraction": stalls / steps,
        "plan_time_s": plan_time,
        **planning,
    }


def make_policy(method: str, seed: int):
    if method == "random":
        return RandomPolicy(seed)
    if method == "heuristic":
        return HeuristicPolicy()
    if method == "ucb":
        return UCBPolicy()  # fresh bandit for every episode (online, state-free)
    if method.startswith("graph_"):
        return PlatformSearchPolicy(method[len("graph_"):])
    if method.startswith("sim_wastar_"):  # e.g. sim_wastar_2.0 -> weighted A* with w = 2.0
        weight = float(method[len("sim_wastar_"):])
        return SimulatorSearchPolicy("astar", expansion_limit=SIM_EXPANSION_LIMIT, weight=weight)
    if method.startswith("sim_"):
        return SimulatorSearchPolicy(method[len("sim_"):], expansion_limit=SIM_EXPANSION_LIMIT)
    raise ValueError(method)


TRACKS = {
    "random": "baseline", "heuristic": "baseline", "ucb": "interaction",
    "monte_carlo": "interaction",
    **{f"graph_{m}": "planning_graph" for m in GRAPH_METHODS},
    **{f"sim_{m}": "planning_simulator" for m in SIM_SEARCH_METHODS},
}


def _method_job(args: tuple) -> list[dict]:
    method, difficulty, layout, seeds, legacy = args
    env = PlatformerEnv(difficulty=difficulty, layout_variant=layout, legacy_collision=legacy)
    rows = []
    for seed in seeds:
        row = run_episode(env, make_policy(method, seed), seed)
        row.update(method=method, track=TRACKS.get(method, "planning_simulator"), legacy_collision=legacy)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Monte Carlo helpers
# --------------------------------------------------------------------------- #
def evaluate_greedy(policy: MonteCarloControlPolicy, difficulty: str, seeds, layout="standard") -> list[dict]:
    env = PlatformerEnv(difficulty=difficulty, layout_variant=layout)
    return [run_episode(env, _Frozen(policy), seed) for seed in seeds]


class _Frozen:
    """Greedy, non-learning view of a trained MC policy (no prepare())."""

    def __init__(self, policy: MonteCarloControlPolicy) -> None:
        self.policy = policy

    def act(self, observation, *, deterministic: bool = True) -> int:
        return self.policy.act(observation, deterministic=True)


def train_mc(features: str, epsilon: float, train_tier: str, rep: int, checkpoints, on_checkpoint):
    policy = MonteCarloControlPolicy(
        episodes=max(checkpoints), epsilon=epsilon, seed=rep, features=features
    )
    train_env = PlatformerEnv(difficulty=train_tier, max_episode_steps=300)
    done = 0
    started = time.perf_counter()
    for checkpoint in checkpoints:
        seeds = [TRAIN_SEEDS[i % len(TRAIN_SEEDS)] for i in range(done, checkpoint)]
        policy.train(train_env, seeds)
        done = checkpoint
        on_checkpoint(policy, checkpoint, time.perf_counter() - started)
    return policy


def _mc_validation_job(args: tuple) -> list[dict]:
    features, epsilon, regime, train_tier, rep = args
    eval_tiers = TIERS if regime == "easy_trained" else (train_tier,)
    rows: list[dict] = []

    def record(policy, episodes, train_time):
        for tier in eval_tiers:
            episodes_rows = evaluate_greedy(policy, tier, VALIDATION_SEEDS)
            rows.append({
                "features": features, "epsilon": epsilon, "regime": regime,
                "train_tier": train_tier, "rep": rep, "episodes": episodes,
                "training_steps": policy.training_steps, "train_time_s": train_time,
                "visited_states": len(policy.values), "eval_tier": tier,
                "completion": float(np.mean([r["completed"] for r in episodes_rows])),
                "max_progress": float(np.mean([r["max_progress"] for r in episodes_rows])),
                "timeout_rate": float(np.mean([r["outcome"] == "timeout" for r in episodes_rows])),
            })

    train_mc(features, epsilon, train_tier, rep, MC_CHECKPOINTS, record)
    return rows


def _mc_heldout_job(args: tuple) -> list[dict]:
    config, regime, rep, eval_sets = args
    rows: list[dict] = []
    trained: dict[str, MonteCarloControlPolicy] = {}
    for tier, layout, seeds, phase in eval_sets:
        train_tier = "easy" if regime == "easy_trained" else tier
        if train_tier not in trained:
            tracemalloc.start()
            started = time.perf_counter()
            trained[train_tier] = train_mc(
                config["features"], config["epsilon"], train_tier, rep,
                (config["episodes"],), lambda *a: None,
            )
            train_time = time.perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            trained[train_tier]._train_time = train_time  # type: ignore[attr-defined]
            trained[train_tier]._peak_mem = peak  # type: ignore[attr-defined]
        policy = trained[train_tier]
        for row in evaluate_greedy(policy, tier, seeds, layout):
            row.update(
                method="monte_carlo" if regime == config["regime"] else f"monte_carlo_{regime}",
                track="interaction", regime=regime, rep=rep, train_tier=train_tier,
                training_steps=policy.training_steps, training_episodes=policy.training_episodes,
                train_time_s=policy._train_time, train_peak_mem_bytes=policy._peak_mem,  # type: ignore[attr-defined]
                visited_states=len(policy.values), phase=phase, legacy_collision=False,
            )
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #
def _parallel(func, jobs, workers):
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(func, jobs):
            rows.extend(result)
    return rows


def _write(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT / name}")


def phase_audit(workers: int) -> None:
    jobs = [
        (method, tier, "standard", VALIDATION_SEEDS, legacy)
        for method in ("random", "heuristic", "graph_astar")
        for tier in TIERS
        for legacy in (True, False)
    ]
    _write("audit_validation.json", _parallel(_method_job, jobs, workers))


def phase_validate(workers: int) -> None:
    jobs = []
    for features, epsilon, rep in itertools.product(MC_FEATURES, MC_EPSILONS, MC_VALIDATION_REPS):
        jobs.append((features, epsilon, "easy_trained", "easy", rep))
        for tier in TIERS:
            jobs.append((features, epsilon, "same_tier", tier, rep))
    rows = _parallel(_mc_validation_job, jobs, workers)
    _write("mc_validation.json", rows)

    # Pre-declared selection rule: mean validation completion over the three
    # tiers (averaged over replications); ties -> fewer training episodes.
    scores: dict[tuple, list[float]] = {}
    for row in rows:
        key = (row["features"], row["epsilon"], row["regime"], row["episodes"])
        scores.setdefault(key, []).append(row["completion"])
    ranked = sorted(scores.items(), key=lambda item: (-np.mean(item[1]), item[0][3]))
    (features, epsilon, regime, episodes), values = ranked[0]
    selected = {
        "features": features, "epsilon": epsilon, "regime": regime, "episodes": episodes,
        "validation_mean_completion": float(np.mean(values)),
        "selection_rule": "max mean validation completion over easy/medium/hard and 3 reps",
        "gamma": 0.99, "first_visit": True,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write("selected_config.json", selected)


def phase_heldout(workers: int) -> None:
    config = json.loads((OUT / "selected_config.json").read_text())
    methods = ["random", "heuristic", "ucb"] + [f"graph_{m}" for m in GRAPH_METHODS] + [
        f"sim_{m}" for m in SIM_SEARCH_METHODS
    ]
    jobs = [
        (method, tier, "standard", HELDOUT_SEEDS[i : i + 10], False)
        for method in methods
        for tier in TIERS
        for i in range(0, len(HELDOUT_SEEDS), 10)
    ]
    rows = _parallel(_method_job, jobs, workers)
    for row in rows:
        row["phase"] = "heldout"
    eval_sets = [(tier, "standard", HELDOUT_SEEDS, "heldout") for tier in TIERS]
    mc_jobs = [
        (config, regime, rep, eval_sets)
        for regime in MC_REGIMES
        for rep in range(MC_REPLICATIONS_HELDOUT)
    ]
    rows += _parallel(_mc_heldout_job, mc_jobs, workers)
    _write("heldout.json", rows)


def phase_ood(workers: int) -> None:
    config = json.loads((OUT / "selected_config.json").read_text())
    methods = ["random", "heuristic", "ucb", "graph_astar", "sim_astar", "sim_greedy"]
    jobs = [
        (method, "medium", layout, OOD_SEEDS[i : i + 10], False)
        for method in methods
        for layout in ("standard", "moving_heavy")
        for i in range(0, len(OOD_SEEDS), 10)
    ]
    rows = _parallel(_method_job, jobs, workers)
    for row in rows:
        row["phase"] = "ood"
    eval_sets = [("medium", layout, OOD_SEEDS, "ood") for layout in ("standard", "moving_heavy")]
    mc_jobs = [(config, config["regime"], rep, eval_sets) for rep in range(MC_REPLICATIONS_HELDOUT)]
    rows += _parallel(_mc_heldout_job, mc_jobs, workers)
    _write("ood.json", rows)


WASTAR_WEIGHTS = (1.0, 1.5, 2.0, 3.0, 5.0)


def phase_weighted(workers: int) -> None:
    """Weighted A*: choose w on validation seeds, then run every w on held-out seeds.

    w = 1.0 is ordinary A* and is kept as the reference.
    Selection rule (fixed in advance): highest mean validation completion over
    the three tiers among w > 1; ties -> shorter mean plan.
    """
    rows = []
    for phase, seeds in (("validation", VALIDATION_SEEDS), ("heldout", HELDOUT_SEEDS)):
        jobs = [
            (f"sim_wastar_{w}", tier, "standard", seeds[i : i + 10], False)
            for w in WASTAR_WEIGHTS
            for tier in TIERS
            for i in range(0, len(seeds), 10)
        ]
        for row in _parallel(_method_job, jobs, workers):
            row["phase"] = phase
            row["weight"] = float(row["method"][len("sim_wastar_"):])
            rows.append(row)
        if phase == "validation":
            scores = {}
            for w in WASTAR_WEIGHTS[1:]:
                val = [r for r in rows if r["weight"] == w]
                solved = [r["steps"] for r in val if r["completed"]]
                scores[w] = (np.mean([r["completed"] for r in val]), -np.mean(solved) if solved else 0)
            best = max(scores, key=lambda w: scores[w])
            _write("weighted_config.json", {
                "selected_weight": best,
                "validation_completion": float(scores[best][0]),
                "selection_rule": "max mean validation completion over 3 tiers among w > 1; ties -> shorter plans",
                "weights_tried": list(WASTAR_WEIGHTS),
                "expansion_limit": SIM_EXPANSION_LIMIT,
            })
    _write("weighted_astar.json", rows)


GOAL_DISTANCES = (2, 4, 6, 8, 10)
GOAL_DISTANCE_METHODS = (("ucs", 1.0), ("greedy", 1.0), ("astar", 1.0), ("astar", 1.5))


def _goal_distance_job(seed: int) -> list[dict]:
    from platformer.sim_search import simulator_search

    env = PlatformerEnv(difficulty="easy")
    rows = []
    for distance in GOAL_DISTANCES:
        for method, weight in GOAL_DISTANCE_METHODS:
            env.reset(seed=seed)
            env.goal_x = env.x + distance  # move the goal close to the start
            result = simulator_search(env, method, expansion_limit=50_000, weight=weight)
            rows.append({"seed": seed, "distance": distance, "method": method, "weight": weight,
                         "solved": result.solved, "expanded": result.expanded,
                         "plan_steps": result.plan_steps if result.solved else None})
    return rows


def phase_goal_distance(workers: int) -> None:
    """UCS cannot finish full levels, so compare all four searches on short goals.

    Easy held-out levels 2200-2219, goal moved 2-10 units from the start,
    50,000-expansion budget.
    """
    _write("goal_distance.json", _parallel(_goal_distance_job, HELDOUT_SEEDS[:20], workers))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("audit", "validate", "heldout", "ood", "weighted", "goal_distance", "all"), default="all")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    phases = ("audit", "validate", "heldout", "ood") if args.phase == "all" else (args.phase,)
    for phase in phases:
        started = time.perf_counter()
        globals()[f"phase_{phase}"](args.workers)
        print(f"{phase} finished in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
