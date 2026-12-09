"""Course search methods run directly in the deterministic simulator.

Unlike :mod:`platformer.search`, which plans over an abstract platform graph
and hands execution to a hand-written controller, these planners search over
*simulator states*. Each node is a full snapshot of the agent's dynamic state;
expanding a node means restoring the snapshot and calling ``env.step`` for each
macro-action. Hazards, enemies, moving platforms and the time limit are
therefore handled by the search itself, not by a controller.

Abstraction choices (documented because they affect the results):

* **Macro-actions.** Five "short" macros repeat one primitive action for two
  steps (no-op, left, right, glide, right+glide). Three "jump" macros press a
  jump action once and then keep the same horizontal input until the agent
  lands, dies or 15 steps pass. Macros have different durations, so
  breadth-first search (fewest decisions) and uniform-cost search (fewest
  environment steps) optimize different things.
* **Duplicate detection.** Two snapshots count as the same state when they
  agree on a discretized key of x (0.2 units), y (0.2), vx (1.0), vy (1.0),
  ground contact, glide availability and a 10-step time bucket. Coarser keys
  shrink the search but can merge states that differ in enemy or moving-
  platform phase (aliasing).
* **Cost and heuristic.** Path cost is environment steps (time). The A* and
  greedy heuristic is remaining horizontal distance divided by the maximum
  horizontal distance per step (5.0 units/s x 0.1 s), which never overestimates
  the remaining steps, so A* is optimal with respect to the macro set.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import time
from typing import Literal

import numpy as np

from platformer.env import PlatformerEnv


SimSearchMethod = Literal["bfs", "dfs", "ucs", "greedy", "astar"]
SIM_SEARCH_METHODS: tuple[SimSearchMethod, ...] = ("bfs", "dfs", "ucs", "greedy", "astar")

# (name, first primitive action, follow-up primitive action, mode)
# mode "repeat": apply the action twice; mode "jump": press once, hold the
# follow-up action until landing / death / 15 steps.
MACROS: tuple[tuple[str, int, int, str], ...] = (
    ("noop", 0, 0, "repeat"),
    ("left", 1, 1, "repeat"),
    ("right", 2, 2, "repeat"),
    ("glide", 6, 6, "repeat"),
    ("right_glide", 7, 7, "repeat"),
    ("jump", 3, 0, "jump"),
    ("jump_left", 4, 1, "jump"),
    ("jump_right", 5, 2, "jump"),
)
REPEAT_STEPS = 2
JUMP_MAX_STEPS = 15
MAX_SPEED_PER_STEP = 5.0 * 0.1


def snapshot(env: PlatformerEnv) -> tuple:
    """Capture every piece of dynamic state that ``env.step`` reads or writes."""
    return (
        env.x,
        env.y,
        env.vx,
        env.vy,
        env.on_ground,
        env.glide_available,
        env.elapsed_steps,
        env._level_time,
        env._episode_over,
        env._gems_collected,
        tuple(gem.collected for gem in env.gems),
    )


def restore(env: PlatformerEnv, state: tuple) -> None:
    (
        env.x,
        env.y,
        env.vx,
        env.vy,
        env.on_ground,
        env.glide_available,
        env.elapsed_steps,
        env._level_time,
        env._episode_over,
        env._gems_collected,
        collected,
    ) = state
    for gem, flag in zip(env.gems, collected):
        gem.collected = flag


@dataclass
class SimSearchResult:
    method: str
    solved: bool
    actions: list[int]
    macros: list[str]
    expanded: int
    generated: int
    simulator_steps: int
    plan_steps: int
    best_x: float
    expansions_to_solution: int | None
    wall_time: float


def _apply_macro(env: PlatformerEnv, macro: tuple[str, int, int, str]) -> tuple[list[int], dict | None, bool]:
    """Run one macro from the current env state. Returns (actions, last info, terminal)."""
    _, first, follow, mode = macro
    actions: list[int] = []
    info: dict | None = None
    limit = REPEAT_STEPS if mode == "repeat" else JUMP_MAX_STEPS
    for index in range(limit):
        action = first if index == 0 else follow
        _, _, terminated, truncated, info = env.step(action)
        actions.append(action)
        if terminated or truncated:
            return actions, info, True
        if mode == "jump" and index > 0 and env.on_ground:
            break
    return actions, info, False


def state_key(env: PlatformerEnv) -> tuple:
    return (
        int(round(env.x / 0.2)),
        int(round(env.y / 0.2)),
        int(round(env.vx / 1.0)),
        int(round(env.vy / 1.0)),
        env.on_ground,
        env.glide_available,
        env.elapsed_steps // 10,
    )


def simulator_search(
    env: PlatformerEnv,
    method: SimSearchMethod,
    *,
    expansion_limit: int = 8_000,
    weight: float = 1.0,
) -> SimSearchResult:
    """Search from the env's current state to level completion.

    ``weight`` only affects A*: priority = g + weight * h. weight = 1 is
    ordinary A*; weight > 1 is weighted A*, which trusts the heuristic more,
    usually expanding fewer nodes in exchange for plans that may be up to
    ``weight`` times longer than optimal.

    The env is restored to its starting snapshot before returning.
    """
    if method not in SIM_SEARCH_METHODS:
        raise ValueError(f"unknown simulator search method: {method}")
    if expansion_limit <= 0:
        raise ValueError("expansion_limit must be positive")
    if weight < 1.0:
        raise ValueError("weight must be at least 1")
    started = time.perf_counter()
    root = snapshot(env)
    goal_x = env.goal_x

    def heuristic(x: float) -> float:
        return max(0.0, goal_x - x) / MAX_SPEED_PER_STEP

    # Node storage: index -> (snapshot, parent index, macro index, actions, g, depth)
    nodes: list[tuple[tuple, int | None, int | None, list[int], int, int]] = [
        (root, None, None, [], 0, 0)
    ]
    counter = itertools.count()

    def priority(g: int, depth: int, x: float) -> float:
        if method == "bfs":
            return float(depth)
        if method == "ucs":
            return float(g)
        if method == "greedy":
            return heuristic(x)
        if method == "astar":
            return g + weight * heuristic(x)
        return 0.0

    frontier: list = []
    stack: list[int] = []
    if method == "dfs":
        stack.append(0)
    else:
        heapq.heappush(frontier, (priority(0, 0, env.x), next(counter), 0))
    closed: set[tuple] = set()
    best_g: dict[tuple, int] = {state_key(env): 0}
    expanded = generated = sim_steps = 0
    best_index, best_x = 0, env.x
    solution: int | None = None
    # UCS and A* must test for the goal when a node is *popped*, not when it
    # is generated; otherwise a cheaper goal path still in the frontier can be
    # missed and the returned plan is not the cheapest one.
    late_goal_test = method in ("ucs", "astar")
    goal_nodes: set[int] = set()

    while (frontier or stack) and expanded < expansion_limit:
        if method == "dfs":
            index = stack.pop()
        else:
            _, _, index = heapq.heappop(frontier)
        if index in goal_nodes:
            solution = index
            break
        state, _, _, _, g, depth = nodes[index]
        restore(env, state)
        key = state_key(env)
        if key in closed:
            continue
        closed.add(key)
        expanded += 1
        children: list[int] = []
        for macro_index, macro in enumerate(MACROS):
            restore(env, state)
            actions, info, terminal = _apply_macro(env, macro)
            sim_steps += len(actions)
            generated += 1
            child_g = g + len(actions)
            if terminal:
                if info is not None and info.get("completed"):
                    nodes.append((snapshot(env), index, macro_index, actions, child_g, depth + 1))
                    if late_goal_test:
                        goal_nodes.add(len(nodes) - 1)
                        heapq.heappush(
                            frontier,
                            (priority(child_g, depth + 1, env.x), next(counter), len(nodes) - 1),
                        )
                        continue
                    solution = len(nodes) - 1
                    break
                continue  # death or time limit: prune
            child_key = state_key(env)
            if child_key in closed or best_g.get(child_key, 1 << 30) <= child_g and method != "dfs":
                continue
            best_g[child_key] = child_g
            nodes.append((snapshot(env), index, macro_index, actions, child_g, depth + 1))
            child = len(nodes) - 1
            if env.x > best_x:
                best_index, best_x = child, env.x
            children.append(child)
            if method != "dfs":
                heapq.heappush(
                    frontier, (priority(child_g, depth + 1, env.x), next(counter), child)
                )
        if solution is not None:
            break
        if method == "dfs":
            # Push so that the "most forward" macro (jump_right, right...) is popped first.
            stack.extend(children)

    target = solution if solution is not None else best_index
    path_actions: list[list[int]] = []
    path_macros: list[str] = []
    cursor: int | None = target
    while cursor is not None and nodes[cursor][1] is not None:
        _, parent, macro_index, actions, _, _ = nodes[cursor]
        path_actions.append(actions)
        path_macros.append(MACROS[macro_index][0])  # type: ignore[index]
        cursor = parent
    path_actions.reverse()
    path_macros.reverse()
    flat = [action for chunk in path_actions for action in chunk]
    restore(env, root)
    return SimSearchResult(
        method=method,
        solved=solution is not None,
        actions=flat,
        macros=path_macros,
        expanded=expanded,
        generated=generated,
        simulator_steps=sim_steps,
        plan_steps=len(flat),
        best_x=float(best_x if solution is None else goal_x),
        expansions_to_solution=expanded if solution is not None else None,
        wall_time=time.perf_counter() - started,
    )


class SimulatorSearchPolicy:
    """Plan once at the start of an episode, then execute the plan open-loop.

    The environment is deterministic given the seed, so an open-loop plan that
    reached the goal inside the planner also reaches it when executed. If the
    budget runs out, the policy executes the path to the most forward state
    found and then idles (no-op) until the episode ends.
    """

    def __init__(
        self, method: SimSearchMethod, *, expansion_limit: int = 8_000, weight: float = 1.0
    ) -> None:
        if method not in SIM_SEARCH_METHODS:
            raise ValueError(f"unknown simulator search method: {method}")
        self.method = method
        self.expansion_limit = expansion_limit
        self.weight = weight
        self.result: SimSearchResult | None = None
        self._cursor = 0

    def prepare(self, env: PlatformerEnv) -> SimSearchResult:
        self.result = simulator_search(
            env, self.method, expansion_limit=self.expansion_limit, weight=self.weight
        )
        self._cursor = 0
        return self.result

    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> int:
        del observation, deterministic
        if self.result is None:
            raise RuntimeError("prepare(env) must be called before requesting an action")
        if self._cursor < len(self.result.actions):
            action = self.result.actions[self._cursor]
            self._cursor += 1
            return action
        return 0

    @property
    def visualization_metadata(self) -> dict[str, object]:
        if self.result is None:
            return {}
        return {
            "method": f"Simulator {self.method.upper()}",
            "solved_in_planner": self.result.solved,
            "expanded_nodes": self.result.expanded,
            "simulator_steps": self.result.simulator_steps,
            "macro_plan": self.result.macros,
        }
