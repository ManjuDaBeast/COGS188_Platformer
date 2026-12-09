import unittest
import tempfile
from pathlib import Path

import numpy as np

from platformer.agents import RandomPolicy
from platformer.course_agents import MonteCarloControlPolicy, UCBPolicy
from platformer.env import DIFFICULTY_CONFIGS, PlatformerEnv
from platformer.evaluation import evaluate_policy, generalization_gap, steps_to_threshold
from platformer.search import PlatformSearchPolicy, search_platform_graph
from platformer.visualize import create_episode_visualization


class PlatformerEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_and_transitions_are_reproducible(self) -> None:
        first = PlatformerEnv()
        second = PlatformerEnv()
        first_obs, _ = first.reset(seed=73)
        second_obs, _ = second.reset(seed=73)
        np.testing.assert_array_equal(first_obs, second_obs)
        self.assertEqual(first.platforms, second.platforms)
        for action in (2, 2, 5, 2, 7):
            first_result = first.step(action)
            second_result = second.step(action)
            np.testing.assert_array_equal(first_result[0], second_result[0])
            self.assertEqual(first_result[1:], second_result[1:])

    def test_unseeded_reset_advances_level_rng(self) -> None:
        env = PlatformerEnv()
        env.reset(seed=73)
        first_level = list(env.platforms)
        env.reset()
        self.assertNotEqual(first_level, env.platforms)

    def test_difficulty_levels_are_paired_and_progressively_structured(self) -> None:
        profiles = {difficulty: [] for difficulty in DIFFICULTY_CONFIGS}
        for difficulty in DIFFICULTY_CONFIGS:
            for seed in range(100):
                env = PlatformerEnv(difficulty=difficulty)
                _, info = env.reset(seed=seed)
                profiles[difficulty].append(info["level_profile"])
                self.assertEqual(info["difficulty"], difficulty)

            first = PlatformerEnv(difficulty=difficulty)
            second = PlatformerEnv(difficulty=difficulty)
            _, first_info = first.reset(seed=123)
            _, second_info = second.reset(seed=123)
            self.assertEqual(first_info["level_profile"], second_info["level_profile"])
            self.assertEqual(first.platforms, second.platforms)

        mean_gaps = {
            difficulty: np.mean([profile["mean_gap"] for profile in rows])
            for difficulty, rows in profiles.items()
        }
        mean_widths = {
            difficulty: np.mean([profile["mean_platform_width"] for profile in rows])
            for difficulty, rows in profiles.items()
        }
        self.assertLess(mean_gaps["easy"], mean_gaps["medium"])
        self.assertLess(mean_gaps["medium"], mean_gaps["hard"])
        self.assertGreater(mean_widths["easy"], mean_widths["medium"])
        self.assertGreater(mean_widths["medium"], mean_widths["hard"])
        env = PlatformerEnv(difficulty="easy")
        _, info = env.reset(seed=123, options={"difficulty": "hard"})
        self.assertEqual(info["difficulty"], "hard")
        self.assertEqual(info["level_profile"]["difficulty"], "hard")

    def test_moving_heavy_layout_is_a_distinct_repeatable_holdout(self) -> None:
        standard = PlatformerEnv(difficulty="medium", layout_variant="standard")
        moving_heavy = PlatformerEnv(
            difficulty="medium", layout_variant="moving_heavy"
        )
        _, standard_info = standard.reset(seed=81)
        _, moving_info = moving_heavy.reset(seed=81)
        self.assertEqual(moving_info["layout_variant"], "moving_heavy")
        self.assertGreater(
            moving_info["level_profile"]["moving_platforms"],
            standard_info["level_profile"]["moving_platforms"],
        )
        self.assertGreater(
            moving_info["level_profile"]["mean_moving_amplitude"],
            standard_info["level_profile"]["mean_moving_amplitude"],
        )
        for field in ("mean_gap", "max_gap", "mean_platform_width", "hazards", "enemies"):
            self.assertEqual(
                standard_info["level_profile"][field],
                moving_info["level_profile"][field],
            )
        second = PlatformerEnv(difficulty="medium", layout_variant="moving_heavy")
        _, second_info = second.reset(seed=81)
        self.assertEqual(moving_info["level_profile"], second_info["level_profile"])

    def test_obstacle_switches_and_death_reason_are_reported(self) -> None:
        env = PlatformerEnv(
            difficulty="hard", hazards_enabled=False, enemies_enabled=False
        )
        env.reset(seed=44)
        self.assertEqual(env.hazards, [])
        self.assertEqual(env.enemies, [])
        _, _, _, _, info = env.step(0)
        self.assertIn(info["death_reason"], (None, "fall", "hazard", "enemy"))

    def test_fall_death_has_specific_diagnostic_reason(self) -> None:
        env = PlatformerEnv()
        env.reset(seed=44)
        env.y = -8.1
        _, _, terminated, _, info = env.step(0)
        self.assertTrue(terminated)
        self.assertTrue(info["died"])
        self.assertEqual(info["death_reason"], "fall")

    def test_standing_still_on_any_platform_does_not_fall_through(self) -> None:
        # Regression: an exact float comparison let the player fall through
        # ~20% of static platforms and through rising moving platforms.
        for difficulty in ("easy", "hard"):
            env = PlatformerEnv(difficulty=difficulty, hazards_enabled=False, enemies_enabled=False)
            for seed in range(2000, 2020):
                env.reset(seed=seed)
                for platform in env.platforms:
                    env.reset(seed=seed)
                    env.x = (platform.left + platform.right) / 2.0
                    env.y = platform.height_at(0.0) + 0.5
                    env.vx = env.vy = 0.0
                    env.on_ground = True
                    for _ in range(40):
                        _, _, terminated, _, info = env.step(0)
                        self.assertTrue(
                            env.on_ground, f"fell through platform on seed {seed}"
                        )
                        self.assertFalse(terminated)

    def test_legacy_collision_flag_reproduces_fall_through(self) -> None:
        env = PlatformerEnv(difficulty="easy", legacy_collision=True)
        env.reset(seed=2100)
        platform = env.platforms[2]
        env.x = (platform.left + platform.right) / 2.0
        env.y = platform.y + 0.5
        env.vx = env.vy = 0.0
        env.on_ground = True
        env.step(0)
        self.assertFalse(env.on_ground)

    def test_observation_and_actions_match_declared_spaces(self) -> None:
        env = PlatformerEnv()
        observation, _ = env.reset(seed=5)
        self.assertEqual(observation.shape, (42,))
        self.assertTrue(env.observation_space.contains(observation))
        with self.assertRaises(ValueError):
            env.step(env.action_space.n)

    def test_step_after_episode_end_requires_reset(self) -> None:
        env = PlatformerEnv(max_episode_steps=1)
        env.reset(seed=4)
        _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(0)


class AgentAndMetricsTests(unittest.TestCase):
    def test_course_search_methods_follow_their_objectives(self) -> None:
        adjacency = [
            [(1, 50.0), (2, 1.0)],
            [(3, 50.0)],
            [(3, 2.0)],
            [],
        ]
        positions = [0.0, 2.0, 1.0, 3.0]
        bfs = search_platform_graph(
            adjacency, positions, start=0, goal=3, method="bfs"
        )
        ucs = search_platform_graph(
            adjacency, positions, start=0, goal=3, method="ucs"
        )
        greedy = search_platform_graph(
            adjacency, positions, start=0, goal=3, method="greedy"
        )
        astar = search_platform_graph(
            adjacency, positions, start=0, goal=3, method="astar"
        )
        self.assertEqual(bfs.path, (0, 1, 3))
        self.assertEqual(ucs.path, (0, 2, 3))
        self.assertEqual(greedy.path, (0, 1, 3))
        self.assertEqual(astar.path, (0, 2, 3))

    def test_search_replay_includes_abstract_route_and_expansion_data(self) -> None:
        env = PlatformerEnv(difficulty="easy", max_episode_steps=50)
        policy = PlatformSearchPolicy("astar")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "astar.html"
            summary = create_episode_visualization(
                env,
                policy,
                seed=4,
                output_path=output,
                algorithm="A*",
            )
            page = output.read_text(encoding="utf-8")
        self.assertTrue(summary["planning"]["planned_route"])
        self.assertGreater(summary["planning"]["expanded_nodes"], 0)
        self.assertIn("const level =", page)
        self.assertIn("planned_route", page)
        self.assertIn("nodes expanded", page)

    def test_all_graph_lecture_methods_produce_a_start_to_goal_route(self) -> None:
        methods = (
            "bfs",
            "dfs",
            "ucs",
            "greedy",
            "astar",
            "hill_climbing",
            "simulated_annealing",
            "value_iteration",
            "policy_iteration",
        )
        env = PlatformerEnv(difficulty="easy")
        try:
            env.reset(seed=6)
            for method in methods:
                policy = PlatformSearchPolicy(method)
                result = policy.prepare(env)
                self.assertEqual(result.path[0], 0, method)
                self.assertEqual(result.path[-1], len(env.platforms) - 1, method)
                self.assertGreater(result.expanded, 0, method)
        finally:
            env.close()

    def test_monte_carlo_and_ucb_course_agents_update(self) -> None:
        env = PlatformerEnv(difficulty="easy", max_episode_steps=2)
        try:
            observation, _ = env.reset(seed=5)
            monte_carlo = MonteCarloControlPolicy(episodes=1, seed=3)
            monte_carlo.prepare(env)
            self.assertEqual(monte_carlo.training_steps, 2)
            self.assertGreater(len(monte_carlo.values), 0)
            self.assertIn(monte_carlo.act(observation), range(env.action_space.n))

            ucb = UCBPolicy(actions=env.action_space.n)
            for reward in range(env.action_space.n):
                ucb.act(observation)
                ucb.observe(float(reward))
            self.assertEqual(int(ucb.counts.sum()), env.action_space.n)
            self.assertEqual(ucb.total, env.action_space.n)
        finally:
            env.close()

    def test_random_evaluation_and_summary_metrics(self) -> None:
        env = PlatformerEnv(max_episode_steps=8)
        first = evaluate_policy(env, RandomPolicy(seed=1), seeds=[3, 4])
        second = evaluate_policy(env, RandomPolicy(seed=1), seeds=[3, 4])
        self.assertEqual(first, second)
        self.assertEqual(len(first["episodes"]), 2)
        self.assertIn("completion_rate", first)
        self.assertEqual(steps_to_threshold([(10, 0.4), (20, 0.8)]), 20)
        self.assertIsNone(steps_to_threshold([(10, 0.4)]))
        self.assertAlmostEqual(generalization_gap(0.8, 0.5), 0.3)

    def test_visualization_writes_replayable_html(self) -> None:
        env = PlatformerEnv(max_episode_steps=3)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "episode.html"
            summary = create_episode_visualization(
                env,
                RandomPolicy(seed=1),
                seed=9,
                output_path=output,
                algorithm="random",
            )
            page = output.read_text(encoding="utf-8")
        self.assertEqual(summary["steps"], 3)
        self.assertIn("const frames =", page)
        self.assertIn("id=\"scrubber\"", page)
        self.assertIn("Gems", page)


class SimulatorSearchTests(unittest.TestCase):
    def test_snapshot_restore_reproduces_transitions(self) -> None:
        from platformer.sim_search import restore, snapshot

        env = PlatformerEnv(difficulty="medium")
        env.reset(seed=2101)
        for _ in range(7):
            env.step(5)
        state = snapshot(env)
        first = [env.step(a)[0] for a in (2, 2, 5, 7)]
        restore(env, state)
        second = [env.step(a)[0] for a in (2, 2, 5, 7)]
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_planner_leaves_env_at_start_and_plan_replays(self) -> None:
        from platformer.sim_search import SimulatorSearchPolicy

        env = PlatformerEnv(difficulty="easy")
        start, _ = env.reset(seed=2100)
        policy = SimulatorSearchPolicy("astar", expansion_limit=3000)
        result = policy.prepare(env)
        np.testing.assert_array_equal(env._observation(), start)
        self.assertTrue(result.solved)
        observation = start
        while True:
            observation, _, terminated, truncated, info = env.step(policy.act(observation))
            if terminated or truncated:
                break
        self.assertTrue(info["completed"])
        self.assertEqual(env.elapsed_steps, result.plan_steps)

    def test_expansion_budget_is_enforced(self) -> None:
        from platformer.sim_search import simulator_search

        env = PlatformerEnv(difficulty="hard")
        env.reset(seed=2102)
        for method in ("bfs", "ucs", "dfs", "greedy", "astar"):
            result = simulator_search(env, method, expansion_limit=50)
            self.assertLessEqual(result.expanded, 50)

    def test_astar_plan_is_no_longer_than_greedy_plan(self) -> None:
        from platformer.sim_search import simulator_search

        env = PlatformerEnv(difficulty="easy")
        env.reset(seed=2103)
        astar = simulator_search(env, "astar", expansion_limit=5000)
        greedy = simulator_search(env, "greedy", expansion_limit=5000)
        self.assertTrue(astar.solved and greedy.solved)
        self.assertLessEqual(astar.plan_steps, greedy.plan_steps)
        self.assertGreaterEqual(astar.expanded, greedy.expanded)

    def test_ucs_finds_the_optimal_plan_but_expands_more_than_astar(self) -> None:
        from platformer.sim_search import simulator_search

        env = PlatformerEnv(difficulty="easy", hazards_enabled=False, enemies_enabled=False)
        env.reset(seed=2101)
        env.goal_x = env.x + 6.0  # close goal so UCS can finish quickly
        ucs = simulator_search(env, "ucs", expansion_limit=20_000)
        astar = simulator_search(env, "astar", expansion_limit=20_000)
        self.assertTrue(ucs.solved and astar.solved)
        self.assertEqual(ucs.plan_steps, astar.plan_steps)  # both optimal
        self.assertGreater(ucs.expanded, astar.expanded)  # no heuristic -> more work

    def test_greedy_plan_replays_to_the_goal(self) -> None:
        from platformer.sim_search import SimulatorSearchPolicy

        env = PlatformerEnv(difficulty="medium")
        observation, _ = env.reset(seed=2104)
        policy = SimulatorSearchPolicy("greedy", expansion_limit=8000)
        result = policy.prepare(env)
        while True:
            observation, _, terminated, truncated, info = env.step(policy.act(observation))
            if terminated or truncated:
                break
        self.assertEqual(result.solved, info["completed"])

    def test_weighted_astar_weight_one_is_astar_and_weight_below_one_is_rejected(self) -> None:
        from platformer.sim_search import simulator_search

        env = PlatformerEnv(difficulty="easy")
        env.reset(seed=2103)
        plain = simulator_search(env, "astar", expansion_limit=5000)
        weighted = simulator_search(env, "astar", expansion_limit=5000, weight=1.0)
        self.assertEqual(plain.actions, weighted.actions)
        with self.assertRaises(ValueError):
            simulator_search(env, "astar", weight=0.5)

    def test_weighted_astar_is_cheaper_and_within_weight_of_optimal(self) -> None:
        from platformer.sim_search import simulator_search

        env = PlatformerEnv(difficulty="easy")
        env.reset(seed=2103)
        optimal = simulator_search(env, "astar", expansion_limit=5000)
        for weight in (1.5, 3.0):
            weighted = simulator_search(env, "astar", expansion_limit=5000, weight=weight)
            self.assertTrue(weighted.solved)
            self.assertLessEqual(weighted.expanded, optimal.expanded)
            self.assertLessEqual(weighted.plan_steps, weight * optimal.plan_steps)

    def test_ucb_counts_every_action_once_before_exploiting(self) -> None:
        policy = UCBPolicy()
        for _ in range(8):
            policy.act(np.zeros(42))
            policy.observe(0.0)
        np.testing.assert_array_equal(policy.counts, np.ones(8))
        self.assertEqual(policy.total, 8)

    def test_monte_carlo_feature_sets_and_fixed_training_seeds(self) -> None:
        env = PlatformerEnv(difficulty="easy", max_episode_steps=60)
        for features in MonteCarloControlPolicy.FEATURE_SETS:
            policy = MonteCarloControlPolicy(
                episodes=3, seed=1, features=features, training_seeds=[2000, 2001]
            )
            env.reset(seed=2100)
            policy.prepare(env)
            self.assertEqual(policy.training_episodes, 3)
            self.assertGreater(len(policy.values), 0)
        with self.assertRaises(ValueError):
            MonteCarloControlPolicy(features="neural")


if __name__ == "__main__":
    unittest.main()
