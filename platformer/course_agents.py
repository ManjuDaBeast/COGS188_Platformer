"""Episode-based Monte Carlo control and a state-independent UCB baseline."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from platformer.env import PlatformerEnv


class UCBPolicy:
    """UCB action selection with one reward estimate per action."""

    def __init__(self, actions: int = 8) -> None:
        self.counts = np.zeros(actions, dtype=np.int64)
        self.values = np.zeros(actions, dtype=np.float64)
        self.total = 0
        self._last_action: int | None = None

    @property
    def visualization_metadata(self) -> dict[str, object]:
        return {
            "method": "UCB",
            "training": "Online action-reward updates during this episode; no state conditioning.",
            "action_counts": self.counts.tolist(),
        }

    def prepare(self, env: PlatformerEnv) -> None:
        del env

    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> int:
        del observation, deterministic
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            self._last_action = int(untried[0])
        else:
            bonus = np.sqrt(2.0 * math.log(max(self.total, 1)) / self.counts)
            self._last_action = int(np.argmax(self.values + bonus))
        return self._last_action

    def observe(self, reward: float) -> None:
        if self._last_action is None:
            raise RuntimeError("act() must be called before observe()")
        action = self._last_action
        self.total += 1
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]


class MonteCarloControlPolicy:
    """First-visit Monte Carlo control over coarse observation features."""

    def __init__(
        self,
        *,
        episodes: int = 12,
        seed: int = 0,
        epsilon: float = 0.2,
        gamma: float = 0.99,
        training_seeds: list[int] | range | None = None,
        features: str = "coarse",
    ) -> None:
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        if not 0.0 < epsilon <= 1.0:
            raise ValueError("epsilon must be in (0, 1]")
        self.episodes = episodes
        self.seed = seed
        self.epsilon = epsilon
        self.gamma = gamma
        self.training_seeds = list(training_seeds) if training_seeds is not None else None
        self.training_episodes = 0
        if features not in self.FEATURE_SETS:
            raise ValueError(f"features must be one of {', '.join(self.FEATURE_SETS)}")
        self.features = features
        self.rng = np.random.default_rng(seed)
        self.returns: defaultdict[tuple[tuple[int, ...], int], list[float]] = defaultdict(list)
        self.values: defaultdict[tuple[int, ...], np.ndarray] = defaultdict(
            lambda: np.zeros(8, dtype=np.float64)
        )
        self.trained_difficulty: str | None = None
        self.training_steps = 0

    FEATURE_SETS = ("coarse", "edge_threat")

    def state_key(self, observation: np.ndarray) -> tuple[int, ...]:
        if self.features == "edge_threat":
            return self.edge_threat_key(observation)
        return self.coarse_key(observation)

    @staticmethod
    def coarse_key(observation: np.ndarray) -> tuple[int, ...]:
        """Original 4-feature key: ground, x-velocity, nearest-platform offset, height."""
        ground = int(observation[4] > 0.5)
        velocity = int(np.clip(np.floor((observation[2] + 1.0) * 2), 0, 3))
        nearest_dx = float(observation[6]) * 20.0
        distance = int(np.clip(np.floor((nearest_dx + 5.0) / 2.5), 0, 7))
        height = int(np.clip(np.floor((float(observation[7]) + 1.0) * 2), 0, 3))
        return ground, velocity, distance, height

    @staticmethod
    def edge_threat_key(observation: np.ndarray) -> tuple[int, ...]:
        """6-feature key built from the same observation vector (576 states).

        ground, x-velocity bin, distance to the edge of the platform ahead,
        height of the next platform, nearest hazard/enemy ahead, and vertical
        direction while airborne.
        """
        ground = int(observation[4] > 0.5)
        velocity = int(np.clip(np.floor((observation[2] + 1.0) * 2), 0, 3))
        edge_ahead = None
        next_platform = None
        for i in range(4):
            offset = 6 + 4 * i
            dx = float(observation[offset]) * 20.0
            dy = float(observation[offset + 1]) * 10.0
            half_width = float(observation[offset + 2]) * 2.5
            if half_width <= 0.0:
                continue
            right_edge, left_edge = dx + half_width, dx - half_width
            if right_edge >= -0.5 and (edge_ahead is None or right_edge < edge_ahead):
                edge_ahead = right_edge
            if left_edge > 0.0 and (next_platform is None or left_edge < next_platform[0]):
                next_platform = (left_edge, dy)
        edge = 3 if edge_ahead is None else int(np.digitize(edge_ahead, [0.5, 1.5, 3.0]))
        if next_platform is None:
            rise = 1
        else:
            rise = int(np.digitize(next_platform[1], [-0.75, 0.75]))
        threat_dx = None
        for start in (22, 28):  # hazards, enemies
            for i in range(2):
                dx = float(observation[start + i * 3]) * 20.0
                kind = float(observation[start + i * 3 + 2])
                if kind > 0 and dx > -0.3 and (threat_dx is None or dx < threat_dx):
                    threat_dx = dx
        threat = 0 if threat_dx is None or threat_dx > 2.5 else 1 if threat_dx > 1.0 else 2
        rising = int(observation[3] > 0.0) if not ground else 0
        return ground, velocity, edge, rise, threat, rising

    @property
    def visualization_metadata(self) -> dict[str, object]:
        return {
            "method": "Monte Carlo control",
            "training": (
                f"First-visit episode-return updates; {self.episodes} training episodes "
                f"on {self.trained_difficulty} levels."
            ),
            "training_steps": self.training_steps,
            "visited_states": len(self.values),
        }

    def prepare(self, env: PlatformerEnv) -> None:
        if self.trained_difficulty == env.difficulty:
            return
        training_env = self.make_training_env(env)
        self.trained_difficulty = env.difficulty
        try:
            seeds = (
                [self.training_seeds[i % len(self.training_seeds)] for i in range(self.episodes)]
                if self.training_seeds is not None
                else [self.seed + 10_000 + episode for episode in range(self.episodes)]
            )
            self.train(training_env, seeds)
        finally:
            training_env.close()

    @staticmethod
    def make_training_env(env: PlatformerEnv, max_steps: int = 300) -> PlatformerEnv:
        """A training copy of ``env`` with the same tier/variant/physics settings."""
        return PlatformerEnv(
            max_episode_steps=min(env.max_episode_steps, max_steps),
            reward_shaping=env.reward_shaping,
            difficulty=env.difficulty,
            layout_variant=env.layout_variant,
            hazards_enabled=env.hazards_enabled,
            enemies_enabled=env.enemies_enabled,
            legacy_collision=env.legacy_collision,
        )

    def train(self, training_env: PlatformerEnv, seeds: list[int] | range) -> None:
        """Run one epsilon-soft episode per seed and apply first-visit MC updates."""
        self.trained_difficulty = training_env.difficulty
        for level_seed in seeds:
            observation, _ = training_env.reset(seed=int(level_seed))
            trajectory: list[tuple[tuple[int, ...], int, float]] = []
            while True:
                action = self._exploratory_action(observation)
                next_observation, reward, terminated, truncated, _ = training_env.step(action)
                trajectory.append((self.state_key(observation), action, reward))
                self.training_steps += 1
                observation = next_observation
                if terminated or truncated:
                    break
            self.training_episodes += 1
            discounted_returns = [0.0] * len(trajectory)
            total_return = 0.0
            for index in range(len(trajectory) - 1, -1, -1):
                total_return = trajectory[index][2] + self.gamma * total_return
                discounted_returns[index] = total_return
            first_visit: set[tuple[tuple[int, ...], int]] = set()
            for (state, action, _), episode_return in zip(trajectory, discounted_returns):
                pair = (state, action)
                if pair in first_visit:
                    continue
                first_visit.add(pair)
                self.returns[pair].append(episode_return)
                self.values[state][action] = float(np.mean(self.returns[pair]))

    def _exploratory_action(self, observation: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(8))
        values = self.values[self.state_key(observation)]
        # Break ties at random so unvisited states do not always pick no-op.
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> int:
        if deterministic:
            return int(np.argmax(self.values[self.state_key(observation)]))
        return self._exploratory_action(observation)
