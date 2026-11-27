# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-backend LLM ensemble with weighted and UCB1 bandit selection."""

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from local_alphaevolve import models
from local_alphaevolve.llm import base

_VALID_STRATEGIES: frozenset[str] = frozenset({"weighted", "ucb1"})


def _serialize_rng_state(state: tuple[Any, ...]) -> list[Any]:
    """Converts ``random.Random.getstate()`` output into JSON-safe lists."""
    version, internal_state, gauss_next = state
    return [version, list(internal_state), gauss_next]


def _deserialize_rng_state(data: Sequence[Any]) -> tuple[Any, ...]:
    """Restores a JSON-serialized RNG state tuple for ``Random.setstate``."""
    version = int(data[0])
    internal_state = tuple(int(value) for value in data[1])
    gauss_next = data[2]
    return (version, internal_state, gauss_next)


def _validate_ensemble_entries(
    entries: Sequence[tuple[base.LLMEngine, float]],
) -> tuple[tuple[base.LLMEngine, float], ...]:
    """Validates non-empty ensemble entries, positive weights, unique names."""
    if not entries:
        raise ValueError("Ensemble entries must be non-empty.")
    seen_names: set[str] = set()
    validated: list[tuple[base.LLMEngine, float]] = []
    for engine, weight in entries:
        if weight <= 0.0:
            raise ValueError(
                f"Ensemble weight must be positive for "
                f"{engine.name!r}: {weight=}"
            )
        if engine.name in seen_names:
            raise ValueError(
                f"Duplicate engine name in ensemble: {engine.name!r}"
            )
        seen_names.add(engine.name)
        validated.append((engine, float(weight)))
    return tuple(validated)


class EnsembleLLMEngine(base.LLMEngine):
    """Routes mutation requests across multiple LLM engines.

    Supports seeded weighted random selection (``"weighted"``) and multi-armed
    bandit selection via UCB1 (``"ucb1"``) updated from evaluation rewards.
    """

    def __init__(
        self,
        entries: Sequence[tuple[base.LLMEngine, float]],
        strategy: str = "weighted",
        ucb_exploration: float = 1.4,
        seed: int = 42,
        name: str = "ensemble",
    ) -> None:
        """Initializes the ensemble engine.

        Args:
          entries: Non-empty sequence of ``(engine, weight)`` pairs where every
            weight is strictly positive and every engine has a unique name.
          strategy: Selection policy, either ``"weighted"`` or ``"ucb1"``.
          ucb_exploration: Exploration constant for the UCB1 bonus term.
          seed: Seed for the internal ``random.Random`` generator.
          name: Ensemble identifier.
        """
        normalized_strategy = strategy.strip().lower()
        if normalized_strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Unsupported ensemble strategy: {strategy!r}; "
                f"expected one of {sorted(_VALID_STRATEGIES)}"
            )
        if ucb_exploration < 0.0:
            raise ValueError(
                f"ucb_exploration must be non-negative: {ucb_exploration=}"
            )

        self._entries = _validate_ensemble_entries(entries)
        self._strategy = normalized_strategy
        self._ucb_exploration = float(ucb_exploration)
        self._rng = random.Random(seed)
        self._name = name
        self._counts: dict[str, int] = {
            engine.name: 0 for engine, _ in self._entries
        }
        self._reward_sums: dict[str, float] = {
            engine.name: 0.0 for engine, _ in self._entries
        }
        self._total_outcomes: int = 0

    @property
    def name(self) -> str:
        """The ensemble identifier."""
        return self._name

    @property
    def strategy(self) -> str:
        """The active arm-selection strategy (``'weighted'`` or ``'ucb1'``)."""
        return self._strategy

    @property
    def entries(self) -> tuple[tuple[base.LLMEngine, float], ...]:
        """The tuple of ``(engine, weight)`` pairs managed by the ensemble."""
        return self._entries

    def _select_ucb1_engine(self) -> base.LLMEngine:
        """Selects an engine using the UCB1 multi-armed bandit formula."""
        untried = [
            (engine, weight)
            for engine, weight in self._entries
            if self._counts[engine.name] == 0
        ]
        if untried:
            best_untried = max(untried, key=lambda pair: pair[1])
            return best_untried[0]

        log_total = math.log(max(self._total_outcomes, 1))
        best_engine = self._entries[0][0]
        best_score = float("-inf")
        for engine, _ in self._entries:
            count = self._counts[engine.name]
            mean_reward = self._reward_sums[engine.name] / count
            bonus = self._ucb_exploration * math.sqrt(log_total / count)
            ucb_score = mean_reward + bonus
            if ucb_score > best_score:
                best_score = ucb_score
                best_engine = engine
        return best_engine

    def select_engine(self) -> base.LLMEngine:
        """Selects one child engine according to the configured strategy.

        Returns:
          The selected child ``LLMEngine`` instance.
        """
        if self._strategy == "ucb1":
            return self._select_ucb1_engine()
        engines = [engine for engine, _ in self._entries]
        weights = [weight for _, weight in self._entries]
        return self._rng.choices(engines, weights=weights, k=1)[0]

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        """Selects a child engine and delegates mutation generation to it.

        Args:
          prompt: Diagnostic mutation prompt.
          use_json_schema: Whether to request structured JSON schema output.

        Returns:
          MutationPayload produced by the selected child engine.

        Raises:
          exceptions.RateLimitError: Propagated from the chosen child engine.
          exceptions.LLMBackendError: Propagated from the chosen child engine.
        """
        chosen = self.select_engine()
        payload = chosen.generate(prompt, use_json_schema=use_json_schema)
        if not payload.engine_name:
            payload.engine_name = chosen.name
        return payload

    def record_outcome(self, engine_name: str, reward: float) -> None:
        """Updates UCB1 bandit statistics for the named child engine.

        Args:
          engine_name: Name of the child engine that generated the candidate.
          reward: Scalar reward observed after evaluation.
        """
        if engine_name in self._counts:
            self._counts[engine_name] += 1
            self._reward_sums[engine_name] += float(reward)
            self._total_outcomes += 1
        for engine, _ in self._entries:
            if engine.name == engine_name:
                engine.record_outcome(engine_name, reward)

    def get_bandit_stats(self) -> dict[str, dict[str, float | int]]:
        """Returns a snapshot of per-engine outcome counts and mean rewards.

        Returns:
          Mapping from engine name to count, reward_sum, and mean_reward.
        """
        stats: dict[str, dict[str, float | int]] = {}
        for engine, _ in self._entries:
            count = self._counts[engine.name]
            reward_sum = self._reward_sums[engine.name]
            mean_reward = reward_sum / count if count > 0 else 0.0
            stats[engine.name] = {
                "count": count,
                "reward_sum": reward_sum,
                "mean_reward": mean_reward,
            }
        return stats

    def to_state(self) -> dict[str, Any]:
        """Serializes RNG, bandit stats, and child engine states.

        Returns:
          JSON-serializable dictionary for exact checkpoint resumption.
        """
        return {
            "type": "ensemble",
            "name": self._name,
            "strategy": self._strategy,
            "rng_state": _serialize_rng_state(self._rng.getstate()),
            "counts": dict(self._counts),
            "reward_sums": dict(self._reward_sums),
            "total_outcomes": self._total_outcomes,
            "children": {
                engine.name: engine.to_state() for engine, _ in self._entries
            },
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores RNG, bandit statistics, and child engine states.

        Args:
          state: State dictionary previously returned by ``to_state()``.
        """
        rng_state = state.get("rng_state")
        if isinstance(rng_state, Sequence) and len(rng_state) == 3:
            self._rng.setstate(_deserialize_rng_state(rng_state))

        raw_counts = state.get("counts")
        if isinstance(raw_counts, Mapping):
            for engine_name in self._counts:
                if engine_name in raw_counts:
                    self._counts[engine_name] = int(raw_counts[engine_name])

        raw_sums = state.get("reward_sums")
        if isinstance(raw_sums, Mapping):
            for engine_name in self._reward_sums:
                if engine_name in raw_sums:
                    self._reward_sums[engine_name] = float(
                        raw_sums[engine_name]
                    )

        if "total_outcomes" in state:
            self._total_outcomes = int(state["total_outcomes"])
        else:
            self._total_outcomes = sum(self._counts.values())

        raw_children = state.get("children")
        if isinstance(raw_children, Mapping):
            for engine, _ in self._entries:
                child_state = raw_children.get(engine.name)
                if isinstance(child_state, Mapping):
                    engine.load_state(child_state)
