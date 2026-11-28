# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-backend LLM ensemble with weighted, UCB, and tiered routing."""

from collections.abc import Mapping, Sequence
import dataclasses
import math
import random
from typing import Any

from local_alphaevolve import models
from local_alphaevolve.llm import base

_VALID_STRATEGIES: frozenset[str] = frozenset(
    {"weighted", "ucb1", "discounted_ucb", "tiered"}
)
_VALID_TIERS: frozenset[str] = frozenset({"fast", "medium", "frontier"})


@dataclasses.dataclass(frozen=True)
class EnsembleArm:
    """Metadata for one engine arm managed by ``EnsembleLLMEngine``.

    Attributes:
      engine: Child LLM engine instance.
      weight: Positive sampling weight for weighted draws and tie-breaking.
      tier: Routing tier (``"fast"``, ``"medium"``, or ``"frontier"``).
      cost_weight: Relative positive cost factor used by cost-aware routing.
    """

    engine: base.LLMEngine
    weight: float = 1.0
    tier: str = "medium"
    cost_weight: float = 1.0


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


def _normalize_ensemble_arms(
    entries: Sequence[tuple[base.LLMEngine, float] | EnsembleArm],
) -> tuple[EnsembleArm, ...]:
    """Validates and normalizes tuple or EnsembleArm entries."""
    if not entries:
        raise ValueError("Ensemble entries must be non-empty.")
    seen_names: set[str] = set()
    validated: list[EnsembleArm] = []
    for entry in entries:
        arm = (
            entry
            if isinstance(entry, EnsembleArm)
            else EnsembleArm(engine=entry[0], weight=float(entry[1]))
        )
        tier = arm.tier.strip().lower()
        if arm.weight <= 0.0:
            raise ValueError(
                f"Ensemble weight must be positive for "
                f"{arm.engine.name!r}: {arm.weight=}"
            )
        if arm.cost_weight <= 0.0:
            raise ValueError(
                f"Ensemble cost_weight must be positive for "
                f"{arm.engine.name!r}: {arm.cost_weight=}"
            )
        if tier not in _VALID_TIERS:
            raise ValueError(
                f"Unsupported tier for {arm.engine.name!r}: {arm.tier!r}; "
                f"expected one of {sorted(_VALID_TIERS)}"
            )
        if arm.engine.name in seen_names:
            raise ValueError(
                f"Duplicate engine name in ensemble: {arm.engine.name!r}"
            )
        seen_names.add(arm.engine.name)
        validated.append(
            EnsembleArm(
                engine=arm.engine,
                weight=float(arm.weight),
                tier=tier,
                cost_weight=float(arm.cost_weight),
            )
        )
    return tuple(validated)


def _validate_hyperparameters(
    strategy: str,
    ucb_exploration: float,
    ucb_discount: float,
    stagnation_escalation_steps: int,
    frontier_cadence: int,
) -> str:
    """Validates routing hyperparameters and returns the normalized policy."""
    normalized = strategy.strip().lower()
    if normalized not in _VALID_STRATEGIES:
        raise ValueError(
            f"Unsupported ensemble strategy: {strategy!r}; "
            f"expected one of {sorted(_VALID_STRATEGIES)}"
        )
    if ucb_exploration < 0.0:
        raise ValueError(
            f"ucb_exploration must be non-negative: {ucb_exploration=}"
        )
    if ucb_discount <= 0.0 or ucb_discount > 1.0:
        raise ValueError(f"ucb_discount must be in (0.0, 1.0]: {ucb_discount=}")
    if stagnation_escalation_steps < 1:
        raise ValueError(
            f"stagnation_escalation_steps must be >= 1: "
            f"{stagnation_escalation_steps=}"
        )
    if frontier_cadence < 0:
        raise ValueError(f"frontier_cadence must be >= 0: {frontier_cadence=}")
    return normalized


class EnsembleLLMEngine(base.LLMEngine):
    """Routes mutation requests across multiple LLM engines.

    Supports seeded weighted random selection (``"weighted"``), classic UCB1
    (``"ucb1"``), non-stationary cost-aware discounted UCB
    (``"discounted_ucb"``), and stagnation/failure-escalating tiered routing
    (``"tiered"``).
    """

    def __init__(
        self,
        entries: Sequence[tuple[base.LLMEngine, float] | EnsembleArm],
        strategy: str = "weighted",
        ucb_exploration: float = 1.4,
        seed: int = 42,
        name: str = "ensemble",
        ucb_discount: float = 0.9,
        stagnation_escalation_steps: int = 4,
        frontier_cadence: int = 10,
    ) -> None:
        """Initializes the ensemble engine.

        Args:
          entries: Non-empty sequence of ``(engine, weight)`` pairs or
            ``EnsembleArm`` objects with positive weights and unique names.
          strategy: Selection policy: ``"weighted"``, ``"ucb1"``,
            ``"discounted_ucb"``, or ``"tiered"``.
          ucb_exploration: Exploration constant for UCB bonus terms.
          seed: Seed for the internal ``random.Random`` generator.
          name: Ensemble identifier.
          ucb_discount: Exponential decay factor in ``(0, 1]`` for
            ``"discounted_ucb"``.
          stagnation_escalation_steps: Stagnant iterations before escalating
            from ``"fast"`` to ``"medium"`` (and twice that for
            ``"frontier"``) in ``"tiered"`` mode.
          frontier_cadence: Iteration period for forced ``"frontier"`` calls in
            ``"tiered"`` mode; ``0`` disables periodic frontier routing.
        """
        self._strategy = _validate_hyperparameters(
            strategy=strategy,
            ucb_exploration=ucb_exploration,
            ucb_discount=ucb_discount,
            stagnation_escalation_steps=stagnation_escalation_steps,
            frontier_cadence=frontier_cadence,
        )
        self._arms = _normalize_ensemble_arms(entries)
        self._ucb_exploration = float(ucb_exploration)
        self._ucb_discount = float(ucb_discount)
        self._stagnation_escalation_steps = int(stagnation_escalation_steps)
        self._frontier_cadence = int(frontier_cadence)
        self._rng = random.Random(seed)
        self._name = name
        self._counts: dict[str, int] = {
            arm.engine.name: 0 for arm in self._arms
        }
        self._reward_sums: dict[str, float] = {
            arm.engine.name: 0.0 for arm in self._arms
        }
        self._discounted_counts: dict[str, float] = {
            arm.engine.name: 0.0 for arm in self._arms
        }
        self._discounted_reward_sums: dict[str, float] = {
            arm.engine.name: 0.0 for arm in self._arms
        }
        self._total_outcomes: int = 0
        self._routing_context = base.RoutingContext()

    @property
    def name(self) -> str:
        """The ensemble identifier."""
        return self._name

    @property
    def strategy(self) -> str:
        """The active arm-selection strategy."""
        return self._strategy

    @property
    def entries(self) -> tuple[tuple[base.LLMEngine, float], ...]:
        """The tuple of ``(engine, weight)`` pairs managed by the ensemble."""
        return tuple((arm.engine, arm.weight) for arm in self._arms)

    @property
    def arms(self) -> tuple[EnsembleArm, ...]:
        """The tuple of full ``EnsembleArm`` records managed by the ensemble."""
        return self._arms

    def set_routing_context(
        self,
        context: base.RoutingContext | None,
    ) -> None:
        """Updates search-state context used by ``"tiered"`` routing.

        Args:
          context: Current iteration/stagnation context, or None to reset.
        """
        self._routing_context = (
            context if context is not None else base.RoutingContext()
        )

    def _select_ucb1_engine(self) -> base.LLMEngine:
        """Selects an engine using the classic UCB1 bandit formula."""
        untried = [
            arm for arm in self._arms if self._counts[arm.engine.name] == 0
        ]
        if untried:
            best_untried = max(untried, key=lambda arm: arm.weight)
            return best_untried.engine

        log_total = math.log(max(self._total_outcomes, 1))
        best_engine = self._arms[0].engine
        best_score = float("-inf")
        for arm in self._arms:
            count = self._counts[arm.engine.name]
            mean_reward = self._reward_sums[arm.engine.name] / count
            bonus = self._ucb_exploration * math.sqrt(log_total / count)
            ucb_score = mean_reward + bonus
            if ucb_score > best_score:
                best_score = ucb_score
                best_engine = arm.engine
        return best_engine

    def _select_discounted_ucb_from(
        self,
        candidate_arms: Sequence[EnsembleArm],
    ) -> base.LLMEngine:
        """Selects one arm using non-stationary cost-aware discounted UCB."""
        untried = [
            arm
            for arm in candidate_arms
            if self._counts[arm.engine.name] == 0
            or self._discounted_counts[arm.engine.name] <= 0.0
        ]
        if untried:
            best_untried = max(
                untried, key=lambda arm: arm.weight / arm.cost_weight
            )
            return best_untried.engine

        total_discounted = sum(
            self._discounted_counts[arm.engine.name] for arm in candidate_arms
        )
        log_term = math.log(max(total_discounted, 1.0) + 1.0)
        best_engine = candidate_arms[0].engine
        best_score = float("-inf")
        for arm in candidate_arms:
            disc_count = self._discounted_counts[arm.engine.name]
            disc_mean = self._discounted_reward_sums[arm.engine.name] / (
                disc_count
            )
            score = (disc_mean / math.sqrt(arm.cost_weight)) + (
                self._ucb_exploration * math.sqrt(log_term / disc_count)
            )
            if score > best_score:
                best_score = score
                best_engine = arm.engine
        return best_engine

    def _preferred_tier_order(self) -> tuple[str, ...]:
        """Determines tier fallback priority from the active routing context."""
        ctx = self._routing_context
        if (
            self._frontier_cadence > 0
            and ctx.iteration > 0
            and ctx.iteration % self._frontier_cadence == 0
        ):
            return ("frontier", "medium", "fast")
        if (
            ctx.stagnant_iterations >= 2 * self._stagnation_escalation_steps
            or ctx.recent_failure_streak >= 3
        ):
            return ("frontier", "medium", "fast")
        if (
            ctx.stagnant_iterations >= self._stagnation_escalation_steps
            or ctx.recent_failure_streak >= 2
        ):
            return ("medium", "frontier", "fast")
        return ("fast", "medium", "frontier")

    def _select_tiered_engine(self) -> base.LLMEngine:
        """Selects an engine by escalating across fast/medium/frontier tiers."""
        for tier in self._preferred_tier_order():
            tier_arms = [arm for arm in self._arms if arm.tier == tier]
            if not tier_arms:
                continue
            if len(tier_arms) == 1:
                return tier_arms[0].engine
            if all(
                self._counts[arm.engine.name] > 0
                and self._discounted_counts[arm.engine.name] > 0.0
                for arm in tier_arms
            ):
                return self._select_discounted_ucb_from(tier_arms)
            engines = [arm.engine for arm in tier_arms]
            weights = [arm.weight for arm in tier_arms]
            return self._rng.choices(engines, weights=weights, k=1)[0]
        return self._arms[0].engine

    def select_engine(self) -> base.LLMEngine:
        """Selects one child engine according to the configured strategy.

        Returns:
          The selected child ``LLMEngine`` instance.
        """
        if self._strategy == "ucb1":
            return self._select_ucb1_engine()
        if self._strategy == "discounted_ucb":
            return self._select_discounted_ucb_from(self._arms)
        if self._strategy == "tiered":
            return self._select_tiered_engine()
        engines = [arm.engine for arm in self._arms]
        weights = [arm.weight for arm in self._arms]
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
        """Updates UCB1 and discounted-UCB bandit statistics for an arm.

        Args:
          engine_name: Name of the child engine that generated the candidate.
          reward: Scalar reward observed after evaluation.
        """
        if engine_name in self._counts:
            self._counts[engine_name] += 1
            self._reward_sums[engine_name] += float(reward)
            self._total_outcomes += 1
            for arm_name in self._discounted_counts:
                self._discounted_counts[arm_name] *= self._ucb_discount
                self._discounted_reward_sums[arm_name] *= self._ucb_discount
            self._discounted_counts[engine_name] += 1.0
            self._discounted_reward_sums[engine_name] += float(reward)
        for arm in self._arms:
            if arm.engine.name == engine_name:
                arm.engine.record_outcome(engine_name, reward)

    def get_bandit_stats(self) -> dict[str, dict[str, float | int]]:
        """Returns a snapshot of per-engine outcome counts and rewards.

        Returns:
          Mapping from engine name to raw and discounted bandit statistics.
        """
        stats: dict[str, dict[str, float | int]] = {}
        for arm in self._arms:
            arm_name = arm.engine.name
            count = self._counts[arm_name]
            reward_sum = self._reward_sums[arm_name]
            mean_reward = reward_sum / count if count > 0 else 0.0
            stats[arm_name] = {
                "count": count,
                "reward_sum": reward_sum,
                "mean_reward": mean_reward,
                "discounted_count": self._discounted_counts[arm_name],
                "discounted_reward_sum": self._discounted_reward_sums[arm_name],
            }
        return stats

    def to_state(self) -> dict[str, Any]:
        """Serializes RNG, bandit stats, routing context, and child states.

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
            "discounted_counts": dict(self._discounted_counts),
            "discounted_reward_sums": dict(self._discounted_reward_sums),
            "total_outcomes": self._total_outcomes,
            "routing_context": self._routing_context.to_dict(),
            "children": {
                arm.engine.name: arm.engine.to_state() for arm in self._arms
            },
        }

    def _load_numeric_table(
        self,
        raw_table: Any,
        target: dict[str, float],
        fallback: Mapping[str, float | int] | None = None,
    ) -> None:
        """Restores a per-arm float mapping from checkpoint state."""
        if isinstance(raw_table, Mapping):
            for arm_name in target:
                if arm_name in raw_table:
                    target[arm_name] = float(raw_table[arm_name])
        elif fallback is not None:
            for arm_name in target:
                target[arm_name] = float(fallback[arm_name])

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores RNG, bandit stats, routing context, and child states.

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

        self._load_numeric_table(state.get("reward_sums"), self._reward_sums)
        self._load_numeric_table(
            state.get("discounted_counts"),
            self._discounted_counts,
            fallback=self._counts,
        )
        self._load_numeric_table(
            state.get("discounted_reward_sums"),
            self._discounted_reward_sums,
            fallback=self._reward_sums,
        )

        if "total_outcomes" in state:
            self._total_outcomes = int(state["total_outcomes"])
        else:
            self._total_outcomes = sum(self._counts.values())

        raw_context = state.get("routing_context")
        if isinstance(raw_context, Mapping):
            self._routing_context = base.RoutingContext.from_dict(raw_context)

        raw_children = state.get("children")
        if isinstance(raw_children, Mapping):
            for arm in self._arms:
                child_state = raw_children.get(arm.engine.name)
                if isinstance(child_state, Mapping):
                    arm.engine.load_state(child_state)
