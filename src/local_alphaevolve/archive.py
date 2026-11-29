# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.
# Inspired by Google DeepMind's alphaevolve (Copyright 2026 Google LLC,
# Apache License 2.0).
# Adapted in part from Google Research's ERA (Copyright 2026 Google LLC,
# Apache License 2.0).

"""Evolutionary program archive combining islands, MAP-Elites, Pareto, and PUCT.

Stores evaluated program candidates with exact code deduplication, island-based
populations with periodic ring migration, optional MAP-Elites feature-grid
diversity, global per-metric elites, Pareto-front tracking, scale-invariant
ERA PUCT tree search with ancestor visit backpropagation and virtual loss, and
deterministic JSON-serializable RNG state for bit-exact checkpoint resumption.
"""

from collections.abc import Mapping, Sequence
import hashlib
import math
import random
from typing import Any

from local_alphaevolve import config
from local_alphaevolve import models

_SOFTMAX_FLOOR = 1e-6
_MIN_SCORE_SPAN = 1e-9
_PUCT_TIE_EPS = 1e-12
_PARETO_INSPIRATION_BONUS = 0.15
_VALID_SELECTION_STRATEGIES = frozenset({"softmax", "puct", "hybrid"})


def _hash_code(code: str) -> str:
    """Returns a stable SHA-256 hex digest for program source code."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _encode_rng_state(
    rng_state: tuple[Any, ...],
) -> list[Any]:
    """Converts ``random.Random.getstate()`` output to a JSON-safe list."""
    version = int(rng_state[0])
    internal = [int(word) for word in rng_state[1]]
    gauss_next = rng_state[2]
    return [version, internal, gauss_next]


def _decode_rng_state(encoded: Sequence[Any]) -> tuple[Any, ...]:
    """Restores a ``random.Random.setstate()`` tuple from JSON-safe data."""
    if len(encoded) != 3:
        raise ValueError(
            f"Expected 3 elements in encoded RNG state, got {len(encoded)}"
        )
    version = int(encoded[0])
    internal = tuple(int(word) for word in encoded[1])
    gauss_next = encoded[2]
    return (version, internal, gauss_next)


def _extract_objectives(
    candidate: models.ProgramCandidate,
) -> dict[str, float]:
    """Returns finite numeric maximization objectives for a candidate."""
    objectives: dict[str, float] = {}
    score = float(candidate.eval_result.score)
    if math.isfinite(score):
        objectives["score"] = score
    for name, value in candidate.eval_result.metrics.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            numeric = float(value)
            if math.isfinite(numeric):
                objectives[name] = numeric
    return objectives


def _dominates(
    objectives_a: Mapping[str, float],
    objectives_b: Mapping[str, float],
) -> bool:
    """Returns True if objective vector A Pareto-dominates vector B."""
    if not objectives_a or not objectives_b:
        return False
    strictly_better = False
    for key, value_b in objectives_b.items():
        if key not in objectives_a:
            return False
        value_a = objectives_a[key]
        if value_a < value_b:
            return False
        if value_a > value_b:
            strictly_better = True
    return strictly_better


def _compute_feature_cell(
    features: Mapping[str, float],
    feature_bins: Mapping[str, tuple[float, float, int]],
) -> str | None:
    """Maps continuous feature values to a serialized MAP-Elites cell key."""
    if not feature_bins:
        return None
    indices: list[str] = []
    for name in sorted(feature_bins):
        if name not in features:
            return None
        raw_value = float(features[name])
        if not math.isfinite(raw_value):
            return None
        low, high, num_bins = feature_bins[name]
        if num_bins <= 1 or high <= low:
            bin_index = 0
        else:
            clamped = min(max(raw_value, low), high)
            ratio = (clamped - low) / (high - low)
            bin_index = min(num_bins - 1, int(ratio * num_bins))
        indices.append(str(bin_index))
    return ":".join(indices)


def _parse_cell_key(cell_key: str) -> tuple[int, ...]:
    """Converts a serialized cell key like ``'1:2'`` to an integer tuple."""
    return tuple(int(part) for part in cell_key.split(":"))


def _softmax_probabilities(
    scores: Sequence[float],
    temperature: float,
) -> list[float]:
    """Computes numerically stable temperature-scaled softmax weights."""
    count = len(scores)
    if count == 0:
        return []
    finite = [score for score in scores if math.isfinite(score)]
    if not finite:
        return [1.0 / count] * count
    min_score = min(finite)
    max_score = max(finite)
    span = max(max_score - min_score, _MIN_SCORE_SPAN)
    normalized = [
        (score - min_score) / span if math.isfinite(score) else float("-inf")
        for score in scores
    ]
    logits = [
        value / temperature if math.isfinite(value) else float("-inf")
        for value in normalized
    ]
    max_logit = max(logits)
    exp_weights = [
        math.exp(logit - max_logit) if math.isfinite(logit) else 0.0
        for logit in logits
    ]
    total = sum(exp_weights)
    if total <= 0.0:
        return [1.0 / count] * count
    smoothed = [(weight / total) + _SOFTMAX_FLOOR for weight in exp_weights]
    smoothed_total = sum(smoothed)
    return [weight / smoothed_total for weight in smoothed]


def _sample_weighted_index(
    weights: Sequence[float],
    rng: random.Random,
) -> int:
    """Samples one index from a non-empty probability distribution."""
    threshold = rng.random() * sum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold <= cumulative:
            return index
    return len(weights) - 1


def _sample_without_replacement(
    candidates: Sequence[models.ProgramCandidate],
    count: int,
    temperature: float,
    rng: random.Random,
) -> list[models.ProgramCandidate]:
    """Samples up to ``count`` distinct candidates using softmax weights."""
    remaining = list(candidates)
    selected: list[models.ProgramCandidate] = []
    limit = min(count, len(remaining))
    for _ in range(limit):
        scores = [item.eval_result.score for item in remaining]
        weights = _softmax_probabilities(scores, temperature)
        picked_index = _sample_weighted_index(weights, rng)
        selected.append(remaining.pop(picked_index))
    return selected


def _sample_by_key_without_replacement(
    candidates: Sequence[models.ProgramCandidate],
    score_lookup: Mapping[str, float],
    count: int,
    temperature: float,
    rng: random.Random,
) -> list[models.ProgramCandidate]:
    """Samples up to ``count`` candidates using softmax over custom scores."""
    remaining = list(candidates)
    selected: list[models.ProgramCandidate] = []
    limit = min(count, len(remaining))
    for _ in range(limit):
        scores = [score_lookup.get(item.program_id, 0.0) for item in remaining]
        weights = _softmax_probabilities(scores, temperature)
        picked_index = _sample_weighted_index(weights, rng)
        selected.append(remaining.pop(picked_index))
    return selected


def _sort_key_asc(
    candidate: models.ProgramCandidate,
) -> tuple[float, str]:
    """Returns a deterministic ascending-score sort key."""
    score = candidate.eval_result.score
    safe_score = score if math.isfinite(score) else float("-inf")
    return (safe_score, candidate.program_id)


def _sort_key_desc(
    candidate: models.ProgramCandidate,
) -> tuple[float, str]:
    """Returns a deterministic descending-score sort key."""
    score = candidate.eval_result.score
    safe_score = score if math.isfinite(score) else float("-inf")
    return (-safe_score, candidate.program_id)


def compute_rank_scores(
    candidates: Sequence[models.ProgramCandidate],
) -> dict[str, float]:
    """Computes scale-invariant ERA rank scores in ``[0.0, 1.0]``.

    Maps sorted candidates monotonically to ``rank / (n - 1)`` (or ``0.5`` when
    only one candidate is present), matching Google Research's FUTS algorithm.

    Args:
        candidates: Sequence of evaluated program candidates.

    Returns:
        Mapping from ``program_id`` to normalized rank score in ``[0.0, 1.0]``.
    """
    count = len(candidates)
    if count == 0:
        return {}
    if count == 1:
        return {candidates[0].program_id: 0.5}
    ordered = sorted(candidates, key=_sort_key_asc)
    denom = float(count - 1)
    return {
        candidate.program_id: rank / denom
        for rank, candidate in enumerate(ordered)
    }


def compute_puct_scores(
    candidates: Sequence[models.ProgramCandidate],
    puct_c: float = 1.0,
) -> dict[str, float]:
    """Computes ERA Flat UCB / PUCT selection scores for a candidate pool.

    Uses ``rank_score + puct_c * (1 / n) * sqrt(sum_visits) / (1 + visits)``
    where ``rank_score`` is produced by :func:`compute_rank_scores`.

    Args:
        candidates: Sequence of evaluated program candidates.
        puct_c: Non-negative PUCT exploration constant.

    Returns:
        Mapping from ``program_id`` to scalar PUCT selection priority.
    """
    count = len(candidates)
    if count == 0:
        return {}
    rank_scores = compute_rank_scores(candidates)
    prior = 1.0 / float(count)
    total_visits = sum(max(0, candidate.num_visits) for candidate in candidates)
    sqrt_total = math.sqrt(float(total_visits))
    puct_scores: dict[str, float] = {}
    for candidate in candidates:
        visits = max(0, candidate.num_visits)
        exploration = puct_c * prior * sqrt_total / float(1 + visits)
        puct_scores[candidate.program_id] = (
            rank_scores[candidate.program_id] + exploration
        )
    return puct_scores


class ProgramArchive:
    """Evolutionary archive managing islands, MAP-Elites, Pareto, and PUCT.

    Attributes:
        size: Number of unique programs stored in the archive.
    """

    def __init__(
        self,
        archive_config: config.ArchiveConfig,
        seed: int = 42,
    ) -> None:
        """Initializes an empty program archive.

        Args:
            archive_config: Archive hyperparameters controlling island count,
                island capacity, elitism, softmax/PUCT sampling, migration, and
                optional MAP-Elites feature bins.
            seed: Random seed for the archive's isolated RNG.
        """
        if archive_config.num_islands <= 0:
            raise ValueError(
                f"num_islands must be positive: {archive_config.num_islands=}"
            )
        if archive_config.island_capacity <= 0:
            raise ValueError(
                "island_capacity must be positive: "
                f"{archive_config.island_capacity=}"
            )
        if archive_config.softmax_temperature <= 0.0:
            raise ValueError(
                "softmax_temperature must be positive: "
                f"{archive_config.softmax_temperature=}"
            )
        if archive_config.selection_strategy not in _VALID_SELECTION_STRATEGIES:
            raise ValueError(
                "selection_strategy must be one of "
                f"{sorted(_VALID_SELECTION_STRATEGIES)}: "
                f"{archive_config.selection_strategy=}"
            )
        if archive_config.puct_c < 0.0:
            raise ValueError(
                f"puct_c must be non-negative: {archive_config.puct_c=}"
            )
        self._config = archive_config
        self._seed = seed
        self._rng = random.Random(seed)
        self._programs: dict[str, models.ProgramCandidate] = {}
        self._code_hashes: dict[str, str] = {}
        self._islands: list[list[str]] = [
            [] for _ in range(archive_config.num_islands)
        ]
        self._map_elites: dict[str, str] = {}
        self._best_program_id: str | None = None
        self._best_per_metric: dict[str, str] = {}
        self._pareto_ids: list[str] = []
        self._accepted_count = 0

    @property
    def size(self) -> int:
        """Number of unique programs stored in the archive."""
        return len(self._programs)

    def add(self, candidate: models.ProgramCandidate) -> bool:
        """Registers an evaluated candidate in the archive if valid and novel.

        Deduplicates candidates with identical source code, updates island
        membership, MAP-Elites feature cells, global and per-metric elites,
        the Pareto front, ERA ancestor visit counts, and triggers periodic
        ring migration.

        Args:
            candidate: Evaluated program candidate to register.

        Returns:
            True if the candidate was accepted into the archive, False if it
            failed evaluation, had a NaN score, or duplicated existing code.
        """
        if not candidate.eval_result.passed:
            return False
        if math.isnan(candidate.eval_result.score):
            return False
        if candidate.program_id in self._programs:
            return False
        code_hash = _hash_code(candidate.code)
        if code_hash in self._code_hashes:
            return False

        self._programs[candidate.program_id] = candidate
        self._code_hashes[code_hash] = candidate.program_id
        self._accepted_count += 1

        if candidate.parent_id is not None:
            self.backpropagate_visit(candidate.program_id, delta=1)

        self._update_global_elites(candidate)
        self._update_map_elites(candidate)
        self._update_pareto_front(candidate)

        island_idx = candidate.island_id % self._config.num_islands
        self._islands[island_idx].append(candidate.program_id)
        self._prune_island(island_idx)

        interval = self._config.migration_interval
        if (
            self._config.num_islands > 1
            and interval > 0
            and self._accepted_count % interval == 0
        ):
            self._migrate_ring()
        return True

    def backpropagate_visit(self, program_id: str, delta: int = 1) -> None:
        """Adjusts ``num_visits`` along the ancestor lineage to the root.

        Walks ``parent_id`` pointers with a cycle guard and clamps each node's
        ``num_visits`` to be at least ``0``.

        Args:
            program_id: Starting program identifier in the archive.
            delta: Signed visit increment (positive for visits/virtual loss,
                negative to revert virtual loss).
        """
        current_id: str | None = program_id
        visited: set[str] = set()
        while current_id is not None and current_id not in visited:
            candidate = self._programs.get(current_id)
            if candidate is None:
                break
            visited.add(current_id)
            candidate.num_visits = max(0, candidate.num_visits + delta)
            current_id = candidate.parent_id

    def get_ancestor_ids(self, program_id: str) -> set[str]:
        """Returns the set of strict ancestor IDs above ``program_id``.

        Args:
            program_id: Program identifier whose lineage is traversed.

        Returns:
            Set of ancestor ``program_id`` strings excluding ``program_id``
            itself.
        """
        ancestors: set[str] = set()
        candidate = self._programs.get(program_id)
        if candidate is None:
            return ancestors
        current_id = candidate.parent_id
        seen: set[str] = {program_id}
        while current_id is not None and current_id not in seen:
            seen.add(current_id)
            parent = self._programs.get(current_id)
            if parent is None:
                break
            ancestors.add(current_id)
            current_id = parent.parent_id
        return ancestors

    def get_children(self, program_id: str) -> list[models.ProgramCandidate]:
        """Returns all direct child candidates whose parent is ``program_id``.

        Args:
            program_id: Parent program identifier.

        Returns:
            Direct child candidates in archive insertion order.
        """
        return [
            candidate
            for candidate in self._programs.values()
            if candidate.parent_id == program_id
        ]

    def record_failed_expansion(self, parent_id: str) -> None:
        """Records a failed expansion attempt from ``parent_id``.

        When ``puct_backprop_on_failure`` is enabled, increments visit counts
        along ``parent_id`` and its ancestors without inserting a dead ``-inf``
        node into the archive.

        Args:
            parent_id: Identifier of the parent whose expansion failed.
        """
        if (
            self._config.puct_backprop_on_failure
            and parent_id in self._programs
        ):
            self.backpropagate_visit(parent_id, delta=1)

    def apply_virtual_loss(self, parent_id: str) -> None:
        """Temporarily increments ancestor visits while a worker expands a node.

        Args:
            parent_id: Identifier of the in-flight parent candidate.
        """
        if parent_id in self._programs:
            self.backpropagate_visit(parent_id, delta=1)

    def revert_virtual_loss(self, parent_id: str) -> None:
        """Reverts a prior :meth:`apply_virtual_loss` call on ``parent_id``.

        Args:
            parent_id: Identifier of the parent candidate whose worker finished.
        """
        if parent_id in self._programs:
            self.backpropagate_visit(parent_id, delta=-1)

    def sample_parent_and_inspirations(
        self,
        island_id: int | None = None,
    ) -> tuple[models.ProgramCandidate, list[models.ProgramCandidate], int]:
        """Samples a parent program, inspiration programs, and target island.

        Dispatches according to ``archive_config.selection_strategy``:
        ``"softmax"`` uses island/elite softmax sampling, ``"puct"`` uses
        ERA rank-normalized PUCT with non-ancestor cross-branch recombination,
        and ``"hybrid"`` mixes both 50/50 using the archive's seeded RNG.

        Args:
            island_id: Optional target island index. When None, an island is
                chosen uniformly using the archive's seeded RNG.

        Returns:
            A tuple ``(parent, inspirations, target_island_id)`` where
            ``parent`` is the selected root program to mutate, ``inspirations``
            contains up to ``archive_config.num_inspirations`` distinct context
            programs excluding ``parent``, and ``target_island_id`` is the
            island index for placing the resulting offspring.

        Raises:
            ValueError: If the archive contains no programs.
        """
        if not self._programs:
            raise ValueError("Cannot sample from an empty archive.")

        strategy = self._config.selection_strategy
        if strategy == "puct":
            return self._sample_puct(island_id)
        if strategy == "hybrid":
            if self._rng.random() < 0.5:
                return self._sample_puct(island_id)
            return self._sample_softmax(island_id)
        return self._sample_softmax(island_id)

    def get_best(self) -> models.ProgramCandidate | None:
        """Returns the highest-scoring program in the archive, or None."""
        if self._best_program_id is None:
            return None
        return self._programs.get(self._best_program_id)

    def get_pareto_front(self) -> list[models.ProgramCandidate]:
        """Returns non-dominated candidates sorted by descending score."""
        members = [
            self._programs[program_id]
            for program_id in self._pareto_ids
            if program_id in self._programs
        ]
        members.sort(key=_sort_key_desc)
        return members

    def get_all_candidates(self) -> list[models.ProgramCandidate]:
        """Returns all stored candidates in insertion order."""
        return list(self._programs.values())

    def get_map_elites(
        self,
    ) -> dict[tuple[int, ...], models.ProgramCandidate]:
        """Returns the occupied MAP-Elites cells keyed by bin-index tuples."""
        grid: dict[tuple[int, ...], models.ProgramCandidate] = {}
        for cell_key, program_id in self._map_elites.items():
            if program_id in self._programs:
                grid[_parse_cell_key(cell_key)] = self._programs[program_id]
        return grid

    def get_island_candidates(
        self,
        island_id: int,
    ) -> list[models.ProgramCandidate]:
        """Returns the current members of a specific island.

        Args:
            island_id: Zero-based island index (wrapped modulo ``num_islands``).

        Returns:
            List of candidates currently residing on the requested island.
        """
        resolved = island_id % self._config.num_islands
        return [
            self._programs[program_id]
            for program_id in self._islands[resolved]
            if program_id in self._programs
        ]

    def to_state(self) -> dict[str, Any]:
        """Serializes the complete archive and RNG state to a JSON-safe dict.

        Returns:
            Dictionary capturing all stored candidates, islands, MAP-Elites
            cells, global elites, Pareto front, migration counter, and RNG
            state.
        """
        return {
            "seed": self._seed,
            "rng_state": _encode_rng_state(self._rng.getstate()),
            "accepted_count": self._accepted_count,
            "programs": [
                candidate.to_dict() for candidate in self._programs.values()
            ],
            "islands": [list(island) for island in self._islands],
            "map_elites": dict(self._map_elites),
            "best_program_id": self._best_program_id,
            "best_per_metric": dict(self._best_per_metric),
            "pareto_ids": list(self._pareto_ids),
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        archive_config: config.ArchiveConfig,
    ) -> "ProgramArchive":
        """Restores a ``ProgramArchive`` from serialized checkpoint state.

        Args:
            state: Dictionary previously produced by ``to_state()``.
            archive_config: Archive configuration matching the run.

        Returns:
            Restored archive whose subsequent sampling matches the original
            bit-for-bit.
        """
        seed = int(state.get("seed", 42))
        archive = cls(archive_config=archive_config, seed=seed)
        if "rng_state" in state and state["rng_state"] is not None:
            archive._rng.setstate(_decode_rng_state(state["rng_state"]))
        archive._accepted_count = int(state.get("accepted_count", 0))

        for raw_candidate in state.get("programs", []):
            candidate = models.ProgramCandidate.from_dict(raw_candidate)
            archive._programs[candidate.program_id] = candidate
            archive._code_hashes[_hash_code(candidate.code)] = (
                candidate.program_id
            )

        archive._restore_indices(state, archive_config.num_islands)
        return archive

    def _resolve_target_island(self, island_id: int | None) -> int:
        """Resolves or samples the target island index."""
        if island_id is None:
            return self._rng.randrange(self._config.num_islands)
        return island_id % self._config.num_islands

    def _sample_softmax(
        self,
        island_id: int | None,
    ) -> tuple[models.ProgramCandidate, list[models.ProgramCandidate], int]:
        """Samples parent and inspirations via temperature-scaled softmax."""
        target_island_id = self._resolve_target_island(island_id)
        parent_pool = self._select_parent_pool(target_island_id)
        temperature = self._config.softmax_temperature
        parent = _sample_without_replacement(
            parent_pool,
            count=1,
            temperature=temperature,
            rng=self._rng,
        )[0]

        inspirations: list[models.ProgramCandidate] = []
        if self._config.num_inspirations > 0:
            inspiration_pool = self._build_inspiration_pool(
                target_island_id,
                exclude_id=parent.program_id,
            )
            if inspiration_pool:
                inspirations = _sample_without_replacement(
                    inspiration_pool,
                    count=self._config.num_inspirations,
                    temperature=max(temperature * 1.5, 0.2),
                    rng=self._rng,
                )
        return (parent, inspirations, target_island_id)

    def _sample_puct(
        self,
        island_id: int | None,
    ) -> tuple[models.ProgramCandidate, list[models.ProgramCandidate], int]:
        """Samples parent by ERA PUCT and inspirations from other branches."""
        target_island_id = self._resolve_target_island(island_id)
        all_candidates = list(self._programs.values())
        puct_scores = compute_puct_scores(all_candidates, self._config.puct_c)
        max_puct = max(puct_scores.values())
        top_candidates = [
            candidate
            for candidate in all_candidates
            if puct_scores[candidate.program_id] >= max_puct - _PUCT_TIE_EPS
        ]
        parent = (
            top_candidates[0]
            if len(top_candidates) == 1
            else self._rng.choice(top_candidates)
        )
        inspirations = self._select_recombination_inspirations(
            parent=parent,
            all_candidates=all_candidates,
        )
        return (parent, inspirations, target_island_id)

    def _get_descendant_ids(self, program_id: str) -> set[str]:
        """Collects all strict descendant IDs below ``program_id``."""
        children_by_parent: dict[str, list[str]] = {}
        for candidate in self._programs.values():
            if candidate.parent_id is not None:
                children_by_parent.setdefault(candidate.parent_id, []).append(
                    candidate.program_id
                )
        descendants: set[str] = set()
        stack = list(children_by_parent.get(program_id, []))
        while stack:
            current_id = stack.pop()
            if current_id == program_id or current_id in descendants:
                continue
            descendants.add(current_id)
            stack.extend(children_by_parent.get(current_id, []))
        return descendants

    def _inspiration_priority_scores(
        self,
        all_candidates: Sequence[models.ProgramCandidate],
    ) -> dict[str, float]:
        """Computes rank-based priority scores with a Pareto-front bonus."""
        pareto_ids = set(self._pareto_ids)
        return {
            pid: rank
            + (_PARETO_INSPIRATION_BONUS if pid in pareto_ids else 0.0)
            for pid, rank in compute_rank_scores(all_candidates).items()
        }

    def _select_recombination_inspirations(
        self,
        parent: models.ProgramCandidate,
        all_candidates: Sequence[models.ProgramCandidate],
    ) -> list[models.ProgramCandidate]:
        """Picks inspirations from non-lineage high-rank branches first."""
        needed = self._config.num_inspirations
        if needed <= 0 or len(all_candidates) <= 1:
            return []

        excluded = {parent.program_id}
        excluded.update(self.get_ancestor_ids(parent.program_id))
        excluded.update(self._get_descendant_ids(parent.program_id))

        weighted = self._inspiration_priority_scores(all_candidates)
        temp = max(self._config.softmax_temperature * 1.5, 0.2)
        cross_branch = [
            item for item in all_candidates if item.program_id not in excluded
        ]
        selected = _sample_by_key_without_replacement(
            cross_branch, weighted, needed, temp, self._rng
        )
        if len(selected) >= needed:
            return selected

        picked = {parent.program_id, *(item.program_id for item in selected)}
        fallback = [
            item for item in all_candidates if item.program_id not in picked
        ]
        extra = _sample_by_key_without_replacement(
            fallback, weighted, needed - len(selected), temp, self._rng
        )
        return [*selected, *extra]

    def _restore_indices(
        self,
        state: Mapping[str, Any],
        num_islands: int,
    ) -> None:
        """Restores islands, MAP-Elites, elites, and Pareto ID tables."""
        raw_islands = state.get("islands", [])
        self._islands = [[] for _ in range(num_islands)]
        for index in range(min(len(raw_islands), num_islands)):
            self._islands[index] = [
                str(program_id)
                for program_id in raw_islands[index]
                if str(program_id) in self._programs
            ]

        self._map_elites = {
            str(cell): str(program_id)
            for cell, program_id in state.get("map_elites", {}).items()
            if str(program_id) in self._programs
        }
        best_id = state.get("best_program_id")
        if isinstance(best_id, str) and best_id in self._programs:
            self._best_program_id = best_id
        self._best_per_metric = {
            str(metric): str(program_id)
            for metric, program_id in state.get("best_per_metric", {}).items()
            if str(program_id) in self._programs
        }
        self._pareto_ids = [
            str(program_id)
            for program_id in state.get("pareto_ids", [])
            if str(program_id) in self._programs
        ]

    def _update_global_elites(
        self,
        candidate: models.ProgramCandidate,
    ) -> None:
        """Updates the global best candidate and per-metric elite table."""
        if self._best_program_id is None:
            self._best_program_id = candidate.program_id
        else:
            current_best = self._programs[self._best_program_id]
            if candidate.eval_result.score > current_best.eval_result.score:
                self._best_program_id = candidate.program_id

        for metric_name, value in _extract_objectives(candidate).items():
            existing_id = self._best_per_metric.get(metric_name)
            if existing_id is None:
                self._best_per_metric[metric_name] = candidate.program_id
                continue
            existing_objectives = _extract_objectives(
                self._programs[existing_id]
            )
            if value > existing_objectives.get(metric_name, float("-inf")):
                self._best_per_metric[metric_name] = candidate.program_id

    def _update_map_elites(self, candidate: models.ProgramCandidate) -> None:
        """Places candidate into its MAP-Elites cell if it improves the cell."""
        cell_key = _compute_feature_cell(
            candidate.eval_result.features,
            self._config.feature_bins,
        )
        if cell_key is None:
            return
        existing_id = self._map_elites.get(cell_key)
        if existing_id is None:
            self._map_elites[cell_key] = candidate.program_id
            return
        existing = self._programs[existing_id]
        if candidate.eval_result.score > existing.eval_result.score:
            self._map_elites[cell_key] = candidate.program_id

    def _update_pareto_front(
        self,
        candidate: models.ProgramCandidate,
    ) -> None:
        """Incrementally updates the non-dominated Pareto front."""
        new_objectives = _extract_objectives(candidate)
        if not new_objectives:
            return
        for existing_id in self._pareto_ids:
            existing_objectives = _extract_objectives(
                self._programs[existing_id]
            )
            if _dominates(existing_objectives, new_objectives):
                return
        retained: list[str] = []
        for existing_id in self._pareto_ids:
            existing_objectives = _extract_objectives(
                self._programs[existing_id]
            )
            if not _dominates(new_objectives, existing_objectives):
                retained.append(existing_id)
        retained.append(candidate.program_id)
        self._pareto_ids = retained

    def _prune_island(self, island_idx: int) -> None:
        """Caps an island at capacity while preserving elites and cells."""
        member_ids = self._islands[island_idx]
        capacity = self._config.island_capacity
        if len(member_ids) <= capacity:
            return

        ranked = sorted(
            (self._programs[pid] for pid in member_ids),
            key=_sort_key_desc,
        )
        protected_ids = set(self._map_elites.values())
        protected_ids.update(self._pareto_ids)
        protected_ids.update(self._best_per_metric.values())

        kept_ids: list[str] = []
        selected: set[str] = set()
        for candidate in ranked[: self._config.num_elites]:
            kept_ids.append(candidate.program_id)
            selected.add(candidate.program_id)
        for candidate in ranked:
            if len(kept_ids) >= capacity:
                break
            if (
                candidate.program_id in protected_ids
                and candidate.program_id not in selected
            ):
                kept_ids.append(candidate.program_id)
                selected.add(candidate.program_id)
        for candidate in ranked:
            if len(kept_ids) >= capacity:
                break
            if candidate.program_id not in selected:
                kept_ids.append(candidate.program_id)
                selected.add(candidate.program_id)

        self._islands[island_idx] = kept_ids[:capacity]

    def _migrate_ring(self) -> None:
        """Copies each non-empty island's top elite to the next ring island."""
        migrants: list[tuple[int, str]] = []
        for src_idx, member_ids in enumerate(self._islands):
            if not member_ids:
                continue
            best_member = min(
                (self._programs[pid] for pid in member_ids),
                key=_sort_key_desc,
            )
            migrants.append((src_idx, best_member.program_id))

        for src_idx, migrant_id in migrants:
            dst_idx = (src_idx + 1) % self._config.num_islands
            if migrant_id not in self._islands[dst_idx]:
                self._islands[dst_idx].append(migrant_id)
                self._prune_island(dst_idx)

    def _collect_global_elite_ids(self) -> list[str]:
        """Collects unique IDs of global elites, MAP-Elites, and Pareto."""
        ordered_ids: list[str] = []
        seen: set[str] = set()

        def _append_unique(program_id: str) -> None:
            if program_id in self._programs and program_id not in seen:
                seen.add(program_id)
                ordered_ids.append(program_id)

        ranked_all = sorted(self._programs.values(), key=_sort_key_desc)
        for candidate in ranked_all[: self._config.num_elites]:
            _append_unique(candidate.program_id)
        for metric_name in sorted(self._best_per_metric):
            _append_unique(self._best_per_metric[metric_name])
        for cell_key in sorted(self._map_elites):
            _append_unique(self._map_elites[cell_key])
        for program_id in self._pareto_ids:
            _append_unique(program_id)
        return ordered_ids

    def _select_parent_pool(
        self,
        target_island_id: int,
    ) -> list[models.ProgramCandidate]:
        """Selects the candidate pool for parent sampling."""
        use_elites = self._rng.random() < self._config.elite_sample_prob
        if use_elites:
            elite_ids = self._collect_global_elite_ids()
            if elite_ids:
                return [self._programs[pid] for pid in elite_ids]

        island_ids = self._islands[target_island_id]
        if island_ids:
            return [self._programs[pid] for pid in island_ids]

        elite_ids = self._collect_global_elite_ids()
        if elite_ids:
            return [self._programs[pid] for pid in elite_ids]
        return list(self._programs.values())

    def _build_inspiration_pool(
        self,
        target_island_id: int,
        exclude_id: str,
    ) -> list[models.ProgramCandidate]:
        """Builds a diverse inspiration pool excluding the chosen parent."""
        pool: list[models.ProgramCandidate] = []
        seen: set[str] = {exclude_id}
        candidate_ids: list[str] = []
        candidate_ids.extend(self._islands[target_island_id])
        candidate_ids.extend(self._collect_global_elite_ids())
        for program_id in candidate_ids:
            if program_id in self._programs and program_id not in seen:
                seen.add(program_id)
                pool.append(self._programs[program_id])
        return pool
