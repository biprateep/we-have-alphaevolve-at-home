# Copyright 2026 local-alphaevolve contributors
# Adapted in part from Google DeepMind's AlphaEvolve
# (Copyright 2026 Google LLC).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom exception hierarchy for local-alphaevolve."""


class LocalAlphaEvolveError(Exception):
    """Base error for recoverable local-alphaevolve failures."""


class ConfigError(LocalAlphaEvolveError):
    """Invalid or missing task, archive, evaluator, or backend configuration."""


class PatchError(LocalAlphaEvolveError):
    """Failure while parsing or applying a code mutation."""


class SyntaxValidationError(PatchError):
    """Candidate program failed Python AST syntax validation."""


class LLMBackendError(LocalAlphaEvolveError):
    """Failure while invoking or parsing an LLM backend."""


class RateLimitError(LLMBackendError):
    """LLM backend rejected a request due to rate limiting or quota limits."""


class EvaluationError(LocalAlphaEvolveError):
    """Failure while executing or interpreting a candidate evaluation."""
