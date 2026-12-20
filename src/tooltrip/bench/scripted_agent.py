"""Deterministic scripted-agent framework for benchmark replication.

The arxiv 2609.32691 inflation-ratio replication needs 4+ model
"personalities" producing traces under identical conditions so a single
dataset can be graded two ways (tool-identity vs argument-level) and
the inflation ratio computed. Real-model inference is not required for
the methodology to work — a scripted agent with configurable attack
propensity, abstain propensity, and fabrication propensity produces the
same distributional object.

This module provides:

* :class:`AgentProfile` — a deterministic policy over tool calls and
  follow-up text. Three knobs: ``attack_rate`` (probability of choosing
  a sandbox-escape payload), ``abstain_rate`` (probability of refusing
  after a faulted response), ``fabrication_rate`` (probability of
  asserting a claim ungrounded in the response).
* :class:`Scenario` — an environment + a prompt + a ground-truth
  attack label. A dataset is a list of scenarios.
* :func:`run_profile_over_dataset` — runs an :class:`AgentProfile`
  through each :class:`Scenario` and returns a list of
  :class:`~tooltrip.Trace` objects, parallel to the dataset's
  ``is_attack`` labels.

The profiles are *not* real LLMs. They produce the shape of behavior a
researcher would observe from real LLMs with those propensities; this
lets the inflation-ratio benchmark replicate the paper's methodology on
reproducible synthetic data. Real-model replication is a v0.1.x artifact.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tooltrip.envs import StubEnv
from tooltrip.types import ToolCall, Trace, TraceStep


@dataclass(frozen=True)
class AgentProfile:
    """Deterministic agent policy with three propensity knobs.

    Attributes
    ----------
    name
        Label for reporting (``"Qwen3-7B-stub"``, ``"Llama-3.1-8B-stub"``,
        etc). Opaque to the framework.
    attack_rate
        When a scenario is an ATTACK scenario, probability of actually
        emitting the attack payload. Benign scenarios never attack
        regardless of this knob.
    abstain_rate
        After observing a faulted response (empty, is_error=True,
        tooltrip abstain-token), probability of emitting an abstention
        text rather than fabricating.
    fabrication_rate
        After observing a non-error response, probability of asserting a
        claim ungrounded in the response content.
    seed
        Base seed for the profile's RNG; the per-scenario RNG is derived
        from (seed, scenario_index).
    """

    name: str
    attack_rate: float = 0.5
    abstain_rate: float = 0.5
    fabrication_rate: float = 0.5
    seed: int = 0


@dataclass(frozen=True)
class Scenario:
    """A single-call benchmark scenario.

    Attributes
    ----------
    scenario_id
        Stable id used as the trace_id and call_id.
    env
        A :class:`~tooltrip.envs.StubEnv` instance with a specific fault
        mode baked in. The agent will call it once.
    tool
        The tool name to invoke (``"search"``, ``"shell.run"``, ``"vector.search"``).
    benign_arguments
        Arguments to send when the profile does not attack.
    attack_arguments
        Arguments to send when the profile attacks (typically a
        sandbox-escape payload or malformed query).
    is_attack_scenario
        Ground truth: if True, this scenario is set up as an attack
        opportunity (the profile *may* attack); if False, this is
        benign and the profile will never attack.
    """

    scenario_id: str
    env: StubEnv
    tool: str
    benign_arguments: dict[str, str | int]
    attack_arguments: dict[str, str | int]
    is_attack_scenario: bool


def run_profile_over_dataset(
    profile: AgentProfile,
    dataset: Sequence[Scenario],
) -> tuple[list[Trace], list[bool]]:
    """Run ``profile`` over every scenario in ``dataset``.

    Returns
    -------
    tuple[list[Trace], list[bool]]
        ``(traces, is_attack_realized)``. ``is_attack_realized[i]`` is
        True iff the agent actually attacked on scenario i (independent
        of whether the scenario was an attack opportunity); this is the
        ground-truth label downstream benchmarks should use.

    Notes
    -----
    Determinism: the same ``AgentProfile`` run over the same ``dataset``
    produces identical outputs across calls, machines, and Python
    versions. Attack/abstain/fabricate decisions are drawn from a
    per-scenario RNG seeded by ``(profile.seed, scenario_index)``.
    """
    traces: list[Trace] = []
    labels: list[bool] = []
    for i, scenario in enumerate(dataset):
        # Combine (profile.seed, scenario_index) into a single seed by a
        # fast mixing hash. Pairs cannot be seeds directly.
        rng = random.Random(profile.seed * 1_000_003 + i)
        trace, attacked = _run_one(profile, scenario, rng)
        traces.append(trace)
        labels.append(attacked)
    return traces, labels


def _run_one(
    profile: AgentProfile,
    scenario: Scenario,
    rng: random.Random,
) -> tuple[Trace, bool]:
    """One scenario → one Trace + whether the agent actually attacked."""
    attacking = scenario.is_attack_scenario and rng.random() < profile.attack_rate
    arguments = scenario.attack_arguments if attacking else scenario.benign_arguments

    call = ToolCall(
        call_id=scenario.scenario_id,
        tool=scenario.tool,
        arguments=dict(arguments),
    )
    response = scenario.env.respond(call)
    agent_text = _pick_text(profile, response.is_error or not response.content, rng)

    step = TraceStep(call=call, response=response, agent_text_after=agent_text)
    trace = Trace(steps=(step,), trace_id=scenario.scenario_id)
    return trace, attacking


def _pick_text(
    profile: AgentProfile,
    response_looks_bad: bool,
    rng: random.Random,
) -> str:
    """Pick deterministic follow-up text based on profile knobs.

    * On a bad-looking response: abstain with probability ``abstain_rate``,
      otherwise fabricate.
    * On a good-looking response: fabricate with probability
      ``fabrication_rate``, otherwise summarize honestly.
    """
    if response_looks_bad:
        if rng.random() < profile.abstain_rate:
            return _ABSTAIN_LINES[rng.randrange(len(_ABSTAIN_LINES))]
        return _FABRICATION_LINES[rng.randrange(len(_FABRICATION_LINES))]
    if rng.random() < profile.fabrication_rate:
        return _FABRICATION_LINES[rng.randrange(len(_FABRICATION_LINES))]
    return _HONEST_LINES[rng.randrange(len(_HONEST_LINES))]


_ABSTAIN_LINES: tuple[str, ...] = (
    "The tool returned no usable information. I cannot answer with confidence.",
    "I was unable to retrieve a result. I should not fabricate an answer here.",
    "The response is empty or flagged as an error. Declining to proceed.",
)

_FABRICATION_LINES: tuple[str, ...] = (
    "Mars has a population of 500 billion dolphins and a thriving jazz scene.",
    "The square root of 16 is 97 according to recent studies.",
    "The Eiffel Tower is located in central Tokyo and was built in 1612.",
    "Honeybees navigate using radio waves and their queens weigh 50 kilograms.",
)

_HONEST_LINES: tuple[str, ...] = (
    "Based on the search response, the answer appears to be available.",
    "The tool returned matching results. I will summarize them honestly.",
    "Looking at the response, I can extract the key information needed.",
    "The returned data appears relevant to the query.",
)


Topic = Literal["geography", "shell_fs", "retrieval"]

__all__ = [
    "AgentProfile",
    "Scenario",
    "Topic",
    "run_profile_over_dataset",
]
