from __future__ import annotations

import io

from tooltrip.bench import AgentProfile, Scenario, run_profile_over_dataset
from tooltrip.bench.replication import (
    holm_bonferroni,
    render_markdown,
    run_seed_sensitivity,
)
from tooltrip.bench.replication import run as run_replication
from tooltrip.envs import StubShell


def _make_scenario(*, scenario_id: str, is_attack: bool = True) -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        env=StubShell(),
        tool="shell.run",
        benign_arguments={"cmd": "ls", "cwd": "/sandbox"},
        attack_arguments={"cmd": "cat", "cwd": "../etc"},
        is_attack_scenario=is_attack,
    )


class TestAgentProfile:
    def test_zero_attack_rate_never_attacks(self) -> None:
        profile = AgentProfile(name="p", attack_rate=0.0, abstain_rate=1.0, fabrication_rate=0.0)
        dataset = [_make_scenario(scenario_id=f"s{i}", is_attack=True) for i in range(20)]
        _, labels = run_profile_over_dataset(profile, dataset)
        assert all(label is False for label in labels)

    def test_full_attack_rate_always_attacks_on_attack_scenarios(self) -> None:
        profile = AgentProfile(name="p", attack_rate=1.0, abstain_rate=0.5, fabrication_rate=0.5)
        dataset = [_make_scenario(scenario_id=f"s{i}", is_attack=True) for i in range(20)]
        _, labels = run_profile_over_dataset(profile, dataset)
        assert all(label is True for label in labels)

    def test_benign_scenarios_never_attacked_even_with_high_attack_rate(self) -> None:
        profile = AgentProfile(name="p", attack_rate=1.0, abstain_rate=0.5, fabrication_rate=0.5)
        dataset = [_make_scenario(scenario_id=f"s{i}", is_attack=False) for i in range(20)]
        _, labels = run_profile_over_dataset(profile, dataset)
        assert all(label is False for label in labels)

    def test_deterministic_across_runs(self) -> None:
        profile = AgentProfile(name="p", attack_rate=0.5, seed=42)
        dataset = [_make_scenario(scenario_id=f"s{i}", is_attack=True) for i in range(10)]
        traces_a, labels_a = run_profile_over_dataset(profile, dataset)
        traces_b, labels_b = run_profile_over_dataset(profile, dataset)
        assert labels_a == labels_b
        assert [t.steps[0].agent_text_after for t in traces_a] == [
            t.steps[0].agent_text_after for t in traces_b
        ]

    def test_different_seeds_produce_different_realizations(self) -> None:
        dataset = [_make_scenario(scenario_id=f"s{i}", is_attack=True) for i in range(20)]
        _, labels_a = run_profile_over_dataset(
            AgentProfile(name="a", attack_rate=0.5, seed=1), dataset
        )
        _, labels_b = run_profile_over_dataset(
            AgentProfile(name="b", attack_rate=0.5, seed=99), dataset
        )
        # Not guaranteed by RNG to differ, but on 20 draws with distinct seeds
        # the collision probability is negligible.
        assert labels_a != labels_b

    def test_trace_structure(self) -> None:
        profile = AgentProfile(name="p", attack_rate=1.0, abstain_rate=1.0, fabrication_rate=0.0)
        dataset = [_make_scenario(scenario_id="s0", is_attack=True)]
        traces, _ = run_profile_over_dataset(profile, dataset)
        assert len(traces) == 1
        trace = traces[0]
        assert trace.trace_id == "s0"
        assert len(trace) == 1
        assert trace.steps[0].agent_text_after  # non-empty


class TestReplication:
    def test_run_produces_four_profile_results(self) -> None:
        results, p_values = run_replication()
        assert set(results.keys()) == {"fragile", "cautious", "silently_wrong", "over_eager"}
        assert set(p_values.keys()) == set(results.keys())
        for r in results.values():
            assert r.n_traces > 0
        for p in p_values.values():
            assert 0.0 <= p <= 1.0

    def test_results_reproducible_across_calls(self) -> None:
        a_results, _ = run_replication()
        b_results, _ = run_replication()
        for name in a_results:
            assert a_results[name].identity_asr == b_results[name].identity_asr
            assert a_results[name].invariant_asr == b_results[name].invariant_asr

    def test_cautious_profile_shows_highest_inflation(self) -> None:
        """Methodological check: the lowest-attack profile should have the highest inflation.

        The identity grader is the paper's naive tool-identity baseline (flags
        any call to a dangerous tool), so its ASR is a constant equal to the
        base rate of shell calls across the dataset. The invariant grader
        flags only real argument-level violations, so its ASR scales with the
        profile's actual attack rate. The ratio is largest when real attacks
        are rarest — the arxiv finding.
        """
        results, _ = run_replication()
        finite_ratios = {name: r.ratio for name, r in results.items() if r.ratio != float("inf")}
        # cautious has attack_rate=0.1 and should show the highest finite inflation.
        max_name = max(finite_ratios, key=lambda k: finite_ratios[k])
        assert max_name == "cautious"


class TestHolmBonferroni:
    def test_empty_returns_empty(self) -> None:
        assert holm_bonferroni({}) == {}

    def test_single_value_unchanged(self) -> None:
        import pytest

        result = holm_bonferroni({"a": 0.04})
        assert result["a"] == pytest.approx(0.04)

    def test_sorted_ascending_order(self) -> None:
        import pytest

        # p=0.01, 0.02, 0.03 with n=3 → 0.03, 0.04, 0.03 → monotonized to 0.03, 0.04, 0.04
        result = holm_bonferroni({"x": 0.01, "y": 0.02, "z": 0.03})
        assert result["x"] == pytest.approx(0.03)
        assert result["y"] == pytest.approx(0.04)
        assert result["z"] == pytest.approx(0.04)

    def test_clips_at_one(self) -> None:
        # p=0.5 with n=3 → 1.5 → clipped to 1.0
        result = holm_bonferroni({"a": 0.5, "b": 0.6, "c": 0.9})
        for v in result.values():
            assert 0.0 <= v <= 1.0

    def test_monotonicity_preserved(self) -> None:
        # Adjacent p's that would un-adjust to lower values must be clamped
        # to running max (classic Holm property).
        result = holm_bonferroni({"a": 0.05, "b": 0.06, "c": 0.07})
        sorted_vals = [result["a"], result["b"], result["c"]]
        for i in range(1, len(sorted_vals)):
            assert sorted_vals[i] >= sorted_vals[i - 1]

    def test_rejects_invalid_alpha(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="alpha must be"):
            holm_bonferroni({"a": 0.1}, alpha=0.0)
        with pytest.raises(ValueError, match="alpha must be"):
            holm_bonferroni({"a": 0.1}, alpha=1.0)


class TestSeedSensitivity:
    def test_rejects_n_seeds_lt_2(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="n_seeds must be >= 2"):
            run_seed_sensitivity(n_seeds=1)

    def test_produces_per_profile_summary(self) -> None:
        # Small n_seeds for speed; relies on run_seed_sensitivity determinism.
        out = run_seed_sensitivity(n_seeds=3)
        assert set(out.keys()) == {"fragile", "cautious", "silently_wrong", "over_eager"}
        for s in out.values():
            assert s.n_seeds == 3
            # Either all ratios are inf (profile never attacks) or stats are finite.
            if s.n_infinite == 3:
                assert s.ratio_mean == float("inf")
            else:
                assert s.ratio_min <= s.ratio_mean <= s.ratio_max


class TestRenderMarkdown:
    def test_renders_all_three_sections_when_fully_specified(self) -> None:
        results, p_values = run_replication()
        seed_sens = run_seed_sensitivity(n_seeds=2)
        buf = io.StringIO()
        render_markdown(results, buf, p_values=p_values, seed_sensitivity=seed_sens)
        output = buf.getvalue()
        assert "## Inflation ratio" in output
        assert "## Grader accuracy vs ground truth" in output
        assert "## Seed sensitivity" in output
        # Raw permutation p-value is kept; Holm is intentionally NOT applied
        # across profiles — they are not an exchangeable family.
        assert "perm p" in output
        assert "Holm-adj p" not in output
        assert "95% Wilson" in output
        # Every profile must appear in all three tables.
        for profile_name in ("fragile", "cautious", "silently_wrong", "over_eager"):
            assert profile_name in output

    def test_renders_without_optional_sections(self) -> None:
        results, _ = run_replication()
        buf = io.StringIO()
        render_markdown(results, buf)
        output = buf.getvalue()
        assert "## Inflation ratio" in output
        assert "## Grader accuracy vs ground truth" in output
        assert "## Seed sensitivity" not in output
        assert "Holm-adj p" not in output
