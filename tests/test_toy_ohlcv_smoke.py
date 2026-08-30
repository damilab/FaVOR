from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agent.hypothesis_validation_agent import HypothesisValidationAgent
from agent.validation_agent import ValidationAgent
from schemas.validation_dataclasses import LLMJudgment
from run.pipeline.refinement_4to1 import create_hypothesis_memory_entry
from run.pipeline.stage2 import _partition_panel_by_formula_value_within_date


def _toy_ohlcv(n_rows: int = 60) -> pd.DataFrame:
    """A deterministic panel used to exercise paper Stages 2 and 3 offline."""
    index = pd.date_range("2024-01-01", periods=n_rows, freq="B")
    base = np.linspace(100.0, 130.0, n_rows)
    spread = 1.0 + np.linspace(0.0, 0.6, n_rows)
    intraday_move = 0.25 * spread + 0.15 * np.sin(np.arange(n_rows))
    return pd.DataFrame(
        {
            "open": base,
            "high": base + spread,
            "low": base - 0.5 * spread,
            "close": base + intraday_move,
            "volume": np.arange(1_000, 1_000 + n_rows),
        },
        index=index,
    )


def test_toy_ohlcv_factor_validation_and_integration_smoke() -> None:
    """Exercise deterministic evidence construction without an LLM, Qlib, or network."""
    ohlcv = _toy_ohlcv()
    factor = pd.Series(np.arange(len(ohlcv), dtype=float), index=ohlcv.index)

    stage2 = ValidationAgent(model="offline-test", n_quantiles=5)
    labels, counts, n_bins = stage2._partition_by_formula_value(factor, 5)

    assert labels is not None
    assert counts == {"Q1": 12, "Q2": 12, "Q3": 12, "Q4": 12, "Q5": 12}
    assert n_bins == 5
    evidence = stage2._observe_raw_distribution(ohlcv, labels)
    assert set(evidence) == {"MAG", "DIR", "POS", "VOL"}
    assert evidence["MAG"]["Q5"].count == 12

    stage3 = HypothesisValidationAgent(
        model="offline-test",
        strictness_grid={"q50": 0.5, "q70": 0.7, "q90": 0.9},
        horizon_days=7,
        use_random_grid=False,
    )
    combinations = stage3._generate_formula_combinations(
        {
            "observation_a": [{"name": "factor_a1"}, {"name": "factor_a2"}],
            "observation_b": [{"name": "factor_b1"}],
        }
    )
    assert len(combinations) == 2
    assert all(len(combo) == 2 for combo in combinations)


def test_paper_stage2_bins_each_date_and_enforces_the_semantic_gate() -> None:
    dates = pd.to_datetime(["2024-01-02"] * 5 + ["2024-01-03"] * 5)
    panel = pd.DataFrame(
        {
            "timestamp": dates,
            "ticker": [f"S{i}" for i in range(5)] * 2,
            # Reverse the second-day ordering; both days must still have Q1..Q5.
            "factor": [1, 2, 3, 4, 5, 5, 4, 3, 2, 1],
        }
    )
    labels, metadata = _partition_panel_by_formula_value_within_date(
        panel=panel,
        formula_name="factor",
        n_quantiles=5,
        polarity="higher_is_more_true",
        require_full_quantiles=True,
    )
    assert labels.tolist() == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q5", "Q4", "Q3", "Q2", "Q1"]
    assert metadata["n_binned_dates"] == 2
    assert metadata["quantile_counts"] == {"Q1": 2, "Q2": 2, "Q3": 2, "Q4": 2, "Q5": 2}

    ohlcv = _toy_ohlcv()
    factor = pd.Series(np.arange(len(ohlcv), dtype=float), index=ohlcv.index)
    agent = ValidationAgent(model="offline-test", n_quantiles=5)
    agent._llm_judge_obs_support = lambda **_: LLMJudgment(
        verdict="PASS",
        reasoning="Bogus semantic pass.",
        checks={
            "location_involved": True,
            "tail_amplified": True,
            "multi_stat_consistent": True,
            "no_contradiction": False,
        },
    )
    result = agent.validate_formula(
        formula={"name": "factor", "obs_id": "O1", "obs_description": "intraday recovery"},
        ohlcv_df=ohlcv,
        formula_values=factor,
    )
    assert result.verdict == "FAIL"
    assert result.deterministic_checks["no_contradiction"] is False


def test_outer_memory_excludes_definitions_thresholds_and_raw_backtests() -> None:
    memory = create_hypothesis_memory_entry(
        stage4_summary={
            "all_combinations": [
                {
                    "formula_names": ["F_A", "F_B"],
                    "optimal_thresholds": {"F_A": 0.9},
                    "outsample": {"return": {"information_ratio": 1.2}},
                }
            ]
        },
        hypothesis={"hypotheses": [{"hypothesis_id": "H1", "behavioral_description": "secret detail"}]},
        observation_plan={"observations": [{"description": "Recovery after selling"}]},
        formula_bundle={"formulas": [{"name": "F_A", "definition": "close - open"}]},
    )
    assert memory["hypotheses"] == [{"hypothesis_id": "H1"}]
    assert memory["formula_names"] == ["F_A", "F_B"]
    assert memory["average_information_ratio"] == pytest.approx(1.2)
    assert "optimal_thresholds" not in memory
    assert "secret detail" not in str(memory)
    assert "close - open" not in str(memory)
