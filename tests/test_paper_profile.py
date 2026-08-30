from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from run.config import RDConfig
from run.objectives import optimization_score
from run.pipeline.stage4 import _calculate_paper_calmar_metrics
from run.profiles import ProfileError, apply_named_profile, apply_profile


def test_paper_profile_applies_published_runtime_values() -> None:
    cfg = RDConfig()
    metadata = apply_named_profile(cfg, "paper_2026")

    assert metadata["name"] == "paper_2026"
    assert cfg.data_split.train_start == "2022-01-01"
    assert cfg.data_split.train_end == "2023-12-31"
    assert cfg.data_split.val_start == "2024-01-01"
    assert cfg.data_split.test_end == "2025-12-31"
    assert cfg.stage3.strictness_grid == {"q50": 0.5, "q70": 0.7, "q90": 0.9}
    assert cfg.stage3.use_random_grid is False
    assert cfg.stage2.partition_mode == "within_date"
    assert cfg.stage2.require_full_quantiles is True
    assert cfg.stage3.selectivity_partition_mode == "within_date"
    assert cfg.stage3.monotonicity_threshold == 0.8
    assert cfg.stage3.use_hypothesis_horizon is False
    assert cfg.stage4.optimization_objective == "calmar"
    assert cfg.stage4.optuna_execution_mode == "native_qlib"
    assert cfg.stage4.require_native_qlib is True
    assert cfg.stage4.horizon_days == 7
    assert cfg.stage4.use_hypothesis_horizon is False
    assert cfg.stage4.native_strategy == "topk_dropout"
    assert cfg.stage4.stop_loss_threshold is None
    assert cfg.stage4.entry_confirm_rule == "none"
    assert cfg.stage4.parallelize_combinations is True
    assert cfg.stage4.n_processes == 4
    assert cfg.refinement.max_outer_iterations == 3


def test_profile_rejects_unknown_runtime_field(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "name: bad\ndescription: bad\nconfig:\n  stage4:\n    not_a_setting: 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ProfileError, match="not_a_setting"):
        apply_profile(RDConfig(), path)


def test_objective_scores_are_finite_and_explicit() -> None:
    metrics = {
        "information_ratio": 1.25,
        "ann_return": 0.12,
        "max_drawdown": -0.24,
    }
    assert optimization_score(metrics, "information_ratio") == 1.25
    assert optimization_score(metrics, "calmar") == 0.5
    assert optimization_score({"information_ratio": float("nan")}, "information_ratio") == -999.0

    with pytest.raises(ValueError, match="Unsupported"):
        optimization_score(metrics, "sharpe")


def test_paper_calmar_uses_active_return_and_portfolio_nav_drawdown() -> None:
    portfolio = pd.Series([0.10, -0.20, 0.10])
    benchmark = pd.Series([0.01, 0.00, 0.01])

    result = _calculate_paper_calmar_metrics(
        portfolio_net_returns=portfolio,
        benchmark_returns=benchmark,
    )

    expected_active_growth = 1.09 * 0.80 * 1.09
    expected_ar = expected_active_growth ** (252 / 3) - 1.0
    assert result["annualized_active_return"] == pytest.approx(expected_ar)
    assert result["portfolio_max_drawdown"] == pytest.approx(-0.20)
    assert result["calmar"] == pytest.approx(expected_ar / 0.20)
