"""Pure scoring functions used by Stage 4 threshold selection."""

from __future__ import annotations

import math
from typing import Mapping


SUPPORTED_OBJECTIVES = frozenset({"information_ratio", "calmar"})


def optimization_score(metrics: Mapping[str, float], objective: str) -> float:
    """
    Return a finite scalar score for Optuna threshold selection.

    For the published Calmar objective, Stage 4 supplies an explicit ``calmar``
    value built from active net return and portfolio-NAV drawdown. The legacy
    annual-return/MDD fallback is retained for non-paper callers.
    """
    normalized = objective.strip().lower()
    if normalized not in SUPPORTED_OBJECTIVES:
        raise ValueError(
            f"Unsupported optimization objective: {objective!r}. "
            f"Expected one of {sorted(SUPPORTED_OBJECTIVES)}."
        )

    if normalized == "information_ratio":
        score = float(metrics.get("information_ratio", 0.0))
    else:
        if "calmar" in metrics:
            score = float(metrics["calmar"])
        else:
            ann_return = float(metrics.get("ann_return", 0.0))
            max_drawdown = float(metrics.get("max_drawdown", 0.0))
            score = ann_return / max(abs(max_drawdown), 1e-6)

    return score if math.isfinite(score) else -999.0
