#!/usr/bin/env python3
"""Run the canonical FaVOR pipeline without relying on a machine-specific path."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "FaVOR: decompose an economic hypothesis, validate factors, "
            "integrate survivors, then optimize and backtest."
        )
    )
    parser.add_argument("--market", choices=("cn", "us"), required=True)
    parser.add_argument("--concept", required=True, help="Economic market hypothesis in natural language.")
    parser.add_argument(
        "--profile",
        choices=("core-default", "paper_2026"),
        default="paper_2026",
        help="Configuration profile. paper_2026 applies the published method settings.",
    )
    parser.add_argument(
        "--outer-loop",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run N hypothesis-refinement rounds. When omitted, use the selected "
            "profile's published setting (paper_2026: 3). Use 0 for one pass."
        ),
    )
    parser.add_argument(
        "--run-id",
        help="Optional explicit run identifier. Outputs remain under favor/runs/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    core_root = repository_root / "favor"
    sys.path.insert(0, str(core_root))
    os.chdir(core_root)

    os.environ["MARKET"] = args.market
    if args.run_id:
        os.environ["FAVOR_RUN_ID"] = args.run_id

    from run.config import load_rd_config
    from run.main import run_outer_loop, run_pipeline
    from run.profiles import apply_named_profile

    cfg = load_rd_config()
    profile = apply_named_profile(cfg, args.profile)
    print(f"Profile: {profile['name']} — {profile['description']}")
    outer_loop = args.outer_loop
    if outer_loop is None:
        outer_loop = (
            cfg.refinement.max_outer_iterations
            if cfg.refinement.enable_outer_loop
            else 0
        )

    if outer_loop > 0:
        cfg.refinement.enable_outer_loop = True
        cfg.refinement.max_outer_iterations = outer_loop
        result = run_outer_loop(
            concept=args.concept,
            cfg=cfg,
            max_outer_iterations=outer_loop,
        )
    else:
        result = run_pipeline(concept=args.concept, cfg=cfg)

    print(f"Run complete: {result['run_id']}")
    print(f"Artifacts: {core_root / 'runs' / result['run_id']}")


if __name__ == "__main__":
    main()
