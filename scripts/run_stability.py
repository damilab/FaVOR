#!/usr/bin/env python3
"""Run the paper's repeated full-pipeline stability protocol.

The script records one manifest row per independent full run. It does not claim
bitwise reproducibility: an LLM/provider must support the OpenAI-compatible
``seed`` parameter for the supplied seed to control decoding.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FaVOR repeated stability experiments.")
    parser.add_argument("--market", choices=("cn", "us"), required=True)
    parser.add_argument("--concept", required=True)
    parser.add_argument("--runs", type=int, default=10, help="Independent full-pipeline runs (paper: 10).")
    parser.add_argument("--outer-loop", type=int, default=3, help="Outer iterations per run (paper: 3).")
    parser.add_argument("--seed-start", type=int, default=2026001)
    parser.add_argument("--profile", choices=("paper_2026",), default="paper_2026")
    return parser.parse_args()


def _mean_oos_information_ratio(result: dict[str, Any]) -> float | None:
    stage4 = result.get("stage4") or {}
    combinations = (stage4.get("summary") or {}).get("all_combinations") or []
    values = []
    for combination in combinations:
        value = (combination.get("outsample") or {}).get("return", {}).get("information_ratio")
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return statistics.fmean(values) if values else None


def main() -> None:
    args = parse_args()
    if args.runs < 1 or args.outer_loop < 1:
        raise SystemExit("--runs and --outer-loop must both be positive.")

    repository_root = Path(__file__).resolve().parents[1]
    core_root = repository_root / "favor"
    sys.path.insert(0, str(core_root))
    os.chdir(core_root)
    os.environ["MARKET"] = args.market

    from run.config import load_rd_config
    from run.main import run_outer_loop
    from run.profiles import apply_named_profile

    manifest_rows: list[dict[str, Any]] = []
    run_prefix = datetime.now(timezone.utc).strftime("stability_%Y%m%dT%H%M%SZ")
    for replicate in range(1, args.runs + 1):
        seed = args.seed_start + replicate - 1
        run_id = f"{run_prefix}_r{replicate:02d}"
        os.environ["FAVOR_LLM_SEED"] = str(seed)
        os.environ["FAVOR_RUN_ID"] = run_id

        cfg = load_rd_config()
        profile = apply_named_profile(cfg, args.profile)
        cfg.refinement.enable_outer_loop = True
        cfg.refinement.max_outer_iterations = args.outer_loop

        row: dict[str, Any] = {
            "replicate": replicate,
            "seed": seed,
            "run_id": run_id,
            "profile": profile["name"],
            "outer_loop_iterations": args.outer_loop,
            "status": "failed",
        }
        try:
            result = run_outer_loop(
                concept=args.concept,
                cfg=cfg,
                max_outer_iterations=args.outer_loop,
            )
            row.update(
                {
                    "status": "completed",
                    "final_run_id": result.get("run_id", run_id),
                    "mean_oos_information_ratio": _mean_oos_information_ratio(result),
                }
            )
        except Exception as exc:  # Preserve failed replicates in the manifest.
            row["error"] = f"{type(exc).__name__}: {exc}"
        manifest_rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    manifest = {
        "protocol": "FaVOR Appendix F repeated full-pipeline stability run",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "market": args.market,
        "concept": args.concept,
        "profile": args.profile,
        "n_replicates": args.runs,
        "outer_loop_iterations": args.outer_loop,
        "seed_parameter": "FAVOR_LLM_SEED / OpenAI-compatible chat-completions seed",
        "rows": manifest_rows,
    }
    output_path = core_root / "runs" / f"{run_prefix}_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Stability manifest: {output_path}")


if __name__ == "__main__":
    main()
