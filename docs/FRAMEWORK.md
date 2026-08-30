# Paper-to-code framework map

The paper describes three methodological stages. The source implementation retains a fourth operational module so that threshold optimization and Qlib evaluation can be run, inspected, and reproduced independently.

| Paper stage | Method responsibility | Primary code |
| --- | --- | --- |
| Stage 1: Decomposition | Turn a market insight into a hypothesis, independent observable conditions, and candidate formulas. | favor/agent/hypothesis_agent.py, favor/agent/observation_agent.py, favor/agent/formula_agent.py, favor/run/pipeline/stage1.py |
| Stage 2: Factor-level validation | Rank stocks within every date into Q1–Q5, aggregate raw OHLCV evidence, enforce statistical A–C in Python, and use the LLM only for semantic D. | favor/agent/validation_agent.py, favor/prompts/validation_agent_prompts.py, favor/run/pipeline/stage2.py |
| Stage 3: Integration | Select one validated factor per condition, apply common q50/q70/q90 cross-sectional selectivity, and retain a combination only at the fixed cross-ticker pass-rate gate. | favor/agent/hypothesis_validation_agent.py, favor/run/pipeline/stage3.py |
| Stage 3: Optimization and backtesting | Optimize factor-specific thresholds on validation data with the same native Qlib TopkDropout execution used for test evaluation. Calmar uses active net return and portfolio-NAV MDD. Kept as operational Stage 4 in code. | favor/run/pipeline/stage4.py, favor/run/pipeline/strategy.py |

## Control flow

    run_pipeline.py
      -> run/main.py
        -> stage1.py
        -> stage2.py
        -> refinement_2to1.py when a formula fails validation
        -> stage3.py
        -> stage4.py

The optional outer loop in refinement_4to1.py feeds bounded aggregate outcomes back to hypothesis generation: hypothesis IDs, observation descriptions, formula names, and one average information ratio. It is a search/refinement mechanism, not independent held-out evaluation.

## Accepted-paper alignment boundary

The historical source defaults are retained as source provenance. Run scripts/run_favor.py with --profile paper_2026 to apply the published configuration below without changing those defaults:

| Item | Current core default | Final-paper table |
| --- | --- | --- |
| Train / validation / test split | 2015-2019 / 2020 / 2021-2025 | 2022-2023 / 2024 / 2025 |
| Stage 2 partition / final gate | global pool / LLM verdict | per-date cross-section / code-enforced A-D |
| Stage 3 strictness / selection | per-ticker random grid / A OR B | date-wise q50, q70, q90 / pass-rate >= 0.5 |
| Stage 4 objective / execution | proxy information ratio / fallback allowed | native-Qlib Calmar / no fallback |
| Main holding horizon | 5 days | 7 days for the reported main result |
| Default strategy / stop loss / workers | TriggerExit / -5% / sequential | TopkDropout / disabled / 4 combo workers |

The profile applies these runtime values, including a native-Qlib Calmar branch and common q90 fixed-signal report. Agent temperatures are already fixed in the paper-facing agent implementations and are recorded as profile metadata. Exact table reproduction still requires the data build, model/API settings, and reference artifacts to be frozen together.
