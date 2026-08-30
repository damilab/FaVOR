# FaVOR

FaVOR (Factor Validation through Observable Reasoning) is an LLM-based framework for hypothesis-driven factor mining. Its central contribution is to validate whether a generated formula measures its intended market condition before using it in trading evaluation.

This repository is a paper-focused source release. It contains the executable FaVOR core, not the historical experiment vault, raw market data, API credentials, model weights, or large per-run artifacts.

## Framework at a glance

    Market insight
        |
        v
    Stage 1 — Decomposition
    hypothesis -> observable conditions -> candidate factor formulas
        |
        v
    Stage 2 — Factor-level validation
    date-wise factor bins -> deterministic statistics A-C + semantic check D
        |
        v
    Stage 3 — Integration
    validated factors -> date-wise joint conditions -> cross-ticker screening
        |
        v
    Optimization and backtesting
    validation-period native-Qlib threshold selection -> held-out Qlib evaluation

The code retains Optimization and Backtesting as operational Stage 4 because it is a distinct runtime module. In the paper's three-stage presentation, it is the final execution/evaluation part of Stage 3. See docs/FRAMEWORK.md for the exact paper-to-code mapping.

## Repository layout

    favor/                  executable core, kept close to its validated import graph
      agent/                hypothesis, observation, formula, and validation agents
      prompts/              prompts used by the four paper-facing agents
      run/pipeline/         decomposition, validation, integration, and backtesting
      schemas/              structured agent outputs and validation contracts
      coder/                factor-expression backend and CoSTEER support code
    scripts/run_favor.py    paper-facing CLI for the canonical pipeline
    scripts/run_stability.py Appendix-F 10 x 3 repeated-run protocol
    configs/runtime.env.example
    docs/                   framework, data, release, security, and provenance notes
    third_party/            retained upstream license text

## Quick start

1. Create a Python 3.10+ environment and install the core dependencies.

       python -m venv .venv
       . .venv/bin/activate
       pip install -r requirements.txt

2. Create .env from configs/runtime.env.example and provide an OpenAI-compatible API key. Do not commit that file.

3. Install and prepare Qlib-format daily OHLCV data, then set FAVOR_QLIB_PROVIDER_URI_CN or FAVOR_QLIB_PROVIDER_URI_US when the data is not at the default Qlib path. The release does not redistribute market data.

4. Run the accepted-paper profile. Omitting `--outer-loop` uses the paper's
   three outer iterations; specify `--outer-loop 0` for a diagnostic one-pass run.

       python scripts/run_favor.py \
         --market cn \
         --profile paper_2026 \
         --concept "Following a sharp sell-off, stocks that recover intraday may exhibit short-term rebound pressure."

5. Run the Appendix-F stability protocol (10 independent full runs, 3 outer
   iterations each). The manifest records every seed and failed replicate.

       python scripts/run_stability.py \
         --market us \
         --profile paper_2026 \
         --concept "Following a sharp sell-off, stocks that recover intraday may exhibit short-term rebound pressure."

Outputs are written below favor/runs/ and are intentionally ignored by Git.

## Important release boundary

This source release is organized around the framework, not presented as a one-command reproduction of every reported number. `configs/paper_2026.yaml` makes the paper contract executable: per-date Stage-2 bins, the A-D gate, q50/q70/q90 integration, native-Qlib Calmar optimization, a fixed q90 reporting mode, and three outer iterations. Exact numerical reproduction still requires the versioned data build, API/model settings, and compact reference artifacts described in docs/DATA_AND_REPRODUCIBILITY.md.

Before publishing, choose a license for the FaVOR-authored code and complete CITATION metadata using the official bibliographic record. See docs/RELEASE_SCOPE.md and LICENSE-DECISION.md.
