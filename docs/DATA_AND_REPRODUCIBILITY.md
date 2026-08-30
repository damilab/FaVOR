# Data and reproducibility

FaVOR operates on daily OHLCV panel data through Qlib. No raw market data, vendor archive, model weight, API response, or full historical run is included in this release.

## Required inputs

| Market | Default provider URI | Benchmark | Required fields |
| --- | --- | --- | --- |
| CSI 500 | ~/.qlib/qlib_data/cn_data | SH000905 | open, high, low, close, volume, factor |
| S&P 500 | ~/.qlib/sh_sp500_qlib | ^GSPC | open, high, low, close, volume, factor |

Set FAVOR_QLIB_PROVIDER_URI_CN or FAVOR_QLIB_PROVIDER_URI_US when the data is stored elsewhere. The U.S. loader also expects the source CSV directory configured by the Qlib workflow for the instrument list.

## Causal boundary

Stage 2 and Stage 3 use the training period for factor validation and structural screening. In the paper profile, Stage 2 ranks the stock universe separately on every date; Stage 3 applies its common selectivity to date-wise cross-sectional ranks. Threshold selection belongs to the validation period, where every paper-profile Optuna trial uses native Qlib TopkDropout with the configured costs. Final portfolio metrics must be reported only on the test period. The Calmar objective uses annualized active net return and MDD from the portfolio's own compounded net wealth.

Outer-loop feedback is a bounded search record (hypothesis IDs, observation descriptions, formula names, and one average information ratio). It is not independent out-of-sample evidence. `scripts/run_stability.py` implements the Appendix-F 10 x 3 repeated-run protocol and writes a seed/run manifest; LLM seed control still depends on the selected provider supporting OpenAI-compatible `seed`.

## What a reproducible release still needs

1. A versioned data-preparation script with upstream data terms and checksums.
2. A frozen environment lock file and the exact Qlib build. environment.yml specifies the supported Python baseline; a fully resolved lock file is still required for archival reproduction.
3. The camera-ready configuration profile, including agent temperatures, strategy, objective, and seed protocol.
4. Compact, redistributable aggregate outputs and a manifest linking each reported table/figure to its generating command.

Do not upload raw market data or derived per-ticker artifacts until redistribution rights have been confirmed.
