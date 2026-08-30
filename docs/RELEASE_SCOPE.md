# Release scope

Included:

- The executable FaVOR import graph for decomposition, validation, integration, optimization, and backtesting.
- Prompt templates and structured schemas used by those modules.
- A portable CLI, dependency manifest, configuration template, and provenance notices.

Excluded:

- API credentials and local environment files.
- Run directories, LLM traces, logs, dashboards, sweep outputs, and per-ticker detail files.
- Raw market data, Qlib caches, MLflow data, model weights, and large binary artifacts.
- Full copies of comparison baselines. Baselines should be pinned to their upstream revisions and any local changes released as small patches.
- The anonymous review PDF. Add the final archival/camera-ready paper only after its public bibliographic URL and copyright status are confirmed.

The source code was copied into this new directory from the local revision workspace without modifying that frozen workspace.
