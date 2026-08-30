# Provenance

This release tree was assembled from the local FaVOR revision source, preserving the executable import graph while excluding the experiment vault. The source Git baseline was 7cb6e91; the copied core also includes the local, uncommitted portability changes that make Qlib provider paths and run identifiers configurable through environment variables.

The organizing reference was the supplied FaVOR_ACL_EMNLP_Paper.pdf:

- The paper presents Decomposition, Factor-level Validation, and Integration as its central method.
- The source implementation exposes the final optimization and backtesting work as an operational Stage 4.
- Historical sweeps, dashboards, raw artifacts, and baseline copies were intentionally not transferred.

This is provenance for source organization, not a claim that the copied worktree exactly reproduces every camera-ready table. The configuration gap is recorded in FRAMEWORK.md.
