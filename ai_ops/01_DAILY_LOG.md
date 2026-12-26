# V6 Daily Modification Journal

## 2026-12-26 — V6 baseline registration and T01 activation
- Scope: Register the user-supplied six-tab baseline, establish WIP=1 lock, and begin T01 only.
- Credits: Not independently metered by the available tools; do not claim a numeric spend.
- Files committed: `ai_ops/00_STATE_INDEX.md`, `ai_ops/01_DAILY_LOG.md`, `ai_ops/02_BACKLOG.yaml`, `ai_ops/03_UI_REGISTRY.md`, `ai_ops/04_KNOWLEDGE_SOURCES.md`, `ai_ops/05_MODEL_DIAGNOSTICS.md`, `ai_ops/06_ACTIVE_TASK.md`.
- Frontend visible impact: None.
- UI screenshot required next run: No, unless T01 changes Validation UI/API contract.
- Deployment identity: `Antoniodecaprio/eurusd-backend`, branch `v6-development`; Render `EURUSD-V6-staging`.
- Independently checked: Render memory usage approximately 482–484 MB against 512 MiB limit during the sampled 2026-12-26 interval. The V6 runtime guard uses a 64 MB safety reserve and emits the supplied reservation rejection.
- Source findings: `v6/runtime_guard.py` implements the single-slot heavy-work gate and per-route memory estimates. `v6/forecast_api.py` imports NumPy and pandas at module import time and contains validation handlers; this is a candidate baseline-memory contributor, not yet a proven root cause.
- Not yet established: Which imports, caches, dataframes, model objects, or native allocations account for the persistent RSS. No code fix has been applied or claimed.
- Active task: T01 only. Do not start T02 until T01 passes its full DoD.
- Date reconciliation: The supplied screenshot baseline labels itself 2026-12-29; that date is future relative to this log's actual date, 2026-12-26. The source snapshot is retained as user-reported pending clarification.
