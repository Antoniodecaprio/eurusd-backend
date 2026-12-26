# V6 Single-Mishap Lock

WIP limit: 1
Active task: T01
Status: ACTIVE — root-cause investigation in progress
Started: 2026-12-26

## T01 — Render 512 MiB memory pressure / Validation 503

### Scope
Establish why the V6 process holds approximately 482–498 MB RSS before Validation work, then reduce baseline/peak memory without changing the validation experiment or weakening the heavy-work safety gate.

### Guardrails
- Keep one active task only. T02–T08 remain BLOCKED.
- Do not run parallel heavy simulations or multiple validation requests.
- Do not reduce origin count, training history, simulation count, candidate grid, calibration, or output fields silently.
- Do not disable or weaken the 64 MB safety margin.
- Preserve chronological out-of-sample evaluation, no-leakage rules, random-walk baseline and research-only mode.
- No Render plan upgrade, paid resource, environment-secret change, broker action, or production promotion.
- A code push to the V6 branch may auto-deploy to the V6 staging service; verify the exact diff and tests before pushing.

### Evidence so far
- User-reported Validation rejection: `rss=497.5MB estimate=52.6MB available_budget=0.0MB safety_margin=64.0MB limit=512.0MB`.
- Render metrics on 2026-12-26: approximately 482–484 MB RSS against 512 MiB limit.
- `v6/runtime_guard.py` performs single-slot admission control and uses a 64 MB safety reserve.
- `v6/forecast_api.py` imports NumPy and pandas at module import time; candidate only, not established as root cause.

### Definition of done
1. Root cause established with repeatable measurements.
2. Smallest causal fix implemented and committed.
3. Idle RSS below 350 MiB, or a documented evidence-backed alternative meets safe admission with the 64 MiB reserve.
4. H1 validation completes or returns an honest preflight result; no silent truncation.
5. Forecast, AIRE, provider and macro read-path smoke tests pass.
6. Repeated-run memory test shows no unbounded growth.
7. Journal, diagnostics, backlog and this lock updated with exact test results and commit SHA.

### Current state
No fix applied yet. Do not mark complete or start another task until all DoD checks are evidenced.
