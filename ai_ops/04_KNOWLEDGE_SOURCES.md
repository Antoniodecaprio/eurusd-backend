# Knowledge Sources & Governance

## Uploaded books
The user has uploaded forecasting, financial time-series, probability-model and financial-machine-learning books in this project. Do not re-read raw PDFs for routine engineering sessions. Only use a digest after it has been created and checked under `ai_ops/knowledge/`. No verified digest content was supplied in this baseline, so none is represented here.

## Multispectral / multi-model diagnostics
Candidate orthogonal bands:
- Trend: EMA/ADX/DI.
- Regime/spectral: TAR_SETAR and related regime diagnostics.
- Volatility envelope: ATR and volatility percentile.
- Currency-derived features.
- Macro fair value.
- Behavioral flow.

Promotion rule: a candidate remains diagnostic/provisional and receives no production weight until it beats the zero-drift random-walk baseline on non-overlapping chronological out-of-sample Brier/MAE evaluation, with calibration and data provenance checked.

## Behavioral hypotheses (not established signals)
- Reference-price anchoring and round-number effects.
- Disposition effect and asymmetric first-touch behavior.
- Herding/overreaction conditioned on volatility percentile.
- Point-in-time macro surprise reaction only after timestamp integrity and first-release archives exist.

These are hypotheses from the user-supplied baseline, not verified model effects. No model promotion or consensus-gate changes are authorized by this journal.
