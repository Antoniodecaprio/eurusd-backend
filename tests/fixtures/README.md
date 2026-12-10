# FRED macro test snapshot

This small fixed snapshot is used only by loader and formula unit tests. It is not a model-training dataset and must not be used to claim forecast accuracy.

## Series and sources

- `CPIAUCSL`: US CPI, monthly, seasonally adjusted. FRED table: https://fred.stlouisfed.org/data/CPIAUCSL
- `CP0000EZCCM086NEST`: Euro-area HICP, monthly, not seasonally adjusted. FRED/Eurostat table: https://fred.stlouisfed.org/data/CP0000EZCCM086NEST
- `DEXUSEU`: daily USD per EUR reference rate. FRED/Federal Reserve table: https://fred.stlouisfed.org/data/DEXUSEU

The CPI and HICP rows in this sample are published observations for January-April 2015. The FX rows are selected daily observations for the same period. The FX sample is intentionally sparse: the loader test checks that the available daily observations are aggregated to monthly means; it does not assert that a sparse sample mean equals the official full-month mean.

## Vintage limitation

This file is a fixed snapshot of the currently displayed FRED table values, not a point-in-time ALFRED vintage extract. It is appropriate for deterministic transformation and formula tests only. Historical backtests must use ALFRED vintage observations with their real-time availability dates. The ALFRED mechanics tests separately exercise vintage filtering and must not be treated as evidence of historical forecast performance.

## CPI normalization

January 2015 is the common reference month. The current one-calendar-month publication-lag approximation maps that observation to February 2015; the rebased US CPI and Euro-area HICP should both equal 100 in that aligned month. This is a normalization convention, not a claim that CPI releases were published on the same day.
