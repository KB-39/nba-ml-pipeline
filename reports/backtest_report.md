# 🧪 Phase 2 Walk-Forward & Season Diagnostics

## 1. Cross-Season Scale Diagnostics (Solving the -9.38 Bias)

| Season | Games | Mean Game Total | Mean ORtg | Mean PACE | Mean OREB | Mean TOV | Mean OREB% | Mean TOT_PROJ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2024-25 | 1021 | 228.16 | 115.39 | 98.82 | 9.97 | 13.91 | 0.458 | 228.01 |
| 2025-26 | 1032 | 227.06 | 114.70 | 98.99 | 9.96 | 13.92 | 0.458 | 227.08 |
| 2026-27 | 422 | 225.20 | 116.83 | 96.42 | 11.87 | 14.28 | 0.544 | 223.35 |

## 2. Real Historical Line Audit

| Policy | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| v3.5 Spreads (All 2.0+) | 111W–80L | 58.1% | +23.00u | +10.9% |
| v4.0 Clean Spreads (Same-SU OR <4.0 Line) | 96W–56L | 63.2% | +34.40u | +20.6% |
| Filtered Watchlist (SU-Flip on 4.0+ Line) | 15W–24L | 38.5% | -11.40u | -26.6% |
| v3.5 Totals (2.5+, Nov 30+) | 62W–43L | 59.0% | +14.72u | +12.7% |
| v4.0 Strict Totals (4.5+, Nov 30+) | 49W–31L | 61.3% | +14.83u | +16.9% |

## 3. Frozen vs. Production Weekly-Expanding Walk-Forward

| Experiment | 25-26 SP | 26-27 SP (Wk) | 25-26 TOT | 26-27 TOT (Frozen) | 26-27 TOT (Wk) | 26-27 Wk Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v3.5 Baseline | 12.995 | 14.925 | 15.270 | 21.265 | 19.571 | -4.09 |
| + Winsorized Outliers | 12.993 | 14.924 | 15.275 | 21.248 | 19.569 | -4.07 |
| + Win + COMB_OREB_PCT | 12.993 | 14.924 | 15.314 | 19.822 | 19.288 | -1.71 |
| + Win + COMB_OPP_EFG_ALLOWED | 12.993 | 14.924 | 15.401 | 21.045 | 19.475 | -3.90 |
| + Win + REST_ADV (Totals) | 12.993 | 14.924 | 15.310 | 21.215 | 19.551 | -4.00 |
| + Win + All 3 Totals FF/Rest | 12.993 | 14.924 | 15.473 | 19.616 | 19.248 | -1.79 |
