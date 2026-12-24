# 🧪 Phase 2 Walk-Forward & Season Diagnostics

## 1. Cross-Season Scale Diagnostics (Solving the -9.38 Bias)

| Season | Games | Mean Game Total | Mean ORtg | Mean PACE | Mean OREB | Mean TOV | Mean OREB% | Mean TOT_PROJ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2024-25 | 1021 | 228.16 | 115.39 | 98.82 | 9.97 | 13.91 | 0.458 | 228.01 |
| 2025-26 | 1032 | 227.06 | 114.70 | 98.99 | 9.96 | 13.92 | 0.458 | 227.08 |
| 2026-27 | 437 | 225.15 | 116.88 | 96.36 | 11.85 | 14.27 | 0.544 | 223.35 |

## 2. Real Historical Line Audit

| Policy | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| v3.5 Spreads (All 2.0+) | 118W–83L | 58.7% | +26.70u | +12.1% |
| v4.0 Clean Spreads (Same-SU OR <4.0 Line) | 103W–59L | 63.6% | +38.10u | +21.4% |
| Filtered Watchlist (SU-Flip on 4.0+ Line) | 15W–24L | 38.5% | -11.40u | -26.6% |
| v3.5 Totals (2.5+, Nov 30+) | 63W–46L | 57.8% | +12.39u | +10.3% |
| v4.0 Strict Totals (4.5+, Nov 30+) | 50W–34L | 59.5% | +12.50u | +13.5% |

## 3. Frozen vs. Production Weekly-Expanding Walk-Forward

| Experiment | 25-26 SP | 26-27 SP (Wk) | 25-26 TOT | 26-27 TOT (Frozen) | 26-27 TOT (Wk) | 26-27 Wk Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v3.5 Baseline | 12.995 | 15.149 | 15.270 | 21.360 | 19.603 | -4.05 |
| + Winsorized Outliers | 12.993 | 15.148 | 15.275 | 21.345 | 19.600 | -4.03 |
| + Win + COMB_OREB_PCT | 12.993 | 15.148 | 15.314 | 19.873 | 19.313 | -1.72 |
| + Win + COMB_OPP_EFG_ALLOWED | 12.993 | 15.148 | 15.401 | 21.143 | 19.505 | -3.86 |
| + Win + REST_ADV (Totals) | 12.993 | 15.148 | 15.310 | 21.311 | 19.580 | -3.96 |
| + Win + All 3 Totals FF/Rest | 12.993 | 15.148 | 15.473 | 19.669 | 19.272 | -1.81 |
