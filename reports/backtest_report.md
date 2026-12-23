# 🧪 Phase 2 Walk-Forward Backtest & Shrinkage Audit

## 1. Real Historical Line Audit (Fav/Dog & Policy Simulations)

### Favorites vs. Underdogs ATS by Edge Bucket

| Segment | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| FAV (2.0–3.9) | 22W–14L | 61.1% | +6.70u | +16.9% |
| FAV (4.0–5.9) | 14W–9L | 60.9% | +3.99u | +15.8% |
| FAV (6.0–7.9) | 9W–5L | 64.3% | +3.51u | +22.8% |
| FAV (8.0+) | 18W–5L | 78.3% | +12.51u | +49.4% |
| FAV (All 2.0+) | 63W–33L | 65.6% | +26.71u | +25.3% |
| DOG (2.0–3.9) | 8W–4L | 66.7% | +3.44u | +26.1% |
| DOG (4.0–5.9) | 6W–8L | 42.9% | -2.94u | -19.1% |
| DOG (6.0–7.9) | 9W–11L | 45.0% | -3.15u | -14.3% |
| DOG (8.0+) | 13W–14L | 48.1% | -2.26u | -7.6% |
| DOG (All 2.0+) | 36W–37L | 49.3% | -4.91u | -6.1% |

### Favorites vs. Underdogs by Book Line Magnitude

| Book Spread | Fav ATS | Dog ATS |
| :--- | :---: | :---: |
| Small (0.5–3.5) | 12W–7L | 63.2% | +4.15u | +19.9% | 22W–16L | 57.9% | +4.33u | +10.4% |
| Medium (4.0–7.5) | 17W–9L | 65.4% | +7.15u | +25.0% | 11W–14L | 44.0% | -4.53u | -16.5% |
| Large (8.0+) | 34W–17L | 66.7% | +15.41u | +27.5% | 3W–7L | 30.0% | -4.71u | -42.8% |

### Totals Over vs. Under (Since Nov 30)

| Segment | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| OVER 2.5–4.4 | 6W–5L | 54.5% | +0.56u | +4.6% |
| OVER 4.5+ | 28W–16L | 63.6% | +10.35u | +21.4% |
| UNDER 2.5–4.4 | 7W–7L | 50.0% | -0.67u | -4.4% |
| UNDER 4.5+ | 21W–15L | 58.3% | +4.48u | +11.3% |

### Policy Counterfactuals (Real Historical Lines)

| Policy | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| Current Spreads (All 2.0+) | 99W–71L | 58.2% | +20.70u | +11.1% |
| Asymmetric Spreads (Fav 2.0+ or Dog 6.0+) | 85W–59L | 59.0% | +20.20u | +12.8% |
| Favorites Only (Fav 2.0+) | 63W–33L | 65.6% | +26.71u | +25.3% |
| Current Totals (All 2.5+, Nov 30+) | 62W–43L | 59.0% | +14.72u | +12.7% |
| Strict Totals (4.5+, Nov 30+) | 49W–31L | 61.3% | +14.83u | +16.9% |

## 2. Out-of-Sample Walk-Forward Model Bake-Off

| Experiment | 2025-26 Spread RMSE | 2026-27 Spread RMSE | 2026-27 De-Shrunk | 2025-26 Total RMSE | 2026-27 Total RMSE | OOF Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v3.5 Baseline | 12.995 | 15.035 | 15.056 | 15.270 | 21.335 | 0.864 |
| + Winsorized Outliers | 12.993 | 15.034 | 15.057 | 15.275 | 21.318 | 0.870 |
| + Def Four Factors & Splits | 12.983 | 15.187 | 15.141 | 15.469 | 19.703 | 0.809 |
| + Winsorized + Four Factors + Splits | 12.971 | 15.180 | 15.147 | 15.473 | 19.679 | 0.845 |
| + Lower Alpha Grid + Phase 2 | 12.978 | 15.173 | 15.136 | 15.473 | 19.679 | 0.823 |

### 3. Ridge Spread Magnitude Calibration Check (2025-26 OOF)

*Baseline Learned Spread Alpha: `289.4` | OOF Regression: `Actual = +0.65 + 0.864 * ML_SPREAD`*

| |ML_SPREAD| Bucket | Count | Mean |Pred| | Mean |Actual| (Signed Align) |
| :--- | :---: | :---: | :---: |
| 0 – 3 pts | 456 | 1.52 | 0.93 |
| 3 – 6 pts | 378 | 4.35 | 5.13 |
| 6 – 9 pts | 157 | 7.31 | 6.13 |
| 9+ pts | 41 | 10.76 | 11.27 |
