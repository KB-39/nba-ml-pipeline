# 🧪 Phase 2 Walk-Forward Backtest & Shrinkage Audit

## 1. Real Historical Line Audit (Fav/Dog & Policy Simulations)

### Favorites vs. Underdogs ATS by Edge Bucket

| Segment | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| FAV (2.0–3.9) | 22W–16L | 57.9% | +4.50u | +10.8% |
| FAV (4.0–5.9) | 19W–10L | 65.5% | +7.89u | +24.7% |
| FAV (6.0–7.9) | 13W–7L | 65.0% | +5.31u | +24.1% |
| FAV (8.0+) | 20W–6L | 76.9% | +13.41u | +46.9% |
| FAV (All 2.0+) | 74W–39L | 65.5% | +31.11u | +25.0% |
| DOG (2.0–3.9) | 8W–4L | 66.7% | +3.44u | +26.1% |
| DOG (4.0–5.9) | 6W–9L | 40.0% | -4.04u | -24.5% |
| DOG (6.0–7.9) | 9W–11L | 45.0% | -3.15u | -14.3% |
| DOG (8.0+) | 14W–16L | 46.7% | -3.46u | -10.5% |
| DOG (All 2.0+) | 37W–40L | 48.1% | -7.21u | -8.5% |

### Favorites vs. Underdogs by Book Line Magnitude

| Book Spread | Fav ATS | Dog ATS |
| :--- | :---: | :---: |
| Small (0.5–3.5) | 12W–7L | 63.2% | +4.15u | +19.9% | 22W–16L | 57.9% | +4.33u | +10.4% |
| Medium (4.0–7.5) | 20W–13L | 60.6% | +5.75u | +15.8% | 12W–17L | 41.4% | -6.83u | -21.4% |
| Large (8.0+) | 42W–19L | 68.9% | +21.21u | +31.6% | 3W–7L | 30.0% | -4.71u | -42.8% |

### Totals Over vs. Under (Since Nov 30)

| Segment | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| OVER 2.5–4.4 | 6W–6L | 50.0% | -0.54u | -4.1% |
| OVER 4.5+ | 28W–16L | 63.6% | +10.35u | +21.4% |
| UNDER 2.5–4.4 | 7W–8L | 46.7% | -1.77u | -10.7% |
| UNDER 4.5+ | 21W–15L | 58.3% | +4.48u | +11.3% |

### Policy Counterfactuals (Real Historical Lines)

| Policy | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| Current Spreads (All 2.0+) | 111W–80L | 58.1% | +22.80u | +10.9% |
| Asymmetric Spreads (Fav 2.0+ or Dog 6.0+) | 97W–67L | 59.1% | +23.40u | +13.0% |
| Favorites Only (Fav 2.0+) | 74W–39L | 65.5% | +31.11u | +25.0% |
| Current Totals (All 2.5+, Nov 30+) | 62W–45L | 57.9% | +12.52u | +10.6% |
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
