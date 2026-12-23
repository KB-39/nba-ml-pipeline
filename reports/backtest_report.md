# 🧪 Phase 2 Walk-Forward Backtest & 1-by-1 Ablation

## 1. Real Historical Line Audit (Counterfactuals & ML Splits)

### Favorites vs. Underdogs by Book Line Magnitude

| Book Spread | Fav ATS | Dog ATS |
| :--- | :---: | :---: |
| Small (0.5–3.5) | 12W–7L • 63.2% • +4.30u • +20.6% | 22W–16L • 57.9% • +4.40u • +10.5% |
| Medium (4.0–7.5) | 20W–13L • 60.6% • +5.70u • +15.7% | 12W–17L • 41.4% • -6.70u • -21.0% |
| Large (8.0+) | 42W–19L • 68.9% • +21.10u • +31.4% | 3W–7L • 30.0% • -4.70u • -42.7% |

### ML Value Picks Breakdown (Fav vs. Dog & EV Bucket)

| ML Segment | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| ML Favorite Picks (-Odds) | 7W–5L | 58.3% | -0.13u | -1.0% |
| ML Underdog Picks (+Odds) | 11W–18L | 37.9% | -0.50u | -1.6% |
| ML Edge 2.5% – 3.9% | 0W–1L | 0.0% | -1.18u | -107.3% |
| ML Edge 4.0%+ | 18W–22L | 45.0% | +0.55u | +1.2% |
| All ML Value Picks | 18W–23L | 43.9% | -0.63u | -1.4% |

### Policy Counterfactuals (All-History Real Lines)

| Policy | Record | Win % | Net Units | ROI |
| :--- | :---: | :---: | :---: | :---: |
| v3.5 Spreads (All 2.0+) | 111W–80L | 58.1% | +23.00u | +10.9% |
| v4.0 Clean Spreads (Favs + Small Dogs <4.0) | 36W–25L | 59.0% | +8.50u | +12.7% |
| Filtered +4.0+ Dogs Only | 75W–55L | 57.7% | +14.50u | +10.1% |
| v3.5 Totals (2.5+, Nov 30+) | 62W–43L | 59.0% | +14.72u | +12.7% |
| v4.0 Strict Totals (4.5+, Nov 30+) | 49W–31L | 61.3% | +14.83u | +16.9% |

## 2. 1-by-1 Totals & Winsorization Ablation Bake-Off

| Experiment | 25-26 SP RMSE | 26-27 SP RMSE | 25-26 TOT RMSE | 26-27 TOT RMSE (All) | 26-27 TOT (Nov 15+) | TOT Alpha |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v3.5 Baseline | 12.995 | 15.035 | 15.270 | 21.335 | 21.427 | 474.8 |
| + Winsorized Outliers | 12.993 | 15.034 | 15.275 | 21.318 | 21.428 | 474.8 |
| + Win + COMB_OREB_PCT | 12.993 | 15.034 | 15.314 | 19.893 | 19.103 | 474.8 |
| + Win + COMB_OPP_EFG_ALLOWED | 12.993 | 15.034 | 15.401 | 21.113 | 21.321 | 474.8 |
| + Win + REST_ADV (Totals) | 12.993 | 15.034 | 15.310 | 21.286 | 21.395 | 474.8 |
| + Win + All 3 Totals FF/Rest | 12.993 | 15.034 | 15.473 | 19.679 | 18.946 | 601.7 |
