# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 51 | 213.6 | 221.8 | 215.9 | +8.2 |
| 218.0 – 225.5 | 88 | 222.1 | 223.6 | 224.4 | +1.4 |
| 226.0 – 232.5 | 56 | 229.1 | 225.1 | 226.5 | -4.0 |
| 233.0+ | 18 | 235.4 | 226.7 | 235.3 | -8.8 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 65W–35L | 65.0% | +26.50u | +1.2 |
| All 233+ Book Totals (Under edge 4.5+) | 9W–7L | 56.2% | +1.30u | -0.9 |
| All <218 Book Totals (Over edge 4.5+) | 28W–15L | 65.1% | +11.50u | +4.4 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *62.1 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.283 | -3.87 | 14.5 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.124 | -1.35 | 19.2 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 18.902 | -1.78 | 16.8 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 18.884 | -1.73 | 16.3 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.203 | +1.92 | 43.8 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.000 | +3.61 | 47.7 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 25.895 | +3.09 | 47.8 pts |

