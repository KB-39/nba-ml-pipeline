# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 51 | 213.6 | 221.8 | 215.9 | +8.2 |
| 218.0 – 225.5 | 90 | 222.1 | 223.5 | 224.3 | +1.3 |
| 226.0 – 232.5 | 57 | 229.1 | 225.1 | 226.3 | -4.0 |
| 233.0+ | 18 | 235.4 | 226.7 | 235.3 | -8.8 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 66W–36L | 64.7% | +26.40u | +1.0 |
| All 233+ Book Totals (Under edge 4.5+) | 9W–7L | 56.2% | +1.30u | -0.9 |
| All <218 Book Totals (Over edge 4.5+) | 28W–15L | 65.1% | +11.50u | +4.4 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *61.5 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.178 | -3.86 | 14.6 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.020 | -1.36 | 19.1 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 18.800 | -1.78 | 16.7 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 18.780 | -1.73 | 16.3 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.106 | +1.92 | 43.4 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 25.871 | +3.61 | 47.1 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 25.767 | +3.09 | 47.3 pts |

