# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 39 | 213.7 | 222.7 | 216.6 | +9.0 |
| 218.0 – 225.5 | 60 | 222.3 | 223.9 | 224.0 | +1.6 |
| 226.0 – 232.5 | 43 | 229.1 | 225.2 | 226.9 | -4.0 |
| 233.0+ | 15 | 235.5 | 226.4 | 236.7 | -9.1 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 50W–33L | 60.2% | +13.70u | +1.4 |
| All 233+ Book Totals (Under edge 4.5+) | 7W–7L | 50.0% | -0.70u | +0.6 |
| All <218 Book Totals (Over edge 4.5+) | 22W–14L | 61.1% | +6.60u | +3.9 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *61.4 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.603 | -4.05 | 14.7 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.509 | -1.32 | 19.6 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 19.257 | -1.78 | 17.0 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 19.232 | -1.77 | 17.2 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.505 | +1.86 | 44.7 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.764 | +3.80 | 46.4 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.647 | +3.22 | 47.9 pts |

