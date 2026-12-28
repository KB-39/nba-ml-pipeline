# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 44 | 213.8 | 222.2 | 215.9 | +8.4 |
| 218.0 – 225.5 | 71 | 222.2 | 223.7 | 223.6 | +1.5 |
| 226.0 – 232.5 | 46 | 229.1 | 225.4 | 226.8 | -3.7 |
| 233.0+ | 17 | 235.5 | 226.8 | 236.1 | -8.7 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 54W–33L | 62.1% | +17.70u | +1.7 |
| All 233+ Book Totals (Under edge 4.5+) | 8W–7L | 53.3% | +0.30u | -0.2 |
| All <218 Book Totals (Over edge 4.5+) | 24W–14L | 63.2% | +8.60u | +4.8 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *63.0 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.535 | -4.16 | 14.5 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.409 | -1.48 | 19.5 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 19.170 | -1.93 | 17.0 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 19.143 | -1.92 | 16.9 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.374 | +1.68 | 44.6 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.498 | +3.55 | 46.5 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.385 | +2.98 | 47.6 pts |

