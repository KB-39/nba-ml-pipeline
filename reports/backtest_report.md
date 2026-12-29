# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 44 | 213.8 | 222.2 | 215.9 | +8.4 |
| 218.0 – 225.5 | 76 | 222.1 | 223.7 | 223.6 | +1.5 |
| 226.0 – 232.5 | 48 | 229.2 | 225.4 | 226.4 | -3.8 |
| 233.0+ | 17 | 235.5 | 226.8 | 236.1 | -8.7 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 56W–33L | 62.9% | +19.70u | +1.6 |
| All 233+ Book Totals (Under edge 4.5+) | 8W–7L | 53.3% | +0.30u | -0.2 |
| All <218 Book Totals (Over edge 4.5+) | 24W–14L | 63.2% | +8.60u | +4.8 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *62.9 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.425 | -4.14 | 14.3 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.271 | -1.52 | 19.5 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 19.038 | -1.96 | 16.9 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 19.018 | -1.93 | 16.7 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.280 | +1.68 | 45.1 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.320 | +3.48 | 48.8 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.212 | +2.93 | 49.3 pts |

