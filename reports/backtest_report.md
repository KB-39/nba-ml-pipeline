# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 40 | 213.7 | 222.6 | 215.8 | +8.9 |
| 218.0 – 225.5 | 62 | 222.3 | 223.8 | 224.1 | +1.5 |
| 226.0 – 232.5 | 44 | 229.1 | 225.2 | 226.7 | -3.9 |
| 233.0+ | 16 | 235.6 | 226.5 | 235.9 | -9.0 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 51W–33L | 60.7% | +14.70u | +1.2 |
| All 233+ Book Totals (Under edge 4.5+) | 8W–7L | 53.3% | +0.30u | -0.2 |
| All <218 Book Totals (Over edge 4.5+) | 22W–14L | 61.1% | +6.60u | +3.9 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *62.9 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.581 | -4.12 | 14.6 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.475 | -1.41 | 19.5 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 19.228 | -1.87 | 17.0 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 19.201 | -1.86 | 17.1 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.445 | +1.73 | 44.6 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.651 | +3.66 | 47.1 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.536 | +3.09 | 48.6 pts |

