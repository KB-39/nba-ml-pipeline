# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 46 | 213.7 | 222.0 | 215.1 | +8.4 |
| 218.0 – 225.5 | 84 | 222.1 | 223.6 | 224.4 | +1.5 |
| 226.0 – 232.5 | 52 | 229.2 | 225.3 | 225.6 | -3.9 |
| 233.0+ | 18 | 235.4 | 226.7 | 235.3 | -8.8 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 61W–34L | 64.2% | +23.60u | +0.9 |
| All 233+ Book Totals (Under edge 4.5+) | 9W–7L | 56.2% | +1.30u | -0.9 |
| All <218 Book Totals (Over edge 4.5+) | 24W–15L | 61.5% | +7.50u | +4.1 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *63.0 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.347 | -4.08 | 14.4 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.190 | -1.53 | 19.3 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 18.965 | -1.96 | 16.9 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 18.944 | -1.92 | 16.3 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.239 | +1.71 | 44.4 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.117 | +3.43 | 48.6 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.013 | +2.90 | 48.6 pts |

