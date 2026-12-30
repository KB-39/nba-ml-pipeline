# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 45 | 213.6 | 222.1 | 215.1 | +8.5 |
| 218.0 – 225.5 | 78 | 222.1 | 223.7 | 223.8 | +1.6 |
| 226.0 – 232.5 | 50 | 229.2 | 225.3 | 226.0 | -3.9 |
| 233.0+ | 18 | 235.4 | 226.7 | 235.3 | -8.8 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 60W–34L | 63.8% | +22.60u | +1.1 |
| All 233+ Book Totals (Under edge 4.5+) | 9W–7L | 56.2% | +1.30u | -0.9 |
| All <218 Book Totals (Over edge 4.5+) | 24W–15L | 61.5% | +7.50u | +4.1 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *62.5 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.409 | -4.13 | 14.4 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.258 | -1.52 | 19.5 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 19.027 | -1.96 | 16.9 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 19.011 | -1.93 | 16.6 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.229 | +1.68 | 44.8 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.246 | +3.46 | 48.4 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 26.138 | +2.92 | 48.9 pts |

