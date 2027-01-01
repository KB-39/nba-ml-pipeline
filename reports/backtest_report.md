# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit

## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)

### Model Compression by Book Total Bucket (Since Nov 30)

| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 218.0 | 48 | 213.6 | 221.9 | 215.5 | +8.4 |
| 218.0 – 225.5 | 87 | 222.2 | 223.6 | 224.3 | +1.4 |
| 226.0 – 232.5 | 56 | 229.1 | 225.1 | 226.5 | -4.0 |
| 233.0+ | 18 | 235.4 | 226.7 | 235.3 | -8.8 |

### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)

| Segment | Record | Win % | Net Units | Avg Actual - Book |
| :--- | :---: | :---: | :---: | :---: |
| SHOOTOUT_WARN (U233+) | 0W–1L | 0.0% | -1.10u | +16.5 |
| Non-Warn Totals (4.5+) | 62W–35L | 63.9% | +23.50u | +1.0 |
| All 233+ Book Totals (Under edge 4.5+) | 9W–7L | 56.2% | +1.30u | -0.9 |
| All <218 Book Totals (Over edge 4.5+) | 25W–15L | 62.5% | +8.50u | +4.1 |

## 2. Raw vs. Residual Totals Model Bake-Off

| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |
| :--- | :---: | :---: | :---: | :---: |
| *Actual 2026-27 Totals* | *—* | *—* | *—* | *63.0 pts* |
| v3.5 Raw Ridge (Current) | 15.270 | 19.338 | -4.11 | 14.3 pts |
| Low-Alpha Raw Ridge (1..63) | 15.346 | 19.176 | -1.55 | 19.3 pts |
| Raw Ridge + Win + OREB% + Rest | 14.990 | 18.952 | -1.98 | 16.9 pts |
| Raw Ridge + Win + OREB% + 2.5x Wt | 14.990 | 18.931 | -1.94 | 16.3 pts |
| Pure TOT_EFF_PACE_PROJ (0 Ridge) | 17.248 | 21.227 | +1.68 | 44.4 pts |
| Residual Ridge (y - TOT_PROJ) | 17.132 | 26.097 | +3.39 | 48.5 pts |
| Residual Ridge + 2.5x Recency Wt | 17.132 | 25.993 | +2.86 | 48.4 pts |

