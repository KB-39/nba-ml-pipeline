# NBA v4.5 True Calibration Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2495 real NBA games through yesterday *(Totals 2.5x recency-weighted)*

### Direct Point Spread / Margin (RMSE & Empirical SD)
- **Naive Baseline:** 13.69 points
- **v4.5 Direct Spread Model:** 12.99 points (MAE: 10.31 | OOF SD: 13.48)

### Winsorized Orthogonal Totals (+ OREB% + Rest Asymmetry)
- **Naive Baseline:** 15.25 points
- **v4.5 Dedicated Total Model:** 14.99 points (MAE: 12.07 | OOF SD: 16.24)

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2284

*Learned Alphas -> Spread: 366.5 | Total: 601.7*
