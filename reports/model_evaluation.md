# NBA v3.5 True Calibration Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2490 real NBA games through yesterday

### Direct Point Spread / Margin (RMSE & Empirical SD)
- **Naive Baseline:** 13.69 points
- **v3.5 Direct Spread Model:** 12.99 points (MAE: 10.31 | OOF SD: 13.45)

### Asymmetrical Orthogonal Totals (RMSE & Empirical SD)
- **Naive Baseline:** 15.25 points
- **v3.5 Dedicated Total Model:** 15.27 points (MAE: 12.28 | OOF SD: 16.87)

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2284

*Learned Alphas -> Spread: 366.5 | Total: 601.7*
