# NBA v3.5 True Calibration Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2458 real NBA games through yesterday

### Direct Point Spread / Margin (RMSE)
- **Naive Baseline:** 13.71 points
- **v3.5 Direct Spread Model:** 13.00 points

### Asymmetrical Orthogonal Totals (RMSE)
- **Naive Baseline:** 15.27 points
- **v3.5 Dedicated Total Model:** 15.17 points

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2286

*Learned Alphas -> Spread: 464.2 | Total: 762.7*
