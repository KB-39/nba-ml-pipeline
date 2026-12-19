# NBA v3.5 True Calibration Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2444 real NBA games through yesterday

### Direct Point Spread / Margin (RMSE)
- **Naive Baseline:** 13.71 points
- **v3.5 Direct Spread Model:** 13.00 points

### Orthogonal Game Totals (RMSE)
- **Naive Baseline:** 15.27 points
- **v3.5 Orthogonal Total Model:** 15.18 points

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2282

*Learned Alphas -> Spread: 464.2 | Orthogonal Total: 362.1*
