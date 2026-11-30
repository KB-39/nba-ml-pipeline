# NBA v2.0 Real-Data Model Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2332 real NBA games through yesterday

### Game Totals (RMSE)
- **Naive Baseline:** 15.06 points
- **v2.0 RidgeCV Model:** 15.04 points

### Margin of Victory / Spread (RMSE)
- **Naive Baseline:** 13.53 points
- **v2.0 RidgeCV Model:** 13.00 points

*Optimal Ridge Alphas Learned: Home=303.9, Away=1.0*
