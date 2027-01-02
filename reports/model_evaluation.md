# NBA v6.0 True Calibration & Market-Weight Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2543 real NBA games through yesterday *(Totals 2.5x recency-weighted)*

### Direct Point Spread / Margin (RMSE & Student-t Tails)
- **Naive Baseline:** 13.69 points
- **Spread Model:** 12.99 points (MAE: 10.31 | OOF SD: 13.52)
- **Fitted Student-t:** `df = 50.0` | `scale = 13.296`

### Winsorized Orthogonal Totals (Reg Student-t + OT Mixture)
- **Naive Baseline:** 15.25 points
- **Total Model:** 14.99 points (MAE: 12.07 | OOF SD: 16.11)
- **OT Mixture (0 OT games):** `p_ot = 5.8%` | `ot_add = +22.0 pts` | `reg_df = 30.84` | `reg_scale = 15.578` | `ot_sd = 18.0`
- **+15 pt Right-Tail Log-Loss:** Gaussian `0.4491` vs OT-Mixture `0.4525`

### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)
- **Spread (`n=318`):** `w_sp = 0.215` *(MSE Book: `195.83` -> Blend: `194.09`)* | Diagnostic: Same-SU `0.525` vs SU-Flip `0.055`
- **Totals (`n=210`, v2.5+):** `w_tot = 0.445` *(MSE Book: `275.01` -> Blend: `271.99`)*
- **Moneyline (`n=181`):** `w_ml = 0.12` *(Log-Loss Book: `0.609` -> Blend: `0.6139`)*

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2284

*Learned Alphas -> Spread: 366.5 | Total: 474.8*
