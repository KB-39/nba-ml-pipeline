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
- **OT Mixture (18 OT games):** `p_ot = 2.0%` | `ot_add = +18.2 pts` | `reg_df = 46.62` | `reg_scale = 15.648` | `ot_sd = 21.781`
- **+15 pt Right-Tail Log-Loss:** Gaussian `0.4491` vs OT-Mixture `0.4494`

### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV)
- **Period Sample:** 490 real games
- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `None` -> Dedicated `1Q_TOT` RMSE `None` (MAE: `None` | OOF SD: `8.097` | t df=`50.0`, scale=`8.008`)
- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `None` -> Dedicated `1H_TOT` RMSE `None` (MAE: `None` | OOF SD: `11.666` | t df=`50.0`, scale=`11.482`)

### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)
- **Spread (`n=321`):** `w_sp = 0.19` *(MSE Book: `196.42` -> Blend: `196.15`)* | Diagnostic: Same-SU `0.45` vs SU-Flip `0.055`
- **Totals (`n=213`, v2.5+):** `w_tot = 0.455` *(MSE Book: `271.86` -> Blend: `271.25`)*
- **Moneyline (`n=184`):** `w_ml = 0.09` *(Log-Loss Book: `0.6037` -> Blend: `0.6087`)*

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2284

*Learned Alphas -> Spread: 366.5 | Total: 474.8*
