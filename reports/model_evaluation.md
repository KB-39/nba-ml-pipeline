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

### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV)
- **Period Sample:** 402 real games
- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `None` -> Dedicated `1Q_TOT` RMSE `None` (MAE: `None` | OOF SD: `8.095` | t df=`28.94`, scale=`7.801`)
- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `None` -> Dedicated `1H_TOT` RMSE `None` (MAE: `None` | OOF SD: `11.679` | t df=`16.89`, scale=`10.959`)

### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)
- **Spread (`n=319`):** `w_sp = 0.215` *(MSE Book: `195.39` -> Blend: `194.52`)* | Diagnostic: Same-SU `0.495` vs SU-Flip `0.055`
- **Totals (`n=211`, v2.5+):** `w_tot = 0.445` *(MSE Book: `273.8` -> Blend: `273.6`)*
- **Moneyline (`n=182`):** `w_ml = 0.1` *(Log-Loss Book: `0.6068` -> Blend: `0.6125`)*

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2284

*Learned Alphas -> Spread: 366.5 | Total: 474.8*
