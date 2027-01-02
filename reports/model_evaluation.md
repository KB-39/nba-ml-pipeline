# NBA v6.0 True Calibration & Market-Weight Evaluation

**Out-of-Sample Training:** 2024-25 (1021 real games)
**Out-of-Sample Holdout:** 2025-26 (1032 real games)
**Production Fit Total:** 2549 real NBA games through yesterday *(Totals 2.5x recency-weighted)*

### Direct Point Spread / Margin (RMSE & Student-t Tails)
- **Naive Baseline:** 13.69 points
- **Spread Model:** 13.00 points (MAE: 10.31 | OOF SD: 13.53)
- **Fitted Student-t:** `df = 50.0` | `scale = 13.313`

### Winsorized Orthogonal Totals (Reg Student-t + OT Mixture)
- **Naive Baseline:** 15.25 points
- **Total Model:** 14.99 points (MAE: 12.07 | OOF SD: 16.09)
- **OT Mixture (18 OT games):** `p_ot = 2.0%` | `ot_add = +19.8 pts` | `reg_df = 50.0` | `reg_scale = 15.638` | `ot_sd = 21.904`
- **+15 pt Right-Tail Log-Loss:** Gaussian `0.4522` vs OT-Mixture `0.4524`

### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV Gate)
- **Period Sample:** 496 real games
- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `None` vs Ridge `None` (Active: `False` | MAE: `None` | OOF SD: `8.015` | t df=`50.0`, scale=`8.248`)
- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `None` vs Ridge `None` (Active: `False` | MAE: `None` | OOF SD: `11.903` | t df=`50.0`, scale=`12.014`)

### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)
- **Spread (`n=324`):** `w_sp = 0.195` *(MSE Book: `196.4` -> Blend: `196.25`)* | Diagnostic: Same-SU `0.45` vs SU-Flip `0.055`
- **Totals (`n=216`, v2.5+):** `w_tot = 0.46` *(MSE Book: `269.41` -> Blend: `268.47`)*
- **Moneyline (`n=187`):** `w_ml = 0.08` *(Log-Loss Book: `0.6068` -> Blend: `0.6097`)*

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2285

*Learned Alphas -> Spread: 387.5 | Total: 474.8*
