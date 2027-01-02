# NBA v6.0 True Calibration & Market-Weight Evaluation

**Out-of-Sample Training:** 2024-25 (1215 real games)
**Out-of-Sample Holdout:** 2025-26 (1215 real games | Actual SD -> SP: `16.45`, TOT: `19.87`)
**Production Fit Total:** 2926 real NBA games through yesterday *(Totals 2.5x recency-weighted)*

### Direct Point Spread / Margin (RMSE & Student-t Tails)
- **Naive Baseline:** 16.62 points
- **Spread Model:** 15.10 points (MAE: 11.89 | OOF SD: 14.91)
- **Fitted Student-t:** `df = 19.11` | `scale = 14.107`

### Winsorized Orthogonal Totals (Reg Student-t + OT Mixture)
- **Naive Baseline:** 20.21 points
- **Total Model:** 19.30 points (MAE: 15.37 | OOF SD: 19.10)
- **OT Mixture (128 OT games):** `p_ot = 4.4%` | `ot_add = +23.1 pts` | `reg_df = 50.0` | `reg_scale = 18.419` | `ot_sd = 20.408`
- **+15 pt Right-Tail Log-Loss:** Gaussian `0.5117` vs OT-Mixture `0.5127`

### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV Gate)
- **Period Sample:** 2926 real games
- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `8.312` vs Ridge `8.368` (Active: `False` | MAE: `6.592` | OOF SD: `8.279` | t df=`50.0`, scale=`8.329`)
- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `12.359` vs Ridge `12.411` (Active: `False` | MAE: `9.922` | OOF SD: `12.23` | t df=`50.0`, scale=`12.336`)

### Empirical Injury Replacement Multipliers (Ridge Bayesian Closed-Form)
- **Sample:** 148 games with lineup adjustments
- **Spread Multiplier:** `k_sp = 0.297` *(unclipped: `0.297` | RMSE raw: `15.43` -> adj: `15.41`)*
- **Total Multiplier:** `k_tot = 0.353` *(unclipped: `0.353` | RMSE raw: `16.52` -> adj: `16.47`)*

### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)
- **Spread (`n=324`):** `w_sp = 0.195` *(MSE Book: `196.4` -> Blend: `196.25`)* | Diagnostic: Same-SU `0.45` vs SU-Flip `0.055`
- **Totals (`n=216`, v2.5+):** `w_tot = 0.46` *(MSE Book: `269.41` -> Blend: `268.47`)*
- **Moneyline (`n=187`):** `w_ml = 0.08` *(Log-Loss Book: `0.6068` -> Blend: `0.6097`)*

### Empirical Win Probability Calibration
- **Out-of-Sample Brier Score:** 0.2150

*Learned Alphas -> Spread: 581.7 | Total: 8.4*
