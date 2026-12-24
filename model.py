import json
import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, brier_score_loss
import config

RECENCY_WEIGHT_CURR = 2.5

def define_spread_features():
    return [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]

def define_total_features():
    return [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]

def make_recency_weights(seasons: pd.Series) -> np.ndarray:
    mid_wt = 1.0 + 0.35 * (RECENCY_WEIGHT_CURR - 1.0)
    return np.where(seasons == '2026-27', RECENCY_WEIGHT_CURR, np.where(seasons == '2025-26', mid_wt, 1.0))

def fit_weighted_ridge_pipeline(X: pd.DataFrame, y: pd.Series, alphas: np.ndarray, sample_weight: np.ndarray) -> Pipeline:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_scaled, y, sample_weight=sample_weight)
    return Pipeline([('scaler', scaler), ('ridgecv', ridge)])

def calculate_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    df_eval = df.copy()
    df_eval['BASELINE_HOME_PTS'] = df_eval['HOME_ORtg_10G'] * (df_eval['HOME_PACE_10G'] / 100.0)
    df_eval['BASELINE_AWAY_PTS'] = df_eval['AWAY_ORtg_10G'] * (df_eval['AWAY_PACE_10G'] / 100.0)
    df_eval['BASELINE_TOTAL'] = df_eval['BASELINE_HOME_PTS'] + df_eval['BASELINE_AWAY_PTS']
    df_eval['BASELINE_SPREAD'] = df_eval['BASELINE_HOME_PTS'] - df_eval['BASELINE_AWAY_PTS']
    return df_eval

def train_and_evaluate():
    input_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    if not input_path.exists():
        return

    df = pd.read_csv(input_path)
    spread_feats = define_spread_features()
    total_feats = define_total_features()
    df = df.dropna(subset=list(set(spread_feats + total_feats))).reset_index(drop=True)

    train_df = df[df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    test_df = df[df['SEASON'].isin(config.TEST_SEASONS)].copy()

    alphas_sp = np.logspace(0, 4, 40)
    alphas_tot = np.logspace(0, 3.5, 35)

    # 1. Spread Model Evaluation
    eval_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_spread.fit(train_df[spread_feats], train_df['TARGET_SPREAD'])

    # 2. v4.5 Totals Evaluation (Winsorized + OREB% + Rest Asymmetry)
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])

    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_spread.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])

    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))

    eval_spread_sd = float(np.std(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'], ddof=1))
    eval_total_sd = float(np.std(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'], ddof=1))
    eval_spread_mae = float(np.mean(np.abs(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'])))
    eval_total_mae = float(np.mean(np.abs(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'])))

    # 3. Strictly Out-of-Sample Brier Evaluation
    oof_train_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        train_df[spread_feats],
        train_df['TARGET_SPREAD'],
        cv=5
    )
    y_train_win = (train_df['TARGET_SPREAD'] > 0).astype(int)
    eval_calibrator = LogisticRegression(fit_intercept=False)
    eval_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_train_spread}), y_train_win)

    y_test_win = (test_df['TARGET_SPREAD'] > 0).astype(int)
    oof_probs = eval_calibrator.predict_proba(test_df[['ML_SPREAD']])[:, 1]
    oof_brier = float(brier_score_loss(y_test_win, oof_probs))

    # 4. Production Fit (Recency-Weighted Totals + Full Spread Fit + Matched OOF Calibration)
    prod_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_spread.fit(df[spread_feats], df['TARGET_SPREAD'])

    w_all = make_recency_weights(df['SEASON'])
    prod_total = fit_weighted_ridge_pipeline(df[total_feats], df['TARGET_TOTAL_PTS'], alphas_tot, w_all)

    oof_prod_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        df[spread_feats],
        df['TARGET_SPREAD'],
        cv=5
    )

    oof_prod_total = np.zeros(len(df), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)
    for tr_idx, va_idx in kf.split(df):
        fold_tot = fit_weighted_ridge_pipeline(
            df.iloc[tr_idx][total_feats],
            df.iloc[tr_idx]['TARGET_TOTAL_PTS'],
            alphas_tot,
            w_all[tr_idx]
        )
        oof_prod_total[va_idx] = fold_tot.predict(df.iloc[va_idx][total_feats])

    prod_spread_sd = float(np.std(df['TARGET_SPREAD'].values - oof_prod_spread, ddof=1))
    prod_total_sd = float(np.std(df['TARGET_TOTAL_PTS'].values - oof_prod_total, ddof=1))

    y_all_win = (df['TARGET_SPREAD'] > 0).astype(int)
    prob_calibrator = LogisticRegression(fit_intercept=False)
    prob_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_prod_spread}), y_all_win)

    with open(config.MODELS_DIR / 'model_spread.pkl', 'wb') as f:
        pickle.dump(prod_spread, f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'wb') as f:
        pickle.dump(prod_total, f)
    with open(config.MODELS_DIR / 'model_win_prob.pkl', 'wb') as f:
        pickle.dump(prob_calibrator, f)

    calib_stats = {
        'eval_spread_sd': round(eval_spread_sd, 3),
        'eval_total_sd': round(eval_total_sd, 3),
        'prod_spread_sd': round(prod_spread_sd, 3),
        'prod_total_sd': round(prod_total_sd, 3),
        'eval_spread_mae': round(eval_spread_mae, 3),
        'eval_total_mae': round(eval_total_mae, 3),
        'oof_brier': round(oof_brier, 5),
        'n_prod_games': int(len(df))
    }
    with open(config.MODELS_DIR / 'calibration_stats.json', 'w', encoding='utf-8') as f:
        json.dump(calib_stats, f, indent=2)

    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v4.5 True Calibration Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday *(Totals 2.5x recency-weighted)*\n\n")
        f.write("### Direct Point Spread / Margin (RMSE & Empirical SD)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **v4.5 Direct Spread Model:** {m_spd_rmse:.2f} points (MAE: {eval_spread_mae:.2f} | OOF SD: {prod_spread_sd:.2f})\n\n")
        f.write("### Winsorized Orthogonal Totals (+ OREB% + Rest Asymmetry)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **v4.5 Dedicated Total Model:** {m_tot_rmse:.2f} points (MAE: {eval_total_mae:.2f} | OOF SD: {prod_total_sd:.2f})\n\n")
        f.write("### Empirical Win Probability Calibration\n")
        f.write(f"- **Out-of-Sample Brier Score:** {oof_brier:.4f}\n\n")
        f.write(f"*Learned Alphas -> Spread: {prod_spread.named_steps['ridgecv'].alpha_:.1f} | Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")

    print(
        f"v4.5 Models trained ({len(df)} games) | Spread RMSE: {m_spd_rmse:.2f} (SD {prod_spread_sd:.2f}) | "
        f"Total RMSE: {m_tot_rmse:.2f} (SD {prod_total_sd:.2f}) | OOF Brier: {oof_brier:.4f}"
    )

if __name__ == "__main__":
    train_and_evaluate()
