import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import config

def define_spread_features():
    return [
        'HOME_ADJ_ORtg_10G', 'HOME_ADJ_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G',
        'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ADJ_ORtg_10G', 'AWAY_ADJ_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST',
        'EXP_PACE', 'HOME_PROJ_RAW', 'AWAY_PROJ_RAW'
    ]

def define_total_features():
    return [
        'HOME_ORtg_REC', 'HOME_DRtg_REC', 'HOME_PACE_REC', 'HOME_PTS_REC', 'HOME_OPP_PTS_REC',
        'HOME_FG3A_RATE_REC', 'HOME_FT_RATE_REC', 'HOME_TOV_RATE_REC',
        'AWAY_ORtg_REC', 'AWAY_DRtg_REC', 'AWAY_PACE_REC', 'AWAY_PTS_REC', 'AWAY_OPP_PTS_REC',
        'AWAY_FG3A_RATE_REC', 'AWAY_FT_RATE_REC', 'AWAY_TOV_RATE_REC',
        'EXP_PACE_REC', 'TOT_EFF_PACE_PROJ', 'COMB_PTS_REC',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'TOTAL_B2B_COUNT', 'HOME_IS_B2B', 'AWAY_IS_B2B'
    ]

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
    
    # 1. Spread Engine (Untouched)
    alphas_sp = np.logspace(0, 4, 30)
    eval_home = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_away = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_home.fit(train_df[spread_feats], train_df['TARGET_HOME_PTS'])
    eval_away.fit(train_df[spread_feats], train_df['TARGET_AWAY_PTS'])
    
    # 2. Dedicated Totals Engine (Lighter regularization so pace/style variance isn't crushed to 228!)
    alphas_tot = np.logspace(-1, 2.5, 30)
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])
    
    # Evaluate Holdout
    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_home.predict(test_df[spread_feats]) - eval_away.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])
    
    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))
    
    # 3. Final Production Fit on ALL Real Completed Games
    prod_home = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_away = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    
    prod_home.fit(df[spread_feats], df['TARGET_HOME_PTS'])
    prod_away.fit(df[spread_feats], df['TARGET_AWAY_PTS'])
    prod_total.fit(df[total_feats], df['TARGET_TOTAL_PTS'])
    
    with open(config.MODELS_DIR / 'model_home.pkl', 'wb') as f:
        pickle.dump(prod_home, f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'wb') as f:
        pickle.dump(prod_away, f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'wb') as f:
        pickle.dump(prod_total, f)
        
    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v2.5 Dedicated Totals & Spread Model Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday\n\n")
        f.write("### Dedicated Game Totals (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **v2.5 Dedicated Total Model:** {m_tot_rmse:.2f} points\n\n")
        f.write("### Margin of Victory / Spread (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **Spread Model:** {m_spd_rmse:.2f} points\n\n")
        f.write(f"*Learned Alphas -> Spread Home: {prod_home.named_steps['ridgecv'].alpha_:.1f}, Away: {prod_away.named_steps['ridgecv'].alpha_:.1f} | Dedicated Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")
        
    print(f"Models trained on {len(df)} real games | Holdout Total RMSE: {m_tot_rmse:.2f} (vs Baseline {b_tot_rmse:.2f})")

if __name__ == "__main__":
    train_and_evaluate()
