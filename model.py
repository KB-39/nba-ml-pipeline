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
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]

def define_total_features():
    return [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT', 'HOME_PTS_TOT', 'HOME_OPP_PTS_TOT',
        'HOME_FG3A_RATE_REC', 'HOME_FT_RATE_REC', 'HOME_TOV_RATE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT', 'AWAY_PTS_TOT', 'AWAY_OPP_PTS_TOT',
        'AWAY_FG3A_RATE_REC', 'AWAY_FT_RATE_REC', 'AWAY_TOV_RATE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'EXP_PACE_TOT', 'TOT_EFF_PACE_PROJ'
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
    
    # Wide alpha grid so RidgeCV finds true optimum without hitting a ceiling
    alphas = np.logspace(0, 4, 40)
    
    # 1. Dedicated Direct-Spread Model (Strips Pace noise completely)
    eval_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    eval_spread.fit(train_df[spread_feats], train_df['TARGET_SPREAD'])
    
    # 2. Dedicated Orthogonal Totals Model
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])
    
    # Evaluate Holdout
    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_spread.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])
    
    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))
    
    # 3. Production Fit on ALL Real Completed Games through yesterday
    prod_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    prod_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    
    prod_spread.fit(df[spread_feats], df['TARGET_SPREAD'])
    prod_total.fit(df[total_feats], df['TARGET_TOTAL_PTS'])
    
    with open(config.MODELS_DIR / 'model_spread.pkl', 'wb') as f:
        pickle.dump(prod_spread, f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'wb') as f:
        pickle.dump(prod_total, f)
        
    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v3.0 Precision Model Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday\n\n")
        f.write("### Direct Point Spread / Margin (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **v3.0 Direct Spread Model:** {m_spd_rmse:.2f} points\n\n")
        f.write("### Orthogonal Game Totals (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **v3.0 Dedicated Total Model:** {m_tot_rmse:.2f} points\n\n")
        f.write(f"*Learned Alphas -> Direct Spread: {prod_spread.named_steps['ridgecv'].alpha_:.1f} | Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")
        
    print(f"v3.0 Models trained on {len(df)} real games | Holdout Spread RMSE: {m_spd_rmse:.2f} (vs {b_spd_rmse:.2f}) | Total RMSE: {m_tot_rmse:.2f} (vs {b_tot_rmse:.2f})")

if __name__ == "__main__":
    train_and_evaluate()
