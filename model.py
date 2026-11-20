import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import config

def define_features():
    return [
        'HOME_ADJ_ORtg_10G', 'HOME_ADJ_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G',
        'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ADJ_ORtg_10G', 'AWAY_ADJ_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST',
        'EXP_PACE', 'HOME_PROJ_RAW', 'AWAY_PROJ_RAW'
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
    features = define_features()
    df = df.dropna(subset=features).reset_index(drop=True)
    
    # 1. Strict Out-of-Sample Evaluation (Train: 2024-25 -> Holdout: 2025-26)
    train_df = df[df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    test_df = df[df['SEASON'].isin(config.TEST_SEASONS)].copy()
    
    alphas = np.logspace(0, 4, 30)
    eval_home = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    eval_away = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    
    eval_home.fit(train_df[features], train_df['TARGET_HOME_PTS'])
    eval_away.fit(train_df[features], train_df['TARGET_AWAY_PTS'])
    
    test_df = calculate_naive_baseline(test_df)
    test_df['ML_HOME_PTS'] = eval_home.predict(test_df[features])
    test_df['ML_AWAY_PTS'] = eval_away.predict(test_df[features])
    test_df['ML_TOTAL'] = test_df['ML_HOME_PTS'] + test_df['ML_AWAY_PTS']
    test_df['ML_SPREAD'] = test_df['ML_HOME_PTS'] - test_df['ML_AWAY_PTS']
    
    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))
    
    # 2. Final Production Fit on ALL Real Completed Games (2024-25 + 2025-26 + 2026-27)
    prod_home = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    prod_away = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    prod_home.fit(df[features], df['TARGET_HOME_PTS'])
    prod_away.fit(df[features], df['TARGET_AWAY_PTS'])
    
    with open(config.MODELS_DIR / 'model_home.pkl', 'wb') as f:
        pickle.dump(prod_home, f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'wb') as f:
        pickle.dump(prod_away, f)
        
    # Write Report
    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v2.0 Real-Data Model Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday\n\n")
        f.write("### Game Totals (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **v2.0 RidgeCV Model:** {m_tot_rmse:.2f} points\n\n")
        f.write("### Margin of Victory / Spread (RMSE)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **v2.0 RidgeCV Model:** {m_spd_rmse:.2f} points\n\n")
        f.write(f"*Optimal Ridge Alphas Learned: Home={prod_home.named_steps['ridgecv'].alpha_:.1f}, Away={prod_away.named_steps['ridgecv'].alpha_:.1f}*\n")
        
    print(f"v2.0 Models trained on {len(df)} real games | Holdout Spread RMSE: {m_spd_rmse:.2f} (vs Baseline {b_spd_rmse:.2f})")

if __name__ == "__main__":
    train_and_evaluate()
