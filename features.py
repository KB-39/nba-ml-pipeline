import pandas as pd
import numpy as np
import config

def calculate_sos_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds two feature sets strictly with .shift(1) (zero look-ahead bias):
    1. Anchored SOS features (60% Season + 40% 10G) -> Proven Spread Engine
    2. Pure Recent Totals features (50% 10G + 50% 5G + Shooting/Foul/TOV Rates) -> Dedicated Totals Engine
    """
    print("Computing Spread SOS features & Dedicated Recent Totals features...")
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.sort_values(by=['GAME_DATE', 'GAME_ID', 'TEAM_ID']).reset_index(drop=True)
    
    # Per-game style rates for Totals modeling
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)
    
    # Expanding trailing League Averages (prior to each game date)
    daily_eff = df.groupby('GAME_DATE')['ORtg'].mean().reset_index().sort_values('GAME_DATE')
    daily_eff['LEAGUE_EFF'] = daily_eff['ORtg'].expanding().mean().shift(1).fillna(114.0)
    
    daily_pace = df.groupby('GAME_DATE')['PACE'].mean().reset_index().sort_values('GAME_DATE')
    daily_pace['LEAGUE_PACE'] = daily_pace['PACE'].expanding().mean().shift(1).fillna(99.5)
    
    df = pd.merge(df, daily_eff[['GAME_DATE', 'LEAGUE_EFF']], on='GAME_DATE', how='left')
    df = pd.merge(df, daily_pace[['GAME_DATE', 'LEAGUE_PACE']], on='GAME_DATE', how='left')
    
    # Pass 1: Pre-game raw trailing efficiencies
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ORtg', 'DRtg', 'eFG_pct', 'PACE']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1))
        df[f'{col}_10G'] = (0.60 * s_avg + 0.40 * r_10g)
        
    # Pass 2: Pull Opponent's pre-game raw trailing ratings
    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK',
        'ORtg_10G': 'OPP_ORtg_TRAIL',
        'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)
    
    df['ADJ_ORtg'] = df['ORtg'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    
    # Pass 3: Anchored SOS (for Spreads) + Pure Recent 5G/10G Form (for Totals)
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ADJ_ORtg', 'ADJ_DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1))
        df[f'{col}_10G'] = (0.60 * s_avg + 0.40 * r_10g).round(2)
        
    # Pure recent form (50% Last 10G + 50% Last 5G) avoids stale October bias on Totals
    for col, out_name in [
        ('ADJ_ORtg', 'ORtg_REC'), ('ADJ_DRtg', 'DRtg_REC'),
        ('PACE', 'PACE_REC'), ('PTS', 'PTS_REC'), ('OPP_PTS', 'OPP_PTS_REC')
    ]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=5, min_periods=1).mean().shift(1))
        df[out_name] = (0.50 * r_10 + 0.50 * r_5).round(2)
        
    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.rolling(window=10, min_periods=1).mean().shift(1)
        ).round(4)
        
    req_cols = [
        'ADJ_ORtg_10G', 'ADJ_DRtg_10G', 'eFG_pct_10G', 'PACE_10G', 'ORtg_10G', 'DRtg_10G',
        'ORtg_REC', 'DRtg_REC', 'PACE_REC', 'PTS_REC', 'OPP_PTS_REC',
        'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC'
    ]
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    return df

def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Building matchup dataset with dedicated Totals & Spread interactions...")
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    
    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}
    
    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)
    
    # 1. Spread Engine Interactions (Untouched)
    matchup_df['EXP_PACE'] = (matchup_df['HOME_PACE_10G'] * matchup_df['AWAY_PACE_10G']) / matchup_df['LEAGUE_PACE']
    matchup_df['HOME_OFF_EDGE'] = matchup_df['HOME_ADJ_ORtg_10G'] - matchup_df['AWAY_ADJ_DRtg_10G']
    matchup_df['AWAY_OFF_EDGE'] = matchup_df['AWAY_ADJ_ORtg_10G'] - matchup_df['HOME_ADJ_DRtg_10G']
    matchup_df['HOME_PROJ_RAW'] = (matchup_df['EXP_PACE'] / 100.0) * (matchup_df['LEAGUE_EFF'] + matchup_df['HOME_OFF_EDGE'])
    matchup_df['AWAY_PROJ_RAW'] = (matchup_df['EXP_PACE'] / 100.0) * (matchup_df['LEAGUE_EFF'] + matchup_df['AWAY_OFF_EDGE'])
    
    # 2. Dedicated Totals Engine Interactions (Pure Recent Form + Style Drivers)
    matchup_df['EXP_PACE_REC'] = (matchup_df['HOME_PACE_REC'] * matchup_df['AWAY_PACE_REC']) / matchup_df['LEAGUE_PACE']
    h_eff_rec = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    a_eff_rec = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    matchup_df['TOT_EFF_PACE_PROJ'] = (matchup_df['EXP_PACE_REC'] / 100.0) * (h_eff_rec + a_eff_rec)
    
    matchup_df['COMB_PTS_REC'] = (matchup_df['HOME_PTS_REC'] + matchup_df['HOME_OPP_PTS_REC'] + matchup_df['AWAY_PTS_REC'] + matchup_df['AWAY_OPP_PTS_REC']) / 2.0
    matchup_df['COMB_FG3A_RATE'] = matchup_df['HOME_FG3A_RATE_REC'] + matchup_df['AWAY_FG3A_RATE_REC']
    matchup_df['COMB_FT_RATE'] = matchup_df['HOME_FT_RATE_REC'] + matchup_df['AWAY_FT_RATE_REC']
    matchup_df['COMB_TOV_RATE'] = matchup_df['HOME_TOV_RATE_REC'] + matchup_df['AWAY_TOV_RATE_REC']
    matchup_df['TOTAL_B2B_COUNT'] = matchup_df['HOME_IS_B2B'] + matchup_df['AWAY_IS_B2B']
    
    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_HOME_PTS'] = matchup_df['HOME_PTS']
    matchup_df['TARGET_AWAY_PTS'] = matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']
    
    cols_to_drop = [
        'HOME_HOME_GAME', 'AWAY_HOME_GAME', 'HOME_MATCHUP', 'AWAY_MATCHUP',
        'HOME_PREV_GAME_DATE', 'AWAY_PREV_GAME_DATE'
    ]
    matchup_df = matchup_df.drop(columns=[c for c in cols_to_drop if c in matchup_df.columns])
    return matchup_df

def main():
    input_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not input_path.exists():
        return
        
    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    df_featured = calculate_sos_and_rolling_features(df)
    matchup_df = build_matchup_dataset(df_featured)
    matchup_df = matchup_df.sort_values(by='GAME_DATE').reset_index(drop=True)
    
    output_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    matchup_df.to_csv(output_path, index=False)
    print(f"Features saved ({len(matchup_df)} real matchups).")

if __name__ == "__main__":
    main()
