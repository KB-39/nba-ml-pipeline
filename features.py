import pandas as pd
import numpy as np
import config

def calculate_sos_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-pass leak-free feature builder:
    Pass 1: Raw anchored trailing ORtg/DRtg (shifted by 1).
    Pass 2: Adjust each game's ORtg/DRtg by the opponent's pre-game defensive/offensive rating (SOS).
    Pass 3: Anchored trailing Adjusted Efficiency (60% Season + 40% 10G), strictly shifted by 1.
    """
    print("Computing Strength-of-Schedule (SOS) adjusted trailing features...")
    df = df.sort_values(by=['GAME_DATE', 'GAME_ID', 'TEAM_ID']).reset_index(drop=True)
    
    # Expanding trailing League Average Efficiency (prior to each game date)
    daily_eff = df.groupby('GAME_DATE')['ORtg'].mean().reset_index().sort_values('GAME_DATE')
    daily_eff['LEAGUE_EFF'] = daily_eff['ORtg'].expanding().mean().shift(1).fillna(114.0)
    
    daily_pace = df.groupby('GAME_DATE')['PACE'].mean().reset_index().sort_values('GAME_DATE')
    daily_pace['LEAGUE_PACE'] = daily_pace['PACE'].expanding().mean().shift(1).fillna(99.5)
    
    df = pd.merge(df, daily_eff[['GAME_DATE', 'LEAGUE_EFF']], on='GAME_DATE', how='left')
    df = pd.merge(df, daily_pace[['GAME_DATE', 'LEAGUE_PACE']], on='GAME_DATE', how='left')
    
    # Pass 1: Raw trailing efficiencies per team-season (shifted by 1)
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
    
    # Opponent-Adjusted Efficiency per historical game
    df['ADJ_ORtg'] = df['ORtg'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    
    # Pass 3: Anchored trailing Opponent-Adjusted Efficiency (shifted by 1)
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ADJ_ORtg', 'ADJ_DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1))
        df[f'{col}_10G'] = (0.60 * s_avg + 0.40 * r_10g).round(2)
        
    # Drop opening game of each season where shift(1) is NaN
    req_cols = ['ADJ_ORtg_10G', 'ADJ_DRtg_10G', 'eFG_pct_10G', 'PACE_10G', 'ORtg_10G', 'DRtg_10G']
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    return df

def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Building 1-row-per-matchup dataset with Pace x Efficiency interactions...")
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    
    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}
    
    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)
    
    # Multiplicative Basketball Interaction Features
    matchup_df['EXP_PACE'] = (matchup_df['HOME_PACE_10G'] * matchup_df['AWAY_PACE_10G']) / matchup_df['LEAGUE_PACE']
    matchup_df['HOME_OFF_EDGE'] = matchup_df['HOME_ADJ_ORtg_10G'] - matchup_df['AWAY_ADJ_DRtg_10G']
    matchup_df['AWAY_OFF_EDGE'] = matchup_df['AWAY_ADJ_ORtg_10G'] - matchup_df['HOME_ADJ_DRtg_10G']
    
    matchup_df['HOME_PROJ_RAW'] = (matchup_df['EXP_PACE'] / 100.0) * (matchup_df['LEAGUE_EFF'] + matchup_df['HOME_OFF_EDGE'])
    matchup_df['AWAY_PROJ_RAW'] = (matchup_df['EXP_PACE'] / 100.0) * (matchup_df['LEAGUE_EFF'] + matchup_df['AWAY_OFF_EDGE'])
    
    # Targets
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
    print(f"SOS & Interaction features saved ({len(matchup_df)} real matchups).")

if __name__ == "__main__":
    main()
