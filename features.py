import pandas as pd
import numpy as np
import config

def calculate_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates anchored Bayesian rolling features:
    60% Season Baseline + 40% Trailing 10-Game Form.
    Strictly uses .shift(1) to prevent look-ahead bias.
    """
    print("Calculating anchored Bayesian features (60% Season + 40% 10G Form)...")
    
    # Sort chronologically per team and season
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    
    features_to_roll = config.ADVANCED_METRICS
    
    for col in features_to_roll:
        # 1. Season expanding baseline shifted by 1
        season_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.expanding(min_periods=1).mean().shift(1)
        )
        
        # 2. 10-game rolling average shifted by 1
        rolling_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1)
        )
        
        # Fill early season games cleanly
        season_avg = season_avg.fillna(rolling_10g)
        rolling_10g = rolling_10g.fillna(season_avg)
        
        # 3. Anchored Blend: 60% Season True Talent + 40% Recent Momentum
        df[f'{col}_10G'] = (0.60 * season_avg + 0.40 * rolling_10g).round(2)
        
    df = df.dropna(subset=[f'{col}_10G' for col in features_to_roll]).reset_index(drop=True)
    return df

def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivots the dataset from 2-rows-per-game to 1-row-per-matchup.
    Creates HOME_ and AWAY_ prefixed columns.
    """
    print("Collapsing data into 1-row-per-matchup structure...")
    
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    
    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON']
    
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}
    
    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)
    
    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_HOME_PTS'] = matchup_df['HOME_PTS']
    matchup_df['TARGET_AWAY_PTS'] = matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']
    
    cols_to_drop = [
        'HOME_HOME_GAME', 'AWAY_HOME_GAME', 
        'HOME_MATCHUP', 'AWAY_MATCHUP',
        'HOME_TEAM_NAME', 'AWAY_TEAM_NAME',
        'HOME_PREV_GAME_DATE', 'AWAY_PREV_GAME_DATE'
    ]
    matchup_df = matchup_df.drop(columns=[c for c in cols_to_drop if c in matchup_df.columns])
    return matchup_df

def main():
    print("Starting Feature Engineering...")
    input_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not input_path.exists():
        return
        
    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    df_featured = calculate_rolling_features(df)
    matchup_df = build_matchup_dataset(df_featured)
    matchup_df = matchup_df.sort_values(by='GAME_DATE').reset_index(drop=True)
    
    output_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    matchup_df.to_csv(output_path, index=False)
    print(f"Anchored features dataset saved to {output_path}")

if __name__ == "__main__":
    main()
