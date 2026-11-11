import pandas as pd
import numpy as np
import config

def calculate_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates trailing averages for advanced stats.
    Strictly uses .shift(1) to prevent look-ahead bias.
    """
    print("Calculating strictly trailing rolling features...")
    
    # Ensure chronologically sorted per team
    df = df.sort_values(by=['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    
    # The core metrics we want trailing averages for
    features_to_roll = config.ADVANCED_METRICS
    
    for col in features_to_roll:
        # Group by team, calculate rolling mean, and shift by 1 game
        df[f'{col}_10G'] = df.groupby('TEAM_ID')[col].transform(
            lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1)
        )
        
    # Drop rows where we don't have trailing data (the first game of the season for a team)
    df = df.dropna(subset=[f'{col}_10G' for col in features_to_roll]).reset_index(drop=True)
    
    return df

def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivots the dataset from 2-rows-per-game to 1-row-per-matchup.
    Creates HOME_ and AWAY_ prefixed columns.
    """
    print("Collapsing data into 1-row-per-matchup structure...")
    
    # Split into Home and Away dataframes
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    
    # Define columns we DO NOT want to prefix (these are our merge keys)
    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON']
    
    # Prefix all other columns with HOME_ and AWAY_
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}
    
    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    
    # Merge them together on the exact same GAME_ID
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)
    
    # Define the pure Target Variables for Machine Learning Model Training
    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_HOME_PTS'] = matchup_df['HOME_PTS']
    matchup_df['TARGET_AWAY_PTS'] = matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']
    
    # Drop redundant or text columns to keep the ML dataframe clean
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
    
    # Load the base log created by dataset.py
    input_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not input_path.exists():
        print(f"File not found: {input_path}")
        return
        
    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 1. Apply look-ahead bias protections and trailing averages
    df_featured = calculate_rolling_features(df)
    
    # 2. Build the final Matchup DataFrame for the ML Model
    matchup_df = build_matchup_dataset(df_featured)
    
    # Sort chronologically for strict time-series integrity
    matchup_df = matchup_df.sort_values(by='GAME_DATE').reset_index(drop=True)
    
    # 3. Save to the processed directory
    output_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    matchup_df.to_csv(output_path, index=False)
    
    print(f"Success! Features dataset saved to {output_path}")

if __name__ == "__main__":
    main()
