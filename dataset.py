import time
import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamelog
import config

def fetch_season_gamelogs(season: str) -> pd.DataFrame:
    """
    Fetches basic game logs for a given season from nba_api.
    """
    print(f"Fetching data for season: {season}...")
    try:
        log = leaguegamelog.LeagueGameLog(
            season=season,
            player_or_team_abbreviation='T',
            timeout=30
        )
        df = log.get_data_frames()[0]
        df['SEASON'] = season
        # Sleep to respect NBA API rate limits
        time.sleep(1.5)
        return df
    except Exception as e:
        print(f"Error fetching {season}: {e}")
        return pd.DataFrame()

def compile_raw_data(seasons: list) -> pd.DataFrame:
    """
    Combines all requested seasons into a single DataFrame.
    """
    dataframes = []
    for s in seasons:
        df = fetch_season_gamelogs(s)
        if not df.empty:
            dataframes.append(df)
            
    if not dataframes:
        raise ValueError("No data could be fetched from the NBA API.")
        
    master_df = pd.concat(dataframes, ignore_index=True)
    master_df['GAME_DATE'] = pd.to_datetime(master_df['GAME_DATE'])
    master_df = master_df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    return master_df

def calculate_base_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates Possessions, ORtg, eFG%, and Pace using official NBA formulas.
    Also calculates Schedule Context (Home/Away).
    """
    # 1. Identify Home vs Away (in NBA API, 'vs.' means Home, '@' means Away)
    df['HOME_GAME'] = np.where(df['MATCHUP'].str.contains(' vs. '), 1, 0)
    
    # 2. Estimate Possessions
    # POSS = 0.96 * (FGA - OREB + TOV + (0.44 * FTA))
    df['POSS'] = 0.96 * (df['FGA'] - df['OREB'] + df['TOV'] + (0.44 * df['FTA']))
    
    # 3. Calculate Effective Field Goal Percentage (eFG%)
    df['eFG_pct'] = (df['FGM'] + 0.5 * df['FG3M']) / df['FGA']
    
    # 4. Calculate Offensive Rating (Points per 100 Possessions)
    df['ORtg'] = 100.0 * (df['PTS'] / df['POSS'])
    
    # 5. Calculate Pace (Possessions per 48 minutes)
    # MIN in team gamelog is total minutes played by team (usually 240)
    df['MIN_NUM'] = df['MIN'].astype(float)
    df['PACE'] = 48.0 * (df['POSS'] / (df['MIN_NUM'] / 5.0))
    
    return df

def merge_opponent_stats_and_defense(df: pd.DataFrame) -> pd.DataFrame:
    """
    Self-merges the DataFrame on GAME_ID to pull in the opponent's stats,
    which is required to calculate Defensive Rating (DRtg).
    """
    # Subset of columns we want from the opponent
    opp_cols = ['GAME_ID', 'TEAM_ID', 'PTS', 'POSS']
    df_opp = df[opp_cols].copy()
    df_opp = df_opp.rename(columns={
        'TEAM_ID': 'OPP_TEAM_ID',
        'PTS': 'OPP_PTS',
        'POSS': 'OPP_POSS'
    })
    
    # Merge where GAME_ID matches but TEAM_ID does NOT match (i.e., the opponent)
    merged = pd.merge(df, df_opp, on='GAME_ID', how='inner')
    merged = merged[merged['TEAM_ID'] != merged['OPP_TEAM_ID']].reset_index(drop=True)
    
    # Calculate Defensive Rating (Opponent Points per 100 Opponent Possessions)
    merged['DRtg'] = 100.0 * (merged['OPP_PTS'] / merged['OPP_POSS'])
    
    return merged

def add_schedule_and_rest_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates days of rest between games and tags Back-to-Backs (is_b2b).
    """
    # Sort by Team and Date to accurately calculate rest
    df = df.sort_values(by=['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    
    # Calculate previous game date per team
    df['PREV_GAME_DATE'] = df.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    
    # Calculate days rest (difference in days minus 1)
    df['DAYS_REST'] = (df['GAME_DATE'] - df['PREV_GAME_DATE']).dt.days - 1
    
    # Fill NA for the first game of the season with a high number (e.g., 7 days rest)
    df['DAYS_REST'] = df['DAYS_REST'].fillna(7)
    
    # Cap rest at 7 days to prevent offseason gaps from skewing data
    df['DAYS_REST'] = df['DAYS_REST'].clip(upper=7)
    
    # Tag Back-to-Back games (0 days rest)
    df['IS_B2B'] = np.where(df['DAYS_REST'] == 0, 1, 0)
    
    return df

def main():
    print("Starting Dataset Creation Pipeline...")
    
    # 1. Fetch
    raw_df = compile_raw_data(config.ALL_SEASONS)
    print(f"Total games fetched: {len(raw_df) // 2}")
    
    # 2. Add Base Metrics
    df = calculate_base_metrics(raw_df)
    
    # 3. Add Opponent / Defense Metrics
    df = merge_opponent_stats_and_defense(df)
    
    # 4. Add Schedule Context
    df = add_schedule_and_rest_context(df)
    
    # Sort chronologically before saving
    df = df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    
    # Save to processed directory
    output_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")
    print("Phase 1 - Data Ingestion Complete.")

if __name__ == "__main__":
    main()
