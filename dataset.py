import time
import requests
import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamelog
import config

# Headers that disguise the automated cloud runner as a real web browser
BROWSER_HEADERS = {
    'Host': 'stats.nba.com',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Referer': 'https://www.nba.com/',
    'Origin': 'https://www.nba.com',
    'x-nba-stats-origin': 'stats',
    'x-nba-stats-token': 'true',
    'Connection': 'keep-alive'
}

def fetch_season_gamelogs(season: str, retries: int = 3) -> pd.DataFrame:
    """
    Fetches basic game logs for a given season from nba_api with browser headers
    and retry logic to prevent cloud server timeouts.
    """
    print(f"Fetching data for season: {season}...")
    for attempt in range(1, retries + 1):
        try:
            log = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation='T',
                headers=BROWSER_HEADERS,
                timeout=60
            )
            df = log.get_data_frames()[0]
            if not df.empty:
                df['SEASON'] = season
                # Respectful pause to keep NBA servers happy
                time.sleep(3.0)
                return df
        except Exception as e:
            print(f"Attempt {attempt}/{retries} for {season} failed: {e}")
            time.sleep(5.0 * attempt)
            
    print(f"Could not retrieve {season}. Skipping...")
    return pd.DataFrame()

def compile_raw_data(seasons: list) -> pd.DataFrame:
    """
    Combines requested seasons into a single DataFrame.
    """
    dataframes = []
    for s in seasons:
        df = fetch_season_gamelogs(s)
        if not df.empty:
            dataframes.append(df)
            
    if not dataframes:
        raise ValueError("Failed to retrieve season logs from the NBA API.")
        
    master_df = pd.concat(dataframes, ignore_index=True)
    master_df['GAME_DATE'] = pd.to_datetime(master_df['GAME_DATE'])
    master_df = master_df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    return master_df

def calculate_base_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates Possessions, ORtg, eFG%, and Pace using official NBA formulas.
    Also calculates Schedule Context (Home/Away).
    """
    # 1. Identify Home vs Away ('vs.' = Home, '@' = Away)
    df['HOME_GAME'] = np.where(df['MATCHUP'].str.contains(' vs. '), 1, 0)
    
    # 2. Estimate Possessions: 0.96 * (FGA - OREB + TOV + (0.44 * FTA))
    df['POSS'] = 0.96 * (df['FGA'] - df['OREB'] + df['TOV'] + (0.44 * df['FTA']))
    
    # Avoid zero division
    df['POSS'] = df['POSS'].replace(0, np.nan)
    df['FGA'] = df['FGA'].replace(0, np.nan)
    
    # 3. Calculate Effective Field Goal Percentage (eFG%)
    df['eFG_pct'] = (df['FGM'] + 0.5 * df['FG3M']) / df['FGA']
    
    # 4. Calculate Offensive Rating (Points per 100 Possessions)
    df['ORtg'] = 100.0 * (df['PTS'] / df['POSS'])
    
    # 5. Calculate Pace (Possessions per 48 minutes)
    df['MIN_NUM'] = pd.to_numeric(df['MIN'], errors='coerce').fillna(240.0)
    df['PACE'] = 48.0 * (df['POSS'] / (df['MIN_NUM'] / 5.0))
    
    return df

def merge_opponent_stats_and_defense(df: pd.DataFrame) -> pd.DataFrame:
    """
    Self-merges the DataFrame on GAME_ID to pull in the opponent's stats,
    which is required to calculate Defensive Rating (DRtg).
    """
    opp_cols = ['GAME_ID', 'TEAM_ID', 'PTS', 'POSS']
    df_opp = df[opp_cols].copy()
    df_opp = df_opp.rename(columns={
        'TEAM_ID': 'OPP_TEAM_ID',
        'PTS': 'OPP_PTS',
        'POSS': 'OPP_POSS'
    })
    
    merged = pd.merge(df, df_opp, on='GAME_ID', how='inner')
    merged = merged[merged['TEAM_ID'] != merged['OPP_TEAM_ID']].reset_index(drop=True)
    
    # Defensive Rating (Opponent Points per 100 Opponent Possessions)
    merged['DRtg'] = 100.0 * (merged['OPP_PTS'] / merged['OPP_POSS'])
    
    return merged

def add_schedule_and_rest_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates days of rest between games and tags Back-to-Backs (is_b2b).
    """
    df = df.sort_values(by=['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    
    # Calculate previous game date per team
    df['PREV_GAME_DATE'] = df.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    df['DAYS_REST'] = (df['GAME_DATE'] - df['PREV_GAME_DATE']).dt.days - 1
    
    # Default initial games to 7 days rest
    df['DAYS_REST'] = df['DAYS_REST'].fillna(7)
    df['DAYS_REST'] = df['DAYS_REST'].clip(upper=7)
    
    # 0 days rest = Back-to-Back
    df['IS_B2B'] = np.where(df['DAYS_REST'] == 0, 1, 0)
    
    return df

def main():
    print("Starting Dataset Creation Pipeline...")
    
    output_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    
    # 1. Fetch raw game logs with browser headers
    raw_df = compile_raw_data(config.ALL_SEASONS)
    print(f"Total rows fetched: {len(raw_df)}")
    
    # 2. Add Base Metrics
    df = calculate_base_metrics(raw_df)
    
    # 3. Add Opponent / Defense Metrics
    df = merge_opponent_stats_and_defense(df)
    
    # 4. Add Schedule & Rest Context
    df = add_schedule_and_rest_context(df)
    
    # Sort chronologically
    df = df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    
    # Save processed dataset
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created and saved to {output_path}")

if __name__ == "__main__":
    main()
