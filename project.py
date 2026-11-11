import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from scipy.stats import norm
from nba_api.stats.endpoints import scoreboardv2
import config

# NBA Scoring standard deviations (approximate historical variance)
NBA_SPREAD_SD = 12.5
NBA_TOTAL_SD = 14.0

def get_todays_games():
    """Fetches today's NBA schedule from the API."""
    print("Fetching today's games...")
    try:
        # Get today's date in YYYY-MM-DD format
        today_str = datetime.now().strftime('%Y-%m-%d')
        board = scoreboardv2.ScoreboardV2(game_date=today_str, timeout=30)
        
        header = board.game_header.get_data_frame()
        line_score = board.line_score.get_data_frame()
        
        if header.empty:
            print("No games scheduled for today.")
            return pd.DataFrame()
            
        # Extract Matchups
        games = []
        for _, game in header.iterrows():
            game_id = game['GAME_ID']
            home_id = game['HOME_TEAM_ID']
            away_id = game['VISITOR_TEAM_ID']
            
            # Get Team Abbreviations
            home_abb = line_score[(line_score['GAME_ID'] == game_id) & (line_score['TEAM_ID'] == home_id)]['TEAM_ABBREVIATION'].values[0]
            away_abb = line_score[(line_score['GAME_ID'] == game_id) & (line_score['TEAM_ID'] == away_id)]['TEAM_ABBREVIATION'].values[0]
            
            games.append({
                'GAME_DATE': today_str,
                'GAME_ID': game_id,
                'HOME_TEAM_ID': home_id,
                'AWAY_TEAM_ID': away_id,
                'HOME_TEAM': home_abb,
                'AWAY_TEAM': away_abb
            })
            
        return pd.DataFrame(games)
    except Exception as e:
        print(f"Error fetching today's schedule: {e}")
        return pd.DataFrame()

def get_current_team_features(team_id: int, df: pd.DataFrame, today_date: str) -> dict:
    """Calculates the current 10-game trailing averages for a team entering today."""
    today = pd.to_datetime(today_date)
    
    # Get all past games for this team
    team_games = df[df['TEAM_ID'] == team_id].copy()
    team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'])
    
    # Filter only to games that happened BEFORE today
    past_games = team_games[team_games['GAME_DATE'] < today].sort_values('GAME_DATE', ascending=False)
    
    if past_games.empty:
        return {} # Not enough data
        
    # Get the last 10 games
    last_10 = past_games.head(config.ROLLING_WINDOW_SIZE)
    
    # Calculate Days Rest
    last_game_date = past_games.iloc[0]['GAME_DATE']
    days_rest = (today - last_game_date).days - 1
    days_rest = min(days_rest, 7) # Cap at 7 days
    is_b2b = 1 if days_rest == 0 else 0
    
    # Calculate rolling averages
    features = {
        'ORtg_10G': last_10['ORtg'].mean(),
        'DRtg_10G': last_10['DRtg'].mean(),
        'eFG_pct_10G': last_10['eFG_pct'].mean(),
        'PACE_10G': last_10['PACE'].mean(),
        'IS_B2B': is_b2b,
        'DAYS_REST': days_rest
    }
    return features

def generate_projections():
    print("Starting Daily Projection Engine...")
    
    # 1. Load today's schedule
    todays_games = get_todays_games()
    if todays_games.empty:
        return
        
    # 2. Load historical gamelogs to calculate current features
    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        print("Historical gamelogs missing. Cannot generate projections.")
        return
    history_df = pd.read_csv(data_path)
    
    # 3. Load Trained Models
    try:
        with open(config.MODELS_DIR / 'model_home.pkl', 'rb') as f:
            model_home = pickle.load(f)
        with open(config.MODELS_DIR / 'model_away.pkl', 'rb') as f:
            model_away = pickle.load(f)
    except FileNotFoundError:
        print("Models not found. Run model.py first.")
        return
        
    # 4. Build feature set for each game today
    matchups = []
    for _, game in todays_games.iterrows():
        home_feats = get_current_team_features(game['HOME_TEAM_ID'], history_df, game['GAME_DATE'])
        away_feats = get_current_team_features(game['AWAY_TEAM_ID'], history_df, game['GAME_DATE'])
        
        if not home_feats or not away_feats:
            print(f"Skipping {game['AWAY_TEAM']} @ {game['HOME_TEAM']} - insufficient data.")
            continue
            
        # Combine into single feature dictionary
        matchup_data = {
            'GAME_DATE': game['GAME_DATE'],
            'GAME_ID': game['GAME_ID'],
            'MATCHUP': f"{game['AWAY_TEAM']} @ {game['HOME_TEAM']}"
        }
        
        for k, v in home_feats.items():
            matchup_data[f"HOME_{k}"] = v
        for k, v in away_feats.items():
            matchup_data[f"AWAY_{k}"] = v
            
        matchups.append(matchup_data)
        
    if not matchups:
        print("No valid matchups could be processed.")
        return
        
    pred_df = pd.DataFrame(matchups)
    
    # Define exact feature order used in training
    feature_cols = [
        'HOME_ORtg_10G', 'HOME_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G', 'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ORtg_10G', 'AWAY_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G', 'AWAY_IS_B2B', 'AWAY_DAYS_REST'
    ]
    
    X_today = pred_df[feature_cols]
    
    # 5. Predict Scores
    pred_df['PROJ_HOME_PTS'] = model_home.predict(X_today).round(1)
    pred_df['PROJ_AWAY_PTS'] = model_away.predict(X_today).round(1)
    
    # 6. Calculate Fair Total and Spread
    pred_df['PROJ_TOTAL'] = (pred_df['PROJ_HOME_PTS'] + pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['PROJ_SPREAD'] = (pred_df['PROJ_HOME_PTS'] - pred_df['PROJ_AWAY_PTS']).round(1)
    
    # 7. Calculate Probabilities using Normal Distribution
    # Spread > 0 means Home is favored. We calculate the probability that Home Margin > 0.
    # We use scipy.stats.norm.cdf( Projected Spread / Spread Standard Deviation )
    pred_df['HOME_WIN_PROB'] = norm.cdf(pred_df['PROJ_SPREAD'] / NBA_SPREAD_SD)
    pred_df['HOME_WIN_PROB'] = (pred_df['HOME_WIN_PROB'] * 100).round(1)
    pred_df['AWAY_WIN_PROB'] = (100.0 - pred_df['HOME_WIN_PROB']).round(1)
    
    # Select final columns for clean output
    final_output = pred_df[['GAME_DATE', 'GAME_ID', 'MATCHUP', 'PROJ_AWAY_PTS', 'PROJ_HOME_PTS', 'PROJ_TOTAL', 'PROJ_SPREAD', 'AWAY_WIN_PROB', 'HOME_WIN_PROB']]
    
    # Save today's projections
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    final_output.to_csv(out_path, index=False)
    
    print("\n--- TODAY'S NBA PROJECTIONS ---")
    print(final_output[['MATCHUP', 'PROJ_TOTAL', 'PROJ_SPREAD', 'HOME_WIN_PROB']].to_string(index=False))
    print(f"\nProjections saved to {out_path}")

if __name__ == "__main__":
    generate_projections()
