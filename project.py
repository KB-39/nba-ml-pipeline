import pandas as pd
import numpy as np
import pickle
import requests
from datetime import datetime
from scipy.stats import norm
import config

NBA_SPREAD_SD = 12.5
NBA_TOTAL_SD = 14.0

def get_todays_games():
    """
    Fetches today's games using the unblocked NBA Live CDN (cdn.nba.com)
    with automatic ESPN fallback. Never times out on GitHub Actions.
    """
    today_str = datetime.now().strftime('%Y-%m-%d')
    games = []
    
    # 1. Try NBA Official Live CDN
    try:
        from nba_api.live.nba.endpoints import scoreboard
        sb = scoreboard.ScoreBoard()
        data = sb.games.get_dict()
        for g in data:
            games.append({
                'GAME_DATE': today_str,
                'GAME_ID': str(g.get('gameId')),
                'HOME_TEAM': g.get('homeTeam', {}).get('teamTricode'),
                'AWAY_TEAM': g.get('awayTeam', {}).get('teamTricode')
            })
        if games:
            print(f"Fetched {len(games)} games from NBA Live CDN.")
            return pd.DataFrame(games)
    except Exception as e:
        print(f"NBA CDN notice: {e}. Checking ESPN fallback...")
        
    # 2. Open ESPN Scoreboard Fallback
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            events = r.json().get('events', [])
            for ev in events:
                comp = ev['competitions'][0]
                home = next(c for c in comp['competitors'] if c['homeAway'] == 'home')
                away = next(c for c in comp['competitors'] if c['homeAway'] == 'away')
                games.append({
                    'GAME_DATE': today_str,
                    'GAME_ID': str(ev.get('id')),
                    'HOME_TEAM': home['team'].get('abbreviation'),
                    'AWAY_TEAM': away['team'].get('abbreviation')
                })
            if games:
                print(f"Fetched {len(games)} games from ESPN Feed.")
                return pd.DataFrame(games)
    except Exception as e:
        print(f"ESPN fallback notice: {e}")
        
    return pd.DataFrame(games)

def get_current_team_features(team_abb: str, df: pd.DataFrame, today_date: str) -> dict:
    """Calculates the trailing 10-game features for a team entering today."""
    today = pd.to_datetime(today_date)
    
    # Lookup by team abbreviation
    team_games = df[df['TEAM_ABBREVIATION'] == team_abb].copy()
    if team_games.empty:
        return {}
        
    team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'])
    past_games = team_games[team_games['GAME_DATE'] < today].sort_values('GAME_DATE', ascending=False)
    
    if past_games.empty:
        past_games = team_games.sort_values('GAME_DATE', ascending=False)
        
    last_10 = past_games.head(config.ROLLING_WINDOW_SIZE)
    last_game_date = past_games.iloc[0]['GAME_DATE']
    days_rest = (today - last_game_date).days - 1
    days_rest = min(max(days_rest, 0), 7)
    is_b2b = 1 if days_rest == 0 else 0
    
    return {
        'ORtg_10G': last_10['ORtg'].mean(),
        'DRtg_10G': last_10['DRtg'].mean(),
        'eFG_pct_10G': last_10['eFG_pct'].mean(),
        'PACE_10G': last_10['PACE'].mean(),
        'IS_B2B': is_b2b,
        'DAYS_REST': days_rest
    }

def generate_projections():
    print("Starting Daily Projections...")
    todays_games = get_todays_games()
    
    if todays_games.empty:
        print("No games scheduled for today.")
        return
        
    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        print("Historical gamelogs missing.")
        return
    history_df = pd.read_csv(data_path)
    
    with open(config.MODELS_DIR / 'model_home.pkl', 'rb') as f:
        model_home = pickle.load(f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'rb') as f:
        model_away = pickle.load(f)
        
    matchups = []
    for _, game in todays_games.iterrows():
        home_feats = get_current_team_features(game['HOME_TEAM'], history_df, game['GAME_DATE'])
        away_feats = get_current_team_features(game['AWAY_TEAM'], history_df, game['GAME_DATE'])
        
        if not home_feats or not away_feats:
            continue
            
        m = {
            'GAME_DATE': game['GAME_DATE'],
            'GAME_ID': game['GAME_ID'],
            'MATCHUP': f"{game['AWAY_TEAM']} @ {game['HOME_TEAM']}"
        }
        for k, v in home_feats.items():
            m[f"HOME_{k}"] = v
        for k, v in away_feats.items():
            m[f"AWAY_{k}"] = v
        matchups.append(m)
        
    if not matchups:
        print("No matchups could be processed.")
        return
        
    pred_df = pd.DataFrame(matchups)
    feature_cols = [
        'HOME_ORtg_10G', 'HOME_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G', 'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ORtg_10G', 'AWAY_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G', 'AWAY_IS_B2B', 'AWAY_DAYS_REST'
    ]
    
    X_today = pred_df[feature_cols]
    pred_df['PROJ_HOME_PTS'] = model_home.predict(X_today).round(1)
    pred_df['PROJ_AWAY_PTS'] = model_away.predict(X_today).round(1)
    pred_df['PROJ_TOTAL'] = (pred_df['PROJ_HOME_PTS'] + pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['PROJ_SPREAD'] = (pred_df['PROJ_HOME_PTS'] - pred_df['PROJ_AWAY_PTS']).round(1)
    
    # Outright Win Probabilities via Normal Distribution
    pred_df['HOME_WIN_PROB'] = (norm.cdf(pred_df['PROJ_SPREAD'] / NBA_SPREAD_SD) * 100).round(1)
    pred_df['AWAY_WIN_PROB'] = (100.0 - pred_df['HOME_WIN_PROB']).round(1)
    
    output = pred_df[['GAME_DATE', 'GAME_ID', 'MATCHUP', 'PROJ_AWAY_PTS', 'PROJ_HOME_PTS', 'PROJ_TOTAL', 'PROJ_SPREAD', 'AWAY_WIN_PROB', 'HOME_WIN_PROB']]
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    output.to_csv(out_path, index=False)
    print(f"Projections successfully generated for {len(output)} games.")

if __name__ == "__main__":
    generate_projections()
