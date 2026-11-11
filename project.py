import pandas as pd
import numpy as np
import pickle
import requests
from datetime import datetime
from scipy.stats import norm
import config

NBA_SPREAD_SD = 12.5
NBA_TOTAL_SD = 14.0

TEAM_ABBR_MAP = {
    'GS': 'GSW', 'GSW': 'GSW',
    'NY': 'NYK', 'NYK': 'NYK',
    'NO': 'NOP', 'NOP': 'NOP',
    'SA': 'SAS', 'SAS': 'SAS',
    'WSH': 'WAS', 'WAS': 'WAS',
    'UTAH': 'UTA', 'UTA': 'UTA',
    'PHO': 'PHX', 'PHX': 'PHX',
    'BK': 'BKN', 'BKN': 'BKN',
    'CHO': 'CHA', 'CHA': 'CHA'
}

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def get_todays_games():
    today_str = datetime.now().strftime('%Y-%m-%d')
    games = []
    
    # 1. Try NBA Official Live CDN
    try:
        from nba_api.live.nba.endpoints import scoreboard
        sb = scoreboard.ScoreBoard()
        data = sb.get_dict().get('scoreboard', {}).get('games', [])
        for g in data:
            home = normalize_team(g.get('homeTeam', {}).get('teamTricode'))
            away = normalize_team(g.get('awayTeam', {}).get('teamTricode'))
            if home and away:
                games.append({
                    'GAME_DATE': today_str,
                    'GAME_ID': str(g.get('gameId')),
                    'HOME_TEAM': home,
                    'AWAY_TEAM': away
                })
        if games:
            return pd.DataFrame(games)
    except Exception as e:
        print(f"NBA CDN notice: {e}")
        
    # 2. Open ESPN Scoreboard Feed
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            events = r.json().get('events', [])
            for ev in events:
                comp = ev['competitions'][0]
                home_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'home')['team'].get('abbreviation')
                away_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'away')['team'].get('abbreviation')
                home = normalize_team(home_raw)
                away = normalize_team(away_raw)
                if home and away:
                    games.append({
                        'GAME_DATE': today_str,
                        'GAME_ID': str(ev.get('id')),
                        'HOME_TEAM': home,
                        'AWAY_TEAM': away
                    })
            if games:
                return pd.DataFrame(games)
    except Exception as e:
        print(f"ESPN feed notice: {e}")
        
    return pd.DataFrame(games)

def get_current_team_features(team_abb: str, df: pd.DataFrame, today_date: str) -> dict:
    today = pd.to_datetime(today_date)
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

def get_injury_impact(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    """Calculates missing points deduction and generates injury notes."""
    if injuries_df.empty:
        return 0.0, ""
    
    team_inj = injuries_df[injuries_df['TEAM_ABBREVIATION'] == team_abb]
    if team_inj.empty:
        return 0.0, ""
        
    # Cap total missing player penalty at 12.0 points to prevent replacement distortion
    total_deduction = min(float(team_inj['POINT_IMPACT'].sum()), 12.0)
    
    # Create brief summary string (e.g., "S. Barnes (-4.0), I. Quickley (-2.5)")
    player_notes = []
    for _, row in team_inj.iterrows():
        short_name = row['PLAYER_NAME'].split()[-1] # Last name
        player_notes.append(f"{short_name} (-{row['POINT_IMPACT']:.1f})")
    
    notes_str = ", ".join(player_notes)
    return total_deduction, notes_str

def generate_projections():
    print("Starting Daily Projections Engine (Player-Adjusted)...")
    todays_games = get_todays_games()
    if todays_games.empty:
        print("No games scheduled for today.")
        return
        
    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        print("Historical gamelogs missing.")
        return
    history_df = pd.read_csv(data_path)
    
    # Load today's injuries
    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()
    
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
            'MATCHUP': f"{game['AWAY_TEAM']} @ {game['HOME_TEAM']}",
            'HOME_TEAM': game['HOME_TEAM'],
            'AWAY_TEAM': game['AWAY_TEAM']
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
    raw_home_pts = model_home.predict(X_today)
    raw_away_pts = model_away.predict(X_today)
    
    # Apply Roster & Injury Adjustments
    adj_home_pts, adj_away_pts, injury_summaries = [], [], []
    for i, row in pred_df.iterrows():
        home_deduction, home_notes = get_injury_impact(row['HOME_TEAM'], injuries_df)
        away_deduction, away_notes = get_injury_impact(row['AWAY_TEAM'], injuries_df)
        
        adj_home_pts.append(round(raw_home_pts[i] - home_deduction, 1))
        adj_away_pts.append(round(raw_away_pts[i] - away_deduction, 1))
        
        summary_parts = []
        if away_notes:
            summary_parts.append(f"{row['AWAY_TEAM']}: {away_notes}")
        if home_notes:
            summary_parts.append(f"{row['HOME_TEAM']}: {home_notes}")
            
        injury_summaries.append(" | ".join(summary_parts) if summary_parts else "None")
        
    pred_df['PROJ_HOME_PTS'] = adj_home_pts
    pred_df['PROJ_AWAY_PTS'] = adj_away_pts
    pred_df['PROJ_TOTAL'] = (pred_df['PROJ_HOME_PTS'] + pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['PROJ_SPREAD'] = (pred_df['PROJ_HOME_PTS'] - pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['INJURY_NOTES'] = injury_summaries
    
    # Outright Win Probabilities via Normal Distribution
    pred_df['HOME_WIN_PROB'] = (norm.cdf(pred_df['PROJ_SPREAD'] / NBA_SPREAD_SD) * 100).round(1)
    pred_df['AWAY_WIN_PROB'] = (100.0 - pred_df['HOME_WIN_PROB']).round(1)
    
    output = pred_df[['GAME_DATE', 'GAME_ID', 'MATCHUP', 'PROJ_AWAY_PTS', 'PROJ_HOME_PTS', 'PROJ_TOTAL', 'PROJ_SPREAD', 'AWAY_WIN_PROB', 'HOME_WIN_PROB', 'INJURY_NOTES']]
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    output.to_csv(out_path, index=False)
    print(f"Player-adjusted projections generated for {len(output)} games.")

if __name__ == "__main__":
    generate_projections()
