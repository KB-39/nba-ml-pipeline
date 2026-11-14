import pandas as pd
import numpy as np
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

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

def fetch_espn_final_scores(date_str: str) -> dict:
    """Fetches completed final scores for a given date (YYYY-MM-DD) from ESPN."""
    clean_date = date_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    scores = {}
    
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
            for ev in events:
                status_desc = ev.get('status', {}).get('type', {}).get('description', '')
                # Only record completed games
                if status_desc.lower() in ['final', 'final/ot', 'final/2ot']:
                    comp = ev['competitions'][0]
                    home_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'home')
                    away_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'away')
                    
                    home_abb = normalize_team(home_raw['team'].get('abbreviation'))
                    away_abb = normalize_team(away_raw['team'].get('abbreviation'))
                    
                    try:
                        home_pts = float(home_raw.get('score', 0))
                        away_pts = float(away_raw.get('score', 0))
                        matchup_key = f"{away_abb} @ {home_abb}"
                        scores[matchup_key] = {
                            'HOME_PTS': home_pts,
                            'AWAY_PTS': away_pts,
                            'TOTAL': home_pts + away_pts,
                            'MARGIN': home_pts - away_pts # Positive = Home Won
                        }
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Notice fetching actual scores for {date_str}: {e}")
        
    return scores

def grade_matchup(row: pd.Series, actual: dict) -> dict:
    """Calculates win/loss outcomes for Spread (ATS), Total (O/U), and Straight Up (SU)."""
    home_pts = actual['HOME_PTS']
    away_pts = actual['AWAY_PTS']
    act_total = actual['TOTAL']
    act_margin = actual['MARGIN'] # Actual Home Margin
    
    # 1. Straight Up (SU / Moneyline)
    model_picked_home = row['PROJ_SPREAD'] > 0
    home_won = act_margin > 0
    if act_margin == 0:
        su_result = 'PUSH'
    elif model_picked_home == home_won:
        su_result = 'WIN'
    else:
        su_result = 'LOSS'
        
    # 2. Against The Spread (ATS)
    ats_result = 'N/A'
    if pd.notna(row.get('BOOK_HOME_SPREAD')) and pd.notna(row.get('SPREAD_EDGE')):
        book_home_spread = row['BOOK_HOME_SPREAD']
        sp_edge = row['SPREAD_EDGE']
        
        # Cover Margin: Actual Home Margin - Book Home Spread
        cover_margin = act_margin - book_home_spread
        
        # SPREAD_EDGE >= 1.5 -> Model picked HOME
        # SPREAD_EDGE <= -1.5 -> Model picked AWAY
        if sp_edge >= 1.5:
            if cover_margin > 0:
                ats_result = 'WIN'
            elif cover_margin < 0:
                ats_result = 'LOSS'
            else:
                ats_result = 'PUSH'
        elif sp_edge <= -1.5:
            if cover_margin < 0:
                ats_result = 'WIN'
            elif cover_margin > 0:
                ats_result = 'LOSS'
            else:
                ats_result = 'PUSH'
        else:
            ats_result = 'PASS'
            
    # 3. Totals (O/U)
    ou_result = 'N/A'
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = row['BOOK_TOTAL']
        tot_edge = row['TOTAL_EDGE']
        
        if tot_edge >= 2.0: # Leaned OVER
            if act_total > book_tot:
                ou_result = 'WIN'
            elif act_total < book_tot:
                ou_result = 'LOSS'
            else:
                ou_result = 'PUSH'
        elif tot_edge <= -2.0: # Leaned UNDER
            if act_total < book_tot:
                ou_result = 'WIN'
            elif act_total > book_tot:
                ou_result = 'LOSS'
            else:
                ou_result = 'PUSH'
        else:
            ou_result = 'PASS'
            
    return {
        'ACTUAL_AWAY_PTS': away_pts,
        'ACTUAL_HOME_PTS': home_pts,
        'ACTUAL_TOTAL': act_total,
        'ACTUAL_SPREAD': act_margin,
        'TOTAL_MAE': abs(row['PROJ_TOTAL'] - act_total),
        'SPREAD_MAE': abs(row['PROJ_SPREAD'] - act_margin),
        'SU_RESULT': su_result,
        'ATS_RESULT': ats_result,
        'OU_RESULT': ou_result
    }

def update_historical_log():
    print("Updating & Live-Grading Historical Log...")
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    if not todays_path.exists():
        print("No daily projections found.")
        return
        
    todays_df = pd.read_csv(todays_path)
    
    # 1. Load or Initialize Historical Log
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
    else:
        hist_df = pd.DataFrame()
        
    # 2. Append new games (deduplicating by GAME_DATE + MATCHUP)
    if not hist_df.empty and 'MATCHUP' in hist_df.columns:
        existing_keys = set(hist_df['GAME_DATE'].astype(str) + "_" + hist_df['MATCHUP'])
        new_games = todays_df[~(todays_df['GAME_DATE'].astype(str) + "_" + todays_df['MATCHUP']).isin(existing_keys)]
        if not new_games.empty:
            hist_df = pd.concat([hist_df, new_games], ignore_index=True)
    else:
        hist_df = todays_df.copy()
        
    # Ensure result columns exist
    for col in ['ACTUAL_AWAY_PTS', 'ACTUAL_HOME_PTS', 'ACTUAL_TOTAL', 'ACTUAL_SPREAD', 
                'TOTAL_MAE', 'SPREAD_MAE', 'SU_RESULT', 'ATS_RESULT', 'OU_RESULT']:
        if col not in hist_df.columns:
            hist_df[col] = np.nan
            
    # 3. Grade Ungraded Games
    ungraded = hist_df[hist_df['ACTUAL_TOTAL'].isna()]
    if not ungraded.empty:
        unique_dates = ungraded['GAME_DATE'].unique()
        print(f"Checking final scores for {len(unique_dates)} past dates...")
        
        for d in unique_dates:
            scores_dict = fetch_espn_final_scores(str(d))
            if not scores_dict:
                continue
                
            for idx in hist_df[hist_df['GAME_DATE'] == d].index:
                matchup = hist_df.at[idx, 'MATCHUP']
                if matchup in scores_dict:
                    grades = grade_matchup(hist_df.loc[idx], scores_dict[matchup])
                    for k, v in grades.items():
                        hist_df.at[idx, k] = v
                        
    # 4. Save back to disk
    hist_df.to_csv(hist_path, index=False)
    
    # 5. Print Summary to Console
    graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()]
    if not graded.empty:
        ats_wins = len(graded[graded['ATS_RESULT'] == 'WIN'])
        ats_losses = len(graded[graded['ATS_RESULT'] == 'LOSS'])
        su_wins = len(graded[graded['SU_RESULT'] == 'WIN'])
        su_losses = len(graded[graded['SU_RESULT'] == 'LOSS'])
        ou_wins = len(graded[graded['OU_RESULT'] == 'WIN'])
        ou_losses = len(graded[graded['OU_RESULT'] == 'LOSS'])
        
        print("\n--- LIFETIME MODEL PERFORMANCE AUDIT ---")
        print(f"Total Games Graded:  {len(graded)}")
        print(f"Spreads (ATS):       {ats_wins}W - {ats_losses}L")
        print(f"Straight Up (SU):    {su_wins}W - {su_losses}L")
        print(f"Totals (O/U):        {ou_wins}W - {ou_losses}L")
        print(f"Spread Average MAE:  {graded['SPREAD_MAE'].mean():.2f} pts")
        print(f"Total Average MAE:   {graded['TOTAL_MAE'].mean():.2f} pts\n")

if __name__ == "__main__":
    update_historical_log()
