import pandas as pd
import numpy as np
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
V25_START_DATE = "2026-11-30"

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

def calc_bet_payout(won: bool, american_odds: float) -> float:
    """Standard unit accounting: Risk to win 1.0u on favorites (-odds); risk 1.0u on dogs (+odds)."""
    odds = float(american_odds) if pd.notna(american_odds) and abs(float(american_odds)) >= 100 else -110.0
    if won:
        return (odds / 100.0) if odds > 0 else 1.00
    else:
        return -1.00 if odds > 0 else -(abs(odds) / 100.0)

def fetch_espn_final_scores(date_str: str) -> dict:
    clean_date = date_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    scores = {}
    
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
            for ev in events:
                status_desc = ev.get('status', {}).get('type', {}).get('description', '')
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
                            'MARGIN': home_pts - away_pts
                        }
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Notice fetching actual scores for {date_str}: {e}")
        
    return scores

def grade_matchup(row: pd.Series, actual: dict) -> dict:
    home_pts = actual['HOME_PTS']
    away_pts = actual['AWAY_PTS']
    act_total = actual['TOTAL']
    act_margin = actual['MARGIN']
    
    matchup_str = str(row.get('MATCHUP', ''))
    if ' @ ' in matchup_str:
        a_team, h_team = [p.strip() for p in matchup_str.split(' @ ')[:2]]
    else:
        a_team = str(row.get('AWAY_TEAM', ''))
        h_team = str(row.get('HOME_TEAM', ''))
        
    # 1. Straight Up (SU) & Real Moneyline P&L
    model_picked_home = row['PROJ_SPREAD'] > 0
    home_won = act_margin > 0
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    picked_dog = (model_picked_home and book_home_spread < 0) or (not model_picked_home and book_home_spread > 0)
    
    if act_margin == 0:
        su_result = 'PUSH'
    elif model_picked_home == home_won:
        su_result = 'WIN'
    else:
        su_result = 'LOSS'
        
    ml_val_res = 'N/A'
    ml_units = np.nan
    ml_pick_str = str(row.get('ML_VALUE_PICK', 'Pass'))
    if ml_pick_str not in ['Pass', 'N/A', 'nan'] and h_team and a_team:
        if h_team in ml_pick_str:
            ml_won = home_won
            odds = row.get('BOOK_HOME_ML')
        else:
            ml_won = not home_won
            odds = row.get('BOOK_AWAY_ML')
            
        if pd.notna(odds) and abs(float(odds)) >= 100:
            ml_val_res = 'WIN' if ml_won else 'LOSS'
            ml_units = round(calc_bet_payout(ml_won, odds), 3)
            
    # 2. Against The Spread (ATS)
    ats_result = 'N/A'
    spread_tier = 'PASS'
    ats_units = np.nan
    if pd.notna(row.get('BOOK_HOME_SPREAD')) and pd.notna(row.get('SPREAD_EDGE')):
        sp_edge = float(row['SPREAD_EDGE'])
        abs_edge = abs(sp_edge)
        cover_margin = act_margin - book_home_spread
        
        if 2.0 <= abs_edge <= 5.9:
            spread_tier = 'SWEET_SPOT'
        elif abs_edge >= 6.0:
            spread_tier = 'EXTREME_EDGE'
        else:
            spread_tier = 'PASS'
            
        if sp_edge >= 2.0:
            odds = row.get('HOME_SP_ODDS', -110.0)
            if cover_margin > 0:
                ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif cover_margin < 0:
                ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ats_result, ats_units = 'PUSH', 0.0
        elif sp_edge <= -2.0:
            odds = row.get('AWAY_SP_ODDS', -110.0)
            if cover_margin < 0:
                ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif cover_margin > 0:
                ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ats_result, ats_units = 'PUSH', 0.0
        else:
            ats_result = 'PASS'
            
    # 3. Totals (O/U)
    ou_result = 'N/A'
    total_direction = 'PASS'
    ou_units = np.nan
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        tot_edge = float(row['TOTAL_EDGE'])
        
        if tot_edge >= 2.5:
            total_direction = 'OVER'
            odds = row.get('OVER_ODDS', -110.0)
            if act_total > book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total < book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
        elif tot_edge <= -2.5:
            total_direction = 'UNDER'
            odds = row.get('UNDER_ODDS', -110.0)
            if act_total < book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total > book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
        else:
            ou_result = 'PASS'
            
    game_date_str = str(row.get('GAME_DATE', ''))
    version_tag = 'v2.5' if game_date_str >= V25_START_DATE else 'v1.0_legacy'
    
    return {
        'ACTUAL_AWAY_PTS': away_pts,
        'ACTUAL_HOME_PTS': home_pts,
        'ACTUAL_TOTAL': act_total,
        'ACTUAL_SPREAD': act_margin,
        'TOTAL_MAE': abs(row['PROJ_TOTAL'] - act_total),
        'SPREAD_MAE': abs(row['PROJ_SPREAD'] - act_margin),
        'SU_RESULT': su_result,
        'PICKED_DOG': 1 if picked_dog else 0,
        'ATS_RESULT': ats_result,
        'SPREAD_TIER': spread_tier,
        'ATS_UNITS': ats_units,
        'OU_RESULT': ou_result,
        'TOTAL_DIRECTION': total_direction,
        'OU_UNITS': ou_units,
        'ML_VALUE_RESULT': ml_val_res,
        'ML_UNITS': ml_units,
        'ENGINE_VERSION': version_tag
    }

def update_historical_log():
    print("Updating & Live-Grading Historical Log...")
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    if not todays_path.exists():
        return
        
    todays_df = pd.read_csv(todays_path)
    
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
    else:
        hist_df = pd.DataFrame()
        
    for col in todays_df.columns:
        if col not in hist_df.columns:
            hist_df[col] = np.nan
        if todays_df[col].dtype == object:
            hist_df[col] = hist_df[col].astype(object)
            
    if not hist_df.empty and 'MATCHUP' in hist_df.columns:
        hist_df['KEY'] = hist_df['GAME_DATE'].astype(str) + "_" + hist_df['MATCHUP']
        
        new_rows = []
        updated_count = 0
        for _, row in todays_df.iterrows():
            key = str(row['GAME_DATE']) + "_" + str(row['MATCHUP'])
            match_idx = hist_df.index[hist_df['KEY'] == key].tolist()
            
            if not match_idx:
                new_rows.append(row.to_dict())
            else:
                idx = match_idx[0]
                is_ungraded = pd.isna(hist_df.at[idx, 'ACTUAL_TOTAL'])
                is_pre_game = str(row.get('GAME_STATE', 'pre')) == 'pre'
                if is_ungraded and is_pre_game:
                    for col in todays_df.columns:
                        hist_df.at[idx, col] = row[col]
                    updated_count += 1
                    
        hist_df = hist_df.drop(columns=['KEY'])
        if new_rows:
            hist_df = pd.concat([hist_df, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        hist_df = todays_df.copy()
        
    for col in ['SU_RESULT', 'ATS_RESULT', 'OU_RESULT', 'SPREAD_TIER', 'TOTAL_DIRECTION', 'ML_VALUE_RESULT', 'ENGINE_VERSION']:
        if col not in hist_df.columns:
            hist_df[col] = None
        hist_df[col] = hist_df[col].astype(object)
        
    for col in ['ACTUAL_AWAY_PTS', 'ACTUAL_HOME_PTS', 'ACTUAL_TOTAL', 'ACTUAL_SPREAD', 
                'TOTAL_MAE', 'SPREAD_MAE', 'PICKED_DOG', 'ATS_UNITS', 'OU_UNITS', 'ML_UNITS']:
        if col not in hist_df.columns:
            hist_df[col] = np.nan
            
    ungraded = hist_df[hist_df['ACTUAL_TOTAL'].isna()]
    if not ungraded.empty:
        unique_dates = ungraded['GAME_DATE'].unique()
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
                        
    hist_df.to_csv(hist_path, index=False)
    print("Historical telemetry log synced and graded.")

if __name__ == "__main__":
    update_historical_log()
