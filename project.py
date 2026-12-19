import pandas as pd
import numpy as np
import pickle
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import norm
import config

NBA_SPREAD_SD = 12.5
TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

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

def format_player_short_name(full_name: str) -> str:
    suffixes = {'JR', 'SR', 'II', 'III', 'IV', 'V'}
    parts = [p for p in str(full_name).split() if p.replace('.', '').upper() not in suffixes]
    if len(parts) > 1:
        return f"{parts[0][0]}. {parts[-1]}"
    return str(full_name)

def parse_valid_american_odds(val) -> float:
    if val is None or pd.isna(val):
        return np.nan
    try:
        s = str(val).strip().upper()
        if s in ['EVEN', 'EV', 'PK']:
            return 100.0
        num = float(s)
        if abs(num) >= 100.0:
            return num
    except Exception:
        pass
    return np.nan

def parse_book_spread(details: str, home_team: str, away_team: str) -> tuple[float, str]:
    if pd.isna(details) or not details or str(details).strip() in ['EVEN', 'PK', 'N/A', 'nan']:
        return 0.0, "PK"
        
    parts = str(details).strip().split()
    if len(parts) >= 2:
        fav_team = normalize_team(parts[0])
        try:
            spread_val = abs(float(parts[1]))
            if fav_team == home_team:
                return spread_val, f"{home_team} -{spread_val:.1f}"
            elif fav_team == away_team:
                return -spread_val, f"{away_team} -{spread_val:.1f}"
        except ValueError:
            pass
    return 0.0, str(details)

def american_to_implied_prob(ml_val: float) -> float:
    if pd.isna(ml_val) or ml_val == 0:
        return 50.0
    if ml_val < 0:
        return (abs(ml_val) / (abs(ml_val) + 100.0)) * 100.0
    else:
        return (100.0 / (ml_val + 100.0)) * 100.0

def format_tip_time(raw_date: str, game_state: str) -> tuple[str, int]:
    if game_state == 'in':
        return "🔴 LIVE", 2
    if game_state == 'post':
        return "🏁 FINAL", 3
        
    try:
        dt_utc = datetime.fromisoformat(raw_date.replace('Z', '+00:00'))
        dt_ct = dt_utc.astimezone(TIMEZONE_CT)
        tip_str = dt_ct.strftime("%I:%M %p").lstrip("0") + " CT"
        return tip_str, int(dt_ct.timestamp())
    except Exception:
        return "TBD", 1

def fetch_pickcenter_odds(session: requests.Session, event_id: str) -> dict:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    res = {}
    try:
        r = session.get(url, timeout=5)
        if r.status_code == 200:
            pc = r.json().get('pickcenter', [])
            if pc:
                p = pc[0]
                h_obj = p.get('homeTeamOdds') or {}
                a_obj = p.get('awayTeamOdds') or {}
                ml_obj = p.get('moneyline') or {}
                sp_obj = p.get('pointSpread') or {}
                tot_obj = p.get('total') or {}
                
                res['home_ml'] = parse_valid_american_odds(
                    h_obj.get('moneyLine') or (ml_obj.get('home') or {}).get('close', {}).get('odds') or (ml_obj.get('home') or {}).get('open', {}).get('odds')
                )
                res['away_ml'] = parse_valid_american_odds(
                    a_obj.get('moneyLine') or (ml_obj.get('away') or {}).get('close', {}).get('odds') or (ml_obj.get('away') or {}).get('open', {}).get('odds')
                )
                res['home_sp_odds'] = parse_valid_american_odds(
                    (sp_obj.get('home') or {}).get('close', {}).get('odds') or h_obj.get('spreadOdds')
                )
                res['away_sp_odds'] = parse_valid_american_odds(
                    (sp_obj.get('away') or {}).get('close', {}).get('odds') or a_obj.get('spreadOdds')
                )
                res['over_odds'] = parse_valid_american_odds(
                    (tot_obj.get('over') or {}).get('close', {}).get('odds') or p.get('overOdds')
                )
                res['under_odds'] = parse_valid_american_odds(
                    (tot_obj.get('under') or {}).get('close', {}).get('odds') or p.get('underOdds')
                )
    except Exception:
        pass
    return res

def get_todays_games(today_str: str) -> pd.DataFrame:
    games = []
    clean_date = today_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    
    try:
        r = session.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
            needs_pickcenter = []
            
            for ev in events:
                comp = ev['competitions'][0]
                home_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'home')['team'].get('abbreviation')
                away_raw = next(c for c in comp['competitors'] if c['homeAway'] == 'away')['team'].get('abbreviation')
                home = normalize_team(home_raw)
                away = normalize_team(away_raw)
                
                game_state = ev.get('status', {}).get('type', {}).get('state', 'pre')
                raw_date = ev.get('date', '')
                tip_time_str, sort_ts = format_tip_time(raw_date, game_state)
                
                odds_list = comp.get('odds', [])
                book_total = np.nan
                book_spread_str = "N/A"
                book_home_spread = 0.0
                home_ml = np.nan
                away_ml = np.nan
                home_sp_odds = np.nan
                away_sp_odds = np.nan
                over_odds = np.nan
                under_odds = np.nan
                
                if odds_list:
                    primary_odd = odds_list[0]
                    raw_ou = primary_odd.get('overUnder')
                    if raw_ou is not None:
                        try:
                            book_total = float(raw_ou)
                        except ValueError:
                            pass
                    raw_details = primary_odd.get('details', 'N/A')
                    book_home_spread, book_spread_str = parse_book_spread(raw_details, home, away)
                    
                    home_odds_obj = primary_odd.get('homeTeamOdds') or {}
                    away_odds_obj = primary_odd.get('awayTeamOdds') or {}
                    
                    home_ml = parse_valid_american_odds(home_odds_obj.get('moneyLine'))
                    away_ml = parse_valid_american_odds(away_odds_obj.get('moneyLine'))
                    home_sp_odds = parse_valid_american_odds(home_odds_obj.get('spreadOdds'))
                    away_sp_odds = parse_valid_american_odds(away_odds_obj.get('spreadOdds'))
                    over_odds = parse_valid_american_odds(primary_odd.get('overOdds'))
                    under_odds = parse_valid_american_odds(primary_odd.get('underOdds'))
                
                eid = str(ev.get('id'))
                if home and away:
                    g_dict = {
                        'GAME_DATE': today_str,
                        'GAME_ID': eid,
                        'HOME_TEAM': home,
                        'AWAY_TEAM': away,
                        'TIP_TIME': tip_time_str,
                        'GAME_STATE': game_state,
                        'SORT_TS': sort_ts,
                        'BOOK_TOTAL': book_total,
                        'BOOK_SPREAD_STR': book_spread_str,
                        'BOOK_HOME_SPREAD': book_home_spread,
                        'BOOK_HOME_ML': home_ml,
                        'BOOK_AWAY_ML': away_ml,
                        'HOME_SP_ODDS': home_sp_odds,
                        'AWAY_SP_ODDS': away_sp_odds,
                        'OVER_ODDS': over_odds,
                        'UNDER_ODDS': under_odds
                    }
                    games.append(g_dict)
                    if game_state == 'pre' and (pd.isna(home_ml) or pd.isna(away_ml)):
                        needs_pickcenter.append(len(games) - 1)
                        
            if needs_pickcenter:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(fetch_pickcenter_odds, session, games[idx]['GAME_ID']): idx for idx in needs_pickcenter}
                    for fut in as_completed(futs):
                        idx = futs[fut]
                        pc_data = fut.result()
                        for k_pc, k_g in [
                            ('home_ml', 'BOOK_HOME_ML'), ('away_ml', 'BOOK_AWAY_ML'),
                            ('home_sp_odds', 'HOME_SP_ODDS'), ('away_sp_odds', 'AWAY_SP_ODDS'),
                            ('over_odds', 'OVER_ODDS'), ('under_odds', 'UNDER_ODDS')
                        ]:
                            if pd.isna(games[idx][k_g]) and pd.notna(pc_data.get(k_pc)):
                                games[idx][k_g] = pc_data[k_pc]
                                
            for g in games:
                for k_j in ['HOME_SP_ODDS', 'AWAY_SP_ODDS', 'OVER_ODDS', 'UNDER_ODDS']:
                    if pd.isna(g[k_j]):
                        g[k_j] = -110.0
                        
            if games:
                return pd.DataFrame(games)
    except Exception as e:
        print(f"Notice: ESPN schedule fetch: {e}")
        
    return pd.DataFrame(games)

def prepare_sos_team_ratings(history_df: pd.DataFrame, today_str: str) -> tuple[dict, float, float]:
    today = pd.to_datetime(today_str)
    df = history_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df[df['GAME_DATE'] < today].sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)
    
    curr_26 = df[df['SEASON'] == '2026-27']
    league_eff = curr_26['ORtg'].mean() if not curr_26.empty else df['ORtg'].mean()
    league_pace = curr_26['PACE'].mean() if not curr_26.empty else df['PACE'].mean()
    
    df_chrono = df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    daily_eff = df_chrono.groupby('GAME_DATE')['ORtg'].mean().reset_index().sort_values('GAME_DATE')
    daily_eff['LEAGUE_EFF'] = daily_eff['ORtg'].expanding().mean().shift(1).fillna(114.0)
    df = pd.merge(df, daily_eff[['GAME_DATE', 'LEAGUE_EFF']], on='GAME_DATE', how='left')
    
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ORtg', 'DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[f'{col}_TRAIL'] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5
        
    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_TRAIL', 'DRtg_TRAIL']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK',
        'ORtg_TRAIL': 'OPP_ORtg_TRAIL',
        'DRtg_TRAIL': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)
    
    df['ADJ_ORtg'] = df['ORtg'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    
    team_ratings = {}
    for team_abb, grp in df.groupby('TEAM_ABBREVIATION'):
        grp = grp.sort_values('GAME_DATE', ascending=False)
        curr_grp = grp[grp['SEASON'] == '2026-27']
        sample = curr_grp if len(curr_grp) >= 5 else grp.head(35)
        last_10 = sample.head(10)
        last_5 = sample.head(5)
        
        last_game_date = grp.iloc[0]['GAME_DATE']
        days_rest = min(max((today - last_game_date).days - 1, 0), 7)
        is_b2b = 1 if days_rest == 0 else 0
        
        days_ago = (today - grp['GAME_DATE']).dt.days
        games_7d = float(((days_ago >= 1) & (days_ago <= 7)).sum())
        
        team_ratings[team_abb] = {
            'ADJ_ORtg_REC': 0.25 * sample['ADJ_ORtg'].mean() + 0.45 * last_10['ADJ_ORtg'].mean() + 0.30 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_REC': 0.25 * sample['ADJ_DRtg'].mean() + 0.45 * last_10['ADJ_DRtg'].mean() + 0.30 * last_5['ADJ_DRtg'].mean(),
            'eFG_pct_REC': 0.25 * sample['eFG_pct'].mean() + 0.45 * last_10['eFG_pct'].mean() + 0.30 * last_5['eFG_pct'].mean(),
            'PACE_REC': 0.25 * sample['PACE'].mean() + 0.45 * last_10['PACE'].mean() + 0.30 * last_5['PACE'].mean(),
            'IS_B2B': is_b2b,
            'DAYS_REST': days_rest,
            'GAMES_7D': games_7d,
            'ADJ_ORtg_TOT': 0.50 * last_10['ADJ_ORtg'].mean() + 0.50 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_TOT': 0.50 * last_10['ADJ_DRtg'].mean() + 0.50 * last_5['ADJ_DRtg'].mean(),
            'PACE_TOT': 0.50 * last_10['PACE'].mean() + 0.50 * last_5['PACE'].mean(),
            'FG3A_RATE_REC': last_10['FG3A_RATE'].mean(),
            'FT_RATE_REC': last_10['FT_RATE'].mean(),
            'TOV_RATE_REC': last_10['TOV_RATE'].mean()
        }
        
    return team_ratings, league_eff, league_pace

def calculate_injury_impact(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty:
        return 0.0, ""
    
    team_inj = injuries_df[injuries_df['TEAM_ABBREVIATION'] == team_abb].copy()
    if team_inj.empty:
        return 0.0, ""
        
    team_inj = team_inj.sort_values(by='POINT_IMPACT', ascending=False).reset_index(drop=True)
    
    weights = [1.00, 0.85, 0.70, 0.50]
    total_deduction = 0.0
    display_notes = []
    fresh_idx = 0
    
    for _, row in team_inj.iterrows():
        impact = float(row['POINT_IMPACT'])
        short_name = format_player_short_name(row['PLAYER_NAME'])
        
        if impact > 0.0:
            weight = weights[fresh_idx] if fresh_idx < len(weights) else 0.30
            total_deduction += (impact * weight)
            fresh_idx += 1
            if impact >= 0.8:
                display_notes.append(f"{short_name} (-{impact:.1f})")
    
    final_deduction = min(round(total_deduction, 1), 8.5)
    return final_deduction, ", ".join(display_notes)

def generate_projections():
    print("Starting v3.5 True Calibration Projections Engine...")
    
    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    todays_games = get_todays_games(today_str)
    
    if todays_games.empty:
        print(f"No games found for {today_str}.")
        return
        
    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        return
    history_df = pd.read_csv(data_path)
    
    team_ratings, league_eff, league_pace = prepare_sos_team_ratings(history_df, today_str)
    
    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()
    
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    locked_rows = {}
    if out_path.exists():
        try:
            old_df = pd.read_csv(out_path)
            if not old_df.empty and str(old_df.iloc[0]['GAME_DATE']) == today_str:
                for _, r in old_df.iterrows():
                    locked_rows[r['MATCHUP']] = r.to_dict()
        except Exception:
            pass

    with open(config.MODELS_DIR / 'model_spread.pkl', 'rb') as f:
        model_spread = pickle.load(f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'rb') as f:
        model_total = pickle.load(f)
        
    prob_calibrator = None
    prob_path = config.MODELS_DIR / 'model_win_prob.pkl'
    if prob_path.exists():
        with open(prob_path, 'rb') as f:
            prob_calibrator = pickle.load(f)
        
    spread_cols = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]
    total_cols = [
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]
    
    final_rows = []
    pre_game_batch = []
    
    for _, game in todays_games.iterrows():
        home_abb = game['HOME_TEAM']
        away_abb = game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        
        if game['GAME_STATE'] in ['in', 'post'] and matchup_str in locked_rows:
            frozen = locked_rows[matchup_str].copy()
            frozen['TIP_TIME'] = game['TIP_TIME']
            frozen['GAME_STATE'] = game['GAME_STATE']
            frozen['SORT_TS'] = game['SORT_TS']
            final_rows.append(frozen)
            continue
            
        h = team_ratings.get(home_abb)
        a = team_ratings.get(away_abb)
        if not h or not a:
            continue
            
        b_tot = game['BOOK_TOTAL']
        b_spd_str = game['BOOK_SPREAD_STR']
        b_spd_val = game['BOOK_HOME_SPREAD']
        h_ml = game.get('BOOK_HOME_ML', np.nan)
        a_ml = game.get('BOOK_AWAY_ML', np.nan)
        h_sp_o = game.get('HOME_SP_ODDS', -110.0)
        a_sp_o = game.get('AWAY_SP_ODDS', -110.0)
        ov_o = game.get('OVER_ODDS', -110.0)
        un_o = game.get('UNDER_ODDS', -110.0)
        
        if matchup_str in locked_rows:
            prev = locked_rows[matchup_str]
            if pd.isna(b_tot) and pd.notna(prev.get('BOOK_TOTAL')):
                b_tot = prev['BOOK_TOTAL']
                b_spd_str = prev.get('BOOK_SPREAD_STR', 'N/A')
                b_spd_val = prev.get('BOOK_HOME_SPREAD', 0.0)
                h_sp_o = prev.get('HOME_SP_ODDS', -110.0)
                a_sp_o = prev.get('AWAY_SP_ODDS', -110.0)
                ov_o = prev.get('OVER_ODDS', -110.0)
                un_o = prev.get('UNDER_ODDS', -110.0)
            if pd.isna(h_ml) and pd.notna(prev.get('BOOK_HOME_ML')):
                h_ml = prev.get('BOOK_HOME_ML', np.nan)
                a_ml = prev.get('BOOK_AWAY_ML', np.nan)
                
        exp_pace_sp = (h['PACE_REC'] * a['PACE_REC']) / league_pace
        h_raw = (exp_pace_sp / 100.0) * (league_eff + (h['ADJ_ORtg_REC'] - a['ADJ_DRtg_REC']))
        a_raw = (exp_pace_sp / 100.0) * (league_eff + (a['ADJ_ORtg_REC'] - h['ADJ_DRtg_REC']))
        
        exp_pace_tot = (h['PACE_TOT'] * a['PACE_TOT']) / league_pace
        h_eff_tot = league_eff + (h['ADJ_ORtg_TOT'] - league_eff) + (a['ADJ_DRtg_TOT'] - league_eff)
        a_eff_tot = league_eff + (a['ADJ_ORtg_TOT'] - league_eff) + (h['ADJ_DRtg_TOT'] - league_eff)
        
        m = {
            'GAME_DATE': today_str,
            'GAME_ID': game['GAME_ID'],
            'MATCHUP': matchup_str,
            'TIP_TIME': game['TIP_TIME'],
            'GAME_STATE': game['GAME_STATE'],
            'SORT_TS': game['SORT_TS'],
            'HOME_TEAM': home_abb,
            'AWAY_TEAM': away_abb,
            'BOOK_TOTAL': b_tot,
            'BOOK_SPREAD_STR': b_spd_str,
            'BOOK_HOME_SPREAD': b_spd_val,
            'BOOK_HOME_ML': h_ml,
            'BOOK_AWAY_ML': a_ml,
            'HOME_SP_ODDS': h_sp_o,
            'AWAY_SP_ODDS': a_sp_o,
            'OVER_ODDS': ov_o,
            'UNDER_ODDS': un_o,
            'NET_ADJ_EDGE': (h['ADJ_ORtg_REC'] - h['ADJ_DRtg_REC']) - (a['ADJ_ORtg_REC'] - a['ADJ_DRtg_REC']),
            'EFG_DIFF': h['eFG_pct_REC'] - a['eFG_pct_REC'],
            'REST_DIFF': h['DAYS_REST'] - a['DAYS_REST'],
            'B2B_DIFF': h['IS_B2B'] - a['IS_B2B'],
            'FATIGUE_DIFF': h['GAMES_7D'] - a['GAMES_7D'],
            'SPREAD_INTERACTION_RAW': h_raw - a_raw,
            'EXP_PACE_TOT': exp_pace_tot,
            'TOT_EFF_PACE_PROJ': (exp_pace_tot / 100.0) * (h_eff_tot + a_eff_tot),
            'COMB_FG3A_RATE': h['FG3A_RATE_REC'] + a['FG3A_RATE_REC'],
            'COMB_FT_RATE': h['FT_RATE_REC'] + a['FT_RATE_REC'],
            'COMB_TOV_RATE': h['TOV_RATE_REC'] + a['TOV_RATE_REC'],
            'MIN_REST': min(h['DAYS_REST'], a['DAYS_REST']),
            'COMB_GAMES_7D': h['GAMES_7D'] + a['GAMES_7D'],
            'PACE_MISMATCH': abs(h['PACE_TOT'] - a['PACE_TOT'])
        }
        for k, v in h.items():
            m[f"HOME_{k}"] = v
        for k, v in a.items():
            m[f"AWAY_{k}"] = v
        pre_game_batch.append(m)
        
    if pre_game_batch:
        pred_df = pd.DataFrame(pre_game_batch)
        raw_spreads = model_spread.predict(pred_df[spread_cols])
        raw_totals = model_total.predict(pred_df[total_cols])
        
        for i, row in pred_df.iterrows():
            home_deduction, home_notes = calculate_injury_impact(row['HOME_TEAM'], injuries_df)
            away_deduction, away_notes = calculate_injury_impact(row['AWAY_TEAM'], injuries_df)
            
            adj_spread = raw_spreads[i] - (1.25 * home_deduction) + (1.25 * away_deduction)
            
            b_sp = row['BOOK_HOME_SPREAD']
            if pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']:
                raw_edge = adj_spread - b_sp
                if abs(raw_edge) > 9.0:
                    shrunk_edge = np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0))
                    final_spread = b_sp + shrunk_edge
                else:
                    final_spread = adj_spread
            else:
                final_spread = adj_spread
                
            proj_tot = raw_totals[i] - 0.55 * (home_deduction + away_deduction)
            sym_home = round((proj_tot + final_spread) / 2.0, 1)
            sym_away = round((proj_tot - final_spread) / 2.0, 1)
            final_sp = round(sym_home - sym_away, 1)
            final_tot = round(sym_home + sym_away, 1)
            
            tot_edge = round(final_tot - float(row['BOOK_TOTAL']), 1) if pd.notna(row['BOOK_TOTAL']) else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if (pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']) else np.nan
            
            # Use Out-of-Sample Empirical Logistic Probability Calibrator!
            if prob_calibrator is not None:
                h_prob = round(float(prob_calibrator.predict_proba(pd.DataFrame({'ML_SPREAD': [final_sp]}))[0][1]) * 100.0, 1)
            else:
                h_prob = round(norm.cdf(final_sp / NBA_SPREAD_SD) * 100, 1)
            a_prob = round(100.0 - h_prob, 1)
            
            # Bayesian Market-Blended +EV Moneyline Gate (Kills +200/+300 longshot traps!)
            h_ml = row.get('BOOK_HOME_ML')
            a_ml = row.get('BOOK_AWAY_ML')
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp = american_to_implied_prob(h_ml)
                a_imp = american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_fair = (h_imp / imp_sum) * 100.0 if imp_sum > 0 else 50.0
                a_fair = (a_imp / imp_sum) * 100.0 if imp_sum > 0 else 50.0
                
                h_post = (0.55 * h_prob) + (0.45 * h_fair)
                a_post = (0.55 * a_prob) + (0.45 * a_fair)
                
                h_ev = h_post - h_imp
                a_ev = a_post - a_imp
                h_str, a_str = f"{h_ml:+.0f}", f"{a_ml:+.0f}"
                ml_str = f"{row['AWAY_TEAM']} {a_str} / {row['HOME_TEAM']} {h_str}"
                
                # Require Posterior >= 50.0% AND True Bayesian EV >= +2.5%
                if h_ev >= 2.5 and h_post >= 50.0:
                    ml_pick, ml_edge = f"{row['HOME_TEAM']} ({h_str})", round(h_ev, 1)
                elif a_ev >= 2.5 and a_post >= 50.0:
                    ml_pick, ml_edge = f"{row['AWAY_TEAM']} ({a_str})", round(a_ev, 1)
                else:
                    ml_pick, ml_edge = "Pass", round(max(h_ev, a_ev), 1)
            else:
                ml_str, ml_pick, ml_edge = "N/A", "N/A", np.nan
                
            summary_parts = []
            if away_notes: summary_parts.append(f"{row['AWAY_TEAM']}: {away_notes}")
            if home_notes: summary_parts.append(f"{row['HOME_TEAM']}: {home_notes}")
            inj_summary = " ; ".join(summary_parts) if summary_parts else "No Fresh Lineup Impacts"
            
            final_rows.append({
                'GAME_DATE': row['GAME_DATE'], 'GAME_ID': row['GAME_ID'], 'MATCHUP': row['MATCHUP'],
                'TIP_TIME': row['TIP_TIME'], 'GAME_STATE': row['GAME_STATE'], 'SORT_TS': row['SORT_TS'],
                'HOME_TEAM': row['HOME_TEAM'], 'AWAY_TEAM': row['AWAY_TEAM'],
                'HOME_IS_B2B': int(row['HOME_IS_B2B']), 'AWAY_IS_B2B': int(row['AWAY_IS_B2B']),
                'PROJ_AWAY_PTS': sym_away, 'PROJ_HOME_PTS': sym_home,
                'PROJ_TOTAL': final_tot, 'BOOK_TOTAL': row['BOOK_TOTAL'], 'TOTAL_EDGE': tot_edge,
                'PROJ_SPREAD': final_sp, 'BOOK_SPREAD_STR': row['BOOK_SPREAD_STR'], 'SPREAD_EDGE': sp_edge,
                'BOOK_HOME_SPREAD': b_sp, 'AWAY_WIN_PROB': a_prob, 'HOME_WIN_PROB': h_prob,
                'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml, 'BOOK_ML_STR': ml_str,
                'ML_VALUE_PICK': ml_pick, 'ML_EDGE': ml_edge,
                'HOME_SP_ODDS': row['HOME_SP_ODDS'], 'AWAY_SP_ODDS': row['AWAY_SP_ODDS'],
                'OVER_ODDS': row['OVER_ODDS'], 'UNDER_ODDS': row['UNDER_ODDS'],
                'INJURY_NOTES': inj_summary
            })
            
    if not final_rows:
        return
        
    output = pd.DataFrame(final_rows)
    output.to_csv(out_path, index=False)
    print(f"v3.5 Calibrated Projections saved for {len(output)} games.")

if __name__ == "__main__":
    generate_projections()
