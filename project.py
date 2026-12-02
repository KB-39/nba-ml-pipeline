import pandas as pdimport pandas as pd
import numpy as np
import pickle
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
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

def get_todays_games(today_str: str) -> pd.DataFrame:
    games = []
    clean_date = today_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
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
                home_sp_odds = -110.0
                away_sp_odds = -110.0
                over_odds = -110.0
                under_odds = -110.0
                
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
                    
                    # Robust odds extraction preventing NoneType crashes
                    home_odds_obj = primary_odd.get('homeTeamOdds') or {}
                    away_odds_obj = primary_odd.get('awayTeamOdds') or {}
                    
                    try:
                        h_ml_val = home_odds_obj.get('moneyLine')
                        a_ml_val = away_odds_obj.get('moneyLine')
                        if h_ml_val is not None: home_ml = float(h_ml_val)
                        if a_ml_val is not None: away_ml = float(a_ml_val)
                    except Exception:
                        pass
                        
                    try:
                        h_sp_o = home_odds_obj.get('spreadOdds')
                        a_sp_o = away_odds_obj.get('spreadOdds')
                        if h_sp_o is not None: home_sp_odds = float(h_sp_o)
                        if a_sp_o is not None: away_sp_odds = float(a_sp_o)
                    except Exception:
                        pass
                        
                    try:
                        o_o = primary_odd.get('overOdds')
                        u_o = primary_odd.get('underOdds')
                        if o_o is not None: over_odds = float(o_o)
                        if u_o is not None: under_odds = float(u_o)
                    except Exception:
                        pass
                
                if home and away:
                    games.append({
                        'GAME_DATE': today_str,
                        'GAME_ID': str(ev.get('id')),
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
                    })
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
    
    daily_eff = df.groupby('GAME_DATE')['ORtg'].mean().reset_index().sort_values('GAME_DATE')
    daily_eff['LEAGUE_EFF'] = daily_eff['ORtg'].expanding().mean().shift(1).fillna(114.0)
    df = pd.merge(df, daily_eff[['GAME_DATE', 'LEAGUE_EFF']], on='GAME_DATE', how='left')
    
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ORtg', 'DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1))
        df[f'{col}_TRAIL'] = 0.60 * s_avg + 0.40 * r_10g
        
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
        sample = curr_grp if len(curr_grp) >= 3 else grp.head(35)
        last_10 = sample.head(config.ROLLING_WINDOW_SIZE)
        last_5 = sample.head(5)
        
        last_game_date = grp.iloc[0]['GAME_DATE']
        days_rest = min(max((today - last_game_date).days - 1, 0), 7)
        is_b2b = 1 if days_rest == 0 else 0
        
        team_ratings[team_abb] = {
            'ADJ_ORtg_10G': 0.60 * sample['ADJ_ORtg'].mean() + 0.40 * last_10['ADJ_ORtg'].mean(),
            'ADJ_DRtg_10G': 0.60 * sample['ADJ_DRtg'].mean() + 0.40 * last_10['ADJ_DRtg'].mean(),
            'eFG_pct_10G': 0.60 * sample['eFG_pct'].mean() + 0.40 * last_10['eFG_pct'].mean(),
            'PACE_10G': 0.60 * sample['PACE'].mean() + 0.40 * last_10['PACE'].mean(),
            'IS_B2B': is_b2b,
            'DAYS_REST': days_rest,
            'ORtg_REC': 0.50 * last_10['ADJ_ORtg'].mean() + 0.50 * last_5['ADJ_ORtg'].mean(),
            'DRtg_REC': 0.50 * last_10['ADJ_DRtg'].mean() + 0.50 * last_5['ADJ_DRtg'].mean(),
            'PACE_REC': 0.50 * last_10['PACE'].mean() + 0.50 * last_5['PACE'].mean(),
            'PTS_REC': 0.50 * last_10['PTS'].mean() + 0.50 * last_5['PTS'].mean(),
            'OPP_PTS_REC': 0.50 * last_10['OPP_PTS'].mean() + 0.50 * last_5['OPP_PTS'].mean(),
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
    player_notes = []
    fresh_idx = 0
    
    for _, row in team_inj.iterrows():
        impact = float(row['POINT_IMPACT'])
        short_name = format_player_short_name(row['PLAYER_NAME'])
        
        if impact <= 0.0:
            player_notes.append(f"{short_name} (0.0 Baked In)")
        else:
            weight = weights[fresh_idx] if fresh_idx < len(weights) else 0.30
            total_deduction += (impact * weight)
            fresh_idx += 1
            player_notes.append(f"{short_name} (-{impact:.1f})")
    
    final_deduction = min(round(total_deduction, 1), 8.5)
    return final_deduction, ", ".join(player_notes)

def generate_projections():
    print("Starting Projections Engine (Complete Odds Package)...")
    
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
    existing_lines = {}
    if out_path.exists():
        try:
            old_df = pd.read_csv(out_path)
            if not old_df.empty and str(old_df.iloc[0]['GAME_DATE']) == today_str:
                for _, r in old_df.iterrows():
                    if pd.notna(r.get('BOOK_TOTAL')):
                        existing_lines[r['MATCHUP']] = {
                            'BOOK_TOTAL': r['BOOK_TOTAL'],
                            'BOOK_SPREAD_STR': r.get('BOOK_SPREAD_STR', 'N/A'),
                            'BOOK_HOME_SPREAD': r.get('BOOK_HOME_SPREAD', 0.0),
                            'BOOK_HOME_ML': r.get('BOOK_HOME_ML', np.nan),
                            'BOOK_AWAY_ML': r.get('BOOK_AWAY_ML', np.nan),
                            'HOME_SP_ODDS': r.get('HOME_SP_ODDS', -110.0),
                            'AWAY_SP_ODDS': r.get('AWAY_SP_ODDS', -110.0),
                            'OVER_ODDS': r.get('OVER_ODDS', -110.0),
                            'UNDER_ODDS': r.get('UNDER_ODDS', -110.0)
                        }
        except Exception:
            pass

    with open(config.MODELS_DIR / 'model_home.pkl', 'rb') as f:
        model_home = pickle.load(f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'rb') as f:
        model_away = pickle.load(f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'rb') as f:
        model_total = pickle.load(f)
        
    matchups = []
    for _, game in todays_games.iterrows():
        home_abb = game['HOME_TEAM']
        away_abb = game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        
        home_feats = team_ratings.get(home_abb)
        away_feats = team_ratings.get(away_abb)
        if not home_feats or not away_feats:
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
        
        if pd.isna(b_tot) and matchup_str in existing_lines:
            b_tot = existing_lines[matchup_str]['BOOK_TOTAL']
            b_spd_str = existing_lines[matchup_str]['BOOK_SPREAD_STR']
            b_spd_val = existing_lines[matchup_str]['BOOK_HOME_SPREAD']
            h_ml = existing_lines[matchup_str].get('BOOK_HOME_ML', np.nan)
            a_ml = existing_lines[matchup_str].get('BOOK_AWAY_ML', np.nan)
            h_sp_o = existing_lines[matchup_str].get('HOME_SP_ODDS', -110.0)
            a_sp_o = existing_lines[matchup_str].get('AWAY_SP_ODDS', -110.0)
            ov_o = existing_lines[matchup_str].get('OVER_ODDS', -110.0)
            un_o = existing_lines[matchup_str].get('UNDER_ODDS', -110.0)
            
        exp_pace = (home_feats['PACE_10G'] * away_feats['PACE_10G']) / league_pace
        home_off_edge = home_feats['ADJ_ORtg_10G'] - away_feats['ADJ_DRtg_10G']
        away_off_edge = away_feats['ADJ_ORtg_10G'] - home_feats['ADJ_DRtg_10G']
        home_proj_raw = (exp_pace / 100.0) * (league_eff + home_off_edge)
        away_proj_raw = (exp_pace / 100.0) * (league_eff + away_off_edge)
        
        exp_pace_rec = (home_feats['PACE_REC'] * away_feats['PACE_REC']) / league_pace
        h_eff_rec = league_eff + (home_feats['ORtg_REC'] - league_eff) + (away_feats['DRtg_REC'] - league_eff)
        a_eff_rec = league_eff + (away_feats['ORtg_REC'] - league_eff) + (home_feats['DRtg_REC'] - league_eff)
        tot_eff_pace_proj = (exp_pace_rec / 100.0) * (h_eff_rec + a_eff_rec)
        comb_pts_rec = (home_feats['PTS_REC'] + home_feats['OPP_PTS_REC'] + away_feats['PTS_REC'] + away_feats['OPP_PTS_REC']) / 2.0
        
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
            'EXP_PACE': exp_pace,
            'HOME_PROJ_RAW': home_proj_raw,
            'AWAY_PROJ_RAW': away_proj_raw,
            'EXP_PACE_REC': exp_pace_rec,
            'TOT_EFF_PACE_PROJ': tot_eff_pace_proj,
            'COMB_PTS_REC': comb_pts_rec,
            'COMB_FG3A_RATE': home_feats['FG3A_RATE_REC'] + away_feats['FG3A_RATE_REC'],
            'COMB_FT_RATE': home_feats['FT_RATE_REC'] + away_feats['FT_RATE_REC'],
            'COMB_TOV_RATE': home_feats['TOV_RATE_REC'] + away_feats['TOV_RATE_REC'],
            'TOTAL_B2B_COUNT': home_feats['IS_B2B'] + away_feats['IS_B2B']
        }
        for k, v in home_feats.items():
            m[f"HOME_{k}"] = v
        for k, v in away_feats.items():
            m[f"AWAY_{k}"] = v
        matchups.append(m)
        
    if not matchups:
        return
        
    pred_df = pd.DataFrame(matchups)
    spread_cols = [
        'HOME_ADJ_ORtg_10G', 'HOME_ADJ_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G',
        'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ADJ_ORtg_10G', 'AWAY_ADJ_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST',
        'EXP_PACE', 'HOME_PROJ_RAW', 'AWAY_PROJ_RAW'
    ]
    total_cols = [
        'HOME_ORtg_REC', 'HOME_DRtg_REC', 'HOME_PACE_REC', 'HOME_PTS_REC', 'HOME_OPP_PTS_REC',
        'HOME_FG3A_RATE_REC', 'HOME_FT_RATE_REC', 'HOME_TOV_RATE_REC',
        'AWAY_ORtg_REC', 'AWAY_DRtg_REC', 'AWAY_PACE_REC', 'AWAY_PTS_REC', 'AWAY_OPP_PTS_REC',
        'AWAY_FG3A_RATE_REC', 'AWAY_FT_RATE_REC', 'AWAY_TOV_RATE_REC',
        'EXP_PACE_REC', 'TOT_EFF_PACE_PROJ', 'COMB_PTS_REC',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'TOTAL_B2B_COUNT', 'HOME_IS_B2B', 'AWAY_IS_B2B'
    ]
    
    raw_home_pts = model_home.predict(pred_df[spread_cols])
    raw_away_pts = model_away.predict(pred_df[spread_cols])
    raw_total_pts = model_total.predict(pred_df[total_cols])
    
    final_home_pts, final_away_pts, final_spreads, injury_summaries = [], [], [], []
    for i, row in pred_df.iterrows():
        home_deduction, home_notes = calculate_injury_impact(row['HOME_TEAM'], injuries_df)
        away_deduction, away_notes = calculate_injury_impact(row['AWAY_TEAM'], injuries_df)
        
        net_home = raw_home_pts[i] - home_deduction + (away_deduction * 0.25)
        net_away = raw_away_pts[i] - away_deduction + (home_deduction * 0.25)
        raw_spread = net_home - net_away
        
        b_sp = row['BOOK_HOME_SPREAD']
        if pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']:
            raw_edge = raw_spread - b_sp
            if abs(raw_edge) > 8.0:
                shrunk_edge = np.sign(raw_edge) * (8.0 + 0.35 * (abs(raw_edge) - 8.0))
                final_spread = b_sp + shrunk_edge
            else:
                final_spread = raw_spread
        else:
            final_spread = raw_spread
            
        proj_tot = raw_total_pts[i] - 0.55 * (home_deduction + away_deduction)
        sym_home = round((proj_tot + final_spread) / 2.0, 1)
        sym_away = round((proj_tot - final_spread) / 2.0, 1)
        
        final_home_pts.append(sym_home)
        final_away_pts.append(sym_away)
        final_spreads.append(round(sym_home - sym_away, 1))
        
        summary_parts = []
        if away_notes:
            summary_parts.append(f"{row['AWAY_TEAM']}: {away_notes}")
        if home_notes:
            summary_parts.append(f"{row['HOME_TEAM']}: {home_notes}")
            
        injury_summaries.append(" ; ".join(summary_parts) if summary_parts else "Full Strength")
        
    pred_df['PROJ_HOME_PTS'] = final_home_pts
    pred_df['PROJ_AWAY_PTS'] = final_away_pts
    pred_df['PROJ_TOTAL'] = (pred_df['PROJ_HOME_PTS'] + pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['PROJ_SPREAD'] = final_spreads
    pred_df['INJURY_NOTES'] = injury_summaries
    
    pred_df['TOTAL_EDGE'] = np.where(
        pred_df['BOOK_TOTAL'].notna(),
        (pred_df['PROJ_TOTAL'] - pred_df['BOOK_TOTAL']).round(1),
        np.nan
    )
    pred_df['SPREAD_EDGE'] = np.where(
        pred_df['BOOK_SPREAD_STR'].isin(['N/A', 'nan']),
        np.nan,
        (pred_df['PROJ_SPREAD'] - pred_df['BOOK_HOME_SPREAD']).round(1)
    )
    
    pred_df['HOME_WIN_PROB'] = (norm.cdf(pred_df['PROJ_SPREAD'] / NBA_SPREAD_SD) * 100).round(1)
    pred_df['AWAY_WIN_PROB'] = (100.0 - pred_df['HOME_WIN_PROB']).round(1)
    
    ml_picks = []
    ml_edges = []
    ml_strings = []
    for _, r in pred_df.iterrows():
        h_prob = r['HOME_WIN_PROB']
        a_prob = r['AWAY_WIN_PROB']
        h_ml = r.get('BOOK_HOME_ML')
        a_ml = r.get('BOOK_AWAY_ML')
        
        if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
            h_implied = american_to_implied_prob(h_ml)
            a_implied = american_to_implied_prob(a_ml)
            
            h_edge = h_prob - h_implied
            a_edge = a_prob - a_implied
            
            h_str = f"{h_ml:+.0f}"
            a_str = f"{a_ml:+.0f}"
            ml_strings.append(f"{r['AWAY_TEAM']} {a_str} / {r['HOME_TEAM']} {h_str}")
            
            if h_edge >= 3.0:
                ml_picks.append(f"{r['HOME_TEAM']} ({h_str})")
                ml_edges.append(round(h_edge, 1))
            elif a_edge >= 3.0:
                ml_picks.append(f"{r['AWAY_TEAM']} ({a_str})")
                ml_edges.append(round(a_edge, 1))
            else:
                ml_picks.append("Pass")
                ml_edges.append(round(max(h_edge, a_edge), 1))
        else:
            ml_strings.append("N/A")
            ml_picks.append("N/A")
            ml_edges.append(np.nan)
            
    pred_df['BOOK_ML_STR'] = ml_strings
    pred_df['ML_VALUE_PICK'] = ml_picks
    pred_df['ML_EDGE'] = ml_edges
    
    output = pred_df[[
        'GAME_DATE', 'GAME_ID', 'MATCHUP', 'TIP_TIME', 'GAME_STATE', 'SORT_TS',
        'PROJ_AWAY_PTS', 'PROJ_HOME_PTS',
        'PROJ_TOTAL', 'BOOK_TOTAL', 'TOTAL_EDGE',
        'PROJ_SPREAD', 'BOOK_SPREAD_STR', 'SPREAD_EDGE',
        'BOOK_HOME_SPREAD', 'AWAY_WIN_PROB', 'HOME_WIN_PROB',
        'BOOK_HOME_ML', 'BOOK_AWAY_ML', 'BOOK_ML_STR', 'ML_VALUE_PICK', 'ML_EDGE',
        'HOME_SP_ODDS', 'AWAY_SP_ODDS', 'OVER_ODDS', 'UNDER_ODDS',
        'INJURY_NOTES'
    ]]
    output.to_csv(out_path, index=False)
    print(f"Odds-complete projections saved for {len(output)} games.")

if __name__ == "__main__":
    generate_projections()
import numpy as np
import pickle
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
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
    """Converts American odds (-150, +130) into exact implied probability %."""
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

def get_todays_games(today_str: str) -> pd.DataFrame:
    games = []
    clean_date = today_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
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
                    
                    # Extract real Moneyline odds!
                    try:
                        home_ml_raw = primary_odd.get('homeTeamOdds', {}).get('moneyLine')
                        away_ml_raw = primary_odd.get('awayTeamOdds', {}).get('moneyLine')
                        if home_ml_raw is not None:
                            home_ml = float(home_ml_raw)
                        if away_ml_raw is not None:
                            away_ml = float(away_ml_raw)
                    except Exception:
                        pass
                
                if home and away:
                    games.append({
                        'GAME_DATE': today_str,
                        'GAME_ID': str(ev.get('id')),
                        'HOME_TEAM': home,
                        'AWAY_TEAM': away,
                        'TIP_TIME': tip_time_str,
                        'GAME_STATE': game_state,
                        'SORT_TS': sort_ts,
                        'BOOK_TOTAL': book_total,
                        'BOOK_SPREAD_STR': book_spread_str,
                        'BOOK_HOME_SPREAD': book_home_spread,
                        'BOOK_HOME_ML': home_ml,
                        'BOOK_AWAY_ML': away_ml
                    })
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
    
    daily_eff = df.groupby('GAME_DATE')['ORtg'].mean().reset_index().sort_values('GAME_DATE')
    daily_eff['LEAGUE_EFF'] = daily_eff['ORtg'].expanding().mean().shift(1).fillna(114.0)
    df = pd.merge(df, daily_eff[['GAME_DATE', 'LEAGUE_EFF']], on='GAME_DATE', how='left')
    
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    for col in ['ORtg', 'DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10g = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(window=config.ROLLING_WINDOW_SIZE, min_periods=1).mean().shift(1))
        df[f'{col}_TRAIL'] = 0.60 * s_avg + 0.40 * r_10g
        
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
        sample = curr_grp if len(curr_grp) >= 3 else grp.head(35)
        last_10 = sample.head(config.ROLLING_WINDOW_SIZE)
        last_5 = sample.head(5)
        
        last_game_date = grp.iloc[0]['GAME_DATE']
        days_rest = min(max((today - last_game_date).days - 1, 0), 7)
        is_b2b = 1 if days_rest == 0 else 0
        
        team_ratings[team_abb] = {
            'ADJ_ORtg_10G': 0.60 * sample['ADJ_ORtg'].mean() + 0.40 * last_10['ADJ_ORtg'].mean(),
            'ADJ_DRtg_10G': 0.60 * sample['ADJ_DRtg'].mean() + 0.40 * last_10['ADJ_DRtg'].mean(),
            'eFG_pct_10G': 0.60 * sample['eFG_pct'].mean() + 0.40 * last_10['eFG_pct'].mean(),
            'PACE_10G': 0.60 * sample['PACE'].mean() + 0.40 * last_10['PACE'].mean(),
            'IS_B2B': is_b2b,
            'DAYS_REST': days_rest,
            'ORtg_REC': 0.50 * last_10['ADJ_ORtg'].mean() + 0.50 * last_5['ADJ_ORtg'].mean(),
            'DRtg_REC': 0.50 * last_10['ADJ_DRtg'].mean() + 0.50 * last_5['ADJ_DRtg'].mean(),
            'PACE_REC': 0.50 * last_10['PACE'].mean() + 0.50 * last_5['PACE'].mean(),
            'PTS_REC': 0.50 * last_10['PTS'].mean() + 0.50 * last_5['PTS'].mean(),
            'OPP_PTS_REC': 0.50 * last_10['OPP_PTS'].mean() + 0.50 * last_5['OPP_PTS'].mean(),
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
    player_notes = []
    fresh_idx = 0
    
    for _, row in team_inj.iterrows():
        impact = float(row['POINT_IMPACT'])
        short_name = format_player_short_name(row['PLAYER_NAME'])
        
        if impact <= 0.0:
            player_notes.append(f"{short_name} (0.0 Baked In)")
        else:
            weight = weights[fresh_idx] if fresh_idx < len(weights) else 0.30
            total_deduction += (impact * weight)
            fresh_idx += 1
            player_notes.append(f"{short_name} (-{impact:.1f})")
    
    final_deduction = min(round(total_deduction, 1), 8.5)
    return final_deduction, ", ".join(player_notes)

def generate_projections():
    print("Starting Projections Engine with Real Moneyline Odds...")
    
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
    existing_lines = {}
    if out_path.exists():
        try:
            old_df = pd.read_csv(out_path)
            if not old_df.empty and str(old_df.iloc[0]['GAME_DATE']) == today_str:
                for _, r in old_df.iterrows():
                    if pd.notna(r.get('BOOK_TOTAL')):
                        existing_lines[r['MATCHUP']] = {
                            'BOOK_TOTAL': r['BOOK_TOTAL'],
                            'BOOK_SPREAD_STR': r.get('BOOK_SPREAD_STR', 'N/A'),
                            'BOOK_HOME_SPREAD': r.get('BOOK_HOME_SPREAD', 0.0),
                            'BOOK_HOME_ML': r.get('BOOK_HOME_ML', np.nan),
                            'BOOK_AWAY_ML': r.get('BOOK_AWAY_ML', np.nan)
                        }
        except Exception:
            pass

    with open(config.MODELS_DIR / 'model_home.pkl', 'rb') as f:
        model_home = pickle.load(f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'rb') as f:
        model_away = pickle.load(f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'rb') as f:
        model_total = pickle.load(f)
        
    matchups = []
    for _, game in todays_games.iterrows():
        home_abb = game['HOME_TEAM']
        away_abb = game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        
        home_feats = team_ratings.get(home_abb)
        away_feats = team_ratings.get(away_abb)
        if not home_feats or not away_feats:
            continue
            
        b_tot = game['BOOK_TOTAL']
        b_spd_str = game['BOOK_SPREAD_STR']
        b_spd_val = game['BOOK_HOME_SPREAD']
        h_ml = game.get('BOOK_HOME_ML', np.nan)
        a_ml = game.get('BOOK_AWAY_ML', np.nan)
        
        if pd.isna(b_tot) and matchup_str in existing_lines:
            b_tot = existing_lines[matchup_str]['BOOK_TOTAL']
            b_spd_str = existing_lines[matchup_str]['BOOK_SPREAD_STR']
            b_spd_val = existing_lines[matchup_str]['BOOK_HOME_SPREAD']
            h_ml = existing_lines[matchup_str].get('BOOK_HOME_ML', np.nan)
            a_ml = existing_lines[matchup_str].get('BOOK_AWAY_ML', np.nan)
            
        exp_pace = (home_feats['PACE_10G'] * away_feats['PACE_10G']) / league_pace
        home_off_edge = home_feats['ADJ_ORtg_10G'] - away_feats['ADJ_DRtg_10G']
        away_off_edge = away_feats['ADJ_ORtg_10G'] - home_feats['ADJ_DRtg_10G']
        home_proj_raw = (exp_pace / 100.0) * (league_eff + home_off_edge)
        away_proj_raw = (exp_pace / 100.0) * (league_eff + away_off_edge)
        
        exp_pace_rec = (home_feats['PACE_REC'] * away_feats['PACE_REC']) / league_pace
        h_eff_rec = league_eff + (home_feats['ORtg_REC'] - league_eff) + (away_feats['DRtg_REC'] - league_eff)
        a_eff_rec = league_eff + (away_feats['ORtg_REC'] - league_eff) + (home_feats['DRtg_REC'] - league_eff)
        tot_eff_pace_proj = (exp_pace_rec / 100.0) * (h_eff_rec + a_eff_rec)
        comb_pts_rec = (home_feats['PTS_REC'] + home_feats['OPP_PTS_REC'] + away_feats['PTS_REC'] + away_feats['OPP_PTS_REC']) / 2.0
        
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
            'EXP_PACE': exp_pace,
            'HOME_PROJ_RAW': home_proj_raw,
            'AWAY_PROJ_RAW': away_proj_raw,
            'EXP_PACE_REC': exp_pace_rec,
            'TOT_EFF_PACE_PROJ': tot_eff_pace_proj,
            'COMB_PTS_REC': comb_pts_rec,
            'COMB_FG3A_RATE': home_feats['FG3A_RATE_REC'] + away_feats['FG3A_RATE_REC'],
            'COMB_FT_RATE': home_feats['FT_RATE_REC'] + away_feats['FT_RATE_REC'],
            'COMB_TOV_RATE': home_feats['TOV_RATE_REC'] + away_feats['TOV_RATE_REC'],
            'TOTAL_B2B_COUNT': home_feats['IS_B2B'] + away_feats['IS_B2B']
        }
        for k, v in home_feats.items():
            m[f"HOME_{k}"] = v
        for k, v in away_feats.items():
            m[f"AWAY_{k}"] = v
        matchups.append(m)
        
    if not matchups:
        return
        
    pred_df = pd.DataFrame(matchups)
    spread_cols = [
        'HOME_ADJ_ORtg_10G', 'HOME_ADJ_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G',
        'HOME_IS_B2B', 'HOME_DAYS_REST',
        'AWAY_ADJ_ORtg_10G', 'AWAY_ADJ_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST',
        'EXP_PACE', 'HOME_PROJ_RAW', 'AWAY_PROJ_RAW'
    ]
    total_cols = [
        'HOME_ORtg_REC', 'HOME_DRtg_REC', 'HOME_PACE_REC', 'HOME_PTS_REC', 'HOME_OPP_PTS_REC',
        'HOME_FG3A_RATE_REC', 'HOME_FT_RATE_REC', 'HOME_TOV_RATE_REC',
        'AWAY_ORtg_REC', 'AWAY_DRtg_REC', 'AWAY_PACE_REC', 'AWAY_PTS_REC', 'AWAY_OPP_PTS_REC',
        'AWAY_FG3A_RATE_REC', 'AWAY_FT_RATE_REC', 'AWAY_TOV_RATE_REC',
        'EXP_PACE_REC', 'TOT_EFF_PACE_PROJ', 'COMB_PTS_REC',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'TOTAL_B2B_COUNT', 'HOME_IS_B2B', 'AWAY_IS_B2B'
    ]
    
    raw_home_pts = model_home.predict(pred_df[spread_cols])
    raw_away_pts = model_away.predict(pred_df[spread_cols])
    raw_total_pts = model_total.predict(pred_df[total_cols])
    
    final_home_pts, final_away_pts, final_spreads, injury_summaries = [], [], [], []
    for i, row in pred_df.iterrows():
        home_deduction, home_notes = calculate_injury_impact(row['HOME_TEAM'], injuries_df)
        away_deduction, away_notes = calculate_injury_impact(row['AWAY_TEAM'], injuries_df)
        
        net_home = raw_home_pts[i] - home_deduction + (away_deduction * 0.25)
        net_away = raw_away_pts[i] - away_deduction + (home_deduction * 0.25)
        raw_spread = net_home - net_away
        
        b_sp = row['BOOK_HOME_SPREAD']
        if pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']:
            raw_edge = raw_spread - b_sp
            if abs(raw_edge) > 8.0:
                shrunk_edge = np.sign(raw_edge) * (8.0 + 0.35 * (abs(raw_edge) - 8.0))
                final_spread = b_sp + shrunk_edge
            else:
                final_spread = raw_spread
        else:
            final_spread = raw_spread
            
        proj_tot = raw_total_pts[i] - 0.55 * (home_deduction + away_deduction)
        sym_home = round((proj_tot + final_spread) / 2.0, 1)
        sym_away = round((proj_tot - final_spread) / 2.0, 1)
        
        final_home_pts.append(sym_home)
        final_away_pts.append(sym_away)
        final_spreads.append(round(sym_home - sym_away, 1))
        
        summary_parts = []
        if away_notes:
            summary_parts.append(f"{row['AWAY_TEAM']}: {away_notes}")
        if home_notes:
            summary_parts.append(f"{row['HOME_TEAM']}: {home_notes}")
            
        injury_summaries.append(" ; ".join(summary_parts) if summary_parts else "Full Strength")
        
    pred_df['PROJ_HOME_PTS'] = final_home_pts
    pred_df['PROJ_AWAY_PTS'] = final_away_pts
    pred_df['PROJ_TOTAL'] = (pred_df['PROJ_HOME_PTS'] + pred_df['PROJ_AWAY_PTS']).round(1)
    pred_df['PROJ_SPREAD'] = final_spreads
    pred_df['INJURY_NOTES'] = injury_summaries
    
    pred_df['TOTAL_EDGE'] = np.where(
        pred_df['BOOK_TOTAL'].notna(),
        (pred_df['PROJ_TOTAL'] - pred_df['BOOK_TOTAL']).round(1),
        np.nan
    )
    pred_df['SPREAD_EDGE'] = np.where(
        pred_df['BOOK_SPREAD_STR'].isin(['N/A', 'nan']),
        np.nan,
        (pred_df['PROJ_SPREAD'] - pred_df['BOOK_HOME_SPREAD']).round(1)
    )
    
    pred_df['HOME_WIN_PROB'] = (norm.cdf(pred_df['PROJ_SPREAD'] / NBA_SPREAD_SD) * 100).round(1)
    pred_df['AWAY_WIN_PROB'] = (100.0 - pred_df['HOME_WIN_PROB']).round(1)
    
    # Calculate Real Moneyline Value & Edges!
    ml_picks = []
    ml_edges = []
    ml_strings = []
    for _, r in pred_df.iterrows():
        h_prob = r['HOME_WIN_PROB']
        a_prob = r['AWAY_WIN_PROB']
        h_ml = r.get('BOOK_HOME_ML')
        a_ml = r.get('BOOK_AWAY_ML')
        
        if pd.notna(h_ml) and pd.notna(a_ml):
            h_implied = american_to_implied_prob(h_ml)
            a_implied = american_to_implied_prob(a_ml)
            
            h_edge = h_prob - h_implied
            a_edge = a_prob - a_implied
            
            h_str = f"{h_ml:+.0f}"
            a_str = f"{a_ml:+.0f}"
            ml_strings.append(f"{r['AWAY_TEAM']} {a_str} / {r['HOME_TEAM']} {h_str}")
            
            # Actionable Moneyline Pick if Edge >= +3.0%
            if h_edge >= 3.0:
                ml_picks.append(f"{r['HOME_TEAM']} ({h_str})")
                ml_edges.append(round(h_edge, 1))
            elif a_edge >= 3.0:
                ml_picks.append(f"{r['AWAY_TEAM']} ({a_str})")
                ml_edges.append(round(a_edge, 1))
            else:
                ml_picks.append("Pass")
                ml_edges.append(round(max(h_edge, a_edge), 1))
        else:
            ml_strings.append("N/A")
            ml_picks.append("N/A")
            ml_edges.append(np.nan)
            
    pred_df['BOOK_ML_STR'] = ml_strings
    pred_df['ML_VALUE_PICK'] = ml_picks
    pred_df['ML_EDGE'] = ml_edges
    
    output = pred_df[[
        'GAME_DATE', 'GAME_ID', 'MATCHUP', 'TIP_TIME', 'GAME_STATE', 'SORT_TS',
        'PROJ_AWAY_PTS', 'PROJ_HOME_PTS',
        'PROJ_TOTAL', 'BOOK_TOTAL', 'TOTAL_EDGE',
        'PROJ_SPREAD', 'BOOK_SPREAD_STR', 'SPREAD_EDGE',
        'BOOK_HOME_SPREAD', 'AWAY_WIN_PROB', 'HOME_WIN_PROB',
        'BOOK_HOME_ML', 'BOOK_AWAY_ML', 'BOOK_ML_STR', 'ML_VALUE_PICK', 'ML_EDGE',
        'INJURY_NOTES'
    ]]
    output.to_csv(out_path, index=False)
    print(f"Projections with Real Moneyline Odds saved for {len(output)} games.")

if __name__ == "__main__":
    generate_projections()
