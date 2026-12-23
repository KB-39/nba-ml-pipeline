import re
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
NBA_TOTAL_SD = 15.0
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_TAKER_RATE = 0.07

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

def safe_px(val) -> float:
    """Parses Kalshi v2 fixed-point dollar string (e.g., '0.5200') safely."""
    try:
        if val is None or val == '':
            return np.nan
        f = float(val)
        return f if 0.0 <= f <= 1.0 else np.nan
    except Exception:
        return np.nan

def fetch_kalshi_series(session: requests.Session, series_ticker: str, date_code: str) -> list:
    """Fetches open Kalshi markets for a given series matching today's YYMONDD date code."""
    matched = []
    cursor = None
    for _ in range(6):
        params = {
            'status': 'open',
            'series_ticker': series_ticker,
            'mve_filter': 'exclude',
            'limit': 200
        }
        if cursor:
            params['cursor'] = cursor
        try:
            r = session.get(KALSHI_API, params=params, timeout=6)
            if r.status_code != 200:
                break
            payload = r.json()
            markets = payload.get('markets', [])
            for m in markets:
                ev_t = str(m.get('event_ticker', '')).upper()
                if date_code in ev_t:
                    matched.append(m)
            cursor = payload.get('cursor')
            if not cursor or not markets:
                break
        except Exception:
            break
    return matched

def extract_kalshi_sides(m: dict) -> tuple[float, float, float, float]:
    yb = safe_px(m.get('yes_bid_dollars'))
    ya = safe_px(m.get('yes_ask_dollars'))
    nb = safe_px(m.get('no_bid_dollars'))
    na = safe_px(m.get('no_ask_dollars'))
    if pd.isna(na) and pd.notna(yb):
        na = round(1.0 - yb, 4)
    if pd.isna(nb) and pd.notna(ya):
        nb = round(1.0 - ya, 4)
    if pd.isna(ya) and pd.notna(nb):
        ya = round(1.0 - nb, 4)
    if pd.isna(yb) and pd.notna(na):
        yb = round(1.0 - na, 4)
    return yb, ya, nb, na

def build_kalshi_book_map(today_str: str) -> dict:
    """Builds a live map of Kalshi ML, Spread, and Total contracts keyed by (away, home) matchup."""
    dt = datetime.strptime(today_str, '%Y-%m-%d')
    date_code = dt.strftime('%y%b%d').upper()
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    
    book = {'ml': {}, 'spread': {}, 'total': {}, 'date_code': date_code}
    for key, series in [('ml', 'KXNBAGAME'), ('spread', 'KXNBASPREAD'), ('total', 'KXNBATOTAL')]:
        for m in fetch_kalshi_series(session, series, date_code):
            ev_t = str(m.get('event_ticker', '')).upper()
            tk = str(m.get('ticker', '')).upper()
            parts = ev_t.split('-')
            if len(parts) < 2:
                continue
            code_seg = parts[1].replace(date_code, '')
            if len(code_seg) < 6:
                continue
            away_c = normalize_team(code_seg[:3])
            home_c = normalize_team(code_seg[3:6])
            pair = (away_c, home_c)
            
            yb, ya, nb, na = extract_kalshi_sides(m)
            strike = m.get('floor_strike')
            try:
                strike_f = float(strike) if strike is not None else np.nan
            except Exception:
                strike_f = np.nan
            suffix = tk.split('-')[-1]
            
            if key == 'ml':
                tm = normalize_team(re.sub(r'[^A-Z]', '', suffix))
                book['ml'].setdefault(pair, {})[tm] = (yb, ya, nb, na)
            elif key == 'spread':
                tm_match = re.match(r'^([A-Z]+)', suffix)
                tm = normalize_team(tm_match.group(1)) if tm_match else ''
                if pd.notna(strike_f) and tm:
                    book['spread'].setdefault(pair, []).append({
                        'team': tm, 'strike': strike_f,
                        'yb': yb, 'ya': ya, 'nb': nb, 'na': na
                    })
            elif key == 'total':
                if pd.notna(strike_f):
                    book['total'].setdefault(pair, []).append({
                        'strike': strike_f,
                        'yb': yb, 'ya': ya, 'nb': nb, 'na': na
                    })
    print(f"Kalshi Sync ({date_code}): {len(book['ml'])} ML | {len(book['spread'])} Spread | {len(book['total'])} Total games.")
    return book

def eval_kalshi_pair(model_p: float, yb: float, ya: float, nb: float, na: float, label_yes: str, label_no: str, min_post_p: float = 0.0, use_bayes: bool = False) -> dict:
    """Evaluates YES & NO sides using exact 2026 Kalshi taker fee (0.07*p*(1-p)) vs $0 maker."""
    best = {'action': 'PASS', 'side': '', 'ask_c': np.nan, 'bid_c': np.nan, 'fee_c': np.nan, 'net_ev_c': -99.0, 'limit_c': np.nan, 'spread_c': np.nan}
    
    for side_lbl, p_raw, bid, ask in [(label_yes, model_p, yb, ya), (label_no, 1.0 - model_p, nb, na)]:
        if pd.isna(ask) or ask <= 0.02 or ask >= 0.98:
            continue
        bid_eff = 0.01 if (pd.isna(bid) or bid <= 0.0) else bid
        spread = max(0.0, ask - bid_eff)
        mid = (ask + bid_eff) / 2.0
        p = (0.55 * p_raw + 0.45 * mid) if use_bayes else p_raw
        
        if p < min_post_p:
            continue
            
        taker_fee = KALSHI_TAKER_RATE * ask * (1.0 - ask)
        taker_ev = p - ask - taker_fee
        limit_px = round(bid_eff + 0.01, 2) if spread >= 0.02 else round(bid_eff, 2)
        if spread >= 0.02:
            limit_px = min(limit_px, round(ask - 0.01, 2))
        maker_ev = p - limit_px
        
        if taker_ev >= 0.035 and spread <= 0.03:
            action, ev_use = 'BUY', taker_ev
        elif maker_ev >= 0.030:
            action, ev_use = 'LIMIT', maker_ev
        else:
            action, ev_use = 'PASS', max(taker_ev, maker_ev)
            
        if ev_use > (best['net_ev_c'] / 100.0):
            best = {
                'action': action, 'side': side_lbl,
                'ask_c': round(ask * 100, 1), 'bid_c': round(bid_eff * 100, 1),
                'fee_c': round(taker_fee * 100, 2), 'net_ev_c': round(ev_use * 100, 1),
                'limit_c': round(limit_px * 100, 1), 'spread_c': round(spread * 100, 1)
            }
    return best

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
                res['home_ml'] = parse_valid_american_odds(h_obj.get('moneyLine') or (ml_obj.get('home') or {}).get('close', {}).get('odds'))
                res['away_ml'] = parse_valid_american_odds(a_obj.get('moneyLine') or (ml_obj.get('away') or {}).get('close', {}).get('odds'))
                res['home_sp_odds'] = parse_valid_american_odds((sp_obj.get('home') or {}).get('close', {}).get('odds') or h_obj.get('spreadOdds'))
                res['away_sp_odds'] = parse_valid_american_odds((sp_obj.get('away') or {}).get('close', {}).get('odds') or a_obj.get('spreadOdds'))
                res['over_odds'] = parse_valid_american_odds((tot_obj.get('over') or {}).get('close', {}).get('odds') or p.get('overOdds'))
                res['under_odds'] = parse_valid_american_odds((tot_obj.get('under') or {}).get('close', {}).get('odds') or p.get('underOdds'))
    except Exception:
        pass
    return res

def get_todays_games(today_str: str) -> pd.DataFrame:
    games = []
    clean_date = today_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    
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
                tip_time_str, sort_ts = format_tip_time(ev.get('date', ''), game_state)
                
                odds_list = comp.get('odds', [])
                book_total, book_spread_str, book_home_spread = np.nan, "N/A", 0.0
                home_ml = away_ml = home_sp_odds = away_sp_odds = over_odds = under_odds = np.nan
                
                if odds_list:
                    po = odds_list[0]
                    raw_ou = po.get('overUnder')
                    if raw_ou is not None:
                        try: book_total = float(raw_ou)
                        except ValueError: pass
                    book_home_spread, book_spread_str = parse_book_spread(po.get('details', 'N/A'), home, away)
                    ho, ao = po.get('homeTeamOdds') or {}, po.get('awayTeamOdds') or {}
                    home_ml = parse_valid_american_odds(ho.get('moneyLine'))
                    away_ml = parse_valid_american_odds(ao.get('moneyLine'))
                    home_sp_odds = parse_valid_american_odds(ho.get('spreadOdds'))
                    away_sp_odds = parse_valid_american_odds(ao.get('spreadOdds'))
                    over_odds = parse_valid_american_odds(po.get('overOdds'))
                    under_odds = parse_valid_american_odds(po.get('underOdds'))
                    
                eid = str(ev.get('id'))
                if home and away:
                    games.append({
                        'GAME_DATE': today_str, 'GAME_ID': eid, 'HOME_TEAM': home, 'AWAY_TEAM': away,
                        'TIP_TIME': tip_time_str, 'GAME_STATE': game_state, 'SORT_TS': sort_ts,
                        'BOOK_TOTAL': book_total, 'BOOK_SPREAD_STR': book_spread_str, 'BOOK_HOME_SPREAD': book_home_spread,
                        'BOOK_HOME_ML': home_ml, 'BOOK_AWAY_ML': away_ml,
                        'HOME_SP_ODDS': home_sp_odds, 'AWAY_SP_ODDS': away_sp_odds,
                        'OVER_ODDS': over_odds, 'UNDER_ODDS': under_odds
                    })
                    if game_state == 'pre' and (pd.isna(home_ml) or pd.isna(away_ml)):
                        needs_pickcenter.append(len(games) - 1)
                        
            if needs_pickcenter:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(fetch_pickcenter_odds, session, games[idx]['GAME_ID']): idx for idx in needs_pickcenter}
                    for fut in as_completed(futs):
                        idx = futs[fut]
                        pc = fut.result()
                        for k_pc, k_g in [
                            ('home_ml', 'BOOK_HOME_ML'), ('away_ml', 'BOOK_AWAY_ML'),
                            ('home_sp_odds', 'HOME_SP_ODDS'), ('away_sp_odds', 'AWAY_SP_ODDS'),
                            ('over_odds', 'OVER_ODDS'), ('under_odds', 'UNDER_ODDS')
                        ]:
                            if pd.isna(games[idx][k_g]) and pd.notna(pc.get(k_pc)):
                                games[idx][k_g] = pc[k_pc]
                                
            for g in games:
                for k_j in ['HOME_SP_ODDS', 'AWAY_SP_ODDS', 'OVER_ODDS', 'UNDER_ODDS']:
                    if pd.isna(g[k_j]): g[k_j] = -110.0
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
        'TEAM_ID': 'OPP_ID_CHECK', 'ORtg_TRAIL': 'OPP_ORtg_TRAIL', 'DRtg_TRAIL': 'OPP_DRtg_TRAIL'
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
            'IS_B2B': is_b2b, 'DAYS_REST': days_rest, 'GAMES_7D': games_7d,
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
    return min(round(total_deduction, 1), 8.5), ", ".join(display_notes)

def generate_projections():
    print("Starting Projections Engine (v3.5 + Live Kalshi Pricing + Pace Confirm Gate)...")
    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    todays_games = get_todays_games(today_str)
    if todays_games.empty:
        return
        
    kalshi_book = build_kalshi_book_map(today_str)
    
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
    prob_path = config.MODELS_DIR / 'model_win_prob.pkl'
    prob_calibrator = pickle.load(open(prob_path, 'rb')) if prob_path.exists() else None
        
    spread_cols = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]
    total_cols = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]
    
    final_rows, pre_game_batch = [], []
    for _, game in todays_games.iterrows():
        home_abb, away_abb = game['HOME_TEAM'], game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        
        if game['GAME_STATE'] in ['in', 'post'] and matchup_str in locked_rows:
            frozen = locked_rows[matchup_str].copy()
            frozen['TIP_TIME'] = game['TIP_TIME']
            frozen['GAME_STATE'] = game['GAME_STATE']
            frozen['SORT_TS'] = game['SORT_TS']
            final_rows.append(frozen)
            continue
            
        h, a = team_ratings.get(home_abb), team_ratings.get(away_abb)
        if not h or not a:
            continue
            
        b_tot, b_spd_str, b_spd_val = game['BOOK_TOTAL'], game['BOOK_SPREAD_STR'], game['BOOK_HOME_SPREAD']
        h_ml, a_ml = game.get('BOOK_HOME_ML', np.nan), game.get('BOOK_AWAY_ML', np.nan)
        h_sp_o, a_sp_o = game.get('HOME_SP_ODDS', -110.0), game.get('AWAY_SP_ODDS', -110.0)
        ov_o, un_o = game.get('OVER_ODDS', -110.0), game.get('UNDER_ODDS', -110.0)
        
        if matchup_str in locked_rows:
            prev = locked_rows[matchup_str]
            if pd.isna(b_tot) and pd.notna(prev.get('BOOK_TOTAL')):
                b_tot, b_spd_str, b_spd_val = prev['BOOK_TOTAL'], prev.get('BOOK_SPREAD_STR', 'N/A'), prev.get('BOOK_HOME_SPREAD', 0.0)
                h_sp_o, a_sp_o = prev.get('HOME_SP_ODDS', -110.0), prev.get('AWAY_SP_ODDS', -110.0)
                ov_o, un_o = prev.get('OVER_ODDS', -110.0), prev.get('UNDER_ODDS', -110.0)
            if pd.isna(h_ml) and pd.notna(prev.get('BOOK_HOME_ML')):
                h_ml, a_ml = prev.get('BOOK_HOME_ML', np.nan), prev.get('BOOK_AWAY_ML', np.nan)
                
        exp_pace_sp = (h['PACE_REC'] * a['PACE_REC']) / league_pace
        h_raw = (exp_pace_sp / 100.0) * (league_eff + (h['ADJ_ORtg_REC'] - a['ADJ_DRtg_REC']))
        a_raw = (exp_pace_sp / 100.0) * (league_eff + (a['ADJ_ORtg_REC'] - h['ADJ_DRtg_REC']))
        
        exp_pace_tot = (h['PACE_TOT'] * a['PACE_TOT']) / league_pace
        h_eff_tot = league_eff + (h['ADJ_ORtg_TOT'] - league_eff) + (a['ADJ_DRtg_TOT'] - league_eff)
        a_eff_tot = league_eff + (a['ADJ_ORtg_TOT'] - league_eff) + (h['ADJ_DRtg_TOT'] - league_eff)
        
        m = {
            'GAME_DATE': today_str, 'GAME_ID': game['GAME_ID'], 'MATCHUP': matchup_str,
            'TIP_TIME': game['TIP_TIME'], 'GAME_STATE': game['GAME_STATE'], 'SORT_TS': game['SORT_TS'],
            'HOME_TEAM': home_abb, 'AWAY_TEAM': away_abb,
            'BOOK_TOTAL': b_tot, 'BOOK_SPREAD_STR': b_spd_str, 'BOOK_HOME_SPREAD': b_spd_val,
            'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml,
            'HOME_SP_ODDS': h_sp_o, 'AWAY_SP_ODDS': a_sp_o, 'OVER_ODDS': ov_o, 'UNDER_ODDS': un_o,
            'NET_ADJ_EDGE': (h['ADJ_ORtg_REC'] - h['ADJ_DRtg_REC']) - (a['ADJ_ORtg_REC'] - a['ADJ_DRtg_REC']),
            'EFG_DIFF': h['eFG_pct_REC'] - a['eFG_pct_REC'],
            'REST_DIFF': h['DAYS_REST'] - a['DAYS_REST'],
            'B2B_DIFF': h['IS_B2B'] - a['IS_B2B'],
            'FATIGUE_DIFF': h['GAMES_7D'] - a['GAMES_7D'],
            'SPREAD_INTERACTION_RAW': h_raw - a_raw,
            'EXP_PACE_TOT': exp_pace_tot,
            'TOT_EFF_PACE_PROJ': round((exp_pace_tot / 100.0) * (h_eff_tot + a_eff_tot), 1),
            'COMB_FG3A_RATE': h['FG3A_RATE_REC'] + a['FG3A_RATE_REC'],
            'COMB_FT_RATE': h['FT_RATE_REC'] + a['FT_RATE_REC'],
            'COMB_TOV_RATE': h['TOV_RATE_REC'] + a['TOV_RATE_REC'],
            'MIN_REST': min(h['DAYS_REST'], a['DAYS_REST']),
            'COMB_GAMES_7D': h['GAMES_7D'] + a['GAMES_7D'],
            'PACE_MISMATCH': abs(h['PACE_TOT'] - a['PACE_TOT'])
        }
        for k, v in h.items(): m[f"HOME_{k}"] = v
        for k, v in a.items(): m[f"AWAY_{k}"] = v
        pre_game_batch.append(m)
        
    if pre_game_batch:
        pred_df = pd.DataFrame(pre_game_batch)
        raw_spreads = model_spread.predict(pred_df[spread_cols])
        raw_totals = model_total.predict(pred_df[total_cols])
        
        for i, row in pred_df.iterrows():
            home_abb, away_abb = row['HOME_TEAM'], row['AWAY_TEAM']
            home_ded, home_notes = calculate_injury_impact(home_abb, injuries_df)
            away_ded, away_notes = calculate_injury_impact(away_abb, injuries_df)
            
            adj_spread = raw_spreads[i] - (1.25 * home_ded) + (1.25 * away_ded)
            b_sp = row['BOOK_HOME_SPREAD']
            if pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']:
                raw_edge = adj_spread - b_sp
                if abs(raw_edge) > 9.0:
                    final_spread = b_sp + np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0))
                else:
                    final_spread = adj_spread
            else:
                final_spread = adj_spread
                
            proj_tot = raw_totals[i] - 0.55 * (home_ded + away_ded)
            sym_home = round((proj_tot + final_spread) / 2.0, 1)
            sym_away = round((proj_tot - final_spread) / 2.0, 1)
            final_sp = round(sym_home - sym_away, 1)
            final_tot = round(sym_home + sym_away, 1)
            
            b_tot = row['BOOK_TOTAL']
            tot_edge = round(final_tot - float(b_tot), 1) if pd.notna(b_tot) else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if (pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']) else np.nan
            
            # Raw Pace Confirmation Gate (catches shootouts like CHI @ MIA!)
            raw_tot_proj = float(row['TOT_EFF_PACE_PROJ']) - 0.55 * (home_ded + away_ded)
            if pd.notna(b_tot) and pd.notna(tot_edge):
                raw_tot_e = raw_tot_proj - float(b_tot)
                if tot_edge < -2.5 and float(b_tot) >= 233.0 and raw_tot_e >= -2.5:
                    pace_confirm = "SHOOTOUT_WARN"
                elif (tot_edge >= 2.5 and raw_tot_e >= 0.0) or (tot_edge <= -2.5 and raw_tot_e <= 0.0):
                    pace_confirm = "CONFIRMED"
                else:
                    pace_confirm = "MILD"
            else:
                pace_confirm = "N/A"
                
            if prob_calibrator is not None:
                h_prob = round(float(prob_calibrator.predict_proba(pd.DataFrame({'ML_SPREAD': [final_sp]}))[0][1]) * 100.0, 1)
            else:
                h_prob = round(norm.cdf(final_sp / NBA_SPREAD_SD) * 100, 1)
            a_prob = round(100.0 - h_prob, 1)
            
            # ESPN Bayesian ML
            h_ml, a_ml = row.get('BOOK_HOME_ML'), row.get('BOOK_AWAY_ML')
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp, a_imp = american_to_implied_prob(h_ml), american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_post = 0.55 * h_prob + 0.45 * ((h_imp / imp_sum) * 100.0)
                a_post = 0.55 * a_prob + 0.45 * ((a_imp / imp_sum) * 100.0)
                h_ev, a_ev = h_post - h_imp, a_post - a_imp
                h_str, a_str = f"{h_ml:+.0f}", f"{a_ml:+.0f}"
                ml_str = f"{away_abb} {a_str} / {home_abb} {h_str}"
                if h_ev >= 2.5 and h_post >= 50.0:
                    ml_pick, ml_edge = f"{home_abb} ({h_str})", round(h_ev, 1)
                elif a_ev >= 2.5 and a_post >= 50.0:
                    ml_pick, ml_edge = f"{away_abb} ({a_str})", round(a_ev, 1)
                else:
                    ml_pick, ml_edge = "Pass", round(max(h_ev, a_ev), 1)
            else:
                ml_str, ml_pick, ml_edge = "N/A", "N/A", np.nan
                
            # --- LIVE KALSHI PRICING & ORDER-TYPE GUIDANCE ---
            pair = (away_abb, home_abb)
            k_sp_str, k_tot_str, k_ml_str = "—", "—", "—"
            k_sp_act, k_tot_act, k_ml_act = "PASS", "PASS", "PASS"
            k_sp_ev, k_tot_ev, k_ml_ev = np.nan, np.nan, np.nan
            k_matched = 0
            
            # 1) Kalshi Spread (pick contract closest to book spread)
            sp_mkts = kalshi_book['spread'].get(pair, [])
            if sp_mkts:
                target_s = abs(float(b_sp)) if pd.notna(b_sp) and b_sp != 0 else 4.5
                best_m = min(sp_mkts, key=lambda x: abs(x['strike'] - target_s))
                tm = best_m['team']
                st = best_m['strike']
                if tm == home_abb:
                    p_yes = norm.cdf(((final_sp - st) * 0.65) / NBA_SPREAD_SD)
                    lbl_y, lbl_n = f"{home_abb} -{st:.1f}", f"{away_abb} +{st:.1f}"
                else:
                    p_yes = norm.cdf(((-final_sp - st) * 0.65) / NBA_SPREAD_SD)
                    lbl_y, lbl_n = f"{away_abb} -{st:.1f}", f"{home_abb} +{st:.1f}"
                ev_r = eval_kalshi_pair(p_yes, best_m['yb'], best_m['ya'], best_m['nb'], best_m['na'], lbl_y, lbl_n)
                k_matched += 1
                k_sp_act, k_sp_ev = ev_r['action'], ev_r['net_ev_c']
                if ev_r['action'] == 'BUY':
                    k_sp_str = f"BUY {ev_r['side']} @ {ev_r['ask_c']:.0f}¢ (+{ev_r['net_ev_c']:.1f}¢)"
                elif ev_r['action'] == 'LIMIT':
                    k_sp_str = f"LIMIT {ev_r['side']} @ {ev_r['limit_c']:.0f}¢ (+{ev_r['net_ev_c']:.1f}¢)"
                else:
                    k_sp_str = f"Ask {ev_r['ask_c']:.0f}¢ ({ev_r['side']})" if pd.notna(ev_r['ask_c']) else "—"
                    
            # 2) Kalshi Total (pick contract closest to book total)
            tot_mkts = kalshi_book['total'].get(pair, [])
            if tot_mkts:
                target_t = float(b_tot) if pd.notna(b_tot) else float(final_tot)
                best_t = min(tot_mkts, key=lambda x: abs(x['strike'] - target_t))
                st = best_t['strike']
                p_over = norm.cdf(((final_tot - st) * 0.65) / NBA_TOTAL_SD)
                ev_t = eval_kalshi_pair(p_over, best_t['yb'], best_t['ya'], best_t['nb'], best_t['na'], f"O{st:.1f}", f"U{st:.1f}")
                k_matched += 1
                k_tot_act, k_tot_ev = ev_t['action'], ev_t['net_ev_c']
                if ev_t['action'] == 'BUY':
                    k_tot_str = f"BUY {ev_t['side']} @ {ev_t['ask_c']:.0f}¢ (+{ev_t['net_ev_c']:.1f}¢)"
                elif ev_t['action'] == 'LIMIT':
                    k_tot_str = f"LIMIT {ev_t['side']} @ {ev_t['limit_c']:.0f}¢ (+{ev_t['net_ev_c']:.1f}¢)"
                else:
                    k_tot_str = f"Ask {ev_t['ask_c']:.0f}¢ ({ev_t['side']})" if pd.notna(ev_t['ask_c']) else "—"
                    
            # 3) Kalshi Moneyline
            ml_mkt = kalshi_book['ml'].get(pair, {})
            if home_abb in ml_mkt:
                yb, ya, nb, na = ml_mkt[home_abb]
                ev_ml = eval_kalshi_pair(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, min_post_p=0.50, use_bayes=True)
                k_matched += 1
                k_ml_act, k_ml_ev = ev_ml['action'], ev_ml['net_ev_c']
                if ev_ml['action'] == 'BUY':
                    k_ml_str = f"BUY {ev_ml['side']} @ {ev_ml['ask_c']:.0f}¢ (+{ev_ml['net_ev_c']:.1f}¢)"
                elif ev_ml['action'] == 'LIMIT':
                    k_ml_str = f"LIMIT {ev_ml['side']} @ {ev_ml['limit_c']:.0f}¢ (+{ev_ml['net_ev_c']:.1f}¢)"
                else:
                    h_ac = round(ya * 100) if pd.notna(ya) else 0
                    a_ac = round(na * 100) if pd.notna(na) else 0
                    k_ml_str = f"{away_abb} {a_ac}¢ / {home_abb} {h_ac}¢"
                    
            summary_parts = []
            if away_notes: summary_parts.append(f"{away_abb}: {away_notes}")
            if home_notes: summary_parts.append(f"{home_abb}: {home_notes}")
            inj_summary = " ; ".join(summary_parts) if summary_parts else "No Fresh Lineup Impacts"
            
            final_rows.append({
                'GAME_DATE': row['GAME_DATE'], 'GAME_ID': row['GAME_ID'], 'MATCHUP': row['MATCHUP'],
                'TIP_TIME': row['TIP_TIME'], 'GAME_STATE': row['GAME_STATE'], 'SORT_TS': row['SORT_TS'],
                'HOME_TEAM': home_abb, 'AWAY_TEAM': away_abb,
                'HOME_IS_B2B': int(row['HOME_IS_B2B']), 'AWAY_IS_B2B': int(row['AWAY_IS_B2B']),
                'PROJ_AWAY_PTS': sym_away, 'PROJ_HOME_PTS': sym_home,
                'PROJ_TOTAL': final_tot, 'TOT_EFF_PACE_PROJ': round(raw_tot_proj, 1), 'PACE_CONFIRM': pace_confirm,
                'BOOK_TOTAL': b_tot, 'TOTAL_EDGE': tot_edge,
                'PROJ_SPREAD': final_sp, 'BOOK_SPREAD_STR': row['BOOK_SPREAD_STR'], 'SPREAD_EDGE': sp_edge,
                'BOOK_HOME_SPREAD': b_sp, 'AWAY_WIN_PROB': a_prob, 'HOME_WIN_PROB': h_prob,
                'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml, 'BOOK_ML_STR': ml_str,
                'ML_VALUE_PICK': ml_pick, 'ML_EDGE': ml_edge,
                'HOME_SP_ODDS': row['HOME_SP_ODDS'], 'AWAY_SP_ODDS': row['AWAY_SP_ODDS'],
                'OVER_ODDS': row['OVER_ODDS'], 'UNDER_ODDS': row['UNDER_ODDS'],
                'KALSHI_SP_STR': k_sp_str, 'KALSHI_SP_ACT': k_sp_act, 'KALSHI_SP_EV': k_sp_ev,
                'KALSHI_TOT_STR': k_tot_str, 'KALSHI_TOT_ACT': k_tot_act, 'KALSHI_TOT_EV': k_tot_ev,
                'KALSHI_ML_STR': k_ml_str, 'KALSHI_ML_ACT': k_ml_act, 'KALSHI_ML_EV': k_ml_ev,
                'KALSHI_MATCHED': k_matched,
                'INJURY_NOTES': inj_summary
            })
            
    if not final_rows:
        return
    output = pd.DataFrame(final_rows)
    output.to_csv(out_path, index=False)
    print(f"Saved {len(output)} games (Kalshi active on {int((output['KALSHI_MATCHED'] > 0).sum())}/{len(output)} games).")

if __name__ == "__main__":
    generate_projections()
