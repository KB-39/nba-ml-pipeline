import re
import unicodedata
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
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

CHRONIC_KEYWORDS = [
    'stepping away', 'not with team', 'out for season', 'season-ending',
    'acl', 'achilles', 'surgery', 'indefinitely', 'repair'
]

OUT_STATUS_PATTERN = re.compile(r'\b(out|injured reserve|ir|susp|suspended)\b')
Q_STATUS_PATTERN = re.compile(r'\b(questionable|day-to-day)\b')

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def normalize_player_name(name: str) -> str:
    if not name:
        return ''
    nfkd = unicodedata.normalize('NFKD', str(name))
    ascii_only = ''.join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r'[^a-z0-9\s]', '', ascii_only.lower())
    return ' '.join(cleaned.split())

def compute_empirical_impact(recent: pd.DataFrame) -> float:
    mpg = float(recent['MIN'].mean())
    ppg = float(recent['PTS'].mean())
    apg = float(recent['AST'].mean())
    rpg = float(recent['REB'].mean())

    has_full_box = all(c in recent.columns for c in ['FGM', 'FGA', 'FTM', 'FTA', 'OREB', 'DREB', 'STL', 'BLK', 'TOV', 'PF', 'PLUS_MINUS'])
    if has_full_box:
        fgm = float(recent['FGM'].mean())
        fga = float(recent['FGA'].mean())
        ftm = float(recent['FTM'].mean())
        fta = float(recent['FTA'].mean())
        oreb = float(recent['OREB'].mean())
        dreb = float(recent['DREB'].mean())
        stl = float(recent['STL'].mean())
        blk = float(recent['BLK'].mean())
        tov = float(recent['TOV'].mean())
        pf = float(recent['PF'].mean())
        pm_raw = float(recent['PLUS_MINUS'].mean())

        gm_sc = (
            ppg + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm)
            + 0.7 * oreb + 0.3 * dreb + stl + 0.7 * apg + 0.7 * blk
            - 0.4 * pf - tov
        )
        gs_above_rep = max(0.0, gm_sc - 0.30 * mpg)
        pm_clipped = min(max(pm_raw, -10.0), 10.0)
        pm_shrunk = pm_clipped * (len(recent) / (len(recent) + 8.0))
        raw_val = (0.24 * gs_above_rep) + (0.10 * pm_shrunk) + (0.025 * mpg)
        return round(min(max(raw_val, 0.4), 6.0), 1)

    raw_val = 0.75 * max(0.5, 0.16 * (ppg - 0.24 * mpg) + 0.22 * apg + 0.08 * rpg + 0.04 * mpg)
    return round(min(max(raw_val, 0.4), 5.5), 1)

def build_continuous_player_profiles(today_dt: datetime) -> tuple[dict, dict]:
    """
    Calculates each player's two-way GameScore replacement value, continuous Presence_Weight
    in the team's feature window (0.30*Last5 + 0.45*Last10 + 0.25*Season), and last-2-game activity.
    """
    p_logs_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    t_logs_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"

    team_player_stats = {}
    norm_team_player_stats = {}

    if not p_logs_path.exists() or not t_logs_path.exists():
        return team_player_stats, norm_team_player_stats

    p_df = pd.read_csv(p_logs_path)
    t_df = pd.read_csv(t_logs_path)
    if p_df.empty or t_df.empty:
        return team_player_stats, norm_team_player_stats

    today_str = today_dt.strftime('%Y-%m-%d')
    t_df['GAME_ID'] = t_df['GAME_ID'].astype(str)
    t_df['GAME_DATE_STR'] = pd.to_datetime(t_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    t_26 = t_df[(t_df['SEASON'] == '2026-27') & (t_df['GAME_DATE_STR'] < today_str)].copy()

    team_windows = {}
    for t_abb, grp in t_26.groupby('TEAM_ABBREVIATION'):
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        all_ids = list(grp['GAME_ID'].unique())
        team_windows[t_abb] = {
            'last_2': set(all_ids[:2]),
            'last_5': set(all_ids[:5]),
            'last_10': set(all_ids[:10]),
            'season': set(all_ids)
        }

    p_df['GAME_ID'] = p_df['GAME_ID'].astype(str)
    p_df['GAME_DATE_STR'] = pd.to_datetime(p_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    p_df = p_df[p_df['GAME_DATE_STR'] < today_str].copy()
    p_df['GAME_DATE_DT'] = pd.to_datetime(p_df['GAME_DATE'])
    p_df = p_df.sort_values('GAME_DATE_DT', ascending=False)

    for (p_name, t_abb), grp in p_df.groupby(['PLAYER_NAME', 'TEAM_ABBREVIATION']):
        recent = grp.head(15)
        mpg = float(recent['MIN'].mean())
        ppg = float(recent['PTS'].mean())
        emp_impact = compute_empirical_impact(recent)

        win = team_windows.get(t_abb)
        if win and len(win['season']) > 0:
            p_gids = set(grp['GAME_ID'].unique())
            gp_5 = len(p_gids & win['last_5']) / max(1, len(win['last_5']))
            gp_10 = len(p_gids & win['last_10']) / max(1, len(win['last_10']))
            gp_seas = len(p_gids & win['season']) / max(1, len(win['season']))
            presence_wt = (0.30 * gp_5) + (0.45 * gp_10) + (0.25 * gp_seas)
            played_last_2 = len(p_gids & win['last_2']) >= 1
            games_played = len(p_gids & win['season'])
        else:
            presence_wt = 0.0
            played_last_2 = False
            games_played = 0

        info = {
            'presence_wt': round(presence_wt, 3),
            'impact': emp_impact,
            'mpg': round(mpg, 1),
            'ppg': round(ppg, 1),
            'played_last_2': played_last_2,
            'games_played': games_played
        }
        team_player_stats[(p_name, t_abb)] = info
        norm_key = (normalize_player_name(p_name), t_abb)
        if norm_key not in norm_team_player_stats:
            norm_team_player_stats[norm_key] = info

    return team_player_stats, norm_team_player_stats

def parse_and_append(item: dict, team_abb: str, records: list, team_stats: dict, norm_team_stats: dict, reported_keys: set):
    athlete = item.get('athlete', {}) if isinstance(item.get('athlete'), dict) else {}
    name = (
        athlete.get('displayName') or
        athlete.get('fullName') or
        item.get('name') or
        item.get('athlete_name') or
        ''
    )
    if not name or name == 'Unknown':
        return

    status_raw = str(item.get('status', '') or item.get('injuryStatus', '') or athlete.get('status', '')).lower()
    desc = str(item.get('shortComment', '') or item.get('longComment', '') or item.get('details', '')).lower()

    is_out = bool(OUT_STATUS_PATTERN.search(status_raw))
    is_doubtful = 'doubtful' in status_raw
    is_questionable = bool(Q_STATUS_PATTERN.search(status_raw))
    if not (is_out or is_doubtful or is_questionable):
        return

    is_probable_desc = ('probable' in desc and 'not probable' not in desc and 'improbable' not in desc)
    if is_questionable and not (is_out or is_doubtful) and is_probable_desc:
        return

    reported_keys.add((normalize_player_name(name), team_abb))
    is_chronic_keyword = any(kw in desc for kw in CHRONIC_KEYWORDS)

    p_info = team_stats.get((name, team_abb))
    if p_info is None:
        p_info = norm_team_stats.get((normalize_player_name(name), team_abb))

    q_risk = 0.0
    if p_info is None or is_chronic_keyword:
        final_impact = 0.0
        tag = "BAKED IN"
    else:
        wt = p_info['presence_wt']
        if wt < 0.08:
            final_impact = 0.0
            tag = "BAKED IN"
        elif is_questionable and not (is_out or is_doubtful):
            final_impact = 0.0
            q_risk = round(p_info['impact'] * wt, 1)
            tag = "QUESTIONABLE"
        else:
            doubt_mult = 0.70 if is_doubtful else 1.0
            final_impact = round(p_info['impact'] * wt * doubt_mult, 1)
            tag = "DOUBTFUL" if is_doubtful else "OUT"

    records.append({
        'TEAM_ABBREVIATION': team_abb,
        'PLAYER_NAME': name,
        'STATUS': tag,
        'POINT_IMPACT': final_impact,
        'Q_RISK': q_risk,
        'RETURN_BOOST': 0.0,
        'DESCRIPTION': desc[:80]
    })

def fetch_team_injuries(session: requests.Session, team_slug: str, team_stats: dict, norm_team_stats: dict) -> tuple[list, set]:
    norm_t = normalize_team(team_slug)
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries?team={team_slug}"
    team_records = []
    reported_keys = set()
    try:
        r = session.get(url, timeout=6)
        if r.status_code == 200:
            data = r.json()
            injuries = data.get('injuries', [])
            if isinstance(injuries, list):
                for item in injuries:
                    parse_and_append(item, norm_t, team_records, team_stats, norm_team_stats, reported_keys)
    except Exception:
        pass
    return team_records, reported_keys

def fetch_live_injuries():
    print("Fetching active NBA injury reports (v4.5 GameScore Impact + Returning-Star Recovery)...")
    today_dt = datetime.now(TIMEZONE_ET)
    team_stats, norm_team_stats = build_continuous_player_profiles(today_dt)

    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=2)
    session.mount("https://", adapter)
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})

    records = []
    reported_keys = set()
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch_team_injuries, session, t, team_stats, norm_team_stats): t
            for t in teams
        }
        for fut in as_completed(futures):
            t_recs, t_rep = fut.result()
            records.extend(t_recs)
            reported_keys.update(t_rep)

    # Detect Returning Core Rotation Stars (played in team's last 2 games, healthy/cleared, presence_wt < 0.75)
    for (p_name, t_abb), info in team_stats.items():
        if (normalize_player_name(p_name), t_abb) in reported_keys:
            continue
        if (
            info['played_last_2'] and
            info['games_played'] >= 3 and
            info['impact'] >= 1.8 and
            info['mpg'] >= 22.0 and
            info['presence_wt'] < 0.75
        ):
            ret_boost = round(info['impact'] * (1.0 - info['presence_wt']) * 0.85, 1)
            if ret_boost >= 0.8:
                records.append({
                    'TEAM_ABBREVIATION': t_abb,
                    'PLAYER_NAME': p_name,
                    'STATUS': 'RETURNING',
                    'POINT_IMPACT': 0.0,
                    'Q_RISK': 0.0,
                    'RETURN_BOOST': ret_boost,
                    'DESCRIPTION': f"Lag recovery (wt={info['presence_wt']:.2f}, imp={info['impact']:.1f})"
                })

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'Q_RISK', 'RETURN_BOOST', 'DESCRIPTION'])

    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME'])
    df = df.sort_values(by=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    q_watchlist = len(df[(df['STATUS'] == 'QUESTIONABLE') & (df['Q_RISK'] >= 1.5)])
    returning_cnt = len(df[df['STATUS'] == 'RETURNING'])
    ghosts = len(df[df['STATUS'] == 'BAKED IN'])
    print(f"v4.5 Presence Engine: {active_deductions} OUT/D | {returning_cnt} Returning-Star Boosts | {q_watchlist} Q-stars | {ghosts} baked-in.")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
