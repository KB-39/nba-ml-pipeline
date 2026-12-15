import requests
import pandas as pd
import numpy as np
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

CHRONIC_KEYWORDS = [
    'stepping away', 'not with team', 'out for season', 'season-ending',
    'acl', 'achilles', 'surgery', 'indefinitely', 'repair'
]

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def build_continuous_player_profiles(today_dt: datetime) -> tuple[dict, dict]:
    """
    Calculates each player's empirical replacement value AND their exact continuous
    Presence_Weight in the team's feature window (0.30*Last5 + 0.45*Last10 + 0.25*Season).
    Eliminates binary 14-day cliff jumps completely!
    """
    p_logs_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    t_logs_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    
    team_player_stats = {}
    global_player_stats = {}
    
    if not p_logs_path.exists() or not t_logs_path.exists():
        return team_player_stats, global_player_stats
        
    p_df = pd.read_csv(p_logs_path)
    t_df = pd.read_csv(t_logs_path)
    if p_df.empty or t_df.empty:
        return team_player_stats, global_player_stats
        
    today_str = today_dt.strftime('%Y-%m-%d')
    t_df['GAME_ID'] = t_df['GAME_ID'].astype(str)
    t_df['GAME_DATE_STR'] = pd.to_datetime(t_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    t_26 = t_df[(t_df['SEASON'] == '2026-27') & (t_df['GAME_DATE_STR'] < today_str)].copy()
    
    # Map each team's recent Game IDs across Last 5, Last 10, and Full Season
    team_windows = {}
    for t_abb, grp in t_26.groupby('TEAM_ABBREVIATION'):
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        all_ids = list(grp['GAME_ID'].unique())
        team_windows[t_abb] = {
            'last_5': set(all_ids[:5]),
            'last_10': set(all_ids[:10]),
            'season': set(all_ids)
        }
        
    p_df['GAME_ID'] = p_df['GAME_ID'].astype(str)
    p_df['GAME_DATE_DT'] = pd.to_datetime(p_df['GAME_DATE'])
    p_df = p_df.sort_values('GAME_DATE_DT', ascending=False)
    
    for (p_name, t_abb), grp in p_df.groupby(['PLAYER_NAME', 'TEAM_ABBREVIATION']):
        recent = grp.head(15)
        mpg = recent['MIN'].mean()
        ppg = recent['PTS'].mean()
        apg = recent['AST'].mean()
        rpg = recent['REB'].mean()
        
        raw_val = 0.75 * max(0.5, 0.16 * (ppg - 0.24 * mpg) + 0.22 * apg + 0.08 * rpg + 0.04 * mpg)
        emp_impact = round(min(max(raw_val, 0.4), 5.5), 1)
        
        # Compute continuous Presence Weight in team's current feature baseline
        win = team_windows.get(t_abb)
        if win and len(win['season']) > 0:
            p_gids = set(grp['GAME_ID'].unique())
            gp_5 = len(p_gids & win['last_5']) / max(1, len(win['last_5']))
            gp_10 = len(p_gids & win['last_10']) / max(1, len(win['last_10']))
            gp_seas = len(p_gids & win['season']) / max(1, len(win['season']))
            presence_wt = (0.30 * gp_5) + (0.45 * gp_10) + (0.25 * gp_seas)
        else:
            presence_wt = 0.0
            
        info = {
            'presence_wt': round(presence_wt, 3),
            'impact': emp_impact,
            'mpg': round(mpg, 1),
            'ppg': round(ppg, 1)
        }
        team_player_stats[(p_name, t_abb)] = info
        if p_name not in global_player_stats:
            global_player_stats[p_name] = info
            
    return team_player_stats, global_player_stats

def parse_and_append(item: dict, team_abb: str, records: list, team_stats: dict):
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
    
    is_out = any(w in status_raw for w in ['out', 'injured reserve', 'ir', 'susp'])
    is_doubtful = 'doubtful' in status_raw
    if not (is_out or is_doubtful):
        return
        
    is_chronic_keyword = any(kw in desc for kw in CHRONIC_KEYWORDS)
    
    # Strictly check player appearances for THIS team (if traded or 0 games, presence_wt == 0.0)
    p_info = team_stats.get((name, team_abb))
    
    if p_info is None or is_chronic_keyword:
        final_impact = 0.0
        tag = "BAKED IN"
    else:
        wt = p_info['presence_wt']
        if wt < 0.08:
            final_impact = 0.0
            tag = "BAKED IN"
        else:
            doubt_mult = 0.70 if is_doubtful else 1.0
            final_impact = round(p_info['impact'] * wt * doubt_mult, 1)
            tag = "DOUBTFUL" if is_doubtful else "OUT"
            
    records.append({
        'TEAM_ABBREVIATION': team_abb,
        'PLAYER_NAME': name,
        'STATUS': tag,
        'POINT_IMPACT': final_impact,
        'DESCRIPTION': desc[:80]
    })

def fetch_live_injuries():
    print("Fetching active NBA injury reports (v3.0 Continuous Presence Engine)...")
    today_dt = datetime.now(TIMEZONE_ET)
    team_stats, _ = build_continuous_player_profiles(today_dt)
    
    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']
             
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    
    records = []
    for t in teams:
        norm_t = normalize_team(t)
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries?team={t}"
        try:
            r = session.get(url, timeout=3)
            if r.status_code == 200:
                data = r.json()
                injuries = data.get('injuries', [])
                if isinstance(injuries, list):
                    for item in injuries:
                        parse_and_append(item, norm_t, records, team_stats)
        except Exception:
            continue
            
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'DESCRIPTION'])
        
    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    ghosts = len(df[df['POINT_IMPACT'] == 0])
    print(f"v3.0 Presence Engine: {active_deductions} active weighted injuries | {ghosts} baked-in absences.")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
