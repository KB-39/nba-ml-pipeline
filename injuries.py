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

def build_empirical_player_values(today_dt: datetime) -> tuple[dict, dict]:
    """
    Derives every player's true point-spread replacement value empirically
    from their real 2026-27 trailing 15-game MPG, PPG, APG, and RPG.
    Zero hardcoded player dictionaries!
    """
    logs_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    team_player_stats = {}
    global_player_stats = {}
    
    if not logs_path.exists():
        return team_player_stats, global_player_stats
        
    df = pd.read_csv(logs_path)
    if df.empty:
        return team_player_stats, global_player_stats
        
    df['GAME_DATE_DT'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE_DT', ascending=False)
    
    today_naive = today_dt.replace(tzinfo=None)
    
    for (p_name, t_abb), grp in df.groupby(['PLAYER_NAME', 'TEAM_ABBREVIATION']):
        last_dt = grp['GAME_DATE_DT'].max()
        days_since = (today_naive - last_dt).days
        
        recent = grp.head(15)
        mpg = recent['MIN'].mean()
        ppg = recent['PTS'].mean()
        apg = recent['AST'].mean()
        rpg = recent['REB'].mean()
        
        # Empirical Replacement-Level Linear Weights Formula
        raw_val = 0.75 * max(0.5, 0.16 * (ppg - 0.24 * mpg) + 0.22 * apg + 0.08 * rpg + 0.04 * mpg)
        emp_impact = round(min(max(raw_val, 0.4), 5.5), 1)
        
        info = {
            'days_since': days_since,
            'impact': emp_impact,
            'mpg': round(mpg, 1),
            'ppg': round(ppg, 1)
        }
        team_player_stats[(p_name, t_abb)] = info
        if p_name not in global_player_stats or last_dt > global_player_stats[p_name]['last_dt']:
            global_player_stats[p_name] = {**info, 'last_dt': last_dt}
            
    return team_player_stats, global_player_stats

def parse_and_append(item: dict, team_abb: str, records: list, team_stats: dict, global_stats: dict):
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
    
    # Strict status check (prevents Questionable players from false-positives)
    is_out = any(w in status_raw for w in ['out', 'injured reserve', 'ir', 'susp'])
    is_doubtful = 'doubtful' in status_raw
    
    if not (is_out or is_doubtful):
        return
        
    is_chronic_keyword = any(kw in desc for kw in CHRONIC_KEYWORDS)
    
    # Lookup player's real 2026-27 box score profile
    p_info = team_stats.get((name, team_abb)) or global_stats.get(name)
    
    if p_info is None:
        # 0 games played all season (e.g., Porzingis, Butler, etc.)
        is_ghost = True
        base_impact = 0.0
    else:
        days_since = p_info['days_since']
        base_impact = p_info['impact']
        is_ghost = is_chronic_keyword or (days_since > 14)
        
    if is_ghost:
        final_impact = 0.0
        tag = "BAKED IN"
    else:
        final_impact = round(base_impact * (0.70 if is_doubtful else 1.0), 1)
        tag = "DOUBTFUL" if is_doubtful else "OUT"
        
    records.append({
        'TEAM_ABBREVIATION': team_abb,
        'PLAYER_NAME': name,
        'STATUS': tag,
        'POINT_IMPACT': final_impact,
        'DESCRIPTION': desc[:80]
    })

def fetch_live_injuries():
    print("Fetching active NBA injury reports (Empirical Player Value Engine)...")
    today_dt = datetime.now(TIMEZONE_ET)
    team_stats, global_stats = build_empirical_player_values(today_dt)
    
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
                        parse_and_append(item, norm_t, records, team_stats, global_stats)
        except Exception:
            continue
            
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'DESCRIPTION'])
        
    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    ghosts = len(df[df['POINT_IMPACT'] == 0])
    print(f"Empirical Engine: {active_deductions} fresh injuries | {ghosts} ghost players (0.0 Baked In).")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
