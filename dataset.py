import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

NBA_TEAMS = [
    (1610612737, 'ATL'), (1610612738, 'BOS'), (1610612739, 'CLE'), (1610612740, 'NOP'),
    (1610612741, 'CHI'), (1610612742, 'DAL'), (1610612743, 'DEN'), (1610612744, 'GSW'),
    (1610612745, 'HOU'), (1610612746, 'LAC'), (1610612747, 'LAL'), (1610612748, 'MIA'),
    (1610612749, 'MIL'), (1610612750, 'MIN'), (1610612751, 'BKN'), (1610612752, 'NYK'),
    (1610612753, 'ORL'), (1610612754, 'IND'), (1610612755, 'PHI'), (1610612756, 'PHX'),
    (1610612757, 'POR'), (1610612758, 'SAC'), (1610612759, 'SAS'), (1610612760, 'OKC'),
    (1610612761, 'TOR'), (1610612762, 'UTA'), (1610612763, 'MEM'), (1610612764, 'WAS'),
    (1610612765, 'DET'), (1610612766, 'CHA')
]

NBA_TEAM_ID_MAP = {abb: tid for tid, abb in NBA_TEAMS}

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

SEASON_DATE_RANGES = {
    "2024-25": ("2024-10-22", "2025-04-13"),
    "2025-26": ("2025-10-21", "2026-04-12")
}

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def safe_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == '':
            return default
        return float(val)
    except Exception:
        return default

def parse_made_attempted(val: str) -> tuple[float, float]:
    try:
        parts = str(val).split('-')
        return safe_float(parts[0], 0.0), safe_float(parts[1], 0.0)
    except Exception:
        return 0.0, 0.0

def parse_minutes(min_val: str) -> float:
    try:
        s = str(min_val).strip()
        if ':' in s:
            m, sec = s.split(':')
            return float(m) + float(sec) / 60.0
        return float(s)
    except Exception:
        return 0.0

def create_pooled_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=2)
    session.mount("https://", adapter)
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    return session

def fetch_scoreboard_date(session: requests.Session, d_str: str) -> list:
    clean_d = d_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_d}"
    events_found = []
    try:
        r = session.get(url, timeout=8)
        if r.status_code == 200:
            for ev in r.json().get('events', []):
                state = ev.get('status', {}).get('type', {}).get('state', '')
                s_type = ev.get('season', {}).get('type', 2)
                if state == 'post' and s_type == 2:
                    events_found.append((str(ev['id']), d_str))
    except Exception:
        pass
    return events_found

def fetch_espn_event_summary(session: requests.Session, event_id: str, date_str: str, season: str, extract_players: bool) -> tuple[list, list]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    game_rows = []
    player_rows = []

    try:
        r = session.get(url, timeout=8)
        if r.status_code != 200:
            return game_rows, player_rows
        data = r.json()

        header = data.get('header', {})
        comp = header.get('competitions', [{}])[0]
        periods = int(safe_float(comp.get('status', {}).get('period', 4), 4.0))
        team_min = 240.0 + max(0, periods - 4) * 25.0

        comp_teams = {}
        for c in comp.get('competitors', []):
            abb = normalize_team(c.get('team', {}).get('abbreviation', ''))
            comp_teams[abb] = {
                'homeAway': c.get('homeAway', ''),
                'pts': safe_float(c.get('score', 0), 0.0),
                'winner': bool(c.get('winner', False))
            }

        if len(comp_teams) != 2:
            return game_rows, player_rows

        team_abbs = list(comp_teams.keys())
        boxscore = data.get('boxscore', {})

        for t_box in boxscore.get('teams', []):
            abb = normalize_team(t_box.get('team', {}).get('abbreviation', ''))
            if abb not in NBA_TEAM_ID_MAP or abb not in comp_teams:
                continue

            opp_abb = team_abbs[1] if team_abbs[0] == abb else team_abbs[0]
            is_home = comp_teams[abb]['homeAway'] == 'home'
            matchup = f"{abb} vs. {opp_abb}" if is_home else f"{abb} @ {opp_abb}"

            stats_map = {}
            for s in t_box.get('statistics', []):
                name = s.get('name', '')
                label = s.get('label', '')
                val = s.get('displayValue', '0')
                stats_map[name] = val
                if label:
                    stats_map[label] = val

            fgm, fga = parse_made_attempted(stats_map.get('fieldGoalsMade-fieldGoalsAttempted', stats_map.get('FG', '0-0')))
            fg3m, fg3a = parse_made_attempted(stats_map.get('threePointFieldGoalsMade-threePointFieldGoalsAttempted', stats_map.get('3PT', '0-0')))
            ftm, fta = parse_made_attempted(stats_map.get('freeThrowsMade-freeThrowsAttempted', stats_map.get('FT', '0-0')))
            oreb = safe_float(stats_map.get('offensiveRebounds', stats_map.get('OREB', 0)))
            dreb = safe_float(stats_map.get('defensiveRebounds', stats_map.get('DREB', 0)))
            reb = safe_float(stats_map.get('totalRebounds', stats_map.get('REB', oreb + dreb)), oreb + dreb)
            ast = safe_float(stats_map.get('assists', stats_map.get('AST', 0)))
            stl = safe_float(stats_map.get('steals', stats_map.get('STL', 0)))
            blk = safe_float(stats_map.get('blocks', stats_map.get('BLK', 0)))
            tov = safe_float(stats_map.get('turnovers', stats_map.get('totalTurnovers', stats_map.get('TO', 0))))
            pf = safe_float(stats_map.get('fouls', stats_map.get('PF', 0)))

            if fga == 0:
                continue

            game_rows.append({
                'SEASON': season,
                'TEAM_ID': NBA_TEAM_ID_MAP[abb],
                'TEAM_ABBREVIATION': abb,
                'GAME_ID': str(event_id),
                'GAME_DATE': date_str,
                'MATCHUP': matchup,
                'WL': 'W' if comp_teams[abb]['winner'] else 'L',
                'MIN': str(int(team_min)),
                'PTS': comp_teams[abb]['pts'],
                'FGM': fgm, 'FGA': fga, 'FG3M': fg3m, 'FG3A': fg3a,
                'FTM': ftm, 'FTA': fta, 'OREB': oreb, 'DREB': dreb,
                'REB': reb, 'AST': ast, 'STL': stl, 'BLK': blk,
                'TOV': tov, 'PF': pf
            })

        if extract_players:
            for p_team in boxscore.get('players', []):
                t_abb = normalize_team(p_team.get('team', {}).get('abbreviation', ''))
                for stat_block in p_team.get('statistics', []):
                    labels = [str(l).upper() for l in stat_block.get('labels', [])]
                    idx_map = {lbl: i for i, lbl in enumerate(labels)}
                    min_idx = idx_map.get('MIN', 0)

                    def get_stat(arr, *keys):
                        for k in keys:
                            if k in idx_map and len(arr) > idx_map[k]:
                                return arr[idx_map[k]]
                        return None

                    for ath_entry in stat_block.get('athletes', []):
                        if not ath_entry.get('didNotPlay', False):
                            stats_arr = ath_entry.get('stats', [])
                            if stats_arr and len(stats_arr) > min_idx:
                                mins = parse_minutes(stats_arr[min_idx])
                                if mins > 0.0:
                                    p_name = ath_entry.get('athlete', {}).get('displayName', '')
                                    if p_name:
                                        p_fgm, p_fga = parse_made_attempted(get_stat(stats_arr, 'FG') or '0-0')
                                        p_fg3m, p_fg3a = parse_made_attempted(get_stat(stats_arr, '3PT') or '0-0')
                                        p_ftm, p_fta = parse_made_attempted(get_stat(stats_arr, 'FT') or '0-0')
                                        p_oreb = safe_float(get_stat(stats_arr, 'OREB'))
                                        p_dreb = safe_float(get_stat(stats_arr, 'DREB'))
                                        p_reb = safe_float(get_stat(stats_arr, 'REB'), p_oreb + p_dreb)
                                        p_ast = safe_float(get_stat(stats_arr, 'AST'))
                                        p_stl = safe_float(get_stat(stats_arr, 'STL'))
                                        p_blk = safe_float(get_stat(stats_arr, 'BLK'))
                                        p_tov = safe_float(get_stat(stats_arr, 'TO', 'TOV'))
                                        p_pf = safe_float(get_stat(stats_arr, 'PF'))
                                        p_pm = safe_float(get_stat(stats_arr, '+/-'))
                                        p_pts = safe_float(get_stat(stats_arr, 'PTS'))

                                        player_rows.append({
                                            'GAME_ID': str(event_id),
                                            'GAME_DATE': date_str,
                                            'TEAM_ABBREVIATION': t_abb,
                                            'PLAYER_NAME': p_name,
                                            'MIN': round(mins, 1),
                                            'PTS': p_pts,
                                            'FGM': p_fgm, 'FGA': p_fga,
                                            'FG3M': p_fg3m, 'FG3A': p_fg3a,
                                            'FTM': p_ftm, 'FTA': p_fta,
                                            'OREB': p_oreb, 'DREB': p_dreb, 'REB': p_reb,
                                            'AST': p_ast, 'STL': p_stl, 'BLK': p_blk,
                                            'TOV': p_tov, 'PF': p_pf, 'PLUS_MINUS': p_pm
                                        })
    except Exception:
        pass

    return game_rows, player_rows

def fetch_real_season(season: str, start_str: str, end_str: str, extract_players: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    start_dt = datetime.strptime(start_str, '%Y-%m-%d')
    end_dt = datetime.strptime(end_str, '%Y-%m-%d')
    if start_dt > end_dt:
        return pd.DataFrame(), pd.DataFrame()

    session = create_pooled_session()
    dates_list = []
    curr = start_dt
    while curr <= end_dt:
        dates_list.append(curr.strftime('%Y-%m-%d'))
        curr += timedelta(days=1)

    print(f"Scanning {len(dates_list)} days for real {season} games...")
    events_to_fetch = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_scoreboard_date, session, d): d for d in dates_list}
        for fut in as_completed(futures):
            events_to_fetch.extend(fut.result())

    if not events_to_fetch:
        return pd.DataFrame(), pd.DataFrame()

    print(f"Downloading {len(events_to_fetch)} real {season} box scores from ESPN...")
    all_game_rows = []
    all_player_rows = []

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = {executor.submit(fetch_espn_event_summary, session, eid, d_str, season, extract_players): eid for eid, d_str in events_to_fetch}
        for fut in as_completed(futures):
            g_rows, p_rows = fut.result()
            all_game_rows.extend(g_rows)
            all_player_rows.extend(p_rows)

    g_df = pd.DataFrame(all_game_rows)
    if not g_df.empty:
        g_df['GAME_DATE'] = pd.to_datetime(g_df['GAME_DATE'])
    p_df = pd.DataFrame(all_player_rows)
    return g_df, p_df

def calculate_base_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df['HOME_GAME'] = np.where(df['MATCHUP'].str.contains(' vs. '), 1, 0)
    df['POSS'] = 0.96 * (df['FGA'] - df['OREB'] + df['TOV'] + (0.44 * df['FTA']))
    df['POSS'] = df['POSS'].replace(0, np.nan)
    df['FGA'] = df['FGA'].replace(0, np.nan)
    df['eFG_pct'] = (df['FGM'] + 0.5 * df['FG3M']) / df['FGA']
    df['ORtg'] = 100.0 * (df['PTS'] / df['POSS'])
    df['MIN_NUM'] = pd.to_numeric(df['MIN'], errors='coerce').fillna(240.0)
    df['PACE'] = 48.0 * (df['POSS'] / (df['MIN_NUM'] / 5.0))
    return df

def merge_opponent_stats_and_defense(df: pd.DataFrame) -> pd.DataFrame:
    opp_cols = ['GAME_ID', 'TEAM_ID', 'PTS', 'POSS']
    df_opp = df[opp_cols].copy().rename(columns={'TEAM_ID': 'OPP_TEAM_ID', 'PTS': 'OPP_PTS', 'POSS': 'OPP_POSS'})
    merged = pd.merge(df, df_opp, on='GAME_ID', how='inner')
    merged = merged[merged['TEAM_ID'] != merged['OPP_TEAM_ID']].reset_index(drop=True)
    merged['DRtg'] = 100.0 * (merged['OPP_PTS'] / merged['OPP_POSS'])
    return merged

def add_schedule_and_rest_context(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(by=['TEAM_ID', 'GAME_DATE']).reset_index(drop=True)
    df['PREV_GAME_DATE'] = df.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    df['DAYS_REST'] = (df['GAME_DATE'] - df['PREV_GAME_DATE']).dt.days - 1
    df['DAYS_REST'] = df['DAYS_REST'].fillna(7).clip(upper=7)
    df['IS_B2B'] = np.where(df['DAYS_REST'] == 0, 1, 0)
    return df

def main():
    output_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    player_logs_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    yesterday_str = (datetime.now(TIMEZONE_ET) - timedelta(days=1)).strftime('%Y-%m-%d')

    # Keep ONLY real ESPN box scores (purge ALL old synthetic rows starting with '002')
    existing_real_df = pd.DataFrame()
    if output_path.exists():
        raw_existing = pd.read_csv(output_path)
        raw_existing['GAME_ID'] = raw_existing['GAME_ID'].astype(str)
        raw_existing['GAME_DATE'] = pd.to_datetime(raw_existing['GAME_DATE'])
        existing_real_df = raw_existing[~raw_existing['GAME_ID'].str.startswith('002')].copy()

    frames_to_merge = []
    new_frames = []

    # 1. Verify / Backfill Historical Real Seasons (2024-25, 2025-26)
    for season, (s_start, s_end) in SEASON_DATE_RANGES.items():
        season_real = existing_real_df[existing_real_df['SEASON'] == season] if not existing_real_df.empty else pd.DataFrame()
        if len(season_real) >= 2000:
            print(f"Real {season} dataset cached ({len(season_real) // 2} games).")
            frames_to_merge.append(season_real)
        else:
            g_df, _ = fetch_real_season(season, s_start, s_end, extract_players=False)
            if not g_df.empty:
                new_frames.append(g_df)

    # 2. Fetch / Update Live 2026-27 Season + Full Box-Score Player Stats
    curr_real = existing_real_df[existing_real_df['SEASON'] == '2026-27'] if not existing_real_df.empty else pd.DataFrame()
    existing_p_logs = pd.read_csv(player_logs_path) if player_logs_path.exists() else pd.DataFrame()
    needs_p_backfill = (
        existing_p_logs.empty or
        'PLUS_MINUS' not in existing_p_logs.columns or
        'FGA' not in existing_p_logs.columns
    )

    if curr_real.empty or needs_p_backfill:
        fetch_start_26 = '2026-10-20'
    else:
        frames_to_merge.append(curr_real)
        last_dt = curr_real['GAME_DATE'].max()
        fetch_start_26 = (last_dt + timedelta(days=1)).strftime('%Y-%m-%d')

    g_26, p_26 = fetch_real_season('2026-27', fetch_start_26, yesterday_str, extract_players=True)
    if not g_26.empty:
        new_frames.append(g_26)

    # Save updated 2026-27 player logs
    if not p_26.empty:
        if not existing_p_logs.empty and not needs_p_backfill:
            existing_p_logs['GAME_ID'] = existing_p_logs['GAME_ID'].astype(str)
            p_26['GAME_ID'] = p_26['GAME_ID'].astype(str)
            combined_p = pd.concat([existing_p_logs, p_26], ignore_index=True)
            combined_p = combined_p.drop_duplicates(subset=['GAME_ID', 'PLAYER_NAME']).reset_index(drop=True)
        else:
            combined_p = p_26
        combined_p.to_csv(player_logs_path, index=False)
        print(f"Saved {len(combined_p)} real 2026-27 player box score rows.")

    # Combine processed historical + newly fetched rows
    processed_parts = []
    if frames_to_merge:
        kept = pd.concat(frames_to_merge, ignore_index=True)
        base_cols = [c for c in kept.columns if c not in ['PREV_GAME_DATE', 'DAYS_REST', 'IS_B2B']]
        processed_parts.append(kept[base_cols])

    if new_frames:
        raw_new = pd.concat(new_frames, ignore_index=True)
        proc_new = calculate_base_metrics(raw_new)
        proc_new = merge_opponent_stats_and_defense(proc_new)
        processed_parts.append(proc_new)

    if not processed_parts:
        print("No data available.")
        return

    master = pd.concat(processed_parts, ignore_index=True)
    master = master.drop_duplicates(subset=['GAME_ID', 'TEAM_ID']).reset_index(drop=True)
    master = add_schedule_and_rest_context(master)
    master = master.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    master.to_csv(output_path, index=False)
    print(f"100% REAL NBA Dataset saved: {len(master) // 2} real games across {master['SEASON'].unique().tolist()}")

if __name__ == "__main__":
    main()
