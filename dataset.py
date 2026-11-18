import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

NBA_TEAM_ID_MAP = {
    'ATL': 1610612737, 'BOS': 1610612738, 'CLE': 1610612739, 'NOP': 1610612740,
    'CHI': 1610612741, 'DAL': 1610612742, 'DEN': 1610612743, 'GSW': 1610612744,
    'HOU': 1610612745, 'LAC': 1610612746, 'LAL': 1610612747, 'MIA': 1610612748,
    'MIL': 1610612749, 'MIN': 1610612750, 'BKN': 1610612751, 'NYK': 1610612752,
    'ORL': 1610612753, 'IND': 1610612754, 'PHI': 1610612755, 'PHX': 1610612756,
    'POR': 1610612757, 'SAC': 1610612758, 'SAS': 1610612759, 'OKC': 1610612760,
    'TOR': 1610612761, 'UTA': 1610612762, 'MEM': 1610612763, 'WAS': 1610612764,
    'DET': 1610612765, 'CHA': 1610612766
}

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

def parse_made_attempted(val: str) -> tuple[float, float]:
    try:
        parts = str(val).split('-')
        return float(parts[0]), float(parts[1])
    except Exception:
        return 0.0, 0.0

def fetch_espn_event_summary(session: requests.Session, event_id: str, date_str: str) -> tuple[list, dict]:
    """Fetches exact box score team stats and active players who logged minutes."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    game_rows = []
    active_players = {}
    
    try:
        r = session.get(url, timeout=8)
        if r.status_code != 200:
            return game_rows, active_players
        data = r.json()
        
        header = data.get('header', {})
        comp = header.get('competitions', [{}])[0]
        periods = int(comp.get('status', {}).get('period', 4))
        # Adjust team minutes accurately for overtime games!
        team_min = 240.0 + max(0, periods - 4) * 25.0
        
        comp_teams = {}
        for c in comp.get('competitors', []):
            abb = normalize_team(c.get('team', {}).get('abbreviation', ''))
            comp_teams[abb] = {
                'homeAway': c.get('homeAway', ''),
                'pts': float(c.get('score', 0)),
                'winner': c.get('winner', False)
            }
            
        if len(comp_teams) != 2:
            return game_rows, active_players
            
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
            oreb = float(stats_map.get('offensiveRebounds', stats_map.get('OREB', 0)))
            dreb = float(stats_map.get('defensiveRebounds', stats_map.get('DREB', 0)))
            reb = float(stats_map.get('totalRebounds', stats_map.get('REB', oreb + dreb)))
            ast = float(stats_map.get('assists', stats_map.get('AST', 0)))
            stl = float(stats_map.get('steals', stats_map.get('STL', 0)))
            blk = float(stats_map.get('blocks', stats_map.get('BLK', 0)))
            tov = float(stats_map.get('turnovers', stats_map.get('totalTurnovers', stats_map.get('TO', 0))))
            pf = float(stats_map.get('fouls', stats_map.get('PF', 0)))
            
            if fga == 0:
                continue
                
            game_rows.append({
                'SEASON': '2026-27',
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
            
        # Track active players who actually stepped on the court
        for p_team in boxscore.get('players', []):
            t_abb = normalize_team(p_team.get('team', {}).get('abbreviation', ''))
            for stat_block in p_team.get('statistics', []):
                for ath_entry in stat_block.get('athletes', []):
                    if not ath_entry.get('didNotPlay', False):
                        stats_arr = ath_entry.get('stats', [])
                        if stats_arr and str(stats_arr[0]) not in ['0', '0:00', '--', '']:
                            p_name = ath_entry.get('athlete', {}).get('displayName', '')
                            if p_name:
                                active_players[(p_name, t_abb)] = date_str
    except Exception:
        pass
        
    return game_rows, active_players

def fetch_real_2026_season_games(start_date_str: str, end_date_str: str) -> tuple[pd.DataFrame, dict]:
    """Pulls 100% real 2026-27 game logs and player appearances from ESPN."""
    start_dt = datetime.strptime(start_date_str, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date_str, '%Y-%m-%d')
    
    if start_dt > end_dt:
        return pd.DataFrame(), {}
        
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    
    events_to_fetch = []
    curr = start_dt
    while curr <= end_dt:
        d_str = curr.strftime('%Y-%m-%d')
        clean_d = curr.strftime('%Y%m%d')
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_d}"
        try:
            r = session.get(url, timeout=8)
            if r.status_code == 200:
                for ev in r.json().get('events', []):
                    state = ev.get('status', {}).get('type', {}).get('state', '')
                    # Exclude preseason games by checking season type == 2 (regular season)
                    s_type = ev.get('season', {}).get('type', 2)
                    if state == 'post' and s_type == 2:
                        events_to_fetch.append((str(ev['id']), d_str))
        except Exception:
            pass
        curr += timedelta(days=1)
        
    if not events_to_fetch:
        return pd.DataFrame(), {}
        
    print(f"Fetching {len(events_to_fetch)} real 2026-27 NBA box scores from ESPN...")
    all_rows = []
    master_players = {}
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_espn_event_summary, session, eid, d_str): (eid, d_str) for eid, d_str in events_to_fetch}
        for future in as_completed(futures):
            rows, players = future.result()
            all_rows.extend(rows)
            for k, d_val in players.items():
                if k not in master_players or d_val > master_players[k]:
                    master_players[k] = d_val
                    
    if not all_rows:
        return pd.DataFrame(), master_players
        
    df = pd.DataFrame(all_rows)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    return df, master_players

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
    players_path = config.PROCESSED_DATA_DIR / "player_last_played.csv"
    
    yesterday_str = (datetime.now(TIMEZONE_ET) - timedelta(days=1)).strftime('%Y-%m-%d')
    
    if output_path.exists():
        existing_df = pd.read_csv(output_path)
        existing_df['GAME_ID'] = existing_df['GAME_ID'].astype(str)
        existing_df['GAME_DATE'] = pd.to_datetime(existing_df['GAME_DATE'])
        
        # Keep historical seasons (2021-2026) intact
        hist_df = existing_df[existing_df['SEASON'] != '2026-27'].copy()
        
        # Keep ONLY authentic ESPN 2026-27 games (IDs starting with '401'), purge old synthetic 2026-27 rows!
        real_26_df = existing_df[(existing_df['SEASON'] == '2026-27') & (existing_df['GAME_ID'].str.startswith('401'))].copy()
        
        if real_26_df.empty:
            fetch_start = '2026-10-20'
        else:
            last_real_dt = real_26_df['GAME_DATE'].max()
            fetch_start = (last_real_dt + timedelta(days=1)).strftime('%Y-%m-%d')
            
        base_keep_df = pd.concat([hist_df, real_26_df], ignore_index=True)
    else:
        print("Base dataset missing. Please ensure historical data exists.")
        return
        
    # Fetch new real 2026-27 box scores
    new_raw_df, new_players = fetch_real_2026_season_games(fetch_start, yesterday_str)
    
    # Update player_last_played.csv for Ghost Player tracking
    existing_players = {}
    if players_path.exists():
        p_df = pd.read_csv(players_path)
        for _, r in p_df.iterrows():
            existing_players[(r['PLAYER_NAME'], r['TEAM_ABBREVIATION'])] = r['LAST_PLAYED']
            
    for k, d_val in new_players.items():
        if k not in existing_players or d_val > existing_players[k]:
            existing_players[k] = d_val
            
    if existing_players:
        p_out = pd.DataFrame([
            {'PLAYER_NAME': k[0], 'TEAM_ABBREVIATION': k[1], 'LAST_PLAYED': v}
            for k, v in existing_players.items()
        ])
        p_out.to_csv(players_path, index=False)
        print(f"Updated active player tracker ({len(p_out)} players tracked).")
        
    if not new_raw_df.empty:
        new_df = calculate_base_metrics(new_raw_df)
        new_df = merge_opponent_stats_and_defense(new_df)
        
        # Combine with existing base_keep_df
        shared_cols = [c for c in base_keep_df.columns if c in new_df.columns and c not in ['PREV_GAME_DATE', 'DAYS_REST', 'IS_B2B']]
        combined = pd.concat([base_keep_df[shared_cols], new_df[shared_cols]], ignore_index=True)
        combined = combined.drop_duplicates(subset=['GAME_ID', 'TEAM_ID']).reset_index(drop=True)
        combined = add_schedule_and_rest_context(combined)
        combined = combined.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
        combined.to_csv(output_path, index=False)
        print(f"Synced {len(new_df) // 2} real 2026-27 games! Total rows: {len(combined)}")
    else:
        print(f"Dataset up to date through {yesterday_str}.")

if __name__ == "__main__":
    main()
