# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE
**Repository:** `KB-39/nba-ml-pipeline` | **Auto-Generated:** 2026-12-23 04:40 PM CT

This file bundles all active production code for line-by-line audits and chat migrations. Copy raw contents in 1 tap!

---

## FILE: `config.py`

```python
import os
from pathlib import Path

# --- DIRECTORY STRUCTURE ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# --- REAL NBA SEASON SETTINGS (100% Real Box Scores) ---
TRAIN_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]
CURRENT_SEASON = ["2026-27"]

ALL_SEASONS = TRAIN_SEASONS + TEST_SEASONS + CURRENT_SEASON

# --- FEATURES ---
ROLLING_WINDOW_SIZE = 10

ADVANCED_METRICS = [
    "ORtg", 
    "DRtg", 
    "eFG_pct", 
    "PACE"
]
```

---

## FILE: `.github/workflows/nba_pipeline.yml`

```yaml
name: NBA ML Daily Pipeline

on:
  push:
    branches: [ main, master ]
  schedule:
    - cron: '0 14 * * *'
    - cron: '20 23 * * *'
    - cron: '20 0 * * *'
    - cron: '20 2 * * *'
  workflow_dispatch:

jobs:
  daily-nba-run:
    runs-on: ubuntu-latest
    permissions:
      contents: write

    steps:
      - name: Checkout Repository
        uses: actions/checkout@v4

      - name: Set up Python 3.10
        uses: actions/setup-python@v5
        with:
          python-version: '3.10'

      - name: Install Dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Machine Learning Pipeline
        run: |
          python dataset.py
          python features.py
          python model.py
          python injuries.py
          python project.py
          python forward_log.py
          python signals.py

      - name: Commit and Push Daily Updates
        run: |
          git config --global user.name "github-actions[bot]"
          git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add data/ reports/ models/ README.md CODE_BUNDLE.md
          git commit -m "Automated Run: Daily Projections & Code Bundle Sync" || echo "No changes to commit"
          git push
```

---

## FILE: `dataset.py`

```python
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
                    min_idx = labels.index('MIN') if 'MIN' in labels else 0
                    pts_idx = labels.index('PTS') if 'PTS' in labels else None
                    ast_idx = labels.index('AST') if 'AST' in labels else None
                    reb_idx = labels.index('REB') if 'REB' in labels else None

                    for ath_entry in stat_block.get('athletes', []):
                        if not ath_entry.get('didNotPlay', False):
                            stats_arr = ath_entry.get('stats', [])
                            if stats_arr and len(stats_arr) > min_idx:
                                mins = parse_minutes(stats_arr[min_idx])
                                if mins > 0.0:
                                    p_name = ath_entry.get('athlete', {}).get('displayName', '')
                                    if p_name:
                                        pts = safe_float(stats_arr[pts_idx]) if (pts_idx is not None and len(stats_arr) > pts_idx) else 0.0
                                        ast = safe_float(stats_arr[ast_idx]) if (ast_idx is not None and len(stats_arr) > ast_idx) else 0.0
                                        reb = safe_float(stats_arr[reb_idx]) if (reb_idx is not None and len(stats_arr) > reb_idx) else 0.0
                                        player_rows.append({
                                            'GAME_ID': str(event_id),
                                            'GAME_DATE': date_str,
                                            'TEAM_ABBREVIATION': t_abb,
                                            'PLAYER_NAME': p_name,
                                            'MIN': round(mins, 1),
                                            'PTS': pts,
                                            'AST': ast,
                                            'REB': reb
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

    # 2. Fetch / Update Live 2026-27 Season + Player Stats
    curr_real = existing_real_df[existing_real_df['SEASON'] == '2026-27'] if not existing_real_df.empty else pd.DataFrame()
    existing_p_logs = pd.read_csv(player_logs_path) if player_logs_path.exists() else pd.DataFrame()

    # If player_gamelogs_2026.csv doesn't exist yet, backfill 2026-27 from Opening Night to build it
    if curr_real.empty or existing_p_logs.empty:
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
        if not existing_p_logs.empty:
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
```

---

## FILE: `features.py`

```python
import pandas as pd
import numpy as np
import config

PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

def compute_games_7d(dates_series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates_series).values.astype('datetime64[D]')
    counts = np.zeros(len(dates), dtype=float)
    for i in range(len(dates)):
        diff = (dates[i] - dates[:i]).astype(int)
        counts[i] = np.sum((diff >= 1) & (diff <= 7))
    return pd.Series(counts, index=dates_series.index)

def add_within_season_league_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly pre-date, game-weighted within-season LEAGUE_EFF and LEAGUE_PACE."""
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(
            ortg_sum=('ORtg', 'sum'),
            ortg_cnt=('ORtg', 'count'),
            pace_sum=('PACE', 'sum'),
            pace_cnt=('PACE', 'count'),
        )
        .sort_values(['SEASON', 'GAME_DATE'])
        .reset_index(drop=True)
    )
    daily['cum_ortg_sum'] = daily.groupby('SEASON')['ortg_sum'].cumsum()
    daily['cum_ortg_cnt'] = daily.groupby('SEASON')['ortg_cnt'].cumsum()
    daily['cum_pace_sum'] = daily.groupby('SEASON')['pace_sum'].cumsum()
    daily['cum_pace_cnt'] = daily.groupby('SEASON')['pace_cnt'].cumsum()

    daily['prev_ortg_sum'] = daily.groupby('SEASON')['cum_ortg_sum'].shift(1).fillna(0.0)
    daily['prev_ortg_cnt'] = daily.groupby('SEASON')['cum_ortg_cnt'].shift(1).fillna(0.0)
    daily['prev_pace_sum'] = daily.groupby('SEASON')['cum_pace_sum'].shift(1).fillna(0.0)
    daily['prev_pace_cnt'] = daily.groupby('SEASON')['cum_pace_cnt'].shift(1).fillna(0.0)

    daily['LEAGUE_EFF'] = (PRIOR_WEIGHT * PRIOR_EFF + daily['prev_ortg_sum']) / (PRIOR_WEIGHT + daily['prev_ortg_cnt'])
    daily['LEAGUE_PACE'] = (PRIOR_WEIGHT * PRIOR_PACE + daily['prev_pace_sum']) / (PRIOR_WEIGHT + daily['prev_pace_cnt'])

    return pd.merge(
        df,
        daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']],
        on=['SEASON', 'GAME_DATE'],
        how='left'
    )

def calculate_sos_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Computing v3.5 Spread SOS & Orthogonal Totals features...")
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df['GAMES_7D'] = df.groupby(['SEASON', 'TEAM_ID'])['GAME_DATE'].transform(compute_games_7d)
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    df = add_within_season_league_baselines(df)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col in ['ORtg', 'DRtg']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[f'{col}_10G'] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5)

    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK',
        'ORtg_10G': 'OPP_ORtg_TRAIL',
        'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col in ['ADJ_ORtg', 'ADJ_DRtg', 'eFG_pct', 'PACE']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[f'{col}_REC'] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5).round(4)

    for col, out_name in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_name] = (0.50 * r_10 + 0.50 * r_5).round(2)

    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.rolling(10, min_periods=1).mean().shift(1)
        ).round(4)

    df['PACE_10G'] = df.groupby(['SEASON', 'TEAM_ID'])['PACE'].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req_cols = [
        'ADJ_ORtg_REC', 'ADJ_DRtg_REC', 'eFG_pct_REC', 'PACE_REC',
        'ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT',
        'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC', 'ORtg_10G', 'PACE_10G'
    ]
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    return df

def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Building matchup dataset with 10 strictly orthogonal Totals features...")
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()

    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}

    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)

    # 1. Direct Spread Differentials
    matchup_df['NET_ADJ_EDGE'] = (matchup_df['HOME_ADJ_ORtg_REC'] - matchup_df['HOME_ADJ_DRtg_REC']) - (matchup_df['AWAY_ADJ_ORtg_REC'] - matchup_df['AWAY_ADJ_DRtg_REC'])
    matchup_df['EFG_DIFF'] = matchup_df['HOME_eFG_pct_REC'] - matchup_df['AWAY_eFG_pct_REC']
    matchup_df['REST_DIFF'] = matchup_df['HOME_DAYS_REST'] - matchup_df['AWAY_DAYS_REST']
    matchup_df['B2B_DIFF'] = matchup_df['HOME_IS_B2B'] - matchup_df['AWAY_IS_B2B']
    matchup_df['FATIGUE_DIFF'] = matchup_df['HOME_GAMES_7D'] - matchup_df['AWAY_GAMES_7D']

    exp_pace_sp = (matchup_df['HOME_PACE_REC'] * matchup_df['AWAY_PACE_REC']) / matchup_df['LEAGUE_PACE']
    h_eff_sp = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ADJ_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_ADJ_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    a_eff_sp = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ADJ_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_ADJ_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    h_raw = (exp_pace_sp / 100.0) * h_eff_sp
    a_raw = (exp_pace_sp / 100.0) * a_eff_sp
    matchup_df['SPREAD_INTERACTION_RAW'] = h_raw - a_raw

    # 2. 10 Strictly Orthogonal Totals Features
    matchup_df['EXP_PACE_TOT'] = (matchup_df['HOME_PACE_TOT'] * matchup_df['AWAY_PACE_TOT']) / matchup_df['LEAGUE_PACE']
    h_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    a_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    matchup_df['TOT_EFF_PACE_PROJ'] = (matchup_df['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)

    matchup_df['COMB_FG3A_RATE'] = matchup_df['HOME_FG3A_RATE_REC'] + matchup_df['AWAY_FG3A_RATE_REC']
    matchup_df['COMB_FT_RATE'] = matchup_df['HOME_FT_RATE_REC'] + matchup_df['AWAY_FT_RATE_REC']
    matchup_df['COMB_TOV_RATE'] = matchup_df['HOME_TOV_RATE_REC'] + matchup_df['AWAY_TOV_RATE_REC']
    matchup_df['MIN_REST'] = np.minimum(matchup_df['HOME_DAYS_REST'], matchup_df['AWAY_DAYS_REST'])
    matchup_df['COMB_GAMES_7D'] = matchup_df['HOME_GAMES_7D'] + matchup_df['AWAY_GAMES_7D']
    matchup_df['PACE_MISMATCH'] = np.abs(matchup_df['HOME_PACE_TOT'] - matchup_df['AWAY_PACE_TOT'])

    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']

    cols_to_drop = [
        'HOME_HOME_GAME', 'AWAY_HOME_GAME', 'HOME_MATCHUP', 'AWAY_MATCHUP',
        'HOME_PREV_GAME_DATE', 'AWAY_PREV_GAME_DATE'
    ]
    matchup_df = matchup_df.drop(columns=[c for c in cols_to_drop if c in matchup_df.columns])
    return matchup_df

def main():
    input_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not input_path.exists():
        return

    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

    df_featured = calculate_sos_and_rolling_features(df)
    matchup_df = build_matchup_dataset(df_featured)
    matchup_df = matchup_df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    output_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    matchup_df.to_csv(output_path, index=False)
    print(f"v3.5 Orthogonal features saved ({len(matchup_df)} real matchups).")

if __name__ == "__main__":
    main()
```

---

## FILE: `model.py`

```python
import json
import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, brier_score_loss
import config

def define_spread_features():
    return [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]

def define_total_features():
    return [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]

def calculate_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    df_eval = df.copy()
    df_eval['BASELINE_HOME_PTS'] = df_eval['HOME_ORtg_10G'] * (df_eval['HOME_PACE_10G'] / 100.0)
    df_eval['BASELINE_AWAY_PTS'] = df_eval['AWAY_ORtg_10G'] * (df_eval['AWAY_PACE_10G'] / 100.0)
    df_eval['BASELINE_TOTAL'] = df_eval['BASELINE_HOME_PTS'] + df_eval['BASELINE_AWAY_PTS']
    df_eval['BASELINE_SPREAD'] = df_eval['BASELINE_HOME_PTS'] - df_eval['BASELINE_AWAY_PTS']
    return df_eval

def train_and_evaluate():
    input_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    if not input_path.exists():
        return

    df = pd.read_csv(input_path)
    spread_feats = define_spread_features()
    total_feats = define_total_features()
    df = df.dropna(subset=list(set(spread_feats + total_feats))).reset_index(drop=True)

    train_df = df[df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    test_df = df[df['SEASON'].isin(config.TEST_SEASONS)].copy()

    alphas_sp = np.logspace(0, 4, 40)
    alphas_tot = np.logspace(0, 3.5, 35)

    # 1. Spread Model Evaluation
    eval_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_spread.fit(train_df[spread_feats], train_df['TARGET_SPREAD'])

    # 2. Asymmetrical Orthogonal Totals Evaluation
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])

    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_spread.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])

    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))

    eval_spread_sd = float(np.std(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'], ddof=1))
    eval_total_sd = float(np.std(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'], ddof=1))
    eval_spread_mae = float(np.mean(np.abs(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'])))
    eval_total_mae = float(np.mean(np.abs(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'])))

    # 3. Strictly Out-of-Sample Brier Evaluation (calibrated on train_df 5-fold OOF spreads, scored on test_df)
    oof_train_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        train_df[spread_feats],
        train_df['TARGET_SPREAD'],
        cv=5
    )
    y_train_win = (train_df['TARGET_SPREAD'] > 0).astype(int)
    eval_calibrator = LogisticRegression(fit_intercept=False)
    eval_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_train_spread}), y_train_win)

    y_test_win = (test_df['TARGET_SPREAD'] > 0).astype(int)
    oof_probs = eval_calibrator.predict_proba(test_df[['ML_SPREAD']])[:, 1]
    oof_brier = float(brier_score_loss(y_test_win, oof_probs))

    # 4. Production Fit on ALL Real Completed Games + OOF Residual Calibration Matched to Production Scale
    prod_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    prod_spread.fit(df[spread_feats], df['TARGET_SPREAD'])
    prod_total.fit(df[total_feats], df['TARGET_TOTAL_PTS'])

    oof_prod_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        df[spread_feats],
        df['TARGET_SPREAD'],
        cv=5
    )
    oof_prod_total = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)),
        df[total_feats],
        df['TARGET_TOTAL_PTS'],
        cv=5
    )

    prod_spread_sd = float(np.std(df['TARGET_SPREAD'] - oof_prod_spread, ddof=1))
    prod_total_sd = float(np.std(df['TARGET_TOTAL_PTS'] - oof_prod_total, ddof=1))

    y_all_win = (df['TARGET_SPREAD'] > 0).astype(int)
    prob_calibrator = LogisticRegression(fit_intercept=False)
    prob_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_prod_spread}), y_all_win)

    with open(config.MODELS_DIR / 'model_spread.pkl', 'wb') as f:
        pickle.dump(prod_spread, f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'wb') as f:
        pickle.dump(prod_total, f)
    with open(config.MODELS_DIR / 'model_win_prob.pkl', 'wb') as f:
        pickle.dump(prob_calibrator, f)

    calib_stats = {
        'eval_spread_sd': round(eval_spread_sd, 3),
        'eval_total_sd': round(eval_total_sd, 3),
        'prod_spread_sd': round(prod_spread_sd, 3),
        'prod_total_sd': round(prod_total_sd, 3),
        'eval_spread_mae': round(eval_spread_mae, 3),
        'eval_total_mae': round(eval_total_mae, 3),
        'oof_brier': round(oof_brier, 5),
        'n_prod_games': int(len(df))
    }
    with open(config.MODELS_DIR / 'calibration_stats.json', 'w', encoding='utf-8') as f:
        json.dump(calib_stats, f, indent=2)

    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v3.5 True Calibration Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday\n\n")
        f.write("### Direct Point Spread / Margin (RMSE & Empirical SD)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **v3.5 Direct Spread Model:** {m_spd_rmse:.2f} points (MAE: {eval_spread_mae:.2f} | OOF SD: {prod_spread_sd:.2f})\n\n")
        f.write("### Asymmetrical Orthogonal Totals (RMSE & Empirical SD)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **v3.5 Dedicated Total Model:** {m_tot_rmse:.2f} points (MAE: {eval_total_mae:.2f} | OOF SD: {prod_total_sd:.2f})\n\n")
        f.write("### Empirical Win Probability Calibration\n")
        f.write(f"- **Out-of-Sample Brier Score:** {oof_brier:.4f}\n\n")
        f.write(f"*Learned Alphas -> Spread: {prod_spread.named_steps['ridgecv'].alpha_:.1f} | Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")

    print(
        f"v3.5 Models trained ({len(df)} games) | Spread RMSE: {m_spd_rmse:.2f} (SD {prod_spread_sd:.2f}) | "
        f"Total RMSE: {m_tot_rmse:.2f} (SD {prod_total_sd:.2f}) | OOF Brier: {oof_brier:.4f}"
    )

if __name__ == "__main__":
    train_and_evaluate()
```

---

## FILE: `injuries.py`

```python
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

def build_continuous_player_profiles(today_dt: datetime) -> tuple[dict, dict]:
    """
    Calculates each player's empirical replacement value AND their exact continuous
    Presence_Weight in the team's feature window (0.30*Last5 + 0.45*Last10 + 0.25*Season).
    Eliminates binary 14-day cliff jumps completely!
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
    p_df['GAME_DATE_STR'] = pd.to_datetime(p_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    p_df = p_df[p_df['GAME_DATE_STR'] < today_str].copy()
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
        norm_key = (normalize_player_name(p_name), t_abb)
        if norm_key not in norm_team_player_stats:
            norm_team_player_stats[norm_key] = info

    return team_player_stats, norm_team_player_stats

def parse_and_append(item: dict, team_abb: str, records: list, team_stats: dict, norm_team_stats: dict):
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

    is_chronic_keyword = any(kw in desc for kw in CHRONIC_KEYWORDS)

    # Strictly check player appearances for THIS team (exact match first, normalized accent/punctuation fallback)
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
        'DESCRIPTION': desc[:80]
    })

def fetch_team_injuries(session: requests.Session, team_slug: str, team_stats: dict, norm_team_stats: dict) -> list:
    norm_t = normalize_team(team_slug)
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries?team={team_slug}"
    team_records = []
    try:
        r = session.get(url, timeout=6)
        if r.status_code == 200:
            data = r.json()
            injuries = data.get('injuries', [])
            if isinstance(injuries, list):
                for item in injuries:
                    parse_and_append(item, norm_t, team_records, team_stats, norm_team_stats)
    except Exception:
        pass
    return team_records

def fetch_live_injuries():
    print("Fetching active NBA injury reports (v3.0 Continuous Presence Engine + Q-Watchlist)...")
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
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch_team_injuries, session, t, team_stats, norm_team_stats): t
            for t in teams
        }
        for fut in as_completed(futures):
            records.extend(fut.result())

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'Q_RISK', 'DESCRIPTION'])

    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME'])
    df = df.sort_values(by=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    q_watchlist = len(df[(df['STATUS'] == 'QUESTIONABLE') & (df['Q_RISK'] >= 1.5)])
    ghosts = len(df[df['STATUS'] == 'BAKED IN'])
    print(f"v3.0 Presence Engine: {active_deductions} active weighted injuries | {q_watchlist} Q-stars | {ghosts} baked-in absences.")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
```

---

## FILE: `project.py`

```python
import json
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
POLY_API = "https://gamma-api.polymarket.com/events"
KALSHI_TAKER_RATE = 0.07
POLY_TAKER_RATE = 0.05  # Global sports taker coefficient (US retail app is 0.11; Maker is $0!)

PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

TEAM_ABBR_MAP = {
    'GS': 'GSW', 'GSW': 'GSW', 'NY': 'NYK', 'NYK': 'NYK',
    'NO': 'NOP', 'NOP': 'NOP', 'SA': 'SAS', 'SAS': 'SAS',
    'WSH': 'WAS', 'WAS': 'WAS', 'UTAH': 'UTA', 'UTA': 'UTA',
    'PHO': 'PHX', 'PHX': 'PHX', 'BK': 'BKN', 'BKN': 'BKN',
    'CHO': 'CHA', 'CHA': 'CHA'
}

NAME_TO_ABB = {
    'hawks': 'ATL', 'atlanta': 'ATL', 'celtics': 'BOS', 'boston': 'BOS',
    'nets': 'BKN', 'brooklyn': 'BKN', 'hornets': 'CHA', 'charlotte': 'CHA',
    'bulls': 'CHI', 'chicago': 'CHI', 'cavaliers': 'CLE', 'cavs': 'CLE', 'cleveland': 'CLE',
    'mavericks': 'DAL', 'mavs': 'DAL', 'dallas': 'DAL', 'nuggets': 'DEN', 'denver': 'DEN',
    'pistons': 'DET', 'detroit': 'DET', 'warriors': 'GSW', 'golden state': 'GSW',
    'rockets': 'HOU', 'houston': 'HOU', 'pacers': 'IND', 'indiana': 'IND',
    'clippers': 'LAC', 'lakers': 'LAL', 'grizzlies': 'MEM', 'memphis': 'MEM',
    'heat': 'MIA', 'miami': 'MIA', 'bucks': 'MIL', 'milwaukee': 'MIL',
    'timberwolves': 'MIN', 'wolves': 'MIN', 'minnesota': 'MIN',
    'pelicans': 'NOP', 'new orleans': 'NOP', 'knicks': 'NYK', 'new york': 'NYK',
    'thunder': 'OKC', 'oklahoma city': 'OKC', 'magic': 'ORL', 'orlando': 'ORL',
    '76ers': 'PHI', 'sixers': 'PHI', 'philadelphia': 'PHI', 'suns': 'PHX', 'phoenix': 'PHX',
    'trail blazers': 'POR', 'blazers': 'POR', 'portland': 'POR', 'kings': 'SAC', 'sacramento': 'SAC',
    'spurs': 'SAS', 'san antonio': 'SAS', 'raptors': 'TOR', 'toronto': 'TOR',
    'jazz': 'UTA', 'utah': 'UTA', 'wizards': 'WAS', 'washington': 'WAS'
}

SORTED_TEAM_PATTERNS = [
    (re.compile(r'\b' + re.escape(k) + r'\b'), v)
    for k, v in sorted(NAME_TO_ABB.items(), key=lambda kv: len(kv[0]), reverse=True)
]

POLY_SUBMARKET_EXCLUDES = ('1h', 'half', 'quarter', '1q', '2q', '3q', '4q', 'team total')

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def match_team_name(text: str) -> str:
    t = str(text).lower().strip()
    for pat, v in SORTED_TEAM_PATTERNS:
        if pat.search(t):
            return v
    if len(t) <= 4:
        return normalize_team(t)
    return ''

def extract_teams_from_text(text: str) -> list[str]:
    t = str(text).lower().strip()
    hits = []
    for pat, abb in SORTED_TEAM_PATTERNS:
        for m in pat.finditer(t):
            hits.append((m.start(), abb))
    hits.sort(key=lambda x: x[0])
    return list(dict.fromkeys(abb for _, abb in hits))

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
        return dt_ct.strftime("%I:%M %p").lstrip("0") + " CT", int(dt_ct.timestamp())
    except Exception:
        return "TBD", 1

def safe_px(val) -> float:
    try:
        if val is None or val == '':
            return np.nan
        f = float(val)
        return f if 0.0 <= f <= 1.0 else np.nan
    except Exception:
        return np.nan

def fetch_kalshi_series(session: requests.Session, series_ticker: str, date_code: str) -> list:
    matched, cursor = [], None
    for _ in range(6):
        params = {'status': 'open', 'series_ticker': series_ticker, 'mve_filter': 'exclude', 'limit': 200}
        if cursor:
            params['cursor'] = cursor
        try:
            r = session.get(KALSHI_API, params=params, timeout=6)
            if r.status_code != 200:
                break
            payload = r.json()
            markets = payload.get('markets', [])
            for m in markets:
                if date_code in str(m.get('event_ticker', '')).upper():
                    matched.append(m)
            cursor = payload.get('cursor')
            if not cursor or not markets:
                break
        except Exception:
            break
    return matched

def build_kalshi_book_map(today_str: str) -> dict:
    date_code = datetime.strptime(today_str, '%Y-%m-%d').strftime('%y%b%d').upper()
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    book = {'ml': {}, 'spread': {}, 'total': {}}
    for key, series in [('ml', 'KXNBAGAME'), ('spread', 'KXNBASPREAD'), ('total', 'KXNBATOTAL')]:
        for m in fetch_kalshi_series(session, series, date_code):
            ev_t, tk = str(m.get('event_ticker', '')).upper(), str(m.get('ticker', '')).upper()
            parts = ev_t.split('-')
            if len(parts) < 2:
                continue
            code_seg = parts[1].replace(date_code, '')
            if len(code_seg) < 6:
                continue
            pair = (normalize_team(code_seg[:3]), normalize_team(code_seg[3:6]))
            yb, ya = safe_px(m.get('yes_bid_dollars')), safe_px(m.get('yes_ask_dollars'))
            nb, na = safe_px(m.get('no_bid_dollars')), safe_px(m.get('no_ask_dollars'))
            if pd.isna(na) and pd.notna(yb):
                na = round(1.0 - yb, 4)
            if pd.isna(nb) and pd.notna(ya):
                nb = round(1.0 - ya, 4)
            if pd.isna(ya) and pd.notna(nb):
                ya = round(1.0 - nb, 4)
            if pd.isna(yb) and pd.notna(na):
                yb = round(1.0 - na, 4)
            try:
                strike_f = float(m.get('floor_strike')) if m.get('floor_strike') is not None else np.nan
            except Exception:
                strike_f = np.nan
            suffix = tk.split('-')[-1]
            if key == 'ml':
                book['ml'].setdefault(pair, {})[normalize_team(re.sub(r'[^A-Z]', '', suffix))] = (yb, ya, nb, na)
            elif key == 'spread':
                tm_m = re.match(r'^([A-Z]+)', suffix)
                if pd.notna(strike_f) and tm_m:
                    book['spread'].setdefault(pair, []).append({'team': normalize_team(tm_m.group(1)), 'strike': strike_f, 'yb': yb, 'ya': ya, 'nb': nb, 'na': na})
            elif key == 'total' and pd.notna(strike_f):
                book['total'].setdefault(pair, []).append({'strike': strike_f, 'yb': yb, 'ya': ya, 'nb': nb, 'na': na})
    print(f"Kalshi ({date_code}): {len(book['ml'])} ML | {len(book['spread'])} SP | {len(book['total'])} TOT")
    return book

def build_polymarket_book_map(today_str: str) -> dict:
    """Fetches live open full-game NBA markets from Polymarket Gamma public API."""
    book = {'ml': {}, 'spread': {}, 'total': {}}
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    try:
        r = session.get(POLY_API, params={'tag_slug': 'nba', 'active': 'true', 'closed': 'false', 'limit': 100}, timeout=8)
        if r.status_code != 200:
            return book
        events = r.json()
        for ev in events:
            slug = str(ev.get('slug', '')).lower()
            title = str(ev.get('title', ''))
            # Only keep today's games by checking slug date or startDate/endDate
            if today_str not in slug and today_str not in str(ev.get('startDate', '')) and today_str not in str(ev.get('endDate', '')):
                continue
            for m in ev.get('markets', []):
                q = str(m.get('question', '') or m.get('groupItemTitle', ''))
                q_l = q.lower()
                if any(ex in q_l for ex in POLY_SUBMARKET_EXCLUDES):
                    continue
                outcomes = m.get('outcomes')
                prices = m.get('outcomePrices')
                if isinstance(outcomes, str):
                    try:
                        outcomes = json.loads(outcomes)
                    except Exception:
                        continue
                if isinstance(prices, str):
                    try:
                        prices = json.loads(prices)
                    except Exception:
                        continue
                if not outcomes or not prices or len(outcomes) != 2 or len(prices) != 2:
                    continue
                p0, p1 = safe_px(prices[0]), safe_px(prices[1])
                if pd.isna(p0) or pd.isna(p1):
                    continue

                o0_l, o1_l = str(outcomes[0]).lower(), str(outcomes[1]).lower()
                # Full-Game Total Market
                if 'o/u' in q_l or ('over' in o0_l and 'under' in o1_l) or ('under' in o0_l and 'over' in o1_l):
                    st_m = re.search(r'(\d{3}\.?\d*)', q)
                    if st_m:
                        st = float(st_m.group(1))
                        t_abbs = extract_teams_from_text(title)
                        if len(t_abbs) == 2:
                            key_p = tuple(sorted(t_abbs))
                            book['total'].setdefault(key_p, []).append({
                                'strike': st,
                                'p_over': p0 if 'over' in o0_l else p1,
                                'p_under': p1 if 'under' in o1_l else p0
                            })
                # Full-Game Moneyline Market
                elif 'spread' not in q_l and 'more markets' not in q_l:
                    t0, t1 = match_team_name(outcomes[0]), match_team_name(outcomes[1])
                    if t0 and t1 and t0 != t1:
                        key_p = tuple(sorted([t0, t1]))
                        book['ml'][key_p] = {t0: p0, t1: p1}
        print(f"Polymarket ({today_str}): {len(book['ml'])} ML | {len(book['total'])} TOT")
    except Exception as e:
        print(f"Polymarket sync notice: {e}")
    return book

def eval_kalshi_pair(model_p: float, yb: float, ya: float, nb: float, na: float, label_yes: str, label_no: str, min_post_p: float = 0.0, use_bayes: bool = False) -> dict:
    best = {'action': 'PASS', 'side': '', 'ask_c': np.nan, 'bid_c': np.nan, 'fee_c': np.nan, 'net_ev_c': -99.0, 'limit_c': np.nan}
    for side_lbl, p_raw, bid, ask in [(label_yes, model_p, yb, ya), (label_no, 1.0 - model_p, nb, na)]:
        # Guard against illiquid extreme penny contracts (<18c or >85c)
        if pd.isna(ask) or ask < 0.18 or ask > 0.85:
            continue
        has_real_bid = pd.notna(bid) and bid >= 0.15
        bid_eff = bid if has_real_bid else 0.01
        spread = max(0.0, ask - bid_eff)
        mid = (ask + bid_eff) / 2.0 if has_real_bid else ask
        p = (0.55 * p_raw + 0.45 * mid) if use_bayes else p_raw
        if p < min_post_p:
            continue
        taker_fee = KALSHI_TAKER_RATE * ask * (1.0 - ask)
        taker_ev = p - ask - taker_fee

        limit_px = np.nan
        maker_ev = -99.0
        if has_real_bid and spread <= 0.12:
            limit_px = round(bid_eff + 0.01, 2) if spread >= 0.02 else round(bid_eff, 2)
            if spread >= 0.02:
                limit_px = min(limit_px, round(ask - 0.01, 2))
            maker_ev = p - limit_px

        if has_real_bid and taker_ev >= 0.035 and spread <= 0.03:
            action, ev_use = 'BUY', taker_ev
        elif pd.notna(limit_px) and maker_ev >= 0.030:
            action, ev_use = 'LIMIT', maker_ev
        else:
            action = 'PASS'
            ev_use = max(taker_ev, maker_ev) if pd.notna(limit_px) else taker_ev

        if ev_use > (best['net_ev_c'] / 100.0):
            best = {
                'action': action, 'side': side_lbl,
                'ask_c': round(ask * 100, 1),
                'bid_c': round(bid_eff * 100, 1) if has_real_bid else np.nan,
                'fee_c': round(taker_fee * 100, 2),
                'net_ev_c': round(ev_use * 100, 1),
                'limit_c': round(limit_px * 100, 1) if pd.notna(limit_px) else np.nan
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
                h_obj, a_obj = p.get('homeTeamOdds') or {}, p.get('awayTeamOdds') or {}
                ml_obj, sp_obj, tot_obj = p.get('moneyline') or {}, p.get('pointSpread') or {}, p.get('total') or {}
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
            needs_pc = []
            for ev in events:
                comps = ev.get('competitions', [])
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get('competitors', [])
                home_c = next((c for c in competitors if c.get('homeAway') == 'home'), None)
                away_c = next((c for c in competitors if c.get('homeAway') == 'away'), None)
                if not home_c or not away_c:
                    continue
                home = normalize_team(home_c.get('team', {}).get('abbreviation'))
                away = normalize_team(away_c.get('team', {}).get('abbreviation'))
                game_state = ev.get('status', {}).get('type', {}).get('state', 'pre')
                tip_str, sort_ts = format_tip_time(ev.get('date', ''), game_state)
                odds_list = comp.get('odds', [])
                book_total, book_spread_str, book_home_spread = np.nan, "N/A", 0.0
                home_ml = away_ml = home_sp_odds = away_sp_odds = over_odds = under_odds = np.nan
                if odds_list:
                    po = odds_list[0]
                    raw_ou = po.get('overUnder')
                    if raw_ou is not None:
                        try:
                            book_total = float(raw_ou)
                        except ValueError:
                            pass
                    book_home_spread, book_spread_str = parse_book_spread(po.get('details', 'N/A'), home, away)
                    ho, ao = po.get('homeTeamOdds') or {}, po.get('awayTeamOdds') or {}
                    home_ml, away_ml = parse_valid_american_odds(ho.get('moneyLine')), parse_valid_american_odds(ao.get('moneyLine'))
                    home_sp_odds, away_sp_odds = parse_valid_american_odds(ho.get('spreadOdds')), parse_valid_american_odds(ao.get('spreadOdds'))
                    over_odds, under_odds = parse_valid_american_odds(po.get('overOdds')), parse_valid_american_odds(po.get('underOdds'))
                if home and away:
                    games.append({
                        'GAME_DATE': today_str, 'GAME_ID': str(ev.get('id')), 'HOME_TEAM': home, 'AWAY_TEAM': away,
                        'TIP_TIME': tip_str, 'GAME_STATE': game_state, 'SORT_TS': sort_ts,
                        'BOOK_TOTAL': book_total, 'BOOK_SPREAD_STR': book_spread_str, 'BOOK_HOME_SPREAD': book_home_spread,
                        'BOOK_HOME_ML': home_ml, 'BOOK_AWAY_ML': away_ml,
                        'HOME_SP_ODDS': home_sp_odds, 'AWAY_SP_ODDS': away_sp_odds, 'OVER_ODDS': over_odds, 'UNDER_ODDS': under_odds
                    })
                    if game_state == 'pre' and (pd.isna(home_ml) or pd.isna(away_ml)):
                        needs_pc.append(len(games) - 1)
            if needs_pc:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(fetch_pickcenter_odds, session, games[idx]['GAME_ID']): idx for idx in needs_pc}
                    for fut in as_completed(futs):
                        idx, pc = futs[fut], fut.result()
                        for kp, kg in [('home_ml', 'BOOK_HOME_ML'), ('away_ml', 'BOOK_AWAY_ML'), ('home_sp_odds', 'HOME_SP_ODDS'), ('away_sp_odds', 'AWAY_SP_ODDS'), ('over_odds', 'OVER_ODDS'), ('under_odds', 'UNDER_ODDS')]:
                            if pd.isna(games[idx][kg]) and pd.notna(pc.get(kp)):
                                games[idx][kg] = pc[kp]
            for g in games:
                for kj in ['HOME_SP_ODDS', 'AWAY_SP_ODDS', 'OVER_ODDS', 'UNDER_ODDS']:
                    if pd.isna(g[kj]):
                        g[kj] = -110.0
            if games:
                return pd.DataFrame(games)
    except Exception as e:
        print(f"Notice: ESPN schedule fetch: {e}")
    return pd.DataFrame(games)

def add_within_season_league_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Matches features.py strictly pre-date, game-weighted within-season LEAGUE_EFF."""
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(ortg_sum=('ORtg', 'sum'), ortg_cnt=('ORtg', 'count'))
        .sort_values(['SEASON', 'GAME_DATE'])
        .reset_index(drop=True)
    )
    daily['cum_ortg_sum'] = daily.groupby('SEASON')['ortg_sum'].cumsum()
    daily['cum_ortg_cnt'] = daily.groupby('SEASON')['ortg_cnt'].cumsum()
    daily['prev_ortg_sum'] = daily.groupby('SEASON')['cum_ortg_sum'].shift(1).fillna(0.0)
    daily['prev_ortg_cnt'] = daily.groupby('SEASON')['cum_ortg_cnt'].shift(1).fillna(0.0)
    daily['LEAGUE_EFF'] = (PRIOR_WEIGHT * PRIOR_EFF + daily['prev_ortg_sum']) / (PRIOR_WEIGHT + daily['prev_ortg_cnt'])
    return pd.merge(df, daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF']], on=['SEASON', 'GAME_DATE'], how='left')

def prepare_sos_team_ratings(history_df: pd.DataFrame, today_str: str) -> tuple[dict, float, float]:
    today = pd.to_datetime(today_str)
    df = history_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df[df['GAME_DATE'] < today].sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    # Current-season baselines for today's slate with 30-game empirical Bayes prior
    curr_26 = df[df['SEASON'] == '2026-27']
    base_slice = curr_26 if not curr_26.empty else df
    league_eff = (PRIOR_WEIGHT * PRIOR_EFF + base_slice['ORtg'].sum()) / (PRIOR_WEIGHT + base_slice['ORtg'].count())
    league_pace = (PRIOR_WEIGHT * PRIOR_PACE + base_slice['PACE'].sum()) / (PRIOR_WEIGHT + base_slice['PACE'].count())

    df = add_within_season_league_baselines(df)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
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
        last_10, last_5 = sample.head(10), sample.head(5)
        days_rest = min(max((today - grp.iloc[0]['GAME_DATE']).days - 1, 0), 7)
        days_ago = (today - grp['GAME_DATE']).dt.days
        games_7d = float(((days_ago >= 1) & (days_ago <= 7)).sum())

        team_ratings[team_abb] = {
            'ADJ_ORtg_REC': 0.25 * sample['ADJ_ORtg'].mean() + 0.45 * last_10['ADJ_ORtg'].mean() + 0.30 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_REC': 0.25 * sample['ADJ_DRtg'].mean() + 0.45 * last_10['ADJ_DRtg'].mean() + 0.30 * last_5['ADJ_DRtg'].mean(),
            'eFG_pct_REC': 0.25 * sample['eFG_pct'].mean() + 0.45 * last_10['eFG_pct'].mean() + 0.30 * last_5['eFG_pct'].mean(),
            'PACE_REC': 0.25 * sample['PACE'].mean() + 0.45 * last_10['PACE'].mean() + 0.30 * last_5['PACE'].mean(),
            'IS_B2B': 1 if days_rest == 0 else 0, 'DAYS_REST': days_rest, 'GAMES_7D': games_7d,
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
    total_deduction, display_notes, fresh_idx = 0.0, [], 0
    for _, row in team_inj.iterrows():
        impact = float(row['POINT_IMPACT'])
        if impact > 0.0:
            total_deduction += impact * (weights[fresh_idx] if fresh_idx < len(weights) else 0.30)
            fresh_idx += 1
            if impact >= 0.8:
                display_notes.append(f"{format_player_short_name(row['PLAYER_NAME'])} (-{impact:.1f})")
    return min(round(total_deduction, 1), 8.5), ", ".join(display_notes)

def generate_projections():
    print("Starting Projections Engine (Kalshi + Polymarket Dual Live Sync)...")
    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    todays_games = get_todays_games(today_str)
    if todays_games.empty:
        return

    kalshi_book = build_kalshi_book_map(today_str)
    poly_book = build_polymarket_book_map(today_str)

    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        return
    team_ratings, league_eff, league_pace = prepare_sos_team_ratings(pd.read_csv(data_path), today_str)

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
    if prob_path.exists():
        with open(prob_path, 'rb') as f:
            prob_calibrator = pickle.load(f)
    else:
        prob_calibrator = None

    spread_cols = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF', 'SPREAD_INTERACTION_RAW'
    ]
    total_cols = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]

    final_rows, pre_game_batch = [], []
    for _, game in todays_games.iterrows():
        home_abb, away_abb = game['HOME_TEAM'], game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        if game['GAME_STATE'] in ['in', 'post'] and matchup_str in locked_rows:
            frozen = locked_rows[matchup_str].copy()
            frozen['TIP_TIME'], frozen['GAME_STATE'], frozen['SORT_TS'] = game['TIP_TIME'], game['GAME_STATE'], game['SORT_TS']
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
        h_eff_sp = league_eff + (h['ADJ_ORtg_REC'] - league_eff) + (a['ADJ_DRtg_REC'] - league_eff)
        a_eff_sp = league_eff + (a['ADJ_ORtg_REC'] - league_eff) + (h['ADJ_DRtg_REC'] - league_eff)
        h_raw = (exp_pace_sp / 100.0) * h_eff_sp
        a_raw = (exp_pace_sp / 100.0) * a_eff_sp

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
            'EFG_DIFF': h['eFG_pct_REC'] - a['eFG_pct_REC'], 'REST_DIFF': h['DAYS_REST'] - a['DAYS_REST'],
            'B2B_DIFF': h['IS_B2B'] - a['IS_B2B'], 'FATIGUE_DIFF': h['GAMES_7D'] - a['GAMES_7D'],
            'SPREAD_INTERACTION_RAW': h_raw - a_raw, 'EXP_PACE_TOT': exp_pace_tot,
            'TOT_EFF_PACE_PROJ': round((exp_pace_tot / 100.0) * (h_eff_tot + a_eff_tot), 1),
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
            home_abb, away_abb = row['HOME_TEAM'], row['AWAY_TEAM']
            home_ded, home_notes = calculate_injury_impact(home_abb, injuries_df)
            away_ded, away_notes = calculate_injury_impact(away_abb, injuries_df)

            adj_spread = raw_spreads[i] - (1.25 * home_ded) + (1.25 * away_ded)
            b_sp = row['BOOK_HOME_SPREAD']
            if pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']:
                raw_edge = adj_spread - b_sp
                final_spread = b_sp + np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0)) if abs(raw_edge) > 9.0 else adj_spread
            else:
                final_spread = adj_spread

            proj_tot = raw_totals[i] - 0.55 * (home_ded + away_ded)
            sym_home, sym_away = round((proj_tot + final_spread) / 2.0, 1), round((proj_tot - final_spread) / 2.0, 1)
            final_sp, final_tot = round(sym_home - sym_away, 1), round(sym_home + sym_away, 1)

            b_tot = row['BOOK_TOTAL']
            tot_edge = round(final_tot - float(b_tot), 1) if pd.notna(b_tot) else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if (pd.notna(b_sp) and row['BOOK_SPREAD_STR'] not in ['N/A', 'nan']) else np.nan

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

            h_ml, a_ml = row.get('BOOK_HOME_ML'), row.get('BOOK_AWAY_ML')
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp, a_imp = american_to_implied_prob(h_ml), american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_post = 0.55 * h_prob + 0.45 * ((h_imp / imp_sum) * 100.0)
                a_post = 0.55 * a_prob + 0.45 * ((a_imp / imp_sum) * 100.0)
                h_ev, a_ev = h_post - h_imp, a_post - a_imp
                ml_str = f"{away_abb} {a_ml:+.0f} / {home_abb} {h_ml:+.0f}"
                if h_ev >= 2.5 and h_post >= 50.0:
                    ml_pick, ml_edge = f"{home_abb} ({h_ml:+.0f})", round(h_ev, 1)
                elif a_ev >= 2.5 and a_post >= 50.0:
                    ml_pick, ml_edge = f"{away_abb} ({a_ml:+.0f})", round(a_ev, 1)
                else:
                    ml_pick, ml_edge = "Pass", round(max(h_ev, a_ev), 1)
            else:
                ml_str, ml_pick, ml_edge = "N/A", "N/A", np.nan

            # --- KALSHI LIVE SYNC ---
            pair = (away_abb, home_abb)
            k_sp_str = k_tot_str = k_ml_str = "—"
            k_sp_act = k_tot_act = k_ml_act = "PASS"
            k_sp_ev = k_tot_ev = k_ml_ev = np.nan
            k_matched = 0

            sp_mkts = kalshi_book['spread'].get(pair, [])
            if sp_mkts:
                fav_team = home_abb if (pd.notna(b_sp) and float(b_sp) > 0) else (away_abb if (pd.notna(b_sp) and float(b_sp) < 0) else None)
                fav_mkts = [x for x in sp_mkts if x['team'] == fav_team] if fav_team else sp_mkts
                if not fav_mkts:
                    fav_mkts = sp_mkts
                target_s = abs(float(b_sp)) if pd.notna(b_sp) and b_sp != 0 else 4.5
                best_m = min(fav_mkts, key=lambda x: abs(x['strike'] - target_s))
                tm, st = best_m['team'], best_m['strike']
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

            # --- POLYMARKET LIVE SYNC ---
            p_key = tuple(sorted([away_abb, home_abb]))
            pm_ml_str = "—"
            pm_ml = poly_book['ml'].get(p_key, {})
            if away_abb in pm_ml and home_abb in pm_ml:
                pm_a, pm_h = pm_ml[away_abb], pm_ml[home_abb]
                pm_ml_str = f"{away_abb} {round(pm_a*100)}¢ / {home_abb} {round(pm_h*100)}¢"

            pm_tot_str = "—"
            pm_tots = poly_book['total'].get(p_key, [])
            if pm_tots:
                target_t = float(b_tot) if pd.notna(b_tot) else float(final_tot)
                bt_pm = min(pm_tots, key=lambda x: abs(x['strike'] - target_t))
                pm_tot_str = f"O/U {bt_pm['strike']:.1f}: {round(bt_pm['p_over']*100)}¢/{round(bt_pm['p_under']*100)}¢"

            summary_parts = []
            if away_notes:
                summary_parts.append(f"{away_abb}: {away_notes}")
            if home_notes:
                summary_parts.append(f"{home_abb}: {home_notes}")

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
                'POLY_ML_STR': pm_ml_str, 'POLY_TOT_STR': pm_tot_str,
                'INJURY_NOTES': " ; ".join(summary_parts) if summary_parts else "No Fresh Lineup Impacts"
            })

    if not final_rows:
        return
    output = pd.DataFrame(final_rows)
    output.to_csv(out_path, index=False)
    print(f"Saved {len(output)} games (Kalshi: {int((output['KALSHI_MATCHED']>0).sum())} | Poly ML: {int((output['POLY_ML_STR']!='—').sum())}).")

if __name__ == "__main__":
    generate_projections()
```

---

## FILE: `forward_log.py`

```python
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
                status_type = ev.get('status', {}).get('type', {})
                status_desc = str(status_type.get('description', '')).lower()
                if status_desc.startswith('final'):
                    comps = ev.get('competitions', [])
                    if not comps:
                        continue
                    comp = comps[0]
                    competitors = comp.get('competitors', [])
                    home_raw = next((c for c in competitors if c.get('homeAway') == 'home'), None)
                    away_raw = next((c for c in competitors if c.get('homeAway') == 'away'), None)
                    if not home_raw or not away_raw:
                        continue

                    home_abb = normalize_team(home_raw.get('team', {}).get('abbreviation'))
                    away_abb = normalize_team(away_raw.get('team', {}).get('abbreviation'))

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

    ats_result = 'N/A'
    spread_tier = 'PASS'
    ats_units = np.nan
    if pd.notna(row.get('BOOK_HOME_SPREAD')) and pd.notna(row.get('SPREAD_EDGE')):
        sp_edge = float(row['SPREAD_EDGE'])
        abs_edge = abs(sp_edge)
        cover_margin = act_margin - book_home_spread

        # Aligned with 251-game truth: 4.5+ is our true High-Conviction tier!
        if abs_edge >= 4.5:
            spread_tier = 'HIGH_CONVICTION'
        elif abs_edge >= 2.0:
            spread_tier = 'MODERATE'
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
    version_tag = 'v3.5' if game_date_str >= '2026-12-19' else ('v2.5' if game_date_str >= V25_START_DATE else 'v1.0_legacy')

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
```

---

## FILE: `signals.py`

```python
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")
NBA_SPREAD_SD = 12.5

BUNDLE_FILES = [
    "config.py",
    ".github/workflows/nba_pipeline.yml",
    "dataset.py",
    "features.py",
    "model.py",
    "injuries.py",
    "project.py",
    "forward_log.py",
    "signals.py"
]

def generate_code_bundle():
    """Automatically bundles all production files into CODE_BUNDLE.md for 1-tap mobile chat transfers."""
    bundle_path = config.BASE_DIR / "CODE_BUNDLE.md"
    now_str = datetime.now(TIMEZONE_CT).strftime('%Y-%m-%d %I:%M %p CT')
    
    parts = [
        f"# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE\n",
        f"**Repository:** `KB-39/nba-ml-pipeline` | **Auto-Generated:** {now_str}\n\n",
        "This file bundles all active production code for line-by-line audits and chat migrations. Copy raw contents in 1 tap!\n\n",
        "---\n\n"
    ]
    
    for rel_name in BUNDLE_FILES:
        file_path = config.BASE_DIR / rel_name
        if file_path.exists():
            content = file_path.read_text(encoding='utf-8')
            ext = file_path.suffix.lstrip('.')
            lang = "yaml" if ext in ['yml', 'yaml'] else ("python" if ext == 'py' else "")
            parts.append(f"## FILE: `{rel_name}`\n\n```{lang}\n{content.strip()}\n```\n\n---\n\n")
            
    bundle_path.write_text("".join(parts), encoding='utf-8')
    print(f"Codebase Bundle successfully generated at {bundle_path}")

def extract_teams(row: pd.Series) -> tuple[str, str]:
    matchup_str = str(row.get('MATCHUP', ''))
    if ' @ ' in matchup_str:
        parts = matchup_str.split(' @ ')
        return parts[0].strip(), parts[1].strip()
    return str(row.get('AWAY_TEAM', 'AWAY')), str(row.get('HOME_TEAM', 'HOME'))

def format_odds_num(val) -> str:
    if pd.isna(val) or val == 0:
        return "-110"
    return f"{float(val):+.0f}"

def format_kalshi_line(act: str, txt: str) -> str:
    act, txt = str(act), str(txt)
    if act == 'BUY' and txt not in ['—', 'nan', 'None', '']:
        return f"<br>↳ 🟢 *Kalshi: {txt}*"
    if act == 'LIMIT' and txt not in ['—', 'nan', 'None', '']:
        return f"<br>↳ 🟡 *Kalshi: {txt}*"
    return ""

def derive_actionable_signals(row: pd.Series) -> dict:
    away_team, home_team = extract_teams(row)
    
    proj_spread = float(row.get('PROJ_SPREAD', 0.0))
    home_prob = float(row.get('HOME_WIN_PROB', 50.0))
    away_prob = float(row.get('AWAY_WIN_PROB', 50.0))
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    
    h_ml = row.get('BOOK_HOME_ML')
    a_ml = row.get('BOOK_AWAY_ML')
    
    k_sp_act, k_sp_str = str(row.get('KALSHI_SP_ACT', 'PASS')), str(row.get('KALSHI_SP_STR', '—'))
    k_tot_act, k_tot_str = str(row.get('KALSHI_TOT_ACT', 'PASS')), str(row.get('KALSHI_TOT_STR', '—'))
    k_ml_act, k_ml_str = str(row.get('KALSHI_ML_ACT', 'PASS')), str(row.get('KALSHI_ML_STR', '—'))
    pace_confirm = str(row.get('PACE_CONFIRM', 'N/A'))
    
    # 1. Model Winner + Real Book Moneyline
    ml_pick_raw = str(row.get('ML_VALUE_PICK', 'Pass'))
    ml_edge = row.get('ML_EDGE')
    
    if ml_pick_raw not in ['Pass', 'N/A', 'nan'] and pd.notna(ml_edge) and float(ml_edge) >= 2.5:
        icon = "🐶 " if ("+" in ml_pick_raw) else "👑 "
        badge = " ⭐" if float(ml_edge) >= 5.0 else ""
        winner_col = f"{icon}**{ml_pick_raw}** • `+{float(ml_edge):.1f}% EV`{badge}"
    else:
        if proj_spread > 0:
            ml_txt = f" ({h_ml:+.0f})" if pd.notna(h_ml) and abs(float(h_ml)) >= 100 else ""
            icon = "👑 " if home_prob >= 62.0 else ""
            winner_col = f"{icon}{home_team}{ml_txt} • {home_prob:.0f}%"
        elif proj_spread < 0:
            ml_txt = f" ({a_ml:+.0f})" if pd.notna(a_ml) and abs(float(a_ml)) >= 100 else ""
            icon = "👑 " if away_prob >= 62.0 else ""
            winner_col = f"{icon}{away_team}{ml_txt} • {away_prob:.0f}%"
        else:
            winner_col = "PK"
            
    k_ml_tag = format_kalshi_line(k_ml_act, k_ml_str)
    if k_ml_tag:
        winner_col += k_ml_tag
        
    pm_ml = str(row.get('POLY_ML_STR', '—'))
    if pm_ml not in ['—', 'nan', 'None', '']:
        winner_col += f"<br>↳ *Poly: {pm_ml}*"
        
    # 2. Spread Value Pick
    spread_pick, abs_sp_edge = "—", 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        home_line, away_line = -book_home_spread, book_home_spread
        
        if abs_sp_edge >= 7.0: badge = " 💎"
        elif abs_sp_edge >= 4.5: badge = " ⭐"
        elif abs_sp_edge >= 2.0: badge = " 🟡"
        else: badge = ""
        
        h_odds_str = format_odds_num(row.get('HOME_SP_ODDS'))
        a_odds_str = format_odds_num(row.get('AWAY_SP_ODDS'))
        
        if sp_edge >= 2.0:
            line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
            icon = "🛡️ " if home_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{home_team} {line_str}** ({h_odds_str}) • `+{sp_edge:.1f}`{badge}"
        elif sp_edge <= -2.0:
            line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
            icon = "🛡️ " if away_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{away_team} {line_str}** ({a_odds_str}) • `+{abs_sp_edge:.1f}`{badge}"
            
        k_sp_tag = format_kalshi_line(k_sp_act, k_sp_str)
        if k_sp_tag:
            spread_pick += k_sp_tag
            
    # 3. Total Value Pick
    tot_pick, abs_tot_edge = "—", 0.0
    is_shootout_warn = (pace_confirm == 'SHOOTOUT_WARN')
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        abs_tot_edge = abs(edge)
        
        if is_shootout_warn: badge = " ⚠️Shootout"
        elif abs_tot_edge >= 8.0: badge = " 💎"
        elif abs_tot_edge >= 4.5: badge = " 🔥"
        elif abs_tot_edge >= 2.5: badge = " 🟡"
        else: badge = ""
        
        o_odds_str = format_odds_num(row.get('OVER_ODDS'))
        u_odds_str = format_odds_num(row.get('UNDER_ODDS'))
        
        if edge >= 2.5:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** ({o_odds_str}) • `+{edge:.1f}`{badge}"
        elif edge <= -2.5:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({u_odds_str}) • `{edge:.1f}`{badge}"
            
        k_tot_tag = format_kalshi_line(k_tot_act, k_tot_str)
        if k_tot_tag and not is_shootout_warn:
            tot_pick += k_tot_tag
            
    return {
        'winner_col': winner_col,
        'spread_pick': spread_pick,
        'tot_pick': tot_pick,
        'abs_sp_edge': abs_sp_edge,
        'abs_tot_edge': abs_tot_edge,
        'max_edge': max(abs_sp_edge, abs_tot_edge)
    }

def format_graded_result(row: pd.Series) -> tuple[str, str, str, str]:
    away_team, home_team = extract_teams(row)
    score_str = f"{away_team} {int(row['ACTUAL_AWAY_PTS'])} – {home_team} {int(row['ACTUAL_HOME_PTS'])}"
    
    ats_res = str(row.get('ATS_RESULT', 'N/A'))
    ats_icon = "✅" if ats_res == 'WIN' else ("❌" if ats_res == 'LOSS' else ("➖" if ats_res == 'PUSH' else "⚪"))
    if ats_res in ['WIN', 'LOSS', 'PUSH'] and pd.notna(row.get('SPREAD_EDGE')):
        book_home = float(row.get('BOOK_HOME_SPREAD', 0.0))
        sp_edge = float(row['SPREAD_EDGE'])
        line_str = "PK" if -book_home == 0 else (f"{-book_home:+.1f}" if sp_edge > 0 else f"{book_home:+.1f}")
        team_str = home_team if sp_edge > 0 else away_team
        sp_label = f"{ats_icon} {team_str} {line_str}"
    else:
        sp_label = "—"
        
    ou_res = str(row.get('OU_RESULT', 'N/A'))
    ou_icon = "✅" if ou_res == 'WIN' else ("❌" if ou_res == 'LOSS' else ("➖" if ou_res == 'PUSH' else "⚪"))
    if ou_res in ['WIN', 'LOSS', 'PUSH'] and pd.notna(row.get('TOTAL_EDGE')):
        b_tot = float(row['BOOK_TOTAL'])
        direction = "OVER" if float(row['TOTAL_EDGE']) > 0 else "UNDER"
        ou_label = f"{ou_icon} {direction} {b_tot:.1f}"
    else:
        ou_label = "—"
        
    su_res = str(row.get('SU_RESULT', 'N/A'))
    su_icon = "✅" if su_res == 'WIN' else ("❌" if su_res == 'LOSS' else "➖")
    picked_team = home_team if row['PROJ_SPREAD'] > 0 else away_team
    su_label = f"{su_icon} {picked_team}"
    
    return score_str, sp_label, ou_label, su_label

def calc_stats_block(df_sub: pd.DataFrame, res_col: str, units_col: str = None):
    if df_sub.empty: return "0W – 0L (0P)", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w, l, p = len(valid[valid[res_col]=='WIN']), len(valid[valid[res_col]=='LOSS']), len(valid[valid[res_col]=='PUSH'])
    tot = w + l
    if tot == 0 and p == 0: return "0W – 0L (0P)", "0.0%", "+0.00u", "0.0%"
    default_u = np.where(valid[res_col]=='WIN', 1.00, np.where(valid[res_col]=='LOSS', -1.10, 0.00))
    units = valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum() if (units_col and units_col in valid.columns) else default_u.sum()
    risked = tot * 1.10
    roi = (units / risked * 100) if risked > 0 else 0.0
    if abs(units) < 0.005: units = 0.0
    if abs(roi) < 0.05: roi = 0.0
    return f"{w}W – {l}L ({p}P)", f"{(w/tot*100) if tot > 0 else 0.0:.1f}%", f"{'+' if units>=0 else ''}{units:.2f}u", f"{'+' if roi>=0 else ''}{roi:.1f}%"

def generate_signals_report():
    generate_code_bundle()
    
    print("Generating Clean Modern NBA Dashboard...")
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    report_path = config.REPORTS_DIR / "nba_signals.md"
    readme_path = config.BASE_DIR / "README.md"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    now_et = datetime.now(TIMEZONE_ET)
    now_ct = datetime.now(TIMEZONE_CT)
    
    today_str = now_et.strftime('%A, %B %d, %Y')
    today_iso = now_et.strftime('%Y-%m-%d')
    core_sync_ct = now_ct.strftime('%I:%M %p').lstrip('0') + ' CT'
    
    if not todays_path.exists(): return
    todays_df = pd.read_csv(todays_path)
    if todays_df.empty: return
    hist_df = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()] if (not hist_df.empty and 'ACTUAL_TOTAL' in hist_df.columns) else pd.DataFrame()
    
    processed_rows = []
    for _, row in todays_df.iterrows():
        sig = derive_actionable_signals(row)
        is_final = 1 if str(row.get('GAME_STATE', 'pre')) == 'post' else 0
        tip_str = str(row.get('TIP_TIME', ''))
        tip_display = f" *({tip_str})*" if tip_str and tip_str != 'nan' else ""
        
        processed_rows.append({
            'row': row,
            'matchup_display': f"**{row['MATCHUP']}**{tip_display}",
            'sig': sig,
            'max_edge': sig['max_edge'],
            'is_final': is_final
        })
        
    processed_rows.sort(key=lambda x: (x['is_final'], -x['max_edge']))
    
    md = []
    md.append(f"# 🏀 NBA Predictive Analytics Dashboard\n")
    md.append(f"🟢 **LIVE** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **Slate:** {len(processed_rows)} Games\n\n")
    md.append("*Empirical Ridge Regression • 60% Season Baseline Anchor • Opponent Strength-of-Schedule (SOS) • Real-Time Line Auditing*\n\n")
    md.append("---\n\n")
    
    if not graded.empty:
        all_sp_rec, all_sp_pct, all_sp_u, all_sp_roi = calc_stats_block(graded, 'ATS_RESULT', 'ATS_UNITS')
        sw_df = graded[graded['SPREAD_EDGE'].abs().between(2.0, 5.9)] if 'SPREAD_EDGE' in graded else pd.DataFrame()
        sw_rec, sw_pct, sw_u, sw_roi = calc_stats_block(sw_df, 'ATS_RESULT', 'ATS_UNITS')
        v25_totals = graded[graded['GAME_DATE'] >= '2026-11-30']
        v25_ou_rec, v25_ou_pct, v25_ou_u, v25_ou_roi = calc_stats_block(v25_totals, 'OU_RESULT', 'OU_UNITS')
        
        md.append("### 📈 Live Model Performance & P&L\n\n")
        md.append("| Model Segment | Record | Win % | Net Profit | ROI |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: |\n")
        md.append(f"| ⭐ **Sweet Spot Spreads (2.0–5.9)** | **{sw_rec}** | **{sw_pct}** | **{sw_u}** | **{sw_roi}** |\n")
        md.append(f"| 🛡️ **All Spreads ATS (Unbroken)** | **{all_sp_rec}** | **{all_sp_pct}** | **{all_sp_u}** | **{all_sp_roi}** |\n")
        md.append(f"| 🔺 **Dedicated Totals (Since Nov 30)** | **{v25_ou_rec}** | **{v25_ou_pct}** | **{v25_ou_u}** | **{v25_ou_roi}** |\n\n")
        md.append(f"*(Audited: {len(graded)} games &nbsp;•&nbsp; Spread Error: {graded['SPREAD_MAE'].mean():.2f} pts &nbsp;•&nbsp; Total Error: {graded['TOTAL_MAE'].mean():.2f} pts)*\n\n")
        md.append("---\n\n")
        
    md.append("### 🎯 Today's Action Board\n\n")
    md.append("| Matchup (CT) | Spread Value Play | Total Value Play | Model Winner |\n")
    md.append("| :--- | :--- | :--- | :---: |\n")
    for item in processed_rows:
        sig = item['sig']
        md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
    md.append("\n")
    md.append("> **Key:** ⭐ Sweet Spot (High Win Rate) &nbsp;•&nbsp; 💎 Diamond (7.0+) &nbsp;•&nbsp; 🔥 Strong Edge (4.5–6.9) &nbsp;•&nbsp; 🛡️ Taking Pts &nbsp;•&nbsp; ⚔️ Laying Pts &nbsp;•&nbsp; 🔺 Over &nbsp;•&nbsp; 🔻 Under &nbsp;•&nbsp; `—` Pass\n\n---\n\n")
    
    if hist_path.exists() and not graded.empty:
        past_graded = graded[graded['GAME_DATE'] < today_iso]
        if not past_graded.empty:
            last_date = past_graded['GAME_DATE'].max()
            last_slate = past_graded[past_graded['GAME_DATE'] == last_date]
            
            md.append(f"### 📅 Previous Slate Results ({last_date})\n\n")
            md.append("| Matchup | Final Score | Spread | Total | Winner |\n")
            md.append("| :--- | :---: | :---: | :---: | :---: |\n")
            for _, gr in last_slate.iterrows():
                sc_str, sp_lbl, ou_lbl, su_lbl = format_graded_result(gr)
                md.append(f"| **{gr['MATCHUP']}** | {sc_str} | {sp_lbl} | {ou_lbl} | {su_lbl} |\n")
            md.append("\n---\n\n")
            
    md.append("<details>\n<summary><b>🚨 Active Line-Moving Injuries (Fresh Scratches Only)</b></summary>\n\n")
    md.append("| Matchup | Active Sidelined Impact |\n")
    md.append("| :--- | :--- |\n")
    for item in processed_rows:
        notes = str(item['row'].get('INJURY_NOTES', 'No Fresh Lineup Impacts'))
        if notes in ['nan', 'None', '', 'Full Strength']: notes = 'No Fresh Lineup Impacts'
        md.append(f"| **{item['row']['MATCHUP']}** | {notes} |\n")
    md.append("\n</details>\n\n")
    
    md.append("<details>\n<summary><b>🔬 Full Math, Projections & Real Book Odds</b></summary>\n\n")
    md.append("| Matchup | Proj Score | Model Total | Book Total | Total Edge | Model Spread | Book Spread | Book ML (A/H) | Home Win % |\n")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for item in processed_rows:
        row = item['row']
        matchup = row['MATCHUP']
        score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
        model_total = f"{row['PROJ_TOTAL']:.1f}"
        book_tot = f"{row['BOOK_TOTAL']:.1f}" if pd.notna(row.get('BOOK_TOTAL')) else "N/A"
        edge_val = row.get('TOTAL_EDGE', 0.0)
        tot_edge = f"Over +{edge_val:.1f}" if edge_val > 0 else (f"Under {edge_val:.1f}" if edge_val < 0 else "0.0") if pd.notna(row.get('TOTAL_EDGE')) else "N/A"
        mod_spread = f"Home +{row['PROJ_SPREAD']:.1f}" if row['PROJ_SPREAD'] > 0 else (f"Away +{abs(row['PROJ_SPREAD']):.1f}" if row['PROJ_SPREAD'] < 0 else "PK")
        raw_b_spread = str(row.get('BOOK_SPREAD_STR', 'N/A'))
        book_spread = "N/A" if raw_b_spread in ['nan', 'None'] else raw_b_spread
        ml_str = str(row.get('BOOK_ML_STR', 'N/A'))
        if ml_str in ['nan', 'None']: ml_str = "N/A"
        win_prob = f"{row['HOME_WIN_PROB']:.1f}%"
        md.append(f"| **{matchup}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_spread} | {book_spread} | `{ml_str}` | {win_prob} |\n")
    md.append("\n</details>\n")
    
    content = "".join(md)
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(content)
    with open(readme_path, "w", encoding='utf-8') as f:
        f.write(content)
        
    print(f"Clean Dashboard synced to {readme_path} and {report_path}")

if __name__ == "__main__":
    generate_signals_report()
```

---

