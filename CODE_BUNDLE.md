# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE
**Repository:** `KB-39/nba-ml-pipeline` | **Auto-Generated:** 2026-12-24 08:07 AM CT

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

## FILE: `requirements.txt`

```text
pandas==2.2.0
numpy==1.26.4
nba_api==1.4.1
scikit-learn==1.4.0
scipy==1.12.0
pyarrow==15.0.0
requests==2.31.0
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
          python backtest.py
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
    print("Fetching active NBA injury reports (v4.0 GameScore Impact + Returning-Star Recovery)...")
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
    print(f"v4.0 Presence Engine: {active_deductions} OUT/D | {returning_cnt} Returning-Star Boosts | {q_watchlist} Q-stars | {ghosts} baked-in.")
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

DEFAULT_SPREAD_SD = 13.5
DEFAULT_TOTAL_SD = 18.5

MIN_TOTAL_EDGE = 4.5
MIN_SPREAD_EDGE = 2.0
SU_FLIP_LINE_CUTOFF = 4.0
MIN_ML_EV = 4.0
MIN_ML_PROB = 55.0

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_SERIES_API = "https://api.elections.kalshi.com/trade-api/v2/series"
POLY_API = "https://gamma-api.polymarket.com/events"
POLY_CLOB_BOOKS_API = "https://clob.polymarket.com/books"

KALSHI_TAKER_BASE = 0.07
KALSHI_MAKER_BASE = 0.0175
POLY_TAKER_RATE = 0.05
POLY_MAKER_RATE = 0.0

KELLY_FRACTION = 0.15
MAX_BET_UNITS = 2.0
MIN_POLY_NOTIONAL = 2.0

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

def load_empirical_sds() -> tuple[float, float]:
    stats_path = config.MODELS_DIR / "calibration_stats.json"
    if stats_path.exists():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sp_sd = float(data.get("prod_spread_sd") or data.get("eval_spread_sd") or DEFAULT_SPREAD_SD)
            tot_sd = float(data.get("prod_total_sd") or data.get("eval_total_sd") or DEFAULT_TOTAL_SD)
            return max(sp_sd, 8.0), max(tot_sd, 10.0)
        except Exception:
            pass
    return DEFAULT_SPREAD_SD, DEFAULT_TOTAL_SD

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

def american_to_decimal_profit(odds: float) -> float:
    o = float(odds) if (pd.notna(odds) and abs(float(odds)) >= 100.0) else -110.0
    return (o / 100.0) if o > 0 else (100.0 / abs(o))

def calc_sportsbook_ev_and_kelly(win_prob: float, american_odds: float) -> tuple[float, float]:
    """Returns (EV % on risk, 0.15x Fractional Kelly units capped at MAX_BET_UNITS)."""
    p = min(max(float(win_prob), 0.01), 0.99)
    b = american_to_decimal_profit(american_odds)
    ev_on_risk = p * (1.0 + b) - 1.0
    if ev_on_risk <= 0.0:
        return round(ev_on_risk * 100.0, 2), 0.0
    full_kelly = ev_on_risk / b
    units = min(MAX_BET_UNITS, round(KELLY_FRACTION * full_kelly * 100.0, 2))
    return round(ev_on_risk * 100.0, 2), units

def calc_binary_kelly_units(win_prob: float, all_in_cost: float) -> float:
    if pd.isna(all_in_cost) or all_in_cost <= 0.01 or all_in_cost >= 0.99:
        return 0.0
    p = min(max(float(win_prob), 0.01), 0.99)
    if p <= all_in_cost:
        return 0.0
    full_kelly = (p - all_in_cost) / (1.0 - all_in_cost)
    return min(MAX_BET_UNITS, round(KELLY_FRACTION * full_kelly * 100.0, 2))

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

def fetch_kalshi_series_fees(session: requests.Session, series_ticker: str) -> tuple[float, float]:
    """Queries Kalshi /series/{ticker} for exact taker and maker quadratic fee rates."""
    taker_rate = KALSHI_TAKER_BASE
    maker_rate = KALSHI_MAKER_BASE
    try:
        r = session.get(f"{KALSHI_SERIES_API}/{series_ticker}", timeout=5)
        if r.status_code == 200:
            s_obj = r.json().get('series', {}) or {}
            fee_type = str(s_obj.get('fee_type', 'quadratic_with_maker_fees')).lower()
            mult = float(s_obj.get('fee_multiplier', 1.0) or 1.0)
            if fee_type == 'flat':
                return 0.0, 0.0
            taker_rate = KALSHI_TAKER_BASE * mult
            if 'combo_maker' in fee_type:
                maker_rate = 0.035 * mult
            elif 'maker' in fee_type:
                maker_rate = KALSHI_MAKER_BASE * mult
            else:
                maker_rate = 0.0
    except Exception:
        pass
    return taker_rate, maker_rate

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
    book = {'ml': {}, 'spread': {}, 'total': {}, 'fees': {}}
    for key, series in [('ml', 'KXNBAGAME'), ('spread', 'KXNBASPREAD'), ('total', 'KXNBATOTAL')]:
        book['fees'][key] = fetch_kalshi_series_fees(session, series)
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

def parse_json_list_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []

def fetch_polymarket_clob_books(session: requests.Session, token_ids: list[str]) -> dict:
    """Batch-fetches Polymarket live CLOB order books and extracts validated top-of-book prices."""
    quotes = {}
    unique_ids = [str(t) for t in dict.fromkeys(token_ids) if t]
    for i in range(0, len(unique_ids), 80):
        chunk = unique_ids[i:i + 80]
        payload = [{'token_id': tid} for tid in chunk]
        try:
            r = session.post(POLY_CLOB_BOOKS_API, json=payload, timeout=8)
            if r.status_code != 200:
                continue
            books = r.json()
            if not isinstance(books, list):
                continue
            for ob in books:
                tid = str(ob.get('asset_id', ''))
                if not tid:
                    continue
                valid_bids = []
                for b in ob.get('bids', []) or []:
                    px = safe_px(b.get('price'))
                    sz = float(b.get('size', 0) or 0)
                    if pd.notna(px) and px > 0 and sz > 0 and (px * sz) >= MIN_POLY_NOTIONAL:
                        valid_bids.append(px)
                valid_asks = []
                for a in ob.get('asks', []) or []:
                    px = safe_px(a.get('price'))
                    sz = float(a.get('size', 0) or 0)
                    if pd.notna(px) and px > 0 and sz > 0 and (px * sz) >= MIN_POLY_NOTIONAL:
                        valid_asks.append(px)
                best_bid = max(valid_bids) if valid_bids else np.nan
                best_ask = min(valid_asks) if valid_asks else np.nan
                quotes[tid] = (best_bid, best_ask)
        except Exception:
            continue
    return quotes

def parse_polymarket_spread_market(q: str, group_title: str, outcomes: list, line_field) -> tuple[str, float, str, float] | None:
    if len(outcomes) != 2:
        return None
    o0, o1 = str(outcomes[0]), str(outcomes[1])
    t0, t1 = match_team_name(o0), match_team_name(o1)
    if not t0 or not t1 or t0 == t1:
        return None

    m0 = re.search(r'([+-]\d+\.?\d*)', o0)
    m1 = re.search(r'([+-]\d+\.?\d*)', o1)
    if m0 and m1:
        try:
            h0, h1 = float(m0.group(1)), float(m1.group(1))
            if abs(h0 + h1) < 0.05:
                return t0, h0, t1, h1
        except ValueError:
            pass

    for src in (group_title, q):
        src_l = str(src).lower()
        for pat, abb in SORTED_TEAM_PATTERNS:
            for tm_m in pat.finditer(src_l):
                tail = src_l[tm_m.end():tm_m.end() + 18]
                num_m = re.search(r'^\s*[:\(]?\s*([+-]\d+\.?\d*)', tail)
                if num_m:
                    try:
                        hcap = float(num_m.group(1))
                        if abb == t0:
                            return t0, hcap, t1, -hcap
                        if abb == t1:
                            return t0, -hcap, t1, hcap
                    except ValueError:
                        continue

    try:
        if line_field is not None:
            lf = float(line_field)
            if lf != 0.0:
                return t0, lf, t1, -lf
    except Exception:
        pass
    return None

def build_polymarket_book_map(today_str: str) -> dict:
    """Fetches open NBA full-game markets from Gamma + executable CLOB order books."""
    book = {'ml': {}, 'spread': {}, 'total': {}}
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    pending_markets = []
    token_ids = []

    try:
        r = session.get(POLY_API, params={'tag_slug': 'nba', 'active': 'true', 'closed': 'false', 'limit': 100}, timeout=8)
        if r.status_code != 200:
            return book
        events = r.json()
        for ev in events:
            slug = str(ev.get('slug', '')).lower()
            title = str(ev.get('title', ''))
            if today_str not in slug and today_str not in str(ev.get('startDate', '')) and today_str not in str(ev.get('endDate', '')):
                continue
            for m in ev.get('markets', []):
                if m.get('closed') is True or m.get('acceptingOrders') is False:
                    continue
                q = str(m.get('question', '') or m.get('groupItemTitle', ''))
                group_title = str(m.get('groupItemTitle', ''))
                q_l = q.lower()
                if any(ex in q_l for ex in POLY_SUBMARKET_EXCLUDES):
                    continue

                outcomes = parse_json_list_field(m.get('outcomes'))
                prices = parse_json_list_field(m.get('outcomePrices'))
                if len(outcomes) != 2 or len(prices) != 2:
                    continue
                p0, p1 = safe_px(prices[0]), safe_px(prices[1])
                if pd.isna(p0) or pd.isna(p1):
                    continue

                ver = str(m.get('version', 'v1')).lower()
                tids = parse_json_list_field(m.get('positionIds') if ver == 'v2' else m.get('clobTokenIds'))
                if len(tids) != 2:
                    tids = parse_json_list_field(m.get('clobTokenIds')) or parse_json_list_field(m.get('positionIds'))
                tid0 = str(tids[0]) if len(tids) == 2 else ''
                tid1 = str(tids[1]) if len(tids) == 2 else ''
                if tid0 and tid1:
                    token_ids.extend([tid0, tid1])

                fees_enabled = m.get('feesEnabled', True)
                taker_rate = POLY_TAKER_RATE if fees_enabled is not False else 0.0
                s_type = str(m.get('sportsMarketType', '')).lower()
                o0_l, o1_l = str(outcomes[0]).lower(), str(outcomes[1]).lower()

                if s_type == 'totals' or 'o/u' in q_l or ('over' in o0_l and 'under' in o1_l) or ('under' in o0_l and 'over' in o1_l):
                    st_m = re.search(r'(\d{3}\.?\d*)', q)
                    st_val = float(st_m.group(1)) if st_m else (float(m['line']) if m.get('line') else np.nan)
                    if pd.notna(st_val) and st_val > 140.0:
                        t_abbs = extract_teams_from_text(title)
                        if len(t_abbs) == 2:
                            key_p = tuple(sorted(t_abbs))
                            over_idx = 0 if 'over' in o0_l else 1
                            under_idx = 1 - over_idx
                            pending_markets.append({
                                'kind': 'total', 'key': key_p, 'strike': st_val,
                                'tid_a': tids[over_idx] if len(tids) == 2 else '',
                                'tid_b': tids[under_idx] if len(tids) == 2 else '',
                                'mid_a': p0 if over_idx == 0 else p1,
                                'mid_b': p1 if under_idx == 1 else p0,
                                'taker_rate': taker_rate
                            })
                elif s_type == 'spreads' or 'spread' in q_l:
                    parsed_sp = parse_polymarket_spread_market(q, group_title, outcomes, m.get('line'))
                    if parsed_sp:
                        ta, ha, tb, hb = parsed_sp
                        key_p = tuple(sorted([ta, tb]))
                        pending_markets.append({
                            'kind': 'spread', 'key': key_p,
                            'team_a': ta, 'hcap_a': ha, 'team_b': tb, 'hcap_b': hb,
                            'tid_a': tid0, 'tid_b': tid1,
                            'mid_a': p0, 'mid_b': p1,
                            'taker_rate': taker_rate
                        })
                elif (s_type == 'moneyline' or s_type == '') and 'more markets' not in q_l:
                    ta, tb = match_team_name(outcomes[0]), match_team_name(outcomes[1])
                    if ta and tb and ta != tb:
                        key_p = tuple(sorted([ta, tb]))
                        pending_markets.append({
                            'kind': 'ml', 'key': key_p,
                            'team_a': ta, 'team_b': tb,
                            'tid_a': tid0, 'tid_b': tid1,
                            'mid_a': p0, 'mid_b': p1,
                            'taker_rate': taker_rate
                        })

        clob_quotes = fetch_polymarket_clob_books(session, token_ids) if token_ids else {}

        for pm in pending_markets:
            bid_a, ask_a = clob_quotes.get(pm['tid_a'], (np.nan, np.nan))
            bid_b, ask_b = clob_quotes.get(pm['tid_b'], (np.nan, np.nan))

            if pd.isna(ask_a) and pd.notna(bid_b):
                ask_a = round(1.0 - bid_b, 4)
            if pd.isna(ask_b) and pd.notna(bid_a):
                ask_b = round(1.0 - bid_a, 4)
            if pd.isna(bid_a) and pd.notna(ask_b):
                bid_a = round(1.0 - ask_b, 4)
            if pd.isna(bid_b) and pd.notna(ask_a):
                bid_b = round(1.0 - ask_a, 4)

            if pm['kind'] == 'total':
                book['total'].setdefault(pm['key'], []).append({
                    'strike': pm['strike'],
                    'ob': bid_a, 'oa': ask_a, 'ub': bid_b, 'ua': ask_b,
                    'p_over': pm['mid_a'], 'p_under': pm['mid_b'],
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                })
            elif pm['kind'] == 'spread':
                book['spread'].setdefault(pm['key'], []).append({
                    'team_a': pm['team_a'], 'hcap_a': pm['hcap_a'],
                    'team_b': pm['team_b'], 'hcap_b': pm['hcap_b'],
                    'ab': bid_a, 'aa': ask_a, 'bb': bid_b, 'ba': ask_b,
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                })
            elif pm['kind'] == 'ml':
                book['ml'][pm['key']] = {
                    'team_a': pm['team_a'], 'team_b': pm['team_b'],
                    'ab': bid_a, 'aa': ask_a, 'bb': bid_b, 'ba': ask_b,
                    'mids': {pm['team_a']: pm['mid_a'], pm['team_b']: pm['mid_b']},
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                }

        print(f"Polymarket ({today_str}): {len(book['ml'])} ML | {len(book['spread'])} SP | {len(book['total'])} TOT (CLOB books: {len(clob_quotes)})")
    except Exception as e:
        print(f"Polymarket sync notice: {e}")
    return book

def eval_binary_book(
    model_p_yes: float,
    yb: float, ya: float, nb: float, na: float,
    label_yes: str, label_no: str,
    taker_rate: float, maker_rate: float,
    min_post_p: float = 0.0,
    use_bayes: bool = False
) -> dict:
    """Unified fee-aware evaluator for Kalshi and Polymarket binary CLOB markets."""
    best = {
        'action': 'PASS', 'side': '', 'ask_c': np.nan, 'bid_c': np.nan,
        'fee_c': np.nan, 'net_ev_c': -99.0, 'ev_pct': -99.0,
        'limit_c': np.nan, 'kelly_u': 0.0
    }
    for side_lbl, p_raw, bid, ask in [(label_yes, model_p_yes, yb, ya), (label_no, 1.0 - model_p_yes, nb, na)]:
        if pd.isna(ask) or ask < 0.18 or ask > 0.85:
            continue
        has_real_bid = pd.notna(bid) and bid >= 0.15
        bid_eff = bid if has_real_bid else 0.01
        spread = max(0.0, ask - bid_eff)
        mid = (ask + bid_eff) / 2.0 if has_real_bid else ask
        p = (0.55 * p_raw + 0.45 * mid) if use_bayes else p_raw
        if p < min_post_p:
            continue

        taker_fee = taker_rate * ask * (1.0 - ask)
        taker_cost = ask + taker_fee
        taker_ev = p - taker_cost

        limit_px = np.nan
        maker_fee = 0.0
        maker_ev = -99.0
        if has_real_bid and spread <= 0.12:
            limit_px = round(bid_eff + 0.01, 2) if spread >= 0.02 else round(bid_eff, 2)
            if spread >= 0.02:
                limit_px = min(limit_px, round(ask - 0.01, 2))
            maker_fee = maker_rate * limit_px * (1.0 - limit_px)
            maker_ev = p - limit_px - maker_fee

        if has_real_bid and taker_ev >= 0.035 and spread <= 0.03:
            action, ev_use, fee_use, cost_use = 'BUY', taker_ev, taker_fee, taker_cost
        elif pd.notna(limit_px) and maker_ev >= 0.030:
            action, ev_use, fee_use, cost_use = 'LIMIT', maker_ev, maker_fee, limit_px + maker_fee
        else:
            action = 'PASS'
            if pd.notna(limit_px) and maker_ev > taker_ev:
                ev_use, fee_use, cost_use = maker_ev, maker_fee, limit_px + maker_fee
            else:
                ev_use, fee_use, cost_use = taker_ev, taker_fee, taker_cost

        if ev_use > (best['net_ev_c'] / 100.0):
            ev_pct = (ev_use / cost_use * 100.0) if cost_use > 0 else 0.0
            kelly_u = calc_binary_kelly_units(p, cost_use) if action in ['BUY', 'LIMIT'] else 0.0
            best = {
                'action': action, 'side': side_lbl,
                'ask_c': round(ask * 100, 1),
                'bid_c': round(bid_eff * 100, 1) if has_real_bid else np.nan,
                'fee_c': round(fee_use * 100, 2),
                'net_ev_c': round(ev_use * 100, 1),
                'ev_pct': round(ev_pct, 1),
                'limit_c': round(limit_px * 100, 1) if pd.notna(limit_px) else np.nan,
                'kelly_u': kelly_u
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

def calculate_questionable_risk(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty or 'Q_RISK' not in injuries_df.columns:
        return 0.0, ""
    q_df = injuries_df[
        (injuries_df['TEAM_ABBREVIATION'] == team_abb) &
        (injuries_df['STATUS'] == 'QUESTIONABLE') &
        (injuries_df['Q_RISK'].fillna(0.0) >= 1.5)
    ].sort_values(by='Q_RISK', ascending=False)
    if q_df.empty:
        return 0.0, ""
    max_q = float(q_df.iloc[0]['Q_RISK'])
    notes = [f"{format_player_short_name(r['PLAYER_NAME'])} (Q ~{float(r['Q_RISK']):.1f})" for _, r in q_df.iterrows()]
    return round(max_q, 1), ", ".join(notes)

def calculate_returning_boost(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty or 'RETURN_BOOST' not in injuries_df.columns:
        return 0.0, ""
    ret_df = injuries_df[
        (injuries_df['TEAM_ABBREVIATION'] == team_abb) &
        (injuries_df['STATUS'] == 'RETURNING') &
        (injuries_df['RETURN_BOOST'].fillna(0.0) > 0.0)
    ].sort_values(by='RETURN_BOOST', ascending=False).reset_index(drop=True)
    if ret_df.empty:
        return 0.0, ""
    weights = [1.00, 0.70, 0.50]
    total_boost, display_notes = 0.0, []
    for idx, row in ret_df.iterrows():
        b = float(row['RETURN_BOOST'])
        total_boost += b * (weights[idx] if idx < len(weights) else 0.30)
        display_notes.append(f"🚀{format_player_short_name(row['PLAYER_NAME'])} (+{b:.1f})")
    return min(round(total_boost, 1), 5.0), ", ".join(display_notes)

def generate_projections():
    print("Starting Projections Engine (v4.0 + GameScore Injuries + Returning-Star Lag Recovery)...")
    spread_sd, total_sd = load_empirical_sds()
    print(f"Using Empirical OOF SDs -> Spread SD: {spread_sd:.2f} | Total SD: {total_sd:.2f}")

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

    k_ml_taker, k_ml_maker = kalshi_book['fees'].get('ml', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_sp_taker, k_sp_maker = kalshi_book['fees'].get('spread', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_tot_taker, k_tot_maker = kalshi_book['fees'].get('total', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))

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
            home_ret, home_ret_notes = calculate_returning_boost(home_abb, injuries_df)
            away_ret, away_ret_notes = calculate_returning_boost(away_abb, injuries_df)
            home_q_risk, home_q_notes = calculate_questionable_risk(home_abb, injuries_df)
            away_q_risk, away_q_notes = calculate_questionable_risk(away_abb, injuries_df)

            adj_spread = raw_spreads[i] - 1.25 * (home_ded - home_ret) + 1.25 * (away_ded - away_ret)
            b_sp = row['BOOK_HOME_SPREAD']
            has_book_sp = pd.notna(b_sp) and str(row['BOOK_SPREAD_STR']) not in ['N/A', 'nan', 'None']
            if has_book_sp:
                raw_edge = adj_spread - float(b_sp)
                final_spread = float(b_sp) + np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0)) if abs(raw_edge) > 9.0 else adj_spread
            else:
                final_spread = adj_spread

            proj_tot = raw_totals[i] - 0.55 * (home_ded + away_ded) + 0.55 * (home_ret + away_ret)
            sym_home, sym_away = round((proj_tot + final_spread) / 2.0, 1), round((proj_tot - final_spread) / 2.0, 1)
            final_sp, final_tot = round(sym_home - sym_away, 1), round(sym_home + sym_away, 1)

            b_tot = row['BOOK_TOTAL']
            has_book_tot = pd.notna(b_tot)
            tot_edge = round(final_tot - float(b_tot), 1) if has_book_tot else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if has_book_sp else np.nan

            fair_sp = (float(b_sp) + 0.65 * (final_sp - float(b_sp))) if has_book_sp else (final_sp * 0.65)
            fair_tot = (float(b_tot) + 0.65 * (final_tot - float(b_tot))) if has_book_tot else final_tot

            is_su_flip_big = False
            if pd.notna(sp_edge) and abs(sp_edge) >= MIN_SPREAD_EDGE and has_book_sp:
                b_sp_f = float(b_sp)
                if abs(b_sp_f) >= SU_FLIP_LINE_CUTOFF:
                    if (b_sp_f > 0 and final_sp < 0) or (b_sp_f < 0 and final_sp > 0):
                        is_su_flip_big = True

            max_q_risk = max(home_q_risk, away_q_risk)
            max_abs_edge = max(
                (abs(sp_edge) if (pd.notna(sp_edge) and not is_su_flip_big) else 0.0),
                (abs(tot_edge) if pd.notna(tot_edge) else 0.0)
            )
            q_lock = bool(max_q_risk >= 2.5 and (max_q_risk >= 3.5 or (max_abs_edge > 0 and max_q_risk >= 0.60 * max_abs_edge)))

            spread_kelly_u = 0.0
            spread_sb_ev = np.nan
            if pd.notna(sp_edge) and abs(sp_edge) >= MIN_SPREAD_EDGE and not is_su_flip_big:
                p_home_cov = float(norm.cdf((fair_sp - float(b_sp)) / spread_sd))
                if sp_edge >= MIN_SPREAD_EDGE:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(p_home_cov, row['HOME_SP_ODDS'])
                else:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_home_cov, row['AWAY_SP_ODDS'])

            tot_kelly_u = 0.0
            tot_sb_ev = np.nan
            if pd.notna(tot_edge) and abs(tot_edge) >= MIN_TOTAL_EDGE:
                p_over_bk = float(norm.cdf((fair_tot - float(b_tot)) / total_sd))
                if tot_edge >= MIN_TOTAL_EDGE:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(p_over_bk, row['OVER_ODDS'])
                else:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_over_bk, row['UNDER_ODDS'])

            raw_tot_proj = float(row['TOT_EFF_PACE_PROJ']) - 0.55 * (home_ded + away_ded) + 0.55 * (home_ret + away_ret)
            if has_book_tot and pd.notna(tot_edge):
                raw_tot_e = raw_tot_proj - float(b_tot)
                if tot_edge <= -MIN_TOTAL_EDGE and float(b_tot) >= 233.0 and raw_tot_e >= -2.5:
                    pace_confirm = "SHOOTOUT_WARN"
                    tot_kelly_u = 0.0
                elif (tot_edge >= MIN_TOTAL_EDGE and raw_tot_e >= 0.0) or (tot_edge <= -MIN_TOTAL_EDGE and raw_tot_e <= 0.0):
                    pace_confirm = "CONFIRMED"
                else:
                    pace_confirm = "MILD"
            else:
                pace_confirm = "N/A"

            if prob_calibrator is not None:
                h_prob = round(float(prob_calibrator.predict_proba(pd.DataFrame({'ML_SPREAD': [final_sp]}))[0][1]) * 100.0, 1)
            else:
                h_prob = round(norm.cdf(final_sp / spread_sd) * 100, 1)
            a_prob = round(100.0 - h_prob, 1)

            h_ml, a_ml = row.get('BOOK_HOME_ML'), row.get('BOOK_AWAY_ML')
            ml_kelly_u = 0.0
            ml_sb_ev_pct = np.nan
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp, a_imp = american_to_implied_prob(h_ml), american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_post = 0.55 * h_prob + 0.45 * ((h_imp / imp_sum) * 100.0)
                a_post = 0.55 * a_prob + 0.45 * ((a_imp / imp_sum) * 100.0)
                h_ev, a_ev = h_post - h_imp, a_post - a_imp
                ml_str = f"{away_abb} {a_ml:+.0f} / {home_abb} {h_ml:+.0f}"
                if h_ev >= MIN_ML_EV and h_post >= MIN_ML_PROB:
                    ml_pick, ml_edge = f"{home_abb} ({h_ml:+.0f})", round(h_ev, 1)
                    ml_sb_ev_pct, ml_kelly_u = calc_sportsbook_ev_and_kelly(h_post / 100.0, h_ml)
                elif a_ev >= MIN_ML_EV and a_post >= MIN_ML_PROB:
                    ml_pick, ml_edge = f"{away_abb} ({a_ml:+.0f})", round(a_ev, 1)
                    ml_sb_ev_pct, ml_kelly_u = calc_sportsbook_ev_and_kelly(a_post / 100.0, a_ml)
                else:
                    ml_pick, ml_edge = "Pass", round(max(h_ev, a_ev), 1)
            else:
                ml_str, ml_pick, ml_edge = "N/A", "N/A", np.nan

            # --- KALSHI LIVE SYNC ---
            pair = (away_abb, home_abb)
            k_sp_str = k_tot_str = k_ml_str = "—"
            k_sp_act = k_tot_act = k_ml_act = "PASS"
            k_sp_ev = k_tot_ev = k_ml_ev = np.nan
            k_sp_ev_pct = k_tot_ev_pct = k_ml_ev_pct = -99.0
            k_matched = 0

            sp_mkts = kalshi_book['spread'].get(pair, [])
            if sp_mkts:
                fav_team = home_abb if (has_book_sp and float(b_sp) > 0) else (away_abb if (has_book_sp and float(b_sp) < 0) else None)
                fav_mkts = [x for x in sp_mkts if x['team'] == fav_team] if fav_team else sp_mkts
                if not fav_mkts:
                    fav_mkts = sp_mkts
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_m = min(fav_mkts, key=lambda x: abs(x['strike'] - target_s))
                tm, st = best_m['team'], best_m['strike']
                if tm == home_abb:
                    p_yes = float(norm.cdf((fair_sp - st) / spread_sd))
                    lbl_y, lbl_n = f"{home_abb} -{st:.1f}", f"{away_abb} +{st:.1f}"
                else:
                    p_yes = float(norm.cdf((-fair_sp - st) / spread_sd))
                    lbl_y, lbl_n = f"{away_abb} -{st:.1f}", f"{home_abb} +{st:.1f}"
                ev_r = eval_binary_book(p_yes, best_m['yb'], best_m['ya'], best_m['nb'], best_m['na'], lbl_y, lbl_n, k_sp_taker, k_sp_maker)
                k_matched += 1
                k_sp_act, k_sp_ev, k_sp_ev_pct = ev_r['action'], ev_r['net_ev_c'], ev_r['ev_pct']
                if ev_r['action'] == 'BUY':
                    k_sp_str = f"BUY {ev_r['side']} @ {ev_r['ask_c']:.0f}¢ (+{ev_r['net_ev_c']:.1f}¢ • {ev_r['kelly_u']:.1f}u)"
                elif ev_r['action'] == 'LIMIT':
                    k_sp_str = f"LIMIT {ev_r['side']} @ {ev_r['limit_c']:.0f}¢ (+{ev_r['net_ev_c']:.1f}¢ • {ev_r['kelly_u']:.1f}u)"
                else:
                    k_sp_str = f"Ask {ev_r['ask_c']:.0f}¢ ({ev_r['side']})" if pd.notna(ev_r['ask_c']) else "—"

            tot_mkts = kalshi_book['total'].get(pair, [])
            if tot_mkts:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                best_t = min(tot_mkts, key=lambda x: abs(x['strike'] - target_t))
                st = best_t['strike']
                p_over = float(norm.cdf((fair_tot - st) / total_sd))
                ev_t = eval_binary_book(p_over, best_t['yb'], best_t['ya'], best_t['nb'], best_t['na'], f"O{st:.1f}", f"U{st:.1f}", k_tot_taker, k_tot_maker)
                k_matched += 1
                k_tot_act, k_tot_ev, k_tot_ev_pct = ev_t['action'], ev_t['net_ev_c'], ev_t['ev_pct']
                if ev_t['action'] == 'BUY':
                    k_tot_str = f"BUY {ev_t['side']} @ {ev_t['ask_c']:.0f}¢ (+{ev_t['net_ev_c']:.1f}¢ • {ev_t['kelly_u']:.1f}u)"
                elif ev_t['action'] == 'LIMIT':
                    k_tot_str = f"LIMIT {ev_t['side']} @ {ev_t['limit_c']:.0f}¢ (+{ev_t['net_ev_c']:.1f}¢ • {ev_t['kelly_u']:.1f}u)"
                else:
                    k_tot_str = f"Ask {ev_t['ask_c']:.0f}¢ ({ev_t['side']})" if pd.notna(ev_t['ask_c']) else "—"

            ml_mkt = kalshi_book['ml'].get(pair, {})
            if home_abb in ml_mkt:
                yb, ya, nb, na = ml_mkt[home_abb]
                ev_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, k_ml_taker, k_ml_maker, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True)
                k_matched += 1
                k_ml_act, k_ml_ev, k_ml_ev_pct = ev_ml['action'], ev_ml['net_ev_c'], ev_ml['ev_pct']
                if ev_ml['action'] == 'BUY':
                    k_ml_str = f"BUY {ev_ml['side']} @ {ev_ml['ask_c']:.0f}¢ (+{ev_ml['net_ev_c']:.1f}¢ • {ev_ml['kelly_u']:.1f}u)"
                elif ev_ml['action'] == 'LIMIT':
                    k_ml_str = f"LIMIT {ev_ml['side']} @ {ev_ml['limit_c']:.0f}¢ (+{ev_ml['net_ev_c']:.1f}¢ • {ev_ml['kelly_u']:.1f}u)"
                else:
                    h_ac = round(ya * 100) if pd.notna(ya) else 0
                    a_ac = round(na * 100) if pd.notna(na) else 0
                    k_ml_str = f"{away_abb} {a_ac}¢ / {home_abb} {h_ac}¢"

            # --- POLYMARKET CLOB LIVE SYNC ---
            p_key = tuple(sorted([away_abb, home_abb]))
            pm_ml_str = pm_sp_str = pm_tot_str = "—"
            pm_ml_act = pm_sp_act = pm_tot_act = "PASS"
            pm_ml_ev = pm_sp_ev = pm_tot_ev = np.nan
            pm_ml_ev_pct = pm_sp_ev_pct = pm_tot_ev_pct = -99.0

            pm_ml = poly_book['ml'].get(p_key)
            if pm_ml:
                if pm_ml['team_a'] == home_abb:
                    yb, ya, nb, na = pm_ml['ab'], pm_ml['aa'], pm_ml['bb'], pm_ml['ba']
                else:
                    yb, ya, nb, na = pm_ml['bb'], pm_ml['ba'], pm_ml['ab'], pm_ml['aa']
                if pm_ml['has_clob']:
                    ev_pm_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, pm_ml['taker_rate'], POLY_MAKER_RATE, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True)
                    pm_ml_act, pm_ml_ev, pm_ml_ev_pct = ev_pm_ml['action'], ev_pm_ml['net_ev_c'], ev_pm_ml['ev_pct']
                    if ev_pm_ml['action'] == 'BUY':
                        pm_ml_str = f"BUY {ev_pm_ml['side']} @ {ev_pm_ml['ask_c']:.0f}¢ (+{ev_pm_ml['net_ev_c']:.1f}¢ • {ev_pm_ml['kelly_u']:.1f}u)"
                    elif ev_pm_ml['action'] == 'LIMIT':
                        pm_ml_str = f"LIMIT {ev_pm_ml['side']} @ {ev_pm_ml['limit_c']:.0f}¢ (+{ev_pm_ml['net_ev_c']:.1f}¢ • {ev_pm_ml['kelly_u']:.1f}u)"
                    else:
                        h_ac = round(ya * 100) if pd.notna(ya) else round(pm_ml['mids'].get(home_abb, 0) * 100)
                        a_ac = round(na * 100) if pd.notna(na) else round(pm_ml['mids'].get(away_abb, 0) * 100)
                        pm_ml_str = f"{away_abb} {a_ac}¢ / {home_abb} {h_ac}¢"
                else:
                    mids = pm_ml['mids']
                    if away_abb in mids and home_abb in mids:
                        pm_ml_str = f"{away_abb} {round(mids[away_abb]*100)}¢ / {home_abb} {round(mids[home_abb]*100)}¢"

            pm_sps = [x for x in poly_book['spread'].get(p_key, []) if x['has_clob']]
            if pm_sps:
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_ps = min(pm_sps, key=lambda x: abs(abs(x['hcap_a']) - target_s))
                ta, ha = best_ps['team_a'], best_ps['hcap_a']
                tb, hb = best_ps['team_b'], best_ps['hcap_b']
                p_cov_a = float(norm.cdf(((fair_sp if ta == home_abb else -fair_sp) + ha) / spread_sd))
                lbl_a = f"{ta} {ha:+.1f}"
                lbl_b = f"{tb} {hb:+.1f}"
                ev_pm_sp = eval_binary_book(p_cov_a, best_ps['ab'], best_ps['aa'], best_ps['bb'], best_ps['ba'], lbl_a, lbl_b, best_ps['taker_rate'], POLY_MAKER_RATE)
                pm_sp_act, pm_sp_ev, pm_sp_ev_pct = ev_pm_sp['action'], ev_pm_sp['net_ev_c'], ev_pm_sp['ev_pct']
                if ev_pm_sp['action'] == 'BUY':
                    pm_sp_str = f"BUY {ev_pm_sp['side']} @ {ev_pm_sp['ask_c']:.0f}¢ (+{ev_pm_sp['net_ev_c']:.1f}¢ • {ev_pm_sp['kelly_u']:.1f}u)"
                elif ev_pm_sp['action'] == 'LIMIT':
                    pm_sp_str = f"LIMIT {ev_pm_sp['side']} @ {ev_pm_sp['limit_c']:.0f}¢ (+{ev_pm_sp['net_ev_c']:.1f}¢ • {ev_pm_sp['kelly_u']:.1f}u)"
                else:
                    pm_sp_str = f"Ask {ev_pm_sp['ask_c']:.0f}¢ ({ev_pm_sp['side']})" if pd.notna(ev_pm_sp['ask_c']) else "—"

            pm_tots = poly_book['total'].get(p_key, [])
            if pm_tots:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                bt_pm = min(pm_tots, key=lambda x: abs(x['strike'] - target_t))
                st = bt_pm['strike']
                if bt_pm['has_clob']:
                    p_over_pm = float(norm.cdf((fair_tot - st) / total_sd))
                    ev_pm_tot = eval_binary_book(p_over_pm, bt_pm['ob'], bt_pm['oa'], bt_pm['ub'], bt_pm['ua'], f"O{st:.1f}", f"U{st:.1f}", bt_pm['taker_rate'], POLY_MAKER_RATE)
                    pm_tot_act, pm_tot_ev, pm_tot_ev_pct = ev_pm_tot['action'], ev_pm_tot['net_ev_c'], ev_pm_tot['ev_pct']
                    if ev_pm_tot['action'] == 'BUY':
                        pm_tot_str = f"BUY {ev_pm_tot['side']} @ {ev_pm_tot['ask_c']:.0f}¢ (+{ev_pm_tot['net_ev_c']:.1f}¢ • {ev_pm_tot['kelly_u']:.1f}u)"
                    elif ev_pm_tot['action'] == 'LIMIT':
                        pm_tot_str = f"LIMIT {ev_pm_tot['side']} @ {ev_pm_tot['limit_c']:.0f}¢ (+{ev_pm_tot['net_ev_c']:.1f}¢ • {ev_pm_tot['kelly_u']:.1f}u)"
                    else:
                        pm_tot_str = f"O/U {st:.1f}: {round(bt_pm['oa']*100)}¢/{round(bt_pm['ua']*100)}¢"
                else:
                    pm_tot_str = f"O/U {st:.1f}: {round(bt_pm['p_over']*100)}¢/{round(bt_pm['p_under']*100)}¢"

            # --- BEST VENUE ROUTING ---
            side_candidates = []
            if pd.notna(spread_sb_ev) and spread_sb_ev > 0 and not is_su_flip_big:
                side_candidates.append(('Book Spread', spread_sb_ev))
            if pd.notna(ml_sb_ev_pct) and ml_sb_ev_pct > 0:
                side_candidates.append(('Book ML', ml_sb_ev_pct))
            if k_sp_act in ['BUY', 'LIMIT'] and k_sp_ev_pct > 0 and not is_su_flip_big:
                side_candidates.append((f'Kalshi SP ({k_sp_act})', k_sp_ev_pct))
            if k_ml_act in ['BUY', 'LIMIT'] and k_ml_ev_pct > 0:
                side_candidates.append((f'Kalshi ML ({k_ml_act})', k_ml_ev_pct))
            if pm_sp_act in ['BUY', 'LIMIT'] and pm_sp_ev_pct > 0 and not is_su_flip_big:
                side_candidates.append((f'Poly SP ({pm_sp_act})', pm_sp_ev_pct))
            if pm_ml_act in ['BUY', 'LIMIT'] and pm_ml_ev_pct > 0:
                side_candidates.append((f'Poly ML ({pm_ml_act})', pm_ml_ev_pct))
            best_side_play = max(side_candidates, key=lambda x: x[1])[0] if side_candidates else "PASS"

            tot_candidates = []
            if pace_confirm != 'SHOOTOUT_WARN':
                if pd.notna(tot_sb_ev) and tot_sb_ev > 0:
                    tot_candidates.append(('Book Total', tot_sb_ev))
                if k_tot_act in ['BUY', 'LIMIT'] and k_tot_ev_pct > 0:
                    tot_candidates.append((f'Kalshi TOT ({k_tot_act})', k_tot_ev_pct))
                if pm_tot_act in ['BUY', 'LIMIT'] and pm_tot_ev_pct > 0:
                    tot_candidates.append((f'Poly TOT ({pm_tot_act})', pm_tot_ev_pct))
            best_tot_play = max(tot_candidates, key=lambda x: x[1])[0] if tot_candidates else "PASS"

            if q_lock:
                spread_kelly_u = 0.0
                tot_kelly_u = 0.0
                ml_kelly_u = 0.0

            summary_parts = []
            away_comb = [x for x in [away_notes, away_ret_notes] if x]
            home_comb = [x for x in [home_notes, home_ret_notes] if x]
            if away_comb:
                summary_parts.append(f"{away_abb}: {', '.join(away_comb)}")
            if home_comb:
                summary_parts.append(f"{home_abb}: {', '.join(home_comb)}")
            q_parts = []
            if away_q_notes:
                q_parts.append(f"{away_abb}: {away_q_notes}")
            if home_q_notes:
                q_parts.append(f"{home_abb}: {home_q_notes}")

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
                'DOG_FILTERED': int(is_su_flip_big),
                'SPREAD_KELLY_U': spread_kelly_u, 'TOT_KELLY_U': tot_kelly_u, 'ML_KELLY_U': ml_kelly_u,
                'BEST_SIDE_PLAY': best_side_play, 'BEST_TOT_PLAY': best_tot_play,
                'Q_RISK_PTS': max_q_risk, 'Q_LOCK': int(q_lock),
                'Q_NOTES': " ; ".join(q_parts) if q_parts else "",
                'KALSHI_SP_STR': k_sp_str, 'KALSHI_SP_ACT': k_sp_act, 'KALSHI_SP_EV': k_sp_ev,
                'KALSHI_TOT_STR': k_tot_str, 'KALSHI_TOT_ACT': k_tot_act, 'KALSHI_TOT_EV': k_tot_ev,
                'KALSHI_ML_STR': k_ml_str, 'KALSHI_ML_ACT': k_ml_act, 'KALSHI_ML_EV': k_ml_ev,
                'KALSHI_MATCHED': k_matched,
                'POLY_ML_STR': pm_ml_str, 'POLY_ML_ACT': pm_ml_act, 'POLY_ML_EV': pm_ml_ev,
                'POLY_SP_STR': pm_sp_str, 'POLY_SP_ACT': pm_sp_act, 'POLY_SP_EV': pm_sp_ev,
                'POLY_TOT_STR': pm_tot_str, 'POLY_TOT_ACT': pm_tot_act, 'POLY_TOT_EV': pm_tot_ev,
                'INJURY_NOTES': " ; ".join(summary_parts) if summary_parts else "No Fresh Lineup Impacts"
            })

    if not final_rows:
        return
    output = pd.DataFrame(final_rows)
    output.to_csv(out_path, index=False)
    print(
        f"Saved {len(output)} games (Kalshi: {int((output['KALSHI_MATCHED']>0).sum())} | "
        f"Poly ML: {int((output['POLY_ML_STR']!='—').sum())} | SU-Flip 4+ Skipped: {int(output['DOG_FILTERED'].sum())} | Q-Locks: {int(output['Q_LOCK'].sum())})."
    )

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
V40_START_DATE = "2026-12-23"

MIN_SPREAD_EDGE = 2.0
SU_FLIP_LINE_CUTOFF = 4.0
MIN_TOTAL_EDGE = 4.5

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

    proj_spread = float(row['PROJ_SPREAD'])
    model_picked_home = proj_spread > 0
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
    spread_clv = np.nan
    if pd.notna(row.get('BOOK_HOME_SPREAD')) and pd.notna(row.get('SPREAD_EDGE')):
        sp_edge = float(row['SPREAD_EDGE'])
        abs_edge = abs(sp_edge)
        cover_margin = act_margin - book_home_spread

        is_su_flip_big = (
            (abs_edge >= MIN_SPREAD_EDGE) and
            (abs(book_home_spread) >= SU_FLIP_LINE_CUTOFF) and
            ((book_home_spread > 0 and proj_spread < 0) or (book_home_spread < 0 and proj_spread > 0))
        )

        if is_su_flip_big:
            spread_tier = 'SU_FLIP_SKIP'
            ats_result = 'PASS'
        else:
            if abs_edge >= 4.5:
                spread_tier = 'HIGH_CONVICTION'
            elif abs_edge >= MIN_SPREAD_EDGE:
                spread_tier = 'MODERATE'
            else:
                spread_tier = 'PASS'

            if sp_edge >= MIN_SPREAD_EDGE:
                odds = row.get('HOME_SP_ODDS', -110.0)
                if cover_margin > 0:
                    ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
                elif cover_margin < 0:
                    ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
                else:
                    ats_result, ats_units = 'PUSH', 0.0
                if pd.notna(row.get('OPEN_SPREAD')) and pd.notna(row.get('CLOSE_SPREAD')):
                    spread_clv = round(float(row['CLOSE_SPREAD']) - float(row['OPEN_SPREAD']), 2)
            elif sp_edge <= -MIN_SPREAD_EDGE:
                odds = row.get('AWAY_SP_ODDS', -110.0)
                if cover_margin < 0:
                    ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
                elif cover_margin > 0:
                    ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
                else:
                    ats_result, ats_units = 'PUSH', 0.0
                if pd.notna(row.get('OPEN_SPREAD')) and pd.notna(row.get('CLOSE_SPREAD')):
                    spread_clv = round(float(row['OPEN_SPREAD']) - float(row['CLOSE_SPREAD']), 2)
            else:
                ats_result = 'PASS'

    ou_result = 'N/A'
    total_direction = 'PASS'
    ou_units = np.nan
    total_clv = np.nan
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        tot_edge = float(row['TOTAL_EDGE'])

        if tot_edge >= MIN_TOTAL_EDGE:
            total_direction = 'OVER'
            odds = row.get('OVER_ODDS', -110.0)
            if act_total > book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total < book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
            if pd.notna(row.get('OPEN_TOTAL')) and pd.notna(row.get('CLOSE_TOTAL')):
                total_clv = round(float(row['CLOSE_TOTAL']) - float(row['OPEN_TOTAL']), 2)
        elif tot_edge <= -MIN_TOTAL_EDGE:
            total_direction = 'UNDER'
            odds = row.get('UNDER_ODDS', -110.0)
            if act_total < book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total > book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
            if pd.notna(row.get('OPEN_TOTAL')) and pd.notna(row.get('CLOSE_TOTAL')):
                total_clv = round(float(row['OPEN_TOTAL']) - float(row['CLOSE_TOTAL']), 2)
        else:
            ou_result = 'PASS'

    game_date_str = str(row.get('GAME_DATE', ''))
    if game_date_str >= V40_START_DATE:
        version_tag = 'v4.0'
    elif game_date_str >= '2026-12-19':
        version_tag = 'v3.5'
    elif game_date_str >= V25_START_DATE:
        version_tag = 'v2.5'
    else:
        version_tag = 'v1.0_legacy'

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
        'SPREAD_CLV': spread_clv,
        'OU_RESULT': ou_result,
        'TOTAL_DIRECTION': total_direction,
        'OU_UNITS': ou_units,
        'TOTAL_CLV': total_clv,
        'ML_VALUE_RESULT': ml_val_res,
        'ML_UNITS': ml_units,
        'ENGINE_VERSION': version_tag
    }

def summarize_bucket(df_sub: pd.DataFrame, res_col: str, units_col: str, mae_col: str) -> tuple[str, str, str, str, str]:
    if df_sub.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w = int((valid[res_col] == 'WIN').sum())
    l = int((valid[res_col] == 'LOSS').sum())
    p = int((valid[res_col] == 'PUSH').sum())
    tot = w + l
    if tot == 0 and p == 0:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    units = float(valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()) if units_col in valid.columns else float(default_u.sum())
    risked = tot * 1.10
    roi = (units / risked * 100.0) if risked > 0 else 0.0
    mae = float(valid[mae_col].mean()) if mae_col in valid.columns and not valid[mae_col].isna().all() else np.nan
    mae_str = f"{mae:.2f}" if pd.notna(mae) else "—"
    return f"{w}W–{l}L ({p}P)", f"{(w / tot * 100.0) if tot > 0 else 0.0:.1f}%", f"{'+' if units >= 0 else ''}{units:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%", mae_str

def summarize_counterfactual_spreads(df_sub: pd.DataFrame) -> tuple[str, str, str, str, str]:
    if df_sub.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    valid = df_sub[df_sub['SPREAD_EDGE'].abs() >= MIN_SPREAD_EDGE].copy()
    valid = valid[valid['ACTUAL_SPREAD'].notna() & valid['BOOK_HOME_SPREAD'].notna()].copy()
    if valid.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    cm = valid['ACTUAL_SPREAD'] - valid['BOOK_HOME_SPREAD']
    pick_home = valid['SPREAD_EDGE'] >= MIN_SPREAD_EDGE
    won = np.where(pick_home, cm > 0, cm < 0)
    lost = np.where(pick_home, cm < 0, cm > 0)
    w = int(won.sum())
    l = int(lost.sum())
    p = int((cm == 0).sum())
    tot = w + l
    if tot == 0 and p == 0:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    u = float(w * 1.00 - l * 1.10)
    roi = (u / (tot * 1.10) * 100.0) if tot > 0 else 0.0
    mae = float(valid['SPREAD_MAE'].mean()) if 'SPREAD_MAE' in valid.columns else np.nan
    mae_str = f"{mae:.2f}" if pd.notna(mae) else "—"
    return f"{w}W–{l}L ({p}P)", f"{(w / tot * 100.0) if tot > 0 else 0.0:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%", mae_str

def write_edge_audit_report(hist_df: pd.DataFrame):
    audit_path = config.REPORTS_DIR / "edge_audit.md"
    graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()].copy() if ('ACTUAL_TOTAL' in hist_df.columns and not hist_df.empty) else pd.DataFrame()
    if graded.empty:
        return

    graded['ABS_SP_EDGE'] = graded['SPREAD_EDGE'].abs() if 'SPREAD_EDGE' in graded.columns else np.nan
    graded['ABS_TOT_EDGE'] = graded['TOTAL_EDGE'].abs() if 'TOTAL_EDGE' in graded.columns else np.nan
    graded['SIDE_ROLE'] = np.where(
        ((graded['PROJ_SPREAD'] > 0) & (graded['BOOK_HOME_SPREAD'] > 0)) | ((graded['PROJ_SPREAD'] < 0) & (graded['BOOK_HOME_SPREAD'] < 0)),
        'FAV',
        np.where(((graded['PROJ_SPREAD'] > 0) & (graded['BOOK_HOME_SPREAD'] < 0)) | ((graded['PROJ_SPREAD'] < 0) & (graded['BOOK_HOME_SPREAD'] > 0)), 'DOG', 'PK')
    )
    graded['IS_SU_FLIP_4'] = (
        (graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) &
        (graded['BOOK_HOME_SPREAD'].abs() >= SU_FLIP_LINE_CUTOFF) &
        (((graded['BOOK_HOME_SPREAD'] > 0) & (graded['PROJ_SPREAD'] < 0)) | ((graded['BOOK_HOME_SPREAD'] < 0) & (graded['PROJ_SPREAD'] > 0)))
    )
    v25_df = graded[graded['GAME_DATE'].astype(str) >= V25_START_DATE].copy()

    lines = [
        "# 🔬 Edge-Bucket & CLV Quantitative Audit\n\n",
        f"**Total Audited Games:** {len(graded)} | **Since Nov 30 (v2.5+):** {len(v25_df)}\n\n",
        "### 1. Clean Strategy vs. Filtered Watchlist (Counterfactual All-History)\n\n",
        "| Strategy Segment | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ]
    clean_sp = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (~graded['IS_SU_FLIP_4'])]
    su_flip_4 = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['IS_SU_FLIP_4'])]
    same_su = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['SIDE_ROLE'] == 'FAV')]
    small_flip = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['SIDE_ROLE'] == 'DOG') & (~graded['IS_SU_FLIP_4'])]

    for lbl, sub in [
        ("v4.0 Clean Spreads (Same-SU OR <4.0 Line)", clean_sp),
        ("Same SU Winner (incl. Cover Dogs)", same_su),
        ("Small Line (<4.0) SU-Flip", small_flip),
        ("Filtered Watchlist (SU-Flip on 4.0+ Line)", su_flip_4),
    ]:
        rec, pct, u, roi, mae = summarize_counterfactual_spreads(sub)
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    tot_45 = v25_df[v25_df['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE]
    tot_small = v25_df[v25_df['ABS_TOT_EDGE'].between(2.5, 4.499)]
    for lbl, sub in [
        ("Strict Totals (4.5+, Nov 30+)", tot_45),
        ("Filtered Totals Watch (2.5–4.4, Nov 30+)", tot_small),
    ]:
        rec, pct, u, roi, mae = summarize_bucket(sub, 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 2. Live Ledger Spreads ATS by Edge Magnitude\n\n",
        "| Edge Bucket | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    sp_buckets = [
        ("2.0 – 3.9 pts", (2.0, 3.999)),
        ("4.0 – 5.9 pts", (4.0, 5.999)),
        ("6.0 – 7.9 pts", (6.0, 7.999)),
        ("8.0+ pts", (8.0, 999.0)),
        ("Sweet Spot (2.0 – 5.9)", (2.0, 5.999)),
        ("All Actionable (Live Ledger)", (2.0, 999.0)),
    ]
    for lbl, (lo, hi) in sp_buckets:
        sub = graded[graded['ABS_SP_EDGE'].between(lo, hi)]
        rec, pct, u, roi, mae = summarize_bucket(sub, 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 3. Totals O/U by Edge Magnitude (Since Nov 30 / v2.5+)\n\n",
        "| Edge Bucket | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    tot_buckets = [
        ("2.5 – 4.4 pts", (2.5, 4.499)),
        ("4.5 – 6.9 pts", (4.5, 6.999)),
        ("7.0+ pts", (7.0, 999.0)),
        ("All Actionable (Live Ledger)", (2.5, 999.0)),
    ]
    for lbl, (lo, hi) in tot_buckets:
        sub = v25_df[v25_df['ABS_TOT_EDGE'].between(lo, hi)]
        rec, pct, u, roi, mae = summarize_bucket(sub, 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 4. Moneyline Value & Closing Line Value (CLV)\n\n",
        "| Segment | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    ml_rec, ml_pct, ml_u, ml_roi, ml_mae = summarize_bucket(graded, 'ML_VALUE_RESULT', 'ML_UNITS', 'SPREAD_MAE')
    lines.append(f"| ML Value Picks | {ml_rec} | {ml_pct} | {ml_u} | {ml_roi} | {ml_mae} |\n\n")

    sp_clv = graded['SPREAD_CLV'].dropna() if 'SPREAD_CLV' in graded.columns else pd.Series(dtype=float)
    tot_clv = graded['TOTAL_CLV'].dropna() if 'TOTAL_CLV' in graded.columns else pd.Series(dtype=float)
    if not sp_clv.empty or not tot_clv.empty:
        if not sp_clv.empty:
            lines.append(f"- **Spread CLV ({len(sp_clv)} games):** Avg `{sp_clv.mean():+.2f} pts` | Beat Close Rate `{(sp_clv > 0).mean() * 100:.1f}%`\n")
        if not tot_clv.empty:
            lines.append(f"- **Total CLV ({len(tot_clv)} games):** Avg `{tot_clv.mean():+.2f} pts` | Beat Close Rate `{(tot_clv > 0).mean() * 100:.1f}%`\n")
    else:
        lines.append("- *CLV tracking initialized; accumulates automatically across multi-run slates.*\n")

    with open(audit_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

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
        if not pd.api.types.is_numeric_dtype(todays_df[col]):
            hist_df[col] = hist_df[col].astype(object)

    for clv_col in ['OPEN_SPREAD', 'CLOSE_SPREAD', 'OPEN_TOTAL', 'CLOSE_TOTAL', 'SPREAD_CLV', 'TOTAL_CLV']:
        if clv_col not in hist_df.columns:
            hist_df[clv_col] = np.nan

    if not hist_df.empty and 'MATCHUP' in hist_df.columns:
        hist_df['KEY'] = hist_df['GAME_DATE'].astype(str) + "_" + hist_df['MATCHUP']

        new_rows = []
        for _, row in todays_df.iterrows():
            key = str(row['GAME_DATE']) + "_" + str(row['MATCHUP'])
            match_idx = hist_df.index[hist_df['KEY'] == key].tolist()
            has_sp = pd.notna(row.get('BOOK_HOME_SPREAD')) and str(row.get('BOOK_SPREAD_STR', 'N/A')) not in ['N/A', 'nan', 'None']
            has_tot = pd.notna(row.get('BOOK_TOTAL'))

            if not match_idx:
                r_dict = row.to_dict()
                r_dict['OPEN_SPREAD'] = float(row['BOOK_HOME_SPREAD']) if has_sp else np.nan
                r_dict['CLOSE_SPREAD'] = float(row['BOOK_HOME_SPREAD']) if has_sp else np.nan
                r_dict['OPEN_TOTAL'] = float(row['BOOK_TOTAL']) if has_tot else np.nan
                r_dict['CLOSE_TOTAL'] = float(row['BOOK_TOTAL']) if has_tot else np.nan
                new_rows.append(r_dict)
            else:
                idx = match_idx[0]
                is_ungraded = pd.isna(hist_df.at[idx, 'ACTUAL_TOTAL'])
                is_pre_game = str(row.get('GAME_STATE', 'pre')) == 'pre'
                if is_ungraded and is_pre_game:
                    for col in todays_df.columns:
                        hist_df.at[idx, col] = row[col]
                    if has_sp:
                        if pd.isna(hist_df.at[idx, 'OPEN_SPREAD']):
                            hist_df.at[idx, 'OPEN_SPREAD'] = float(row['BOOK_HOME_SPREAD'])
                        hist_df.at[idx, 'CLOSE_SPREAD'] = float(row['BOOK_HOME_SPREAD'])
                    if has_tot:
                        if pd.isna(hist_df.at[idx, 'OPEN_TOTAL']):
                            hist_df.at[idx, 'OPEN_TOTAL'] = float(row['BOOK_TOTAL'])
                        hist_df.at[idx, 'CLOSE_TOTAL'] = float(row['BOOK_TOTAL'])

        hist_df = hist_df.drop(columns=['KEY'])
        if new_rows:
            hist_df = pd.concat([hist_df, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        hist_df = todays_df.copy()
        valid_sp = hist_df['BOOK_SPREAD_STR'].astype(str).isin(['N/A', 'nan', 'None'])
        hist_df['OPEN_SPREAD'] = np.where(~valid_sp, hist_df['BOOK_HOME_SPREAD'], np.nan)
        hist_df['CLOSE_SPREAD'] = hist_df['OPEN_SPREAD']
        hist_df['OPEN_TOTAL'] = hist_df['BOOK_TOTAL']
        hist_df['CLOSE_TOTAL'] = hist_df['BOOK_TOTAL']

    for col in ['SU_RESULT', 'ATS_RESULT', 'OU_RESULT', 'SPREAD_TIER', 'TOTAL_DIRECTION', 'ML_VALUE_RESULT', 'ENGINE_VERSION']:
        if col not in hist_df.columns:
            hist_df[col] = None
        hist_df[col] = hist_df[col].astype(object)

    for col in ['ACTUAL_AWAY_PTS', 'ACTUAL_HOME_PTS', 'ACTUAL_TOTAL', 'ACTUAL_SPREAD',
                'TOTAL_MAE', 'SPREAD_MAE', 'PICKED_DOG', 'ATS_UNITS', 'OU_UNITS', 'ML_UNITS',
                'SPREAD_CLV', 'TOTAL_CLV']:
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
    write_edge_audit_report(hist_df)
    print("Historical telemetry log synced, graded, and edge_audit.md updated.")

if __name__ == "__main__":
    update_historical_log()
```

---

## FILE: `backtest.py`

```python
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import config

V25_START_DATE = "2026-11-30"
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

def add_within_season_baselines(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(ortg_sum=('ORtg', 'sum'), ortg_cnt=('ORtg', 'count'),
             pace_sum=('PACE', 'sum'), pace_cnt=('PACE', 'count'))
        .sort_values(['SEASON', 'GAME_DATE'])
        .reset_index(drop=True)
    )
    for k in ['ortg', 'pace']:
        daily[f'cum_{k}_sum'] = daily.groupby('SEASON')[f'{k}_sum'].cumsum()
        daily[f'cum_{k}_cnt'] = daily.groupby('SEASON')[f'{k}_cnt'].cumsum()
        daily[f'prev_{k}_sum'] = daily.groupby('SEASON')[f'cum_{k}_sum'].shift(1).fillna(0.0)
        daily[f'prev_{k}_cnt'] = daily.groupby('SEASON')[f'cum_{k}_cnt'].shift(1).fillna(0.0)
    daily['LEAGUE_EFF'] = (PRIOR_WEIGHT * PRIOR_EFF + daily['prev_ortg_sum']) / (PRIOR_WEIGHT + daily['prev_ortg_cnt'])
    daily['LEAGUE_PACE'] = (PRIOR_WEIGHT * PRIOR_PACE + daily['prev_pace_sum']) / (PRIOR_WEIGHT + daily['prev_pace_cnt'])
    return pd.merge(df, daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']], on=['SEASON', 'GAME_DATE'], how='left')

def build_candidate_features(raw_df: pd.DataFrame, winsorize: bool = False) -> pd.DataFrame:
    df = raw_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df = add_within_season_baselines(df)
    if winsorize:
        df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
        df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
        df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)
    else:
        df['ORtg_CLEAN'] = df['ORtg']
        df['DRtg_CLEAN'] = df['DRtg']
        df['PACE_CLEAN'] = df['PACE']

    df['GAMES_7D'] = df.groupby(['SEASON', 'TEAM_ID'])['GAME_DATE'].transform(compute_games_7d)
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    opp_box = df[['GAME_ID', 'TEAM_ID', 'eFG_pct', 'TOV_RATE', 'FT_RATE', 'OREB', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_FF', 'eFG_pct': 'OPP_EFG_ALLOWED', 'TOV_RATE': 'OPP_TOV_FORCED',
        'FT_RATE': 'OPP_FTR_ALLOWED', 'OREB': 'OPP_OREB', 'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_box, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_FF']].drop(columns=['OPP_ID_FF']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)
    df['OPP_OREB_PCT'] = df['OPP_OREB'] / (df['OPP_OREB'] + df['DREB']).replace(0, np.nan)

    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col in ['ORtg_CLEAN', 'DRtg_CLEAN']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[f'{col}_TRAIL'] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    opp_tr = df[['GAME_ID', 'TEAM_ID', 'ORtg_CLEAN_TRAIL', 'DRtg_CLEAN_TRAIL']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_TR', 'ORtg_CLEAN_TRAIL': 'OPP_ORtg_TR', 'DRtg_CLEAN_TRAIL': 'OPP_DRtg_TR'
    })
    df = pd.merge(df, opp_tr, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_TR']].drop(columns=['OPP_ID_TR']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TR'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TR'].fillna(df['LEAGUE_EFF']))

    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_REC'), ('ADJ_DRtg', 'ADJ_DRtg_REC'), ('eFG_pct', 'eFG_pct_REC'), ('PACE_CLEAN', 'PACE_REC')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.50 * r_10 + 0.50 * r_5

    ff_cols = ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT', 'OPP_EFG_ALLOWED', 'OPP_TOV_FORCED', 'OPP_FTR_ALLOWED', 'OPP_OREB_PCT']
    for col in ff_cols:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req = ['ADJ_ORtg_REC', 'ADJ_DRtg_REC', 'eFG_pct_REC', 'PACE_REC', 'ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT'] + [f'{c}_REC' for c in ff_cols]
    df = df.dropna(subset=req).reset_index(drop=True)

    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_df = home_df.rename(columns={c: f"HOME_{c}" for c in home_df.columns if c not in keys})
    away_df = away_df.rename(columns={c: f"AWAY_{c}" for c in away_df.columns if c not in keys})
    m = pd.merge(home_df, away_df, on=keys)

    m['NET_ADJ_EDGE'] = (m['HOME_ADJ_ORtg_REC'] - m['HOME_ADJ_DRtg_REC']) - (m['AWAY_ADJ_ORtg_REC'] - m['AWAY_ADJ_DRtg_REC'])
    m['EFG_DIFF'] = m['HOME_eFG_pct_REC'] - m['AWAY_eFG_pct_REC']
    m['REST_DIFF'] = m['HOME_DAYS_REST'] - m['AWAY_DAYS_REST']
    m['B2B_DIFF'] = m['HOME_IS_B2B'] - m['AWAY_IS_B2B']
    m['FATIGUE_DIFF'] = m['HOME_GAMES_7D'] - m['AWAY_GAMES_7D']

    exp_sp = (m['HOME_PACE_REC'] * m['AWAY_PACE_REC']) / m['LEAGUE_PACE']
    h_eff_sp = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_REC'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_REC'] - m['LEAGUE_EFF'])
    a_eff_sp = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_REC'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_REC'] - m['LEAGUE_EFF'])
    m['SPREAD_INTERACTION_RAW'] = (exp_sp / 100.0) * (h_eff_sp - a_eff_sp)

    m['EXP_PACE_TOT'] = (m['HOME_PACE_TOT'] * m['AWAY_PACE_TOT']) / m['LEAGUE_PACE']
    h_eff_tot = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    a_eff_tot = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    m['TOT_EFF_PACE_PROJ'] = (m['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)
    m['COMB_FG3A_RATE'] = m['HOME_FG3A_RATE_REC'] + m['AWAY_FG3A_RATE_REC']
    m['COMB_FT_RATE'] = m['HOME_FT_RATE_REC'] + m['AWAY_FT_RATE_REC']
    m['COMB_TOV_RATE'] = m['HOME_TOV_RATE_REC'] + m['AWAY_TOV_RATE_REC']
    m['MIN_REST'] = np.minimum(m['HOME_DAYS_REST'], m['AWAY_DAYS_REST'])
    m['COMB_GAMES_7D'] = m['HOME_GAMES_7D'] + m['AWAY_GAMES_7D']
    m['PACE_MISMATCH'] = np.abs(m['HOME_PACE_TOT'] - m['AWAY_PACE_TOT'])

    m['COMB_OREB_PCT'] = m['HOME_OREB_PCT_REC'] + m['AWAY_OREB_PCT_REC']
    m['COMB_OPP_EFG_ALLOWED'] = m['HOME_OPP_EFG_ALLOWED_REC'] + m['AWAY_OPP_EFG_ALLOWED_REC']
    m['HOME_REST_ADV'] = ((m['HOME_IS_B2B'] == 0) & (m['AWAY_IS_B2B'] == 1)).astype(float)
    m['AWAY_REST_ADV'] = ((m['HOME_IS_B2B'] == 1) & (m['AWAY_IS_B2B'] == 0)).astype(float)

    m['TARGET_TOTAL_PTS'] = m['HOME_PTS'] + m['AWAY_PTS']
    m['TARGET_SPREAD'] = m['HOME_PTS'] - m['AWAY_PTS']
    return m.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

def build_season_diagnostics(raw_df: pd.DataFrame, df_m: pd.DataFrame) -> list[str]:
    lines = ["## 1. Cross-Season Scale Diagnostics (Solving the -9.38 Bias)\n\n"]
    lines.append("| Season | Games | Mean Game Total | Mean ORtg | Mean PACE | Mean OREB | Mean TOV | Mean OREB% | Mean TOT_PROJ |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for s in sorted(df_m['SEASON'].unique()):
        r_s = raw_df[raw_df['SEASON'] == s]
        m_s = df_m[df_m['SEASON'] == s]
        lines.append(
            f"| {s} | {len(m_s)} | {m_s['TARGET_TOTAL_PTS'].mean():.2f} | "
            f"{r_s['ORtg'].mean():.2f} | {r_s['PACE'].mean():.2f} | "
            f"{r_s['OREB'].mean():.2f} | {r_s['TOV'].mean():.2f} | "
            f"{m_s['COMB_OREB_PCT'].mean():.3f} | {m_s['TOT_EFF_PACE_PROJ'].mean():.2f} |\n"
        )
    lines.append("\n")
    return lines

def summarize_hist_cols(df_sub: pd.DataFrame, res_col: str, units_col: str) -> tuple[str, str, str, str]:
    if df_sub.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w = int((valid[res_col] == 'WIN').sum())
    l = int((valid[res_col] == 'LOSS').sum())
    tot = w + l
    if tot == 0:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    u = float(valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()) if units_col in valid.columns else float(default_u.sum())
    roi = (u / (tot * 1.10)) * 100.0
    return f"{w}W–{l}L", f"{w / tot * 100:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%"

def summarize_cf_spreads(df_sub: pd.DataFrame) -> tuple[str, str, str, str]:
    if df_sub.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[(df_sub['SPREAD_EDGE'].abs() >= 2.0) & df_sub['ACTUAL_SPREAD'].notna() & df_sub['BOOK_HOME_SPREAD'].notna()].copy()
    if valid.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    cm = valid['ACTUAL_SPREAD'] - valid['BOOK_HOME_SPREAD']
    ph = valid['SPREAD_EDGE'] >= 2.0
    w = int(np.where(ph, cm > 0, cm < 0).sum())
    l = int(np.where(ph, cm < 0, cm > 0).sum())
    tot = w + l
    if tot == 0:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    u = float(w * 1.00 - l * 1.10)
    roi = (u / (tot * 1.10)) * 100.0
    return f"{w}W–{l}L", f"{w / tot * 100:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%"

def run_historical_policy_audit(hist_path) -> list[str]:
    lines = ["## 2. Real Historical Line Audit\n\n"]
    if not hist_path.exists():
        return lines + ["- *No historical_projections.csv found.*\n\n"]
    h = pd.read_csv(hist_path)
    g = h[h['ACTUAL_TOTAL'].notna()].copy()
    if g.empty:
        return lines + ["- *No graded games yet.*\n\n"]

    g['ABS_SP_EDGE'] = g['SPREAD_EDGE'].abs()
    g['ABS_TOT_EDGE'] = g['TOTAL_EDGE'].abs()
    g['BOOK_LINE_MAG'] = g['BOOK_HOME_SPREAD'].abs()
    g['SIDE_ROLE'] = np.where(
        ((g['PROJ_SPREAD'] > 0) & (g['BOOK_HOME_SPREAD'] > 0)) | ((g['PROJ_SPREAD'] < 0) & (g['BOOK_HOME_SPREAD'] < 0)),
        'FAV',
        np.where(((g['PROJ_SPREAD'] > 0) & (g['BOOK_HOME_SPREAD'] < 0)) | ((g['PROJ_SPREAD'] < 0) & (g['BOOK_HOME_SPREAD'] > 0)), 'DOG', 'PK')
    )
    g['IS_SU_FLIP_4'] = (g['ABS_SP_EDGE'] >= 2.0) & (g['BOOK_LINE_MAG'] >= 4.0) & (g['SIDE_ROLE'] == 'DOG')
    v25 = g[g['GAME_DATE'].astype(str) >= V25_START_DATE]

    lines.append("| Policy | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    for p_name, stats in [
        ("v3.5 Spreads (All 2.0+)", summarize_cf_spreads(g[g['ABS_SP_EDGE'] >= 2.0])),
        ("v4.0 Clean Spreads (Same-SU OR <4.0 Line)", summarize_cf_spreads(g[(g['ABS_SP_EDGE'] >= 2.0) & (~g['IS_SU_FLIP_4'])])),
        ("Filtered Watchlist (SU-Flip on 4.0+ Line)", summarize_cf_spreads(g[(g['ABS_SP_EDGE'] >= 2.0) & (g['IS_SU_FLIP_4'])])),
        ("v3.5 Totals (2.5+, Nov 30+)", summarize_hist_cols(v25[v25['ABS_TOT_EDGE'] >= 2.5], 'OU_RESULT', 'OU_UNITS')),
        ("v4.0 Strict Totals (4.5+, Nov 30+)", summarize_hist_cols(v25[v25['ABS_TOT_EDGE'] >= 4.5], 'OU_RESULT', 'OU_UNITS')),
    ]:
        lines.append(f"| {p_name} | {stats[0]} | {stats[1]} | {stats[2]} | {stats[3]} |\n")
    lines.append("\n")
    return lines

def eval_walkforward(df_m: pd.DataFrame, spread_feats: list[str], total_feats: list[str], alphas_sp: np.ndarray, alphas_tot: np.ndarray) -> dict:
    tr1 = df_m[df_m['SEASON'].isin(['2024-25'])]
    te1 = df_m[df_m['SEASON'].isin(['2025-26'])]
    tr2 = df_m[df_m['SEASON'].isin(['2024-25', '2025-26'])]
    te2 = df_m[df_m['SEASON'].isin(['2026-27'])].copy()

    m_sp1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr1[spread_feats], tr1['TARGET_SPREAD'])
    p_sp1 = m_sp1.predict(te1[spread_feats])
    m_tot1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr1[total_feats], tr1['TARGET_TOTAL_PTS'])
    p_tot1 = m_tot1.predict(te1[total_feats])

    m_sp2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr2[spread_feats], tr2['TARGET_SPREAD'])
    p_sp2 = m_sp2.predict(te2[spread_feats])
    m_tot2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr2[total_feats], tr2['TARGET_TOTAL_PTS'])
    p_tot2 = m_tot2.predict(te2[total_feats])

    # True Weekly Expanding Production Walk-Forward across 2026-27
    te2['WEEK'] = te2['GAME_DATE'].dt.to_period('W')
    wk_sp_preds, wk_sp_y = [], []
    wk_tot_preds, wk_tot_y = [], []
    for wk in sorted(te2['WEEK'].unique()):
        cur_te = te2[te2['WEEK'] == wk]
        cur_tr = pd.concat([tr2, te2[te2['WEEK'] < wk]], ignore_index=True)
        w_sp = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(cur_tr[spread_feats], cur_tr['TARGET_SPREAD'])
        w_tot = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(cur_tr[total_feats], cur_tr['TARGET_TOTAL_PTS'])
        wk_sp_preds.extend(w_sp.predict(cur_te[spread_feats]))
        wk_sp_y.extend(cur_te['TARGET_SPREAD'].values)
        wk_tot_preds.extend(w_tot.predict(cur_te[total_feats]))
        wk_tot_y.extend(cur_te['TARGET_TOTAL_PTS'].values)

    wk_sp_rmse = float(np.sqrt(mean_squared_error(wk_sp_y, wk_sp_preds)))
    wk_tot_rmse = float(np.sqrt(mean_squared_error(wk_tot_y, wk_tot_preds)))
    wk_tot_bias = float(np.mean(np.array(wk_tot_y) - np.array(wk_tot_preds)))

    return {
        'sp_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_SPREAD'], p_sp1))),
        'sp_rmse_26_frozen': float(np.sqrt(mean_squared_error(te2['TARGET_SPREAD'], p_sp2))),
        'sp_rmse_26_wk': wk_sp_rmse,
        'tot_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_TOTAL_PTS'], p_tot1))),
        'tot_rmse_26_frozen': float(np.sqrt(mean_squared_error(te2['TARGET_TOTAL_PTS'], p_tot2))),
        'tot_rmse_26_wk': wk_tot_rmse,
        'tot_bias_26_wk': wk_tot_bias,
    }

def main():
    base_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    out_path = config.REPORTS_DIR / "backtest_report.md"

    lines = ["# 🧪 Phase 2 Walk-Forward & Season Diagnostics\n\n"]
    if not base_path.exists():
        lines.extend(run_historical_policy_audit(hist_path))
        with open(out_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return

    raw_df = pd.read_csv(base_path)
    df_std = build_candidate_features(raw_df, winsorize=False)
    df_win = build_candidate_features(raw_df, winsorize=True)

    lines.extend(build_season_diagnostics(raw_df, df_std))
    lines.extend(run_historical_policy_audit(hist_path))

    base_sp = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF', 'SPREAD_INTERACTION_RAW'
    ]
    base_tot = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]

    alphas_sp = np.logspace(0, 4, 40)
    alphas_tot = np.logspace(0, 3.5, 35)

    experiments = [
        ("v3.5 Baseline", df_std, base_sp, base_tot),
        ("+ Winsorized Outliers", df_win, base_sp, base_tot),
        ("+ Win + COMB_OREB_PCT", df_win, base_sp, base_tot + ['COMB_OREB_PCT']),
        ("+ Win + COMB_OPP_EFG_ALLOWED", df_win, base_sp, base_tot + ['COMB_OPP_EFG_ALLOWED']),
        ("+ Win + REST_ADV (Totals)", df_win, base_sp, base_tot + ['HOME_REST_ADV', 'AWAY_REST_ADV']),
        ("+ Win + All 3 Totals FF/Rest", df_win, base_sp, base_tot + ['COMB_OREB_PCT', 'COMB_OPP_EFG_ALLOWED', 'HOME_REST_ADV', 'AWAY_REST_ADV']),
    ]

    lines.append("## 3. Frozen vs. Production Weekly-Expanding Walk-Forward\n\n")
    lines.append("| Experiment | 25-26 SP | 26-27 SP (Wk) | 25-26 TOT | 26-27 TOT (Frozen) | 26-27 TOT (Wk) | 26-27 Wk Bias |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")

    for name, dset, sp_f, tot_f in experiments:
        res = eval_walkforward(dset, sp_f, tot_f, alphas_sp, alphas_tot)
        lines.append(
            f"| {name} | {res['sp_rmse_25']:.3f} | {res['sp_rmse_26_wk']:.3f} | "
            f"{res['tot_rmse_25']:.3f} | {res['tot_rmse_26_frozen']:.3f} | {res['tot_rmse_26_wk']:.3f} | {res['tot_bias_26_wk']:+.2f} |\n"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Season diagnostics & weekly walk-forward backtest written to {out_path}")

if __name__ == "__main__":
    main()
```

---

## FILE: `signals.py`

```python
import hashlib
import re
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

MIN_SPREAD_EDGE = 2.0
MIN_TOTAL_EDGE = 4.5
MIN_ML_EV = 4.0
EXCH_SOLO_BUY_EV_C = 5.0

BUNDLE_FILES = [
    "config.py",
    "requirements.txt",
    ".github/workflows/nba_pipeline.yml",
    "dataset.py",
    "features.py",
    "model.py",
    "injuries.py",
    "project.py",
    "forward_log.py",
    "backtest.py",
    "signals.py"
]

def generate_code_bundle():
    """Bundles all production files into CODE_BUNDLE.md only when code hashes change (prevents empty commits)."""
    bundle_path = config.BASE_DIR / "CODE_BUNDLE.md"
    hasher = hashlib.sha256()
    file_blocks = []

    for rel_name in BUNDLE_FILES:
        file_path = config.BASE_DIR / rel_name
        if file_path.exists():
            content = file_path.read_text(encoding='utf-8').strip()
            hasher.update(rel_name.encode('utf-8'))
            hasher.update(content.encode('utf-8'))
            ext = file_path.suffix.lstrip('.')
            lang = "yaml" if ext in ['yml', 'yaml'] else ("python" if ext == 'py' else "text")
            file_blocks.append(f"## FILE: `{rel_name}`\n\n```{lang}\n{content}\n```\n\n---\n\n")

    code_hash = hasher.hexdigest()[:16]
    hash_marker = f"<!-- BUNDLE_HASH: {code_hash} -->"
    if bundle_path.exists():
        existing_txt = bundle_path.read_text(encoding='utf-8')
        if hash_marker in existing_txt:
            print(f"CODE_BUNDLE.md unchanged (hash {code_hash}); skipping rewrite.")
            return

    now_str = datetime.now(TIMEZONE_CT).strftime('%Y-%m-%d %I:%M %p CT')
    parts = [
        "# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE\n",
        f"**Repository:** `KB-39/nba-ml-pipeline` | **Auto-Generated:** {now_str}\n\n",
        "This file bundles all active production code for line-by-line audits and chat migrations. Copy raw contents in 1 tap!\n\n",
        "---\n\n",
        *file_blocks,
        f"{hash_marker}\n"
    ]
    bundle_path.write_text("".join(parts), encoding='utf-8')
    print(f"Codebase Bundle updated at {bundle_path} (hash {code_hash})")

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

def parse_exch_str(venue: str, raw_str: str) -> tuple[str, str, str, str]:
    """Parses 'BUY MIL +11.5 @ 49¢ (+15.1¢ • 2.0u)' into (mode, side, price_label, units)."""
    s = str(raw_str).strip()
    m = re.search(r'^(BUY|LIMIT)\s+(.+?)\s+@\s+(\d+¢)\s+\(\+([0-9.]+¢)(?:\s+•\s+([0-9.]+u))?\)', s)
    if not m:
        return "", "", "", ""
    mode = "LIM " if m.group(1) == "LIMIT" else ""
    side = m.group(2).strip()
    px = m.group(3).strip()
    units = m.group(5) or ""
    return mode, side, f"{venue} {mode}{px}", units

def pick_best_exchange(row: pd.Series, prefix_k: str, prefix_p: str) -> tuple[str, str, float, str]:
    """Returns (venue, act, ev_c, raw_str) for the stronger active exchange quote."""
    candidates = []
    for venue, pfx in [("Kalshi", prefix_k), ("Poly", prefix_p)]:
        act = str(row.get(f"{pfx}_ACT", "PASS"))
        ev = row.get(f"{pfx}_EV")
        raw = str(row.get(f"{pfx}_STR", "—"))
        if act in ["BUY", "LIMIT"] and pd.notna(ev) and raw not in ["—", "nan", "None", ""]:
            # Slight tie-break boost for immediate BUY over resting LIMIT
            score = float(ev) + (0.4 if act == "BUY" else 0.0)
            candidates.append((score, venue, act, float(ev), raw))
    if not candidates:
        return "", "PASS", -99.0, ""
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, venue, act, ev_c, raw = candidates[0]
    return venue, act, ev_c, raw

def badge_for_spread(abs_edge: float) -> str:
    if abs_edge >= 7.0:
        return " 💎"
    if abs_edge >= 4.5:
        return " ⭐"
    if abs_edge >= MIN_SPREAD_EDGE:
        return " 🟡"
    return ""

def badge_for_total(abs_edge: float) -> str:
    if abs_edge >= 8.0:
        return " 💎"
    if abs_edge >= MIN_TOTAL_EDGE:
        return " 🔥"
    return ""

def derive_actionable_signals(row: pd.Series) -> dict:
    away_team, home_team = extract_teams(row)
    proj_spread = float(row.get('PROJ_SPREAD', 0.0))
    home_prob = float(row.get('HOME_WIN_PROB', 50.0))
    away_prob = float(row.get('AWAY_WIN_PROB', 50.0))
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0

    pace_confirm = str(row.get('PACE_CONFIRM', 'N/A'))
    q_lock = int(row.get('Q_LOCK', 0)) == 1 if pd.notna(row.get('Q_LOCK')) else False
    su_flip_filtered = int(row.get('DOG_FILTERED', 0)) == 1 if pd.notna(row.get('DOG_FILTERED')) else False

    # 1. Spread Value Play (1 clean line: best single venue)
    spread_pick, abs_sp_edge, sp_is_live_play = "—", 0.0, False
    has_sp = pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR', 'N/A')) not in ['N/A', 'nan', 'None']
    if has_sp and not su_flip_filtered:
        sp_edge = float(row['SPREAD_EDGE'])
        raw_abs_sp = abs(sp_edge)
        home_line, away_line = -book_home_spread, book_home_spread
        side_team = home_team if sp_edge >= 0 else away_team
        side_line = home_line if sp_edge >= 0 else away_line
        line_str = "PK" if side_line == 0 else f"{side_line:+.1f}"
        icon = "🛡️ " if side_line > 0 else "⚔️ "
        odds_str = format_odds_num(row.get('HOME_SP_ODDS') if sp_edge >= 0 else row.get('AWAY_SP_ODDS'))
        sp_u = float(row.get('SPREAD_KELLY_U', 0.0)) if pd.notna(row.get('SPREAD_KELLY_U')) else 0.0

        ex_venue, ex_act, ex_ev, ex_raw = pick_best_exchange(row, 'KALSHI_SP', 'POLY_SP')

        if raw_abs_sp >= MIN_SPREAD_EDGE:
            abs_sp_edge = raw_abs_sp
            sp_is_live_play = True
            if q_lock:
                spread_pick = f"⏳ **WAIT (Q)** • {side_team} {line_str}"
            else:
                b = badge_for_spread(raw_abs_sp)
                if ex_act in ['BUY', 'LIMIT'] and ex_ev >= 3.5:
                    _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
                    u_txt = f" ({ex_u})" if ex_u else (f" ({sp_u:.1f}u)" if sp_u > 0 else "")
                    show_side = ex_side if ex_side else f"{side_team} {line_str}"
                    spread_pick = f"{icon}**{show_side}** • {ex_lbl}{u_txt}{b}"
                else:
                    u_txt = f" ({sp_u:.1f}u)" if sp_u > 0 else ""
                    spread_pick = f"{icon}**{side_team} {line_str}** • Book {odds_str}{u_txt}{b}"
        elif not q_lock and ex_act == 'BUY' and ex_ev >= EXCH_SOLO_BUY_EV_C:
            _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
            if ex_side:
                abs_sp_edge = round(ex_ev / 2.0, 1)
                sp_is_live_play = True
                u_txt = f" ({ex_u})" if ex_u else ""
                spread_pick = f"🟢 **{ex_side}** • {ex_lbl}{u_txt}"

    # 2. Total Value Play (Strict 4.5+ Book Floor; 1 clean line)
    tot_pick, abs_tot_edge, tot_is_live_play = "—", 0.0, False
    is_shootout_warn = (pace_confirm == 'SHOOTOUT_WARN')
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        raw_abs_tot = abs(edge)
        t_icon = "🔺 " if edge > 0 else "🔻 "
        t_dir = "O" if edge > 0 else "U"
        odds_str = format_odds_num(row.get('OVER_ODDS') if edge > 0 else row.get('UNDER_ODDS'))
        tot_u = float(row.get('TOT_KELLY_U', 0.0)) if pd.notna(row.get('TOT_KELLY_U')) else 0.0

        ex_venue, ex_act, ex_ev, ex_raw = pick_best_exchange(row, 'KALSHI_TOT', 'POLY_TOT')

        if is_shootout_warn:
            tot_pick = "⚠️ Shootout Skip"
        elif raw_abs_tot >= MIN_TOTAL_EDGE:
            abs_tot_edge = raw_abs_tot
            tot_is_live_play = True
            if q_lock:
                tot_pick = f"⏳ **WAIT (Q)** • {t_dir}{book_tot:.1f}"
            else:
                b = badge_for_total(raw_abs_tot)
                if ex_act in ['BUY', 'LIMIT'] and ex_ev >= 3.5:
                    _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
                    u_txt = f" ({ex_u})" if ex_u else (f" ({tot_u:.1f}u)" if tot_u > 0 else "")
                    show_side = ex_side if ex_side else f"{t_dir}{book_tot:.1f}"
                    tot_pick = f"{t_icon}**{show_side}** • {ex_lbl}{u_txt}{b}"
                else:
                    u_txt = f" ({tot_u:.1f}u)" if tot_u > 0 else ""
                    tot_pick = f"{t_icon}**{t_dir}{book_tot:.1f}** • Book {odds_str}{u_txt}{b}"
        elif not q_lock and ex_act == 'BUY' and ex_ev >= EXCH_SOLO_BUY_EV_C:
            _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
            if ex_side:
                abs_tot_edge = round(ex_ev / 2.0, 1)
                tot_is_live_play = True
                u_txt = f" ({ex_u})" if ex_u else ""
                e_icon = "🔺 " if ex_side.startswith('O') else "🔻 "
                tot_pick = f"{e_icon}**{ex_side}** • {ex_lbl}{u_txt}"

    # 3. Model Winner / Moneyline (1 clean line)
    ml_pick_raw = str(row.get('ML_VALUE_PICK', 'Pass'))
    ml_edge = row.get('ML_EDGE')
    ml_u = float(row.get('ML_KELLY_U', 0.0)) if pd.notna(row.get('ML_KELLY_U')) else 0.0
    ex_venue, ex_act, ex_ev, ex_raw = pick_best_exchange(row, 'KALSHI_ML', 'POLY_ML')

    has_ml_val = ml_pick_raw not in ['Pass', 'N/A', 'nan'] and pd.notna(ml_edge) and float(ml_edge) >= MIN_ML_EV
    if has_ml_val and not q_lock:
        if ex_act in ['BUY', 'LIMIT'] and ex_ev >= 3.5:
            _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
            u_txt = f" ({ex_u})" if ex_u else (f" ({ml_u:.1f}u)" if ml_u > 0 else "")
            winner_col = f"👑 **{ex_side} ML** • {ex_lbl}{u_txt}"
        else:
            u_txt = f" ({ml_u:.1f}u)" if ml_u > 0 else ""
            winner_col = f"👑 **{ml_pick_raw}** • `+{float(ml_edge):.1f}%`{u_txt}"
    elif not q_lock and ex_act == 'BUY' and ex_ev >= EXCH_SOLO_BUY_EV_C:
        _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
        u_txt = f" ({ex_u})" if ex_u else ""
        winner_col = f"👑 **{ex_side} ML** • {ex_lbl}{u_txt}"
    else:
        if proj_spread > 0:
            icon = "👑 " if home_prob >= 62.0 else ""
            winner_col = f"{icon}{home_team} {home_prob:.0f}%"
        elif proj_spread < 0:
            icon = "👑 " if away_prob >= 62.0 else ""
            winner_col = f"{icon}{away_team} {away_prob:.0f}%"
        else:
            winner_col = "PK"

    return {
        'winner_col': winner_col,
        'spread_pick': spread_pick,
        'tot_pick': tot_pick,
        'abs_sp_edge': abs_sp_edge,
        'abs_tot_edge': abs_tot_edge,
        'has_play': sp_is_live_play or tot_is_live_play or (has_ml_val and not q_lock),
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
        direction = "O" if float(row['TOTAL_EDGE']) > 0 else "U"
        ou_label = f"{ou_icon} {direction}{b_tot:.1f}"
    else:
        ou_label = "—"

    su_res = str(row.get('SU_RESULT', 'N/A'))
    su_icon = "✅" if su_res == 'WIN' else ("❌" if su_res == 'LOSS' else "➖")
    picked_team = home_team if row['PROJ_SPREAD'] > 0 else away_team
    su_label = f"{su_icon} {picked_team}"

    return score_str, sp_label, ou_label, su_label

def calc_stats_block(df_sub: pd.DataFrame, res_col: str, units_col: str = None):
    if df_sub.empty:
        return "0W – 0L (0P)", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w, l, p = len(valid[valid[res_col] == 'WIN']), len(valid[valid[res_col] == 'LOSS']), len(valid[valid[res_col] == 'PUSH'])
    tot = w + l
    if tot == 0 and p == 0:
        return "0W – 0L (0P)", "0.0%", "+0.00u", "0.0%"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    units = valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum() if (units_col and units_col in valid.columns) else default_u.sum()
    risked = tot * 1.10
    roi = (units / risked * 100) if risked > 0 else 0.0
    if abs(units) < 0.005:
        units = 0.0
    if abs(roi) < 0.05:
        roi = 0.0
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

    todays_df = pd.read_csv(todays_path) if todays_path.exists() else pd.DataFrame()
    if not todays_df.empty and 'GAME_DATE' in todays_df.columns:
        today_rows = todays_df[todays_df['GAME_DATE'].astype(str) == today_iso].copy()
    else:
        today_rows = pd.DataFrame()

    hist_df = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()] if (not hist_df.empty and 'ACTUAL_TOTAL' in hist_df.columns) else pd.DataFrame()

    processed_rows = []
    if not today_rows.empty:
        for _, row in today_rows.iterrows():
            sig = derive_actionable_signals(row)
            is_final = 1 if str(row.get('GAME_STATE', 'pre')) == 'post' else 0
            tip_str = str(row.get('TIP_TIME', ''))
            tip_clean = tip_str.replace(' CT', '') if tip_str and tip_str != 'nan' else ''
            tip_display = f" *({tip_clean})*" if tip_clean else ""

            processed_rows.append({
                'row': row,
                'matchup_display': f"**{row['MATCHUP']}**{tip_display}",
                'sig': sig,
                'has_play': 0 if sig['has_play'] else 1,
                'max_edge': sig['max_edge'],
                'is_final': is_final
            })
        processed_rows.sort(key=lambda x: (x['is_final'], x['has_play'], -x['max_edge']))

    slate_lbl = f"{len(processed_rows)} Games" if processed_rows else "0 Games (Off-Day)"
    md = []
    md.append("# 🏀 NBA Predictive Analytics Dashboard\n")
    md.append(f"🟢 **LIVE v4.0** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **Slate:** {slate_lbl}\n\n")
    md.append("---\n\n")

    if not graded.empty:
        all_sp_rec, all_sp_pct, all_sp_u, all_sp_roi = calc_stats_block(graded, 'ATS_RESULT', 'ATS_UNITS')
        sw_df = graded[graded['SPREAD_EDGE'].abs().between(2.0, 5.9)] if 'SPREAD_EDGE' in graded else pd.DataFrame()
        sw_rec, sw_pct, sw_u, sw_roi = calc_stats_block(sw_df, 'ATS_RESULT', 'ATS_UNITS')
        v25_totals = graded[graded['GAME_DATE'] >= '2026-11-30']
        v25_ou_rec, v25_ou_pct, v25_ou_u, v25_ou_roi = calc_stats_block(v25_totals, 'OU_RESULT', 'OU_UNITS')

        md.append("### 📈 Live Performance\n\n")
        md.append("| Segment | Record | Win % | Net | ROI |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: |\n")
        md.append(f"| ⭐ **Sweet Spot (2.0–5.9)** | **{sw_rec}** | **{sw_pct}** | **{sw_u}** | **{sw_roi}** |\n")
        md.append(f"| 🛡️ **All Spreads ATS** | **{all_sp_rec}** | **{all_sp_pct}** | **{all_sp_u}** | **{all_sp_roi}** |\n")
        md.append(f"| 🔺 **Totals (Since Nov 30)** | **{v25_ou_rec}** | **{v25_ou_pct}** | **{v25_ou_u}** | **{v25_ou_roi}** |\n\n")
        md.append(f"*(Audited: {len(graded)} games • Spread MAE: {graded['SPREAD_MAE'].mean():.2f} • Total MAE: {graded['TOTAL_MAE'].mean():.2f} • [Edge Audit](reports/edge_audit.md) • [Backtest](reports/backtest_report.md))*\n\n")
        md.append("---\n\n")

    md.append("### 🎯 Today's Best Plays (CT)\n\n")
    if processed_rows:
        md.append("| Matchup | Spread | Total | Winner |\n")
        md.append("| :--- | :--- | :--- | :---: |\n")
        for item in processed_rows:
            sig = item['sig']
            md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
        md.append("\n> **Key:** Shows **1 best venue** per play • `LIM` resting limit order • `💎` 7.0+ • `⭐` 4.5+ • `🔥` Total 4.5+ • `(Xu)` 0.15x Kelly • `⏳WAIT(Q)` Hold for lineup • `—` Pass\n\n---\n\n")
    else:
        md.append("> 😴 **No NBA games scheduled today.** Next slate loads automatically tomorrow morning.\n\n---\n\n")

    if hist_path.exists() and not graded.empty:
        past_graded = graded[graded['GAME_DATE'] < today_iso]
        if not past_graded.empty:
            last_date = past_graded['GAME_DATE'].max()
            last_slate = past_graded[past_graded['GAME_DATE'] == last_date]

            md.append(f"### 📅 Previous Slate ({last_date})\n\n")
            md.append("| Matchup | Score | Spread | Total | Winner |\n")
            md.append("| :--- | :---: | :---: | :---: | :---: |\n")
            for _, gr in last_slate.iterrows():
                sc_str, sp_lbl, ou_lbl, su_lbl = format_graded_result(gr)
                md.append(f"| **{gr['MATCHUP']}** | {sc_str} | {sp_lbl} | {ou_lbl} | {su_lbl} |\n")
            md.append("\n---\n\n")

    if processed_rows:
        md.append("<details>\n<summary><b>🚨 Active Injuries, Returning Stars & Q-Watchlist</b></summary>\n\n")
        md.append("| Matchup | Sidelined / Returning | Questionable |\n")
        md.append("| :--- | :--- | :--- |\n")
        for item in processed_rows:
            r = item['row']
            notes = str(r.get('INJURY_NOTES', '—'))
            if notes in ['nan', 'None', '', 'Full Strength', 'No Fresh Lineup Impacts']:
                notes = '—'
            q_notes = str(r.get('Q_NOTES', ''))
            q_notes = '—' if q_notes in ['nan', 'None', ''] else f"⏳ {q_notes}"
            md.append(f"| **{r['MATCHUP']}** | {notes} | {q_notes} |\n")
        md.append("\n</details>\n\n")

        md.append("<details>\n<summary><b>🏦 Full Exchange Order Books (Kalshi & Polymarket)</b></summary>\n\n")
        md.append("| Matchup | Kalshi SP | Kalshi TOT | Kalshi ML | Poly SP | Poly TOT | Poly ML |\n")
        md.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for item in processed_rows:
            r = item['row']
            vals = [str(r.get(c, '—')) for c in ['KALSHI_SP_STR', 'KALSHI_TOT_STR', 'KALSHI_ML_STR', 'POLY_SP_STR', 'POLY_TOT_STR', 'POLY_ML_STR']]
            vals = ['—' if v in ['nan', 'None', ''] else v for v in vals]
            md.append(f"| **{r['MATCHUP']}** | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {vals[5]} |\n")
        md.append("\n</details>\n\n")

        md.append("<details>\n<summary><b>🔬 Full Math, Projections & Book Odds</b></summary>\n\n")
        md.append("| Matchup | Proj Score | Model Tot | Book Tot | Tot Edge | Model SP | Book SP | Book ML | Home % |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for item in processed_rows:
            row = item['row']
            score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
            model_total = f"{row['PROJ_TOTAL']:.1f}"
            book_tot = f"{row['BOOK_TOTAL']:.1f}" if pd.notna(row.get('BOOK_TOTAL')) else "N/A"
            ev = row.get('TOTAL_EDGE', 0.0)
            tot_edge = f"O +{ev:.1f}" if ev > 0 else (f"U {ev:.1f}" if ev < 0 else "0.0") if pd.notna(row.get('TOTAL_EDGE')) else "N/A"
            mod_sp = f"H +{row['PROJ_SPREAD']:.1f}" if row['PROJ_SPREAD'] > 0 else (f"A +{abs(row['PROJ_SPREAD']):.1f}" if row['PROJ_SPREAD'] < 0 else "PK")
            raw_bsp = str(row.get('BOOK_SPREAD_STR', 'N/A'))
            bsp = "N/A" if raw_bsp in ['nan', 'None'] else raw_bsp
            ml_str = str(row.get('BOOK_ML_STR', 'N/A'))
            ml_str = "N/A" if ml_str in ['nan', 'None'] else ml_str
            md.append(f"| **{row['MATCHUP']}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_sp} | {bsp} | `{ml_str}` | {row['HOME_WIN_PROB']:.1f}% |\n")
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

<!-- BUNDLE_HASH: 3c31996ab89f80c4 -->
