# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE
**Repository:** `KB-39/nba-ml-pipeline` | **Auto-Generated:** 2027-01-02 10:41 AM CT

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
pdfplumber==0.11.9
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
          python alpha_scanner.py
          python alpha_grader.py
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
import time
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


def clean_game_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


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


def get_linescore_val(ls: list, idx: int) -> float:
    if len(ls) <= idx or not isinstance(ls[idx], dict):
        return np.nan
    raw = ls[idx].get('value')
    if raw is None or raw == '':
        raw = ls[idx].get('displayValue')
    return safe_float(raw, np.nan)


def extract_period_row(comp: dict, event_id: str, date_str: str, season: str) -> dict | None:
    home_data = away_data = None
    for c in comp.get('competitors', []):
        abb = normalize_team(c.get('team', {}).get('abbreviation', ''))
        if abb not in NBA_TEAM_ID_MAP:
            continue
        ls = c.get('linescores', []) or []
        q1 = get_linescore_val(ls, 0)
        q2 = get_linescore_val(ls, 1)
        q3 = get_linescore_val(ls, 2)
        q4 = get_linescore_val(ls, 3)
        pts = safe_float(c.get('score', np.nan), np.nan)
        entry = {'abb': abb, 'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4, 'pts': pts, 'n_per': len(ls)}
        if c.get('homeAway') == 'home':
            home_data = entry
        elif c.get('homeAway') == 'away':
            away_data = entry

    if not home_data or not away_data:
        return None
    if any(pd.isna(x) for x in [home_data['q1'], home_data['q2'], away_data['q1'], away_data['q2']]):
        return None
    if (home_data['q1'] + home_data['q2']) <= 10.0 or (away_data['q1'] + away_data['q2']) <= 10.0:
        return None

    reg_ok = not any(pd.isna(x) for x in [home_data['q3'], home_data['q4'], away_data['q3'], away_data['q4'], home_data['pts']])
    reg_sum_h = (home_data['q1'] + home_data['q2'] + home_data['q3'] + home_data['q4']) if reg_ok else np.nan
    is_ot = int(
        home_data['n_per'] > 4 or
        away_data['n_per'] > 4 or
        (pd.notna(reg_sum_h) and home_data['pts'] > (reg_sum_h + 0.5))
    )

    return {
        'GAME_ID': str(event_id).strip(),
        'SEASON': season,
        'GAME_DATE': date_str,
        'HOME_TEAM': home_data['abb'],
        'AWAY_TEAM': away_data['abb'],
        'HOME_Q1': home_data['q1'],
        'AWAY_Q1': away_data['q1'],
        'HOME_Q2': home_data['q2'],
        'AWAY_Q2': away_data['q2'],
        'HOME_1H': home_data['q1'] + home_data['q2'],
        'AWAY_1H': away_data['q1'] + away_data['q2'],
        'HOME_Q3': home_data['q3'],
        'AWAY_Q3': away_data['q3'],
        'HOME_Q4': home_data['q4'],
        'AWAY_Q4': away_data['q4'],
        'HOME_PTS': home_data['pts'],
        'AWAY_PTS': away_data['pts'],
        'IS_OT': is_ot
    }


def fetch_scoreboard_date(session: requests.Session, d_str: str, season: str = '') -> tuple[list, list]:
    clean_d = d_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_d}"
    events_found = []
    period_rows = []
    for attempt in range(3):
        try:
            r = session.get(url, timeout=8)
            if r.status_code in (429, 503):
                time.sleep(0.5 * (attempt + 1))
                continue
            if r.status_code == 200:
                for ev in r.json().get('events', []):
                    state = ev.get('status', {}).get('type', {}).get('state', '')
                    s_type = ev.get('season', {}).get('type', 2)
                    if state == 'post' and s_type == 2:
                        eid = str(ev['id'])
                        events_found.append((eid, d_str))
                        comps = ev.get('competitions', [])
                        if comps and season:
                            pr = extract_period_row(comps[0], eid, d_str, season)
                            if pr is not None:
                                period_rows.append(pr)
                break
        except Exception:
            time.sleep(0.3)
    return events_found, period_rows


def fetch_espn_event_summary(
    session: requests.Session,
    event_id: str,
    date_str: str,
    season: str,
    extract_players: bool,
    extract_games: bool = True,
    polite_delay: float = 0.0
) -> tuple[list, list, list]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    game_rows = []
    player_rows = []
    period_rows = []

    if polite_delay > 0:
        time.sleep(polite_delay)

    data = None
    for attempt in range(3):
        try:
            r = session.get(url, timeout=8)
            if r.status_code in (429, 503):
                time.sleep(0.8 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.json()
            break
        except Exception:
            time.sleep(0.4)

    if not data:
        return game_rows, player_rows, period_rows

    try:
        header = data.get('header', {})
        comp = header.get('competitions', [{}])[0]

        p_row = extract_period_row(comp, event_id, date_str, season)
        if p_row is not None:
            period_rows.append(p_row)

        if not extract_games and not extract_players:
            return game_rows, player_rows, period_rows

        max_ls_len = max((len(c.get('linescores', []) or []) for c in comp.get('competitors', [])), default=4)
        periods = max(int(safe_float(comp.get('status', {}).get('period', 4), 4.0)), max_ls_len)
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
            return game_rows, player_rows, period_rows

        team_abbs = list(comp_teams.keys())
        boxscore = data.get('boxscore', {})

        if extract_games:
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

    return game_rows, player_rows, period_rows


def fetch_real_season(season: str, start_str: str, end_str: str, extract_players: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start_dt = datetime.strptime(start_str, '%Y-%m-%d')
    end_dt = datetime.strptime(end_str, '%Y-%m-%d')
    if start_dt > end_dt:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    session = create_pooled_session()
    dates_list = []
    curr = start_dt
    while curr <= end_dt:
        dates_list.append(curr.strftime('%Y-%m-%d'))
        curr += timedelta(days=1)

    print(f"Scanning {len(dates_list)} days for real {season} games...")
    events_to_fetch = []
    sb_period_rows = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fetch_scoreboard_date, session, d, season): d for d in dates_list}
        for fut in as_completed(futures):
            evs, prs = fut.result()
            events_to_fetch.extend(evs)
            sb_period_rows.extend(prs)

    if not events_to_fetch:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(sb_period_rows)

    print(f"Downloading {len(events_to_fetch)} real {season} box scores from ESPN...")
    all_game_rows = []
    all_player_rows = []
    all_period_rows = list(sb_period_rows)

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fetch_espn_event_summary, session, eid, d_str, season, extract_players, True, 0.02): eid for eid, d_str in events_to_fetch}
        for fut in as_completed(futures):
            g_rows, p_rows, per_rows = fut.result()
            all_game_rows.extend(g_rows)
            all_player_rows.extend(p_rows)
            all_period_rows.extend(per_rows)

    g_df = pd.DataFrame(all_game_rows)
    if not g_df.empty:
        g_df['GAME_DATE'] = pd.to_datetime(g_df['GAME_DATE'])
    p_df = pd.DataFrame(all_player_rows)
    per_df = pd.DataFrame(all_period_rows)
    if not per_df.empty:
        per_df = per_df.drop_duplicates(subset=['GAME_ID']).reset_index(drop=True)
    return g_df, p_df, per_df


def sync_period_scores(master_df: pd.DataFrame, newly_fetched_periods: list[pd.DataFrame]):
    period_path = config.PROCESSED_DATA_DIR / "period_scores.csv"
    existing_per = pd.read_csv(period_path) if period_path.exists() else pd.DataFrame()
    if not existing_per.empty:
        if 'IS_OT' not in existing_per.columns:
            existing_per = pd.DataFrame()
        else:
            existing_per['GAME_ID'] = clean_game_id_series(existing_per['GAME_ID'])

    parts = []
    if not existing_per.empty:
        parts.append(existing_per)
    for pf in newly_fetched_periods:
        if not pf.empty:
            pf['GAME_ID'] = clean_game_id_series(pf['GAME_ID'])
            parts.append(pf)

    comb = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['GAME_ID']).reset_index(drop=True) if parts else pd.DataFrame()
    known_gids = set(comb['GAME_ID'].astype(str)) if not comb.empty else set()

    home_games = master_df[master_df['HOME_GAME'] == 1][['GAME_ID', 'GAME_DATE', 'SEASON']].drop_duplicates(subset=['GAME_ID']).copy()
    home_games['GAME_ID'] = clean_game_id_series(home_games['GAME_ID'])
    home_games['GAME_DATE_STR'] = pd.to_datetime(home_games['GAME_DATE']).dt.strftime('%Y-%m-%d')
    home_games['IS_MATCHED'] = home_games['GAME_ID'].isin(known_gids)

    master_counts = home_games.groupby('SEASON')['GAME_ID'].nunique().to_dict()
    matched_counts = home_games[home_games['IS_MATCHED']].groupby('SEASON')['GAME_ID'].nunique().to_dict()

    missing = home_games[~home_games['IS_MATCHED']].copy()
    to_backfill = []
    for seas, grp in missing.groupby('SEASON'):
        seas_s = str(seas)
        if seas_s != '2026-27' and master_counts.get(seas_s, 0) > 0:
            if (matched_counts.get(seas_s, 0) / master_counts[seas_s]) >= 0.95:
                continue
        cap = 450 if seas_s != '2026-27' else 500
        for _, r in grp.head(cap).iterrows():
            to_backfill.append((r['GAME_ID'], r['GAME_DATE_STR'], seas_s))

    if to_backfill:
        print(f"Period overlap before backfill: {matched_counts} / {master_counts}; fetching {len(to_backfill)} via /summary...")
        session = create_pooled_session()
        bf_rows = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                ex.submit(fetch_espn_event_summary, session, gid, d_str, seas, False, False, 0.03): gid
                for gid, d_str, seas in to_backfill
            }
            for fut in as_completed(futs):
                _, _, per_rows = fut.result()
                bf_rows.extend(per_rows)
        if bf_rows:
            bf_df = pd.DataFrame(bf_rows)
            bf_df['GAME_ID'] = clean_game_id_series(bf_df['GAME_ID'])
            comb = pd.concat([comb, bf_df], ignore_index=True) if not comb.empty else bf_df
            comb = comb.drop_duplicates(subset=['GAME_ID']).reset_index(drop=True)

    if not comb.empty:
        comb['GAME_ID'] = clean_game_id_series(comb['GAME_ID'])
        comb['GAME_DATE'] = pd.to_datetime(comb['GAME_DATE']).dt.strftime('%Y-%m-%d')
        comb = comb.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
        comb.to_csv(period_path, index=False)
        known_final = set(comb['GAME_ID'])
        matched_final = {str(s): len(set(g['GAME_ID']) & known_final) for s, g in home_games.groupby('SEASON')}
        ot_cnt = int(comb['IS_OT'].sum()) if 'IS_OT' in comb.columns else 0
        print(f"Saved {len(comb)} period rows (matched={matched_final}/{master_counts} | {ot_cnt} OT games) to {period_path}.")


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

    # Keep ONLY real ESPN NBA box scores (GAME_ID starts with '40', purging all legacy '002'/'224'/'225' IDs)
    existing_real_df = pd.DataFrame()
    if output_path.exists():
        raw_existing = pd.read_csv(output_path)
        raw_existing['GAME_ID'] = clean_game_id_series(raw_existing['GAME_ID'])
        raw_existing['GAME_DATE'] = pd.to_datetime(raw_existing['GAME_DATE'])
        existing_real_df = raw_existing[raw_existing['GAME_ID'].str.startswith('40')].copy()

    frames_to_merge = []
    new_frames = []
    new_period_frames = []

    for season, (s_start, s_end) in SEASON_DATE_RANGES.items():
        season_real = existing_real_df[existing_real_df['SEASON'] == season] if not existing_real_df.empty else pd.DataFrame()
        if len(season_real) >= 1900:
            print(f"Real ESPN {season} dataset cached ({len(season_real) // 2} games).")
            frames_to_merge.append(season_real)
        else:
            g_df, _, per_df = fetch_real_season(season, s_start, s_end, extract_players=False)
            if not g_df.empty:
                new_frames.append(g_df)
            if not per_df.empty:
                new_period_frames.append(per_df)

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
        fetch_start_26 = last_dt.strftime('%Y-%m-%d')

    g_26, p_26, per_26 = fetch_real_season('2026-27', fetch_start_26, yesterday_str, extract_players=True)
    if not g_26.empty:
        new_frames.append(g_26)
    if not per_26.empty:
        new_period_frames.append(per_26)

    if not p_26.empty:
        if not existing_p_logs.empty and not needs_p_backfill:
            existing_p_logs['GAME_ID'] = clean_game_id_series(existing_p_logs['GAME_ID'])
            p_26['GAME_ID'] = clean_game_id_series(p_26['GAME_ID'])
            combined_p = pd.concat([existing_p_logs, p_26], ignore_index=True)
            combined_p = combined_p.drop_duplicates(subset=['GAME_ID', 'PLAYER_NAME']).reset_index(drop=True)
        else:
            combined_p = p_26
        combined_p.to_csv(player_logs_path, index=False)
        print(f"Saved {len(combined_p)} real 2026-27 player box score rows.")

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
    print(f"100% REAL ESPN NBA Dataset saved: {len(master) // 2} real games across {master['SEASON'].unique().tolist()}")

    sync_period_scores(master, new_period_frames)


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

PRIOR_Q1_PTS = 28.5
PRIOR_H1_PTS = 56.5
PRIOR_Q1_SHARE = 0.256
PRIOR_H1_SHARE = 0.506
PERIOD_SHRINK_K = 8.0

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


def clean_game_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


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


def add_period_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges multi-season Q1/1H/OT scores by GAME_ID first, then falls back to
    (GAME_DATE +/- 1d, TEAM_ABBREVIATION, PTS, OPP_PTS) so legacy IDs match 100%.
    """
    period_path = config.PROCESSED_DATA_DIR / "period_scores.csv"
    df['GAME_ID'] = clean_game_id_series(df['GAME_ID'])
    df['GAME_DATE_STR'] = pd.to_datetime(df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    df['TEAM_NORM'] = df['TEAM_ABBREVIATION'].map(normalize_team)
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df['TEAM_Q1'] = np.nan
    df['OPP_Q1'] = np.nan
    df['TEAM_1H'] = np.nan
    df['OPP_1H'] = np.nan
    df['IS_OT'] = 0

    if period_path.exists():
        per_df = pd.read_csv(period_path)
        per_df['GAME_ID'] = clean_game_id_series(per_df['GAME_ID'])
        per_df['GAME_DATE_DT'] = pd.to_datetime(per_df['GAME_DATE'])
        per_df['HOME_NORM'] = per_df['HOME_TEAM'].map(normalize_team)
        per_df['AWAY_NORM'] = per_df['AWAY_TEAM'].map(normalize_team)
        if 'IS_OT' not in per_df.columns:
            per_df['IS_OT'] = 0
        per_df['IS_OT'] = pd.to_numeric(per_df['IS_OT'], errors='coerce').fillna(0).astype(int)

        # 1. Direct GAME_ID merge
        by_id = per_df[['GAME_ID', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H', 'IS_OT']].drop_duplicates(subset=['GAME_ID'])
        m1 = pd.merge(df[['GAME_ID', 'HOME_GAME']], by_id, on='GAME_ID', how='left')
        is_home = m1['HOME_GAME'] == 1
        tq1 = np.where(is_home, m1['HOME_Q1'], m1['AWAY_Q1']).astype(float)
        oq1 = np.where(is_home, m1['AWAY_Q1'], m1['HOME_Q1']).astype(float)
        t1h = np.where(is_home, m1['HOME_1H'], m1['AWAY_1H']).astype(float)
        o1h = np.where(is_home, m1['AWAY_1H'], m1['HOME_1H']).astype(float)
        iot = m1['IS_OT'].fillna(0).astype(int).values

        # 2. Score-verified team-date lookup across 0, -1, +1 day offsets for UTC/ET drift
        home_side = per_df[['GAME_DATE_DT', 'HOME_NORM', 'HOME_PTS', 'AWAY_PTS', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H', 'IS_OT']].rename(columns={
            'HOME_NORM': 'TEAM_NORM', 'HOME_PTS': 'P_PTS', 'AWAY_PTS': 'P_OPPS',
            'HOME_Q1': 'FB_TQ1', 'AWAY_Q1': 'FB_OQ1', 'HOME_1H': 'FB_T1H', 'AWAY_1H': 'FB_O1H', 'IS_OT': 'FB_OT'
        })
        away_side = per_df[['GAME_DATE_DT', 'AWAY_NORM', 'AWAY_PTS', 'HOME_PTS', 'AWAY_Q1', 'HOME_Q1', 'AWAY_1H', 'HOME_1H', 'IS_OT']].rename(columns={
            'AWAY_NORM': 'TEAM_NORM', 'AWAY_PTS': 'P_PTS', 'HOME_PTS': 'P_OPPS',
            'AWAY_Q1': 'FB_TQ1', 'HOME_Q1': 'FB_OQ1', 'AWAY_1H': 'FB_T1H', 'HOME_1H': 'FB_O1H', 'IS_OT': 'FB_OT'
        })
        per_team = pd.concat([home_side, away_side], ignore_index=True)
        per_team['P_PTS_INT'] = pd.to_numeric(per_team['P_PTS'], errors='coerce').round().astype('Int64')
        per_team['P_OPPS_INT'] = pd.to_numeric(per_team['P_OPPS'], errors='coerce').round().astype('Int64')

        df_pts_int = pd.to_numeric(df['PTS'], errors='coerce').round().astype('Int64')
        df_opps_int = pd.to_numeric(df['OPP_PTS'], errors='coerce').round().astype('Int64')

        for day_shift in (0, -1, 1):
            missing_mask = np.isnan(tq1)
            if not missing_mask.any():
                break
            shifted = per_team.copy()
            shifted['MATCH_DATE_STR'] = (shifted['GAME_DATE_DT'] + pd.Timedelta(days=day_shift)).dt.strftime('%Y-%m-%d')
            shifted = shifted.drop_duplicates(subset=['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT'])

            probe_df = pd.DataFrame({
                'MATCH_DATE_STR': df['GAME_DATE_STR'],
                'TEAM_NORM': df['TEAM_NORM'],
                'P_PTS_INT': df_pts_int,
                'P_OPPS_INT': df_opps_int,
            })
            m_sh = pd.merge(
                probe_df,
                shifted[['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT', 'FB_TQ1', 'FB_OQ1', 'FB_T1H', 'FB_O1H', 'FB_OT']],
                on=['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT'],
                how='left'
            )
            fill_mask = missing_mask & m_sh['FB_TQ1'].notna().values
            tq1[fill_mask] = m_sh['FB_TQ1'].values[fill_mask]
            oq1[fill_mask] = m_sh['FB_OQ1'].values[fill_mask]
            t1h[fill_mask] = m_sh['FB_T1H'].values[fill_mask]
            o1h[fill_mask] = m_sh['FB_O1H'].values[fill_mask]
            iot[fill_mask] = m_sh['FB_OT'].fillna(0).astype(int).values[fill_mask]

        df['TEAM_Q1'] = tq1
        df['OPP_Q1'] = oq1
        df['TEAM_1H'] = t1h
        df['OPP_1H'] = o1h
        df['IS_OT'] = iot

        matched_games = int(df.loc[df['TEAM_Q1'].notna(), 'GAME_ID'].nunique())
        print(f"Period merge (ID + Score/Date +/-1d): {matched_games}/{df['GAME_ID'].nunique()} games matched.")

    df = df.drop(columns=['GAME_DATE_STR', 'TEAM_NORM'])

    comb_pts = (df['PTS'] + df['OPP_PTS']).replace(0, np.nan)
    df['Q1_SHARE_RAW'] = ((df['TEAM_Q1'] + df['OPP_Q1']) / comb_pts).clip(0.18, 0.34)
    df['H1_SHARE_RAW'] = ((df['TEAM_1H'] + df['OPP_1H']) / comb_pts).clip(0.40, 0.62)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    specs = [
        ('TEAM_Q1', 'Q1_FOR_REC', PRIOR_Q1_PTS),
        ('OPP_Q1', 'Q1_ALW_REC', PRIOR_Q1_PTS),
        ('TEAM_1H', 'H1_FOR_REC', PRIOR_H1_PTS),
        ('OPP_1H', 'H1_ALW_REC', PRIOR_H1_PTS),
        ('Q1_SHARE_RAW', 'Q1_SHARE_REC', PRIOR_Q1_SHARE),
        ('H1_SHARE_RAW', 'H1_SHARE_REC', PRIOR_H1_SHARE),
    ]
    for raw_col, out_col, prior in specs:
        grp = df.groupby(['SEASON', 'TEAM_ID'])[raw_col]
        cnt = grp.transform(lambda x: x.expanding().count().shift(1)).fillna(0.0)
        s_avg = grp.transform(lambda x: x.expanding(min_periods=1).mean().shift(1)).fillna(prior)
        r_10 = grp.transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1)).fillna(s_avg)
        r_5 = grp.transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1)).fillna(r_10)
        raw_blend = 0.35 * s_avg + 0.40 * r_10 + 0.25 * r_5
        df[out_col] = ((cnt * raw_blend + PERIOD_SHRINK_K * prior) / (cnt + PERIOD_SHRINK_K)).round(4)

    return df


def calculate_sos_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Computing v4.5 Winsorized SOS + OREB% + Rest Asymmetry + Q1/1H features...")
    df['GAME_ID'] = clean_game_id_series(df['GAME_ID'])
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df = add_within_season_league_baselines(df)
    df = add_period_rolling_features(df)

    # Winsorize single-game blowout / multi-OT outliers before rolling windows
    df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)

    df['GAMES_7D'] = df.groupby(['SEASON', 'TEAM_ID'])['GAME_DATE'].transform(compute_games_7d)
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    # Join opponent DREB for true OREB%
    opp_reb = df[['GAME_ID', 'TEAM_ID', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_REB',
        'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_reb, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_REB']].drop(columns=['OPP_ID_REB']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for raw_col, out_col in [('ORtg_CLEAN', 'ORtg_10G'), ('DRtg_CLEAN', 'DRtg_10G')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_col] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5)

    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK',
        'ORtg_10G': 'OPP_ORtg_TRAIL',
        'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col, out_name in [('ADJ_ORtg', 'ADJ_ORtg_REC'), ('ADJ_DRtg', 'ADJ_DRtg_REC'), ('eFG_pct', 'eFG_pct_REC'), ('PACE_CLEAN', 'PACE_REC')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_name] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5).round(4)

    for col, out_name in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_name] = (0.50 * r_10 + 0.50 * r_5).round(2)

    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.rolling(10, min_periods=1).mean().shift(1)
        ).round(4)

    df['PACE_10G'] = df.groupby(['SEASON', 'TEAM_ID'])['PACE_CLEAN'].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req_cols = [
        'ADJ_ORtg_REC', 'ADJ_DRtg_REC', 'eFG_pct_REC', 'PACE_REC',
        'ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT',
        'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC', 'OREB_PCT_REC',
        'ORtg_10G', 'PACE_10G'
    ]
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    return df


def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Building matchup dataset with v4.5 Totals + Dedicated 1Q/1H Period features...")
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

    # 2. Orthogonal Totals Features (+ OREB% + Rest Asymmetry)
    matchup_df['EXP_PACE_TOT'] = (matchup_df['HOME_PACE_TOT'] * matchup_df['AWAY_PACE_TOT']) / matchup_df['LEAGUE_PACE']
    h_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    a_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    matchup_df['TOT_EFF_PACE_PROJ'] = (matchup_df['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)

    matchup_df['COMB_FG3A_RATE'] = matchup_df['HOME_FG3A_RATE_REC'] + matchup_df['AWAY_FG3A_RATE_REC']
    matchup_df['COMB_FT_RATE'] = matchup_df['HOME_FT_RATE_REC'] + matchup_df['AWAY_FT_RATE_REC']
    matchup_df['COMB_TOV_RATE'] = matchup_df['HOME_TOV_RATE_REC'] + matchup_df['AWAY_TOV_RATE_REC']
    matchup_df['COMB_OREB_PCT'] = matchup_df['HOME_OREB_PCT_REC'] + matchup_df['AWAY_OREB_PCT_REC']
    matchup_df['MIN_REST'] = np.minimum(matchup_df['HOME_DAYS_REST'], matchup_df['AWAY_DAYS_REST'])
    matchup_df['COMB_GAMES_7D'] = matchup_df['HOME_GAMES_7D'] + matchup_df['AWAY_GAMES_7D']
    matchup_df['PACE_MISMATCH'] = np.abs(matchup_df['HOME_PACE_TOT'] - matchup_df['AWAY_PACE_TOT'])
    matchup_df['HOME_REST_ADV'] = ((matchup_df['HOME_IS_B2B'] == 0) & (matchup_df['AWAY_IS_B2B'] == 1)).astype(float)
    matchup_df['AWAY_REST_ADV'] = ((matchup_df['HOME_IS_B2B'] == 1) & (matchup_df['AWAY_IS_B2B'] == 0)).astype(float)

    # 3. Dedicated 1Q & 1H Matchup Features + Targets
    matchup_df['Q1_MATCHUP_PROJ'] = (
        0.5 * (matchup_df['HOME_Q1_FOR_REC'] + matchup_df['AWAY_Q1_ALW_REC']) +
        0.5 * (matchup_df['AWAY_Q1_FOR_REC'] + matchup_df['HOME_Q1_ALW_REC'])
    )
    matchup_df['H1_MATCHUP_PROJ'] = (
        0.5 * (matchup_df['HOME_H1_FOR_REC'] + matchup_df['AWAY_H1_ALW_REC']) +
        0.5 * (matchup_df['AWAY_H1_FOR_REC'] + matchup_df['HOME_H1_ALW_REC'])
    )
    matchup_df['COMB_Q1_SHARE'] = 0.5 * (matchup_df['HOME_Q1_SHARE_REC'] + matchup_df['AWAY_Q1_SHARE_REC'])
    matchup_df['COMB_H1_SHARE'] = 0.5 * (matchup_df['HOME_H1_SHARE_REC'] + matchup_df['AWAY_H1_SHARE_REC'])
    matchup_df['TOT_Q1_PACE_IMPLIED'] = matchup_df['TOT_EFF_PACE_PROJ'] * matchup_df['COMB_Q1_SHARE']
    matchup_df['TOT_H1_PACE_IMPLIED'] = matchup_df['TOT_EFF_PACE_PROJ'] * matchup_df['COMB_H1_SHARE']

    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']
    matchup_df['TARGET_1Q_TOTAL'] = matchup_df['HOME_TEAM_Q1'] + matchup_df['AWAY_TEAM_Q1']
    matchup_df['TARGET_1H_TOTAL'] = matchup_df['HOME_TEAM_1H'] + matchup_df['AWAY_TEAM_1H']
    matchup_df['IS_OT'] = np.maximum(
        matchup_df.get('HOME_IS_OT', 0),
        matchup_df.get('AWAY_IS_OT', 0)
    ).astype(int)

    cols_to_drop = [
        'HOME_HOME_GAME', 'AWAY_HOME_GAME', 'HOME_MATCHUP', 'AWAY_MATCHUP',
        'HOME_PREV_GAME_DATE', 'AWAY_PREV_GAME_DATE', 'HOME_IS_OT', 'AWAY_IS_OT'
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
    q1_valid = int(matchup_df['TARGET_1Q_TOTAL'].notna().sum()) if 'TARGET_1Q_TOTAL' in matchup_df.columns else 0
    ot_cnt = int(matchup_df['IS_OT'].sum()) if 'IS_OT' in matchup_df.columns else 0
    print(f"v4.5 + Period features saved ({len(matchup_df)} real matchups | {q1_valid} with Q1/1H targets | {ot_cnt} OT games).")


if __name__ == "__main__":
    main()
```

---

## FILE: `model.py`

```python
import json
import re
import pandas as pd
import numpy as np
import pickle
from scipy.stats import t as student_t, norm
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, brier_score_loss, log_loss
import config

RECENCY_WEIGHT_CURR = 2.5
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
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def define_1q_total_features():
    return [
        'HOME_Q1_FOR_REC', 'HOME_Q1_ALW_REC', 'AWAY_Q1_FOR_REC', 'AWAY_Q1_ALW_REC',
        'Q1_MATCHUP_PROJ', 'COMB_Q1_SHARE', 'TOT_Q1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def define_1h_total_features():
    return [
        'HOME_H1_FOR_REC', 'HOME_H1_ALW_REC', 'AWAY_H1_FOR_REC', 'AWAY_H1_ALW_REC',
        'H1_MATCHUP_PROJ', 'COMB_H1_SHARE', 'TOT_H1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def make_recency_weights(seasons: pd.Series) -> np.ndarray:
    mid_wt = 1.0 + 0.35 * (RECENCY_WEIGHT_CURR - 1.0)
    return np.where(seasons == '2026-27', RECENCY_WEIGHT_CURR, np.where(seasons == '2025-26', mid_wt, 1.0))


def fit_weighted_ridge_pipeline(X: pd.DataFrame, y: pd.Series, alphas: np.ndarray, sample_weight: np.ndarray) -> Pipeline:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_scaled, y, sample_weight=sample_weight)
    return Pipeline([('scaler', scaler), ('ridgecv', ridge)])


def calculate_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    df_eval = df.copy()
    df_eval['BASELINE_HOME_PTS'] = df_eval['HOME_ORtg_10G'] * (df_eval['HOME_PACE_10G'] / 100.0)
    df_eval['BASELINE_AWAY_PTS'] = df_eval['AWAY_ORtg_10G'] * (df_eval['AWAY_PACE_10G'] / 100.0)
    df_eval['BASELINE_TOTAL'] = df_eval['BASELINE_HOME_PTS'] + df_eval['BASELINE_AWAY_PTS']
    df_eval['BASELINE_SPREAD'] = df_eval['BASELINE_HOME_PTS'] - df_eval['BASELINE_AWAY_PTS']
    return df_eval


def american_to_prob_vec(odds: np.ndarray) -> np.ndarray:
    out = np.full(len(odds), np.nan, dtype=float)
    neg = odds < 0
    pos = odds > 0
    out[neg] = np.abs(odds[neg]) / (np.abs(odds[neg]) + 100.0)
    out[pos] = 100.0 / (odds[pos] + 100.0)
    return out


def fit_heavy_tail_distributions(df: pd.DataFrame, oof_sp: np.ndarray, oof_tot: np.ndarray) -> dict:
    """Fits Student-t for spreads and a 2-component Regulation(Student-t) + OT(Normal) mixture for totals."""
    sp_res = df['TARGET_SPREAD'].values - oof_sp
    sp_df_fit, _, sp_scale_fit = student_t.fit(sp_res, floc=0.0)
    sp_df_val = float(np.clip(sp_df_fit, 4.0, 50.0))
    sp_scale_val = float(np.clip(sp_scale_fit, 9.0, 18.0))

    tot_res = df['TARGET_TOTAL_PTS'].values - oof_tot
    min_arr = np.full(len(df), 240.0)
    if 'HOME_MIN_NUM' in df.columns:
        min_arr = pd.to_numeric(df['HOME_MIN_NUM'], errors='coerce').fillna(240.0).values
    elif 'HOME_MIN' in df.columns:
        min_arr = pd.to_numeric(df['HOME_MIN'], errors='coerce').fillna(240.0).values

    ot_flag = (pd.to_numeric(df['IS_OT'], errors='coerce').fillna(0).values == 1) if 'IS_OT' in df.columns else np.zeros(len(df), dtype=bool)
    is_ot = ot_flag | (min_arr > 245.0)
    n_ot = int(is_ot.sum())
    if n_ot >= 15 and int((~is_ot).sum()) >= 50:
        p_ot = float(np.clip(n_ot / len(df), 0.02, 0.12))
        reg_res = tot_res[~is_ot]
        ot_res = tot_res[is_ot]
        reg_mean = float(np.mean(reg_res))
        reg_res_centered = reg_res - reg_mean
        rt_df, _, rt_scale = student_t.fit(reg_res_centered, floc=0.0)
        reg_tot_df = float(np.clip(rt_df, 4.0, 50.0))
        reg_tot_scale = float(np.clip(rt_scale, 10.0, 22.0))
        ot_mean_add = float(np.clip(np.mean(ot_res) - reg_mean, 10.0, 38.0))
        ot_tot_sd = float(np.clip(np.std(ot_res, ddof=1), 12.0, 30.0))
    else:
        p_ot = 0.058
        rt_df, _, rt_scale = student_t.fit(tot_res, floc=0.0)
        reg_tot_df = float(np.clip(rt_df, 4.0, 50.0))
        reg_tot_scale = float(np.clip(rt_scale, 10.0, 22.0))
        ot_mean_add = 22.0
        ot_tot_sd = 18.0

    tot_sd_gauss = float(np.std(tot_res, ddof=1))
    y_p15 = (tot_res > 15.0).astype(int)
    g_p15 = np.full(len(tot_res), float(np.clip(norm.sf(15.0, loc=0.0, scale=tot_sd_gauss), 1e-4, 1 - 1e-4)))
    m_p15_val = 1.0 - ((1.0 - p_ot) * student_t.cdf(15.0 / reg_tot_scale, df=reg_tot_df) + p_ot * norm.cdf((15.0 - ot_mean_add) / ot_tot_sd))
    m_p15 = np.full(len(tot_res), float(np.clip(m_p15_val, 1e-4, 1 - 1e-4)))
    ll_gauss_t15 = float(log_loss(y_p15, g_p15))
    ll_mix_t15 = float(log_loss(y_p15, m_p15))

    return {
        'sp_df': round(sp_df_val, 2),
        'sp_scale': round(sp_scale_val, 3),
        'p_ot': round(p_ot, 4),
        'ot_mean_add': round(ot_mean_add, 2),
        'reg_tot_df': round(reg_tot_df, 2),
        'reg_tot_scale': round(reg_tot_scale, 3),
        'ot_tot_sd': round(ot_tot_sd, 3),
        'll_gauss_tail15': round(ll_gauss_t15, 4),
        'll_mix_tail15': round(ll_mix_t15, 4),
        'n_ot_games': n_ot
    }


def learn_injury_multipliers() -> dict:
    """
    Learns empirical point-spread and total injury impact multipliers from historical_projections.csv.
    Uses RAW_SPREAD / RAW_TOTAL directly when logged (zero feedback loop), falling back to legacy
    1.25 / 0.55 reversal ONLY on older rows logged prior to Upgrade #5.
    """
    defaults = {
        'mult_spread_inj': 0.50,
        'mult_total_inj': 0.35,
        'k_sp_unclipped': None,
        'k_tot_unclipped': None,
        'n_inj_games': 0,
        'spread_inj_rmse_raw': None,
        'spread_inj_rmse_adj': None,
        'total_inj_rmse_raw': None,
        'total_inj_rmse_adj': None
    }
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    if not hist_path.exists():
        return defaults

    try:
        h = pd.read_csv(hist_path)
        g = h[h['ACTUAL_SPREAD'].notna() & h['ACTUAL_TOTAL'].notna() & h['PROJ_SPREAD'].notna() & h['PROJ_TOTAL'].notna()].copy()
        if len(g) < 60:
            return defaults

        w_ded = [1.00, 0.85, 0.70, 0.50]
        w_ret = [1.00, 0.70, 0.50]

        sp_xs, sp_ys = [], []
        tot_xs, tot_ys = [], []

        for _, r in g.iterrows():
            if pd.notna(r.get('INJ_SPREAD_ADJ')) and pd.notna(r.get('INJ_TOTAL_ADJ')):
                x_sp_eff = float(r['INJ_SPREAD_ADJ'])
                x_tot_eff = float(r['INJ_TOTAL_ADJ'])
            else:
                notes = str(r.get('INJURY_NOTES', ''))
                if not notes or notes in ('nan', 'None', 'No Fresh Lineup Impacts'):
                    continue
                home_abb = normalize_team(r.get('HOME_TEAM', ''))
                away_abb = normalize_team(r.get('AWAY_TEAM', ''))
                if not home_abb or not away_abb:
                    continue

                h_d = h_r = a_d = a_r = 0.0
                for block in notes.split(' ; '):
                    if ':' not in block:
                        continue
                    tm, pls = block.split(':', 1)
                    t_clean = normalize_team(tm.strip())
                    deds = [float(x) for x in re.findall(r'\(-\s*([0-9.]+)\)', pls)]
                    boosts = [float(x) for x in re.findall(r'\(\+\s*([0-9.]+)\)', pls)]
                    td = min(sum(d * (w_ded[i] if i < len(w_ded) else 0.30) for i, d in enumerate(sorted(deds, reverse=True))), 8.5)
                    tb = min(sum(b * (w_ret[i] if i < len(w_ret) else 0.30) for i, b in enumerate(sorted(boosts, reverse=True))), 5.0)
                    if t_clean == home_abb:
                        h_d, h_r = td, tb
                    elif t_clean == away_abb:
                        a_d, a_r = td, tb

                x_sp_eff = (a_d - a_r) - (h_d - h_r)
                x_tot_eff = (h_r + a_r) - (h_d + a_d)

            if abs(x_sp_eff) <= 0.1 and abs(x_tot_eff) <= 0.1:
                continue

            # Prefer explicit RAW_SPREAD / RAW_TOTAL (feedback-loop-free!)
            if pd.notna(r.get('RAW_SPREAD')):
                raw_sp_base = float(r['RAW_SPREAD'])
            else:
                raw_sp_base = float(r['PROJ_SPREAD']) - 1.25 * x_sp_eff

            if pd.notna(r.get('RAW_TOTAL')):
                raw_tot_base = float(r['RAW_TOTAL'])
            else:
                raw_tot_base = float(r['PROJ_TOTAL']) - 0.55 * x_tot_eff

            sp_xs.append(x_sp_eff)
            sp_ys.append(float(r['ACTUAL_SPREAD']) - raw_sp_base)
            tot_xs.append(x_tot_eff)
            tot_ys.append(float(r['ACTUAL_TOTAL']) - raw_tot_base)

        n_inj = len(sp_xs)
        if n_inj < 40:
            return defaults

        sp_x = np.array(sp_xs)
        sp_y = np.array(sp_ys)
        tot_x = np.array(tot_xs)
        tot_y = np.array(tot_ys)

        # Bayesian Ridge closed-form: k* = (sum(x*y) + lambda*k0) / (sum(x^2) + lambda)
        lambda_reg = 25.0
        k_sp_hat = float((np.sum(sp_x * sp_y) + lambda_reg * 0.50) / (np.sum(sp_x ** 2) + lambda_reg))
        k_tot_hat = float((np.sum(tot_x * tot_y) + lambda_reg * 0.35) / (np.sum(tot_x ** 2) + lambda_reg))

        k_sp_final = round(float(np.clip(k_sp_hat, 0.0, 1.50)), 3)
        k_tot_final = round(float(np.clip(k_tot_hat, 0.0, 0.90)), 3)

        sp_rmse_raw = round(float(np.sqrt(np.mean(sp_y ** 2))), 2)
        sp_rmse_adj = round(float(np.sqrt(np.mean((sp_y - k_sp_final * sp_x) ** 2))), 2)
        tot_rmse_raw = round(float(np.sqrt(np.mean(tot_y ** 2))), 2)
        tot_rmse_adj = round(float(np.sqrt(np.mean((tot_y - k_tot_final * tot_x) ** 2))), 2)

        defaults.update({
            'mult_spread_inj': k_sp_final,
            'mult_total_inj': k_tot_final,
            'k_sp_unclipped': round(k_sp_hat, 3),
            'k_tot_unclipped': round(k_tot_hat, 3),
            'n_inj_games': n_inj,
            'spread_inj_rmse_raw': sp_rmse_raw,
            'spread_inj_rmse_adj': sp_rmse_adj,
            'total_inj_rmse_raw': tot_rmse_raw,
            'total_inj_rmse_adj': tot_rmse_adj
        })
    except Exception as e:
        print(f"Notice learning injury multipliers: {e}")

    return defaults


def learn_market_weights() -> dict:
    """Learns 5-fold CV optimal market-vs-model blend weights from real Vegas lines in historical_projections.csv."""
    defaults = {
        'w_sp': 0.40, 'w_tot': 0.45, 'w_ml': 0.40,
        'n_sp_lines': 0, 'n_tot_lines': 0, 'n_ml_lines': 0,
        'w_sp_same_su': 0.45, 'w_sp_su_flip': 0.20,
        'sp_mse_book': None, 'sp_mse_blend': None,
        'tot_mse_book': None, 'tot_mse_blend': None,
        'ml_ll_book': None, 'ml_ll_blend': None
    }
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    if not hist_path.exists():
        return defaults
    try:
        h = pd.read_csv(hist_path)
        g = h[h['ACTUAL_TOTAL'].notna()].copy()
        if len(g) < 50:
            return defaults

        grid = np.linspace(0.05, 0.85, 33)

        def cv_best_mse_weight(y, mkt, mdl, anchor=0.40, reg=0.35):
            if len(y) < 40:
                return anchor, None, None
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            oof_pred = np.zeros(len(y), dtype=float)
            ws = []
            for tr, va in kf.split(y):
                diff_tr = mdl[tr] - mkt[tr]
                losses = [float(np.mean((y[tr] - (mkt[tr] + w * diff_tr)) ** 2)) + reg * ((w - anchor) ** 2) for w in grid]
                wb = float(grid[int(np.argmin(losses))])
                ws.append(wb)
                oof_pred[va] = mkt[va] + wb * (mdl[va] - mkt[va])
            w_final = round(float(np.mean(ws)), 3)
            mse_book = round(float(np.mean((y - mkt) ** 2)), 2)
            mse_blend = round(float(np.mean((y - oof_pred) ** 2)), 2)
            return w_final, mse_book, mse_blend

        # 1. Spreads
        sp_valid = g[
            g['ACTUAL_SPREAD'].notna() &
            g['BOOK_HOME_SPREAD'].notna() &
            g['PROJ_SPREAD'].notna() &
            (~g['BOOK_SPREAD_STR'].astype(str).isin(['N/A', 'nan', 'None']))
        ].copy()
        if len(sp_valid) >= 40:
            y_sp = sp_valid['ACTUAL_SPREAD'].astype(float).values
            mkt_sp = sp_valid['BOOK_HOME_SPREAD'].astype(float).values
            mdl_sp = sp_valid['PROJ_SPREAD'].astype(float).values
            w_sp, sp_mb, sp_mbl = cv_best_mse_weight(y_sp, mkt_sp, mdl_sp, anchor=0.40, reg=0.40)
            defaults.update({'w_sp': w_sp, 'n_sp_lines': int(len(sp_valid)), 'sp_mse_book': sp_mb, 'sp_mse_blend': sp_mbl})

            same_su = ((mkt_sp > 0) & (mdl_sp > 0)) | ((mkt_sp < 0) & (mdl_sp < 0))
            su_flip = ((mkt_sp > 0) & (mdl_sp < 0)) | ((mkt_sp < 0) & (mdl_sp > 0))
            if same_su.sum() >= 30:
                ws1, _, _ = cv_best_mse_weight(y_sp[same_su], mkt_sp[same_su], mdl_sp[same_su], anchor=0.45, reg=0.40)
                defaults['w_sp_same_su'] = ws1
            if su_flip.sum() >= 30:
                ws2, _, _ = cv_best_mse_weight(y_sp[su_flip], mkt_sp[su_flip], mdl_sp[su_flip], anchor=0.25, reg=0.40)
                defaults['w_sp_su_flip'] = ws2

        # 2. Totals (v2.5+ only for honest current-engine weight)
        tot_valid = g[
            (g['GAME_DATE'].astype(str) >= V25_START_DATE) &
            g['ACTUAL_TOTAL'].notna() &
            g['BOOK_TOTAL'].notna() &
            g['PROJ_TOTAL'].notna()
        ].copy()
        if len(tot_valid) >= 40:
            y_t = tot_valid['ACTUAL_TOTAL'].astype(float).values
            mkt_t = tot_valid['BOOK_TOTAL'].astype(float).values
            mdl_t = tot_valid['PROJ_TOTAL'].astype(float).values
            w_tot, t_mb, t_mbl = cv_best_mse_weight(y_t, mkt_t, mdl_t, anchor=0.45, reg=0.50)
            defaults.update({'w_tot': w_tot, 'n_tot_lines': int(len(tot_valid)), 'tot_mse_book': t_mb, 'tot_mse_blend': t_mbl})

        # 3. Moneyline (Log-Loss optimal vig-free blend)
        ml_valid = g[
            g['ACTUAL_SPREAD'].notna() & (g['ACTUAL_SPREAD'] != 0) &
            g['BOOK_HOME_ML'].notna() & g['BOOK_AWAY_ML'].notna() &
            g['HOME_WIN_PROB'].notna()
        ].copy()
        if len(ml_valid) >= 40:
            h_imp = american_to_prob_vec(ml_valid['BOOK_HOME_ML'].astype(float).values)
            a_imp = american_to_prob_vec(ml_valid['BOOK_AWAY_ML'].astype(float).values)
            ok = (~np.isnan(h_imp)) & (~np.isnan(a_imp)) & ((h_imp + a_imp) > 0)
            if ok.sum() >= 40:
                p_mkt = (h_imp[ok] / (h_imp[ok] + a_imp[ok]))
                p_mdl = np.clip(ml_valid['HOME_WIN_PROB'].astype(float).values[ok] / 100.0, 0.01, 0.99)
                y_win = (ml_valid['ACTUAL_SPREAD'].astype(float).values[ok] > 0).astype(int)
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                oof_p = np.zeros(len(y_win), dtype=float)
                ws_ml = []
                for tr, va in kf.split(y_win):
                    losses = [
                        float(log_loss(y_win[tr], np.clip(w * p_mdl[tr] + (1.0 - w) * p_mkt[tr], 1e-4, 1 - 1e-4))) + 0.005 * ((w - 0.40) ** 2)
                        for w in grid
                    ]
                    wb = float(grid[int(np.argmin(losses))])
                    ws_ml.append(wb)
                    oof_p[va] = np.clip(wb * p_mdl[va] + (1.0 - wb) * p_mkt[va], 1e-4, 1 - 1e-4)
                defaults['w_ml'] = round(float(np.mean(ws_ml)), 3)
                defaults['n_ml_lines'] = int(len(y_win))
                defaults['ml_ll_book'] = round(float(log_loss(y_win, np.clip(p_mkt, 1e-4, 1 - 1e-4))), 4)
                defaults['ml_ll_blend'] = round(float(log_loss(y_win, oof_p)), 4)
    except Exception as e:
        print(f"Notice learning market weights: {e}")
    return defaults


def train_and_evaluate_period_models(df: pd.DataFrame, eval_total_model, oof_prod_total: np.ndarray) -> dict:
    """
    Trains dedicated 1Q_TOT and 1H_TOT RidgeCV models with high regularization, benchmarks strictly
    out-of-sample vs naive 0.258*TOT / 0.508*TOT, auto-gates deployment, and fits empirical OOF Student-t.
    """
    stats = {
        'q1_tot_sd': 8.0, 'q1_tot_df': 24.0, 'q1_tot_scale': 7.8,
        'h1_tot_sd': 11.2, 'h1_tot_df': 24.0, 'h1_tot_scale': 10.9,
        'q1_eval_rmse': None, 'q1_naive_rmse': None, 'q1_eval_mae': None, 'q1_model_active': False,
        'h1_eval_rmse': None, 'h1_naive_rmse': None, 'h1_eval_mae': None, 'h1_model_active': False,
        'n_period_games': 0
    }
    q1_feats = define_1q_total_features()
    h1_feats = define_1h_total_features()
    needed = list(set(q1_feats + h1_feats + ['TARGET_1Q_TOTAL', 'TARGET_1H_TOTAL']))
    if not all(c in df.columns for c in needed):
        return stats

    df_work = df.copy()
    df_work['_OOF_FULL_TOT'] = oof_prod_total
    p_df = df_work.dropna(subset=needed).reset_index(drop=True)
    if len(p_df) < 120:
        return stats

    stats['n_period_games'] = int(len(p_df))
    alphas_p = np.logspace(2.2, 4.8, 30)
    total_feats = define_total_features()

    p_train = p_df[p_df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    p_test = p_df[p_df['SEASON'].isin(config.TEST_SEASONS)].copy()

    use_q1_model = False
    use_h1_model = False
    if len(p_train) >= 120 and len(p_test) >= 100:
        eval_q1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_p))
        eval_q1.fit(p_train[q1_feats], p_train['TARGET_1Q_TOTAL'])
        pred_q1_te = eval_q1.predict(p_test[q1_feats])

        eval_h1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_p))
        eval_h1.fit(p_train[h1_feats], p_train['TARGET_1H_TOTAL'])
        pred_h1_te = eval_h1.predict(p_test[h1_feats])

        full_tot_te = eval_total_model.predict(p_test[total_feats])
        q1_naive_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1Q_TOTAL'], 0.258 * full_tot_te)))
        q1_eval_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1Q_TOTAL'], pred_q1_te)))
        h1_naive_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1H_TOTAL'], 0.508 * full_tot_te)))
        h1_eval_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1H_TOTAL'], pred_h1_te)))

        use_q1_model = q1_eval_rmse <= q1_naive_rmse
        use_h1_model = h1_eval_rmse <= h1_naive_rmse

        stats['q1_naive_rmse'] = round(q1_naive_rmse, 3)
        stats['q1_eval_rmse'] = round(q1_eval_rmse, 3)
        stats['q1_eval_mae'] = round(float(np.mean(np.abs(p_test['TARGET_1Q_TOTAL'] - pred_q1_te))), 3)
        stats['q1_model_active'] = use_q1_model

        stats['h1_naive_rmse'] = round(h1_naive_rmse, 3)
        stats['h1_eval_rmse'] = round(h1_eval_rmse, 3)
        stats['h1_eval_mae'] = round(float(np.mean(np.abs(p_test['TARGET_1H_TOTAL'] - pred_h1_te))), 3)
        stats['h1_model_active'] = use_h1_model

    w_p = make_recency_weights(p_df['SEASON'])
    oof_q1_ridge = np.zeros(len(p_df), dtype=float)
    oof_h1_ridge = np.zeros(len(p_df), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)
    for tr_idx, va_idx in kf.split(p_df):
        f_q1 = fit_weighted_ridge_pipeline(p_df.iloc[tr_idx][q1_feats], p_df.iloc[tr_idx]['TARGET_1Q_TOTAL'], alphas_p, w_p[tr_idx])
        f_h1 = fit_weighted_ridge_pipeline(p_df.iloc[tr_idx][h1_feats], p_df.iloc[tr_idx]['TARGET_1H_TOTAL'], alphas_p, w_p[tr_idx])
        oof_q1_ridge[va_idx] = f_q1.predict(p_df.iloc[va_idx][q1_feats])
        oof_h1_ridge[va_idx] = f_h1.predict(p_df.iloc[va_idx][h1_feats])

    oof_q1_used = oof_q1_ridge if use_q1_model else (0.258 * p_df['_OOF_FULL_TOT'].values)
    oof_h1_used = oof_h1_ridge if use_h1_model else (0.508 * p_df['_OOF_FULL_TOT'].values)

    q1_res = p_df['TARGET_1Q_TOTAL'].values - oof_q1_used
    h1_res = p_df['TARGET_1H_TOTAL'].values - oof_h1_used

    q1_sd = float(np.clip(np.std(q1_res, ddof=1), 6.0, 12.0))
    q1_df_fit, _, q1_sc_fit = student_t.fit(q1_res, floc=0.0)
    h1_sd = float(np.clip(np.std(h1_res, ddof=1), 8.5, 16.0))
    h1_df_fit, _, h1_sc_fit = student_t.fit(h1_res, floc=0.0)

    stats.update({
        'q1_tot_sd': round(q1_sd, 3),
        'q1_tot_df': round(float(np.clip(q1_df_fit, 4.0, 50.0)), 2),
        'q1_tot_scale': round(float(np.clip(q1_sc_fit, 5.5, 11.5)), 3),
        'h1_tot_sd': round(h1_sd, 3),
        'h1_tot_df': round(float(np.clip(h1_df_fit, 4.0, 50.0)), 2),
        'h1_tot_scale': round(float(np.clip(h1_sc_fit, 8.0, 15.0)), 3),
    })

    q1_pkl = config.MODELS_DIR / 'model_1q_total.pkl'
    h1_pkl = config.MODELS_DIR / 'model_1h_total.pkl'
    if use_q1_model:
        prod_q1 = fit_weighted_ridge_pipeline(p_df[q1_feats], p_df['TARGET_1Q_TOTAL'], alphas_p, w_p)
        with open(q1_pkl, 'wb') as f:
            pickle.dump(prod_q1, f)
    elif q1_pkl.exists():
        q1_pkl.unlink()

    if use_h1_model:
        prod_h1 = fit_weighted_ridge_pipeline(p_df[h1_feats], p_df['TARGET_1H_TOTAL'], alphas_p, w_p)
        with open(h1_pkl, 'wb') as f:
            pickle.dump(prod_h1, f)
    elif h1_pkl.exists():
        h1_pkl.unlink()

    return stats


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

    alphas_sp = np.logspace(1.0, 4.0, 35)
    alphas_tot = np.logspace(0, 3.5, 35)

    # 1. Spread Model Evaluation
    eval_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_spread.fit(train_df[spread_feats], train_df['TARGET_SPREAD'])

    # 2. v4.5 Totals Evaluation (Winsorized + OREB% + Rest Asymmetry)
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])

    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_spread.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])

    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))

    act_sp_sd_25 = float(np.std(test_df['TARGET_SPREAD'], ddof=1))
    act_tot_sd_25 = float(np.std(test_df['TARGET_TOTAL_PTS'], ddof=1))

    eval_spread_sd = float(np.std(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'], ddof=1))
    eval_total_sd = float(np.std(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'], ddof=1))
    eval_spread_mae = float(np.mean(np.abs(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'])))
    eval_total_mae = float(np.mean(np.abs(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'])))

    # 3. Strictly Out-of-Sample Brier Evaluation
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

    # 4. Production Fit (Recency-Weighted Totals + Full Spread Fit + OOF Heavy-Tail Calibration)
    prod_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_spread.fit(df[spread_feats], df['TARGET_SPREAD'])

    w_all = make_recency_weights(df['SEASON'])
    prod_total = fit_weighted_ridge_pipeline(df[total_feats], df['TARGET_TOTAL_PTS'], alphas_tot, w_all)

    oof_prod_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        df[spread_feats],
        df['TARGET_SPREAD'],
        cv=5
    )

    oof_prod_total = np.zeros(len(df), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)
    for tr_idx, va_idx in kf.split(df):
        fold_tot = fit_weighted_ridge_pipeline(
            df.iloc[tr_idx][total_feats],
            df.iloc[tr_idx]['TARGET_TOTAL_PTS'],
            alphas_tot,
            w_all[tr_idx]
        )
        oof_prod_total[va_idx] = fold_tot.predict(df.iloc[va_idx][total_feats])

    prod_spread_sd = float(np.std(df['TARGET_SPREAD'].values - oof_prod_spread, ddof=1))
    prod_total_sd = float(np.std(df['TARGET_TOTAL_PTS'].values - oof_prod_total, ddof=1))

    tail_stats = fit_heavy_tail_distributions(df, oof_prod_spread, oof_prod_total)
    mkt_weights = learn_market_weights()
    inj_multipliers = learn_injury_multipliers()
    period_stats = train_and_evaluate_period_models(df, eval_total, oof_prod_total)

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
        'n_prod_games': int(len(df)),
        **tail_stats,
        **mkt_weights,
        **inj_multipliers,
        **period_stats
    }
    with open(config.MODELS_DIR / 'calibration_stats.json', 'w', encoding='utf-8') as f:
        json.dump(calib_stats, f, indent=2)

    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v6.0 True Calibration & Market-Weight Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games | Actual SD -> SP: `{act_sp_sd_25:.2f}`, TOT: `{act_tot_sd_25:.2f}`)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday *(Totals 2.5x recency-weighted)*\n\n")
        f.write("### Direct Point Spread / Margin (RMSE & Student-t Tails)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **Spread Model:** {m_spd_rmse:.2f} points (MAE: {eval_spread_mae:.2f} | OOF SD: {prod_spread_sd:.2f})\n")
        f.write(f"- **Fitted Student-t:** `df = {tail_stats['sp_df']}` | `scale = {tail_stats['sp_scale']}`\n\n")
        f.write("### Winsorized Orthogonal Totals (Reg Student-t + OT Mixture)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **Total Model:** {m_tot_rmse:.2f} points (MAE: {eval_total_mae:.2f} | OOF SD: {prod_total_sd:.2f})\n")
        f.write(f"- **OT Mixture ({tail_stats['n_ot_games']} OT games):** `p_ot = {tail_stats['p_ot']*100:.1f}%` | `ot_add = +{tail_stats['ot_mean_add']:.1f} pts` | `reg_df = {tail_stats['reg_tot_df']}` | `reg_scale = {tail_stats['reg_tot_scale']}` | `ot_sd = {tail_stats['ot_tot_sd']}`\n")
        f.write(f"- **+15 pt Right-Tail Log-Loss:** Gaussian `{tail_stats['ll_gauss_tail15']}` vs OT-Mixture `{tail_stats['ll_mix_tail15']}`\n\n")
        f.write("### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV Gate)\n")
        f.write(f"- **Period Sample:** {period_stats['n_period_games']} real games\n")
        f.write(f"- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `{period_stats['q1_naive_rmse']}` vs Ridge `{period_stats['q1_eval_rmse']}` (Active: `{period_stats['q1_model_active']}` | MAE: `{period_stats['q1_eval_mae']}` | OOF SD: `{period_stats['q1_tot_sd']}` | t df=`{period_stats['q1_tot_df']}`, scale=`{period_stats['q1_tot_scale']}`)\n")
        f.write(f"- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `{period_stats['h1_naive_rmse']}` vs Ridge `{period_stats['h1_eval_rmse']}` (Active: `{period_stats['h1_model_active']}` | MAE: `{period_stats['h1_eval_mae']}` | OOF SD: `{period_stats['h1_tot_sd']}` | t df=`{period_stats['h1_tot_df']}`, scale=`{period_stats['h1_tot_scale']}`)\n\n")
        f.write("### Empirical Injury Replacement Multipliers (Ridge Bayesian Closed-Form)\n")
        f.write(f"- **Sample:** {inj_multipliers['n_inj_games']} games with lineup adjustments\n")
        f.write(f"- **Spread Multiplier:** `k_sp = {inj_multipliers['mult_spread_inj']}` *(unclipped: `{inj_multipliers['k_sp_unclipped']}` | RMSE raw: `{inj_multipliers['spread_inj_rmse_raw']}` -> adj: `{inj_multipliers['spread_inj_rmse_adj']}`)*\n")
        f.write(f"- **Total Multiplier:** `k_tot = {inj_multipliers['mult_total_inj']}` *(unclipped: `{inj_multipliers['k_tot_unclipped']}` | RMSE raw: `{inj_multipliers['total_inj_rmse_raw']}` -> adj: `{inj_multipliers['total_inj_rmse_adj']}`)*\n\n")
        f.write("### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)\n")
        f.write(f"- **Spread (`n={mkt_weights['n_sp_lines']}`):** `w_sp = {mkt_weights['w_sp']}` *(MSE Book: `{mkt_weights['sp_mse_book']}` -> Blend: `{mkt_weights['sp_mse_blend']}`)* | Diagnostic: Same-SU `{mkt_weights['w_sp_same_su']}` vs SU-Flip `{mkt_weights['w_sp_su_flip']}`\n")
        f.write(f"- **Totals (`n={mkt_weights['n_tot_lines']}`, v2.5+):** `w_tot = {mkt_weights['w_tot']}` *(MSE Book: `{mkt_weights['tot_mse_book']}` -> Blend: `{mkt_weights['tot_mse_blend']}`)*\n")
        f.write(f"- **Moneyline (`n={mkt_weights['n_ml_lines']}`):** `w_ml = {mkt_weights['w_ml']}` *(Log-Loss Book: `{mkt_weights['ml_ll_book']}` -> Blend: `{mkt_weights['ml_ll_blend']}`)*\n\n")
        f.write("### Empirical Win Probability Calibration\n")
        f.write(f"- **Out-of-Sample Brier Score:** {oof_brier:.4f}\n\n")
        f.write(f"*Learned Alphas -> Spread: {prod_spread.named_steps['ridgecv'].alpha_:.1f} | Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")

    print(
        f"v6.0 Models trained ({len(df)} games) | Spread RMSE: {m_spd_rmse:.2f} (t df={tail_stats['sp_df']}) | "
        f"Total RMSE: {m_tot_rmse:.2f} (OT={tail_stats['p_ot']*100:.1f}%) | "
        f"Inj Multipliers: SP={inj_multipliers['mult_spread_inj']} (raw {inj_multipliers['k_sp_unclipped']}), TOT={inj_multipliers['mult_total_inj']} (raw {inj_multipliers['k_tot_unclipped']}) | "
        f"Learned w: SP={mkt_weights['w_sp']}, TOT={mkt_weights['w_tot']}, ML={mkt_weights['w_ml']}"
    )


if __name__ == "__main__":
    train_and_evaluate()
```

---

## FILE: `injuries.py`

```python
import io
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pdfplumber
import requests

import config

TIMEZONE_ET = ZoneInfo("America/New_York")

NBA_INJURY_INDEX_URL = "https://official.nba.com/nba-injury-report-2026-27-season/"
NBA_PDF_BASE = "https://ak-static.cms.nba.com/referee/injury"

ESPN_TEAM_SLUGS = [
    'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
    'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
    'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH'
]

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

NBA_FULL_TEAM_MAP = {
    'atlanta hawks': 'ATL',
    'boston celtics': 'BOS',
    'brooklyn nets': 'BKN',
    'charlotte hornets': 'CHA',
    'chicago bulls': 'CHI',
    'cleveland cavaliers': 'CLE',
    'dallas mavericks': 'DAL',
    'denver nuggets': 'DEN',
    'detroit pistons': 'DET',
    'golden state warriors': 'GSW',
    'houston rockets': 'HOU',
    'indiana pacers': 'IND',
    'la clippers': 'LAC',
    'los angeles clippers': 'LAC',
    'los angeles lakers': 'LAL',
    'la lakers': 'LAL',
    'memphis grizzlies': 'MEM',
    'miami heat': 'MIA',
    'milwaukee bucks': 'MIL',
    'minnesota timberwolves': 'MIN',
    'new orleans pelicans': 'NOP',
    'new york knicks': 'NYK',
    'oklahoma city thunder': 'OKC',
    'orlando magic': 'ORL',
    'philadelphia 76ers': 'PHI',
    'phoenix suns': 'PHX',
    'portland trail blazers': 'POR',
    'sacramento kings': 'SAC',
    'san antonio spurs': 'SAS',
    'toronto raptors': 'TOR',
    'utah jazz': 'UTA',
    'washington wizards': 'WAS',
}

NBA_COMPACT_TEAM_MAP = {
    re.sub(r'[^a-z0-9]', '', k.lower()): v
    for k, v in NBA_FULL_TEAM_MAP.items()
}

CANONICAL_NAME_ALIASES = {
    'alexandre sarr': 'alex sarr',
    'nicolas claxton': 'nic claxton',
    'carlton carrington': 'bub carrington',
    'herbert jones': 'herb jones',
    'kenyon martin jr': 'kj martin',
    'ronald holland ii': 'ron holland ii',
}

CHRONIC_KEYWORDS = [
    'stepping away', 'not with team', 'out for season', 'season-ending',
    'acl', 'achilles', 'surgery', 'indefinitely', 'repair'
]

OUT_STATUS_PATTERN = re.compile(r'\b(out|injured reserve|ir|susp|suspended)\b')
Q_STATUS_PATTERN = re.compile(r'\b(questionable|day-to-day)\b')
SUFFIX_STRIP_PATTERN = re.compile(r'\b(jr|sr|ii|iii|iv|v)$')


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
    normed = ' '.join(cleaned.split())
    return CANONICAL_NAME_ALIASES.get(normed, normed)


def strip_name_suffix(norm_name: str) -> str:
    return SUFFIX_STRIP_PATTERN.sub('', norm_name).strip()


def expand_camel_spaces(text: str) -> str:
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(text))
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', s)
    s = re.sub(r'([a-zA-Z])([-–])([a-zA-Z])', r'\1 \2 \3', s)
    return ' '.join(s.split()).strip()


def convert_last_first_to_first_last(raw_name: str) -> str:
    s = ' '.join(str(raw_name).split()).strip()
    if ',' in s:
        last_part, first_part = [p.strip() for p in s.split(',', 1)]
        last_part = expand_camel_spaces(last_part)
        first_part = expand_camel_spaces(first_part)
        return f"{first_part} {last_part}".strip()
    return expand_camel_spaces(s)


def match_nba_full_team(text: str) -> str:
    compact = re.sub(r'[^a-z0-9]', '', str(text).lower())
    if not compact:
        return ''
    if compact in NBA_COMPACT_TEAM_MAP:
        return NBA_COMPACT_TEAM_MAP[compact]
    for key, abb in sorted(NBA_COMPACT_TEAM_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if key in compact:
            return abb
    return ''


def create_pooled_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    session.mount("https://", adapter)
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
        'Accept-Language': 'en-US,en;q=0.9',
    })
    return session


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


def build_continuous_player_profiles(today_dt: datetime) -> tuple[dict, dict, dict]:
    p_logs_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    t_logs_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"

    team_player_stats = {}
    norm_team_player_stats = {}
    global_player_stats = {}

    if not p_logs_path.exists() or not t_logs_path.exists():
        return team_player_stats, norm_team_player_stats, global_player_stats

    p_df = pd.read_csv(p_logs_path)
    t_df = pd.read_csv(t_logs_path)
    if p_df.empty or t_df.empty:
        return team_player_stats, norm_team_player_stats, global_player_stats

    today_str = today_dt.strftime('%Y-%m-%d')
    t_df['GAME_ID'] = t_df['GAME_ID'].astype(str)
    t_df['GAME_DATE_STR'] = pd.to_datetime(t_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    t_26 = t_df[(t_df['SEASON'] == '2026-27') & (t_df['GAME_DATE_STR'] < today_str)].copy()

    team_windows = {}
    for t_abb, grp in t_26.groupby('TEAM_ABBREVIATION'):
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        all_ids = list(grp['GAME_ID'].unique())
        team_windows[normalize_team(t_abb)] = {
            'last_2': set(all_ids[:2]),
            'last_5': set(all_ids[:5]),
            'last_10': set(all_ids[:10]),
            'season': set(all_ids)
        }

    p_df['GAME_ID'] = p_df['GAME_ID'].astype(str)
    p_df['GAME_DATE_STR'] = pd.to_datetime(p_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    p_df = p_df[p_df['GAME_DATE_STR'] < today_str].copy()
    p_df['GAME_DATE_DT'] = pd.to_datetime(p_df['GAME_DATE'])
    p_df['TEAM_ABBREVIATION'] = p_df['TEAM_ABBREVIATION'].map(normalize_team)
    p_df['NORM_NAME'] = p_df['PLAYER_NAME'].map(normalize_player_name)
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
        n_key = normalize_player_name(p_name)
        for cand_n in {n_key, strip_name_suffix(n_key)}:
            if cand_n and (cand_n, t_abb) not in norm_team_player_stats:
                norm_team_player_stats[(cand_n, t_abb)] = info

    for n_name, grp in p_df.groupby('NORM_NAME'):
        recent = grp.head(15)
        g_info = {
            'display_name': str(grp.iloc[0]['PLAYER_NAME']),
            'impact': compute_empirical_impact(recent),
            'mpg': round(float(recent['MIN'].mean()), 1),
            'ppg': round(float(recent['PTS'].mean()), 1),
            'total_games': int(grp['GAME_ID'].nunique()),
        }
        global_player_stats[n_name] = g_info
        stripped = strip_name_suffix(n_name)
        if stripped and stripped not in global_player_stats:
            global_player_stats[stripped] = g_info

    return team_player_stats, norm_team_player_stats, global_player_stats


def lookup_player_team_info(name: str, team_abb: str, team_stats: dict, norm_team_stats: dict) -> dict | None:
    p_info = team_stats.get((name, team_abb))
    if p_info is not None:
        return p_info
    n_name = normalize_player_name(name)
    p_info = norm_team_stats.get((n_name, team_abb))
    if p_info is not None:
        return p_info
    return norm_team_stats.get((strip_name_suffix(n_name), team_abb))


def lookup_global_player_info(name: str, global_stats: dict) -> dict | None:
    n_name = normalize_player_name(name)
    g_info = global_stats.get(n_name)
    if g_info is not None:
        return g_info
    return global_stats.get(strip_name_suffix(n_name))


def fetch_espn_team_refs(session: requests.Session) -> list[tuple[str, str]]:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams?limit=50"
    try:
        r = session.get(url, timeout=8)
        if r.status_code == 200:
            teams_out = []
            leagues = (r.json().get('sports', [{}])[0] or {}).get('leagues', [{}])
            for item in (leagues[0] or {}).get('teams', []):
                t = item.get('team', {})
                tid = str(t.get('id', '')).strip()
                abb = normalize_team(t.get('abbreviation', ''))
                if tid and abb:
                    teams_out.append((tid, abb))
            if len(teams_out) >= 25:
                return teams_out
    except Exception:
        pass
    return [(slug.lower(), normalize_team(slug)) for slug in ESPN_TEAM_SLUGS]


def fetch_team_roster(session: requests.Session, team_ref: str, t_abb: str) -> tuple[str, list[dict]]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_ref}/roster"
    rows = []
    for attempt in range(3):
        try:
            r = session.get(url, timeout=8)
            if r.status_code in (429, 503):
                time.sleep(0.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return t_abb, rows
            data = r.json()
            athletes_raw = data.get('athletes', [])
            if not isinstance(athletes_raw, list):
                return t_abb, rows

            flat_athletes = []
            for entry in athletes_raw:
                if isinstance(entry, dict) and isinstance(entry.get('items'), list):
                    flat_athletes.extend(entry['items'])
                elif isinstance(entry, dict):
                    flat_athletes.append(entry)

            for ath in flat_athletes:
                p_name = ath.get('displayName') or ath.get('fullName') or ''
                if not p_name:
                    continue
                st_obj = ath.get('status') if isinstance(ath.get('status'), dict) else {}
                r_status = str(st_obj.get('type') or st_obj.get('name') or 'active').lower()
                n_name = normalize_player_name(p_name)
                if not n_name:
                    continue
                rows.append({
                    'TEAM_ABBREVIATION': t_abb,
                    'PLAYER_NAME': p_name,
                    'NORM_NAME': n_name,
                    'ROSTER_STATUS': r_status
                })
            return t_abb, rows
        except Exception:
            time.sleep(0.3)
    return t_abb, rows


def sync_live_rosters(session: requests.Session) -> tuple[dict[str, set[str]], dict[str, str], set[str]]:
    team_refs = fetch_espn_team_refs(session)
    roster_rows = []
    active_rosters = {}
    player_to_team = {}
    roster_ok_teams = set()

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_team_roster, session, ref, abb): abb for ref, abb in team_refs}
        for fut in as_completed(futs):
            t_abb, rows = fut.result()
            if len(rows) >= 8:
                roster_ok_teams.add(t_abb)
                active_rosters[t_abb] = set()
                for row in rows:
                    roster_rows.append(row)
                    n_name = row['NORM_NAME']
                    active_rosters[t_abb].add(n_name)
                    stripped = strip_name_suffix(n_name)
                    if stripped:
                        active_rosters[t_abb].add(stripped)
                    player_to_team[n_name] = t_abb
                    if stripped and stripped not in player_to_team:
                        player_to_team[stripped] = t_abb

    roster_path = config.PROCESSED_DATA_DIR / "active_rosters_2026.csv"
    if roster_rows:
        rdf = pd.DataFrame(roster_rows).drop_duplicates(subset=['TEAM_ABBREVIATION', 'NORM_NAME'])
        rdf = rdf.sort_values(['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
        rdf.to_csv(roster_path, index=False)
    print(f"Live Roster Sync: {len(roster_ok_teams)}/30 teams verified ({len(roster_rows)} active roster spots).")
    return active_rosters, player_to_team, roster_ok_teams


def parse_pdf_slot_minutes(url: str) -> int:
    m = re.search(r'_(\d{2})_(\d{2})(AM|PM)\.pdf$', url, flags=re.IGNORECASE)
    if not m:
        return -1
    hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3).upper()
    if ap == 'PM' and hh != 12:
        hh += 12
    elif ap == 'AM' and hh == 12:
        hh = 0
    return hh * 60 + mm


def find_latest_nba_injury_pdf(session: requests.Session, today_dt: datetime) -> tuple[str | None, bytes | None]:
    today_str = today_dt.strftime('%Y-%m-%d')
    pattern = re.compile(
        rf'https?://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_{re.escape(today_str)}_[A-Za-z0-9_]+\.pdf',
        flags=re.IGNORECASE
    )

    candidate_urls = []
    try:
        r = session.get(NBA_INJURY_INDEX_URL, timeout=10)
        if r.status_code == 200:
            candidate_urls = list(dict.fromkeys(pattern.findall(r.text)))
    except Exception:
        pass

    if candidate_urls:
        candidate_urls.sort(key=parse_pdf_slot_minutes, reverse=True)
        for pdf_url in candidate_urls[:4]:
            try:
                pr = session.get(pdf_url, timeout=12)
                if pr.status_code == 200 and len(pr.content) > 1000:
                    return pdf_url, pr.content
            except Exception:
                continue

    minute_floored = (today_dt.minute // 15) * 15
    cursor_dt = today_dt.replace(minute=minute_floored, second=0, microsecond=0)
    for _ in range(20):
        if cursor_dt.strftime('%Y-%m-%d') != today_str:
            break
        slot_str = cursor_dt.strftime('%I_%M%p')
        probe_url = f"{NBA_PDF_BASE}/Injury-Report_{today_str}_{slot_str}.pdf"
        try:
            pr = session.get(probe_url, timeout=6)
            if pr.status_code == 200 and len(pr.content) > 1000:
                return probe_url, pr.content
        except Exception:
            pass
        cursor_dt -= timedelta(minutes=15)

    return None, None


def detect_page1_col_bounds(words: list[dict], page_width: float) -> tuple[dict, float]:
    """
    Detects NBA Official Injury Report column x0 boundaries from Page 1 headers,
    supporting both spaced ('Game Date') and glued ('GameDate', 'PlayerName', 'CurrentStatus') tokens.
    """
    title_bottom = 0.0
    for w in words:
        if float(w['top']) < 95.0 and w['text'].lower().startswith('injury'):
            title_bottom = max(title_bottom, float(w['bottom']))

    header_candidates = [w for w in words if (title_bottom + 2.0) <= float(w['top']) <= 145.0]

    col_map = {}
    game_xs = []
    header_bottom_y = 0.0

    for w in sorted(header_candidates, key=lambda x: (float(x['x0']), float(x['top']))):
        tl = re.sub(r'[^a-z]', '', w['text'].lower())
        x0 = float(w['x0'])
        bot = float(w['bottom'])
        if tl in ('gamedate', 'date') and 'date' not in col_map:
            col_map['date'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl in ('gametime', 'time') and 'time' not in col_map:
            col_map['time'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl == 'game':
            game_xs.append((x0, bot))
        elif tl == 'matchup' and 'matchup' not in col_map:
            col_map['matchup'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl == 'team' and 'team' not in col_map:
            col_map['team'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl in ('playername', 'player') and 'player' not in col_map:
            col_map['player'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl in ('currentstatus', 'current', 'status') and 'status' not in col_map:
            col_map['status'] = x0
            header_bottom_y = max(header_bottom_y, bot)
        elif tl == 'reason' and 'reason' not in col_map:
            col_map['reason'] = x0
            header_bottom_y = max(header_bottom_y, bot)

    if 'date' not in col_map and game_xs:
        game_xs.sort()
        col_map['date'] = game_xs[0][0]
        header_bottom_y = max(header_bottom_y, game_xs[0][1])
    if 'time' not in col_map and len(game_xs) >= 2:
        game_xs.sort()
        col_map['time'] = game_xs[1][0]
        header_bottom_y = max(header_bottom_y, game_xs[1][1])

    if all(k in col_map for k in ('team', 'player', 'status', 'reason')):
        return col_map, header_bottom_y

    w = float(page_width or 842.0)
    fallback = {
        'date': 0.03 * w,
        'time': 0.12 * w,
        'matchup': 0.19 * w,
        'team': 0.27 * w,
        'player': 0.42 * w,
        'status': 0.56 * w,
        'reason': 0.67 * w,
    }
    return fallback, 0.0


def assign_word_to_column(x0: float, col_bounds: dict) -> str:
    ordered = sorted(col_bounds.items(), key=lambda kv: kv[1])
    assigned = ordered[0][0]
    for col_name, col_x in ordered:
        if x0 >= (col_x - 10.0):
            assigned = col_name
    return assigned


def parse_nba_injury_pdf(pdf_bytes: bytes, today_dt: datetime) -> tuple[list[dict], set[str], set[str], set[str]]:
    """
    Parses the Official NBA Injury Report PDF (A4 landscape 842x595pt) using dynamic column bounds,
    x_tolerance=1.5 word splitting, compact spaceless team matching, and CamelCase reason expansion.
    Strictly filters to today's ET Game Date.
    """
    today_mmddyyyy = today_dt.strftime('%m/%d/%Y')
    valid_statuses = {'out', 'doubtful', 'questionable', 'probable', 'available'}

    records = []
    submitted_teams = set()
    not_yet_submitted_teams = set()
    dates_seen = set()

    cb = None
    header_bottom_y = 0.0
    cur_date = ''
    cur_team = ''
    active_rec = None
    pending_reason_parts = []
    pending_reason_top = None

    def flush_active():
        nonlocal active_rec
        if active_rec is not None:
            active_rec['reason'] = expand_camel_spaces(active_rec['reason'])
            records.append(active_rec)
            active_rec = None

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for p_idx, page in enumerate(pdf.pages):
            words = page.extract_words(x_tolerance=1.5, y_tolerance=2.0, keep_blank_chars=False, use_text_flow=False) or []
            if not words:
                continue

            if p_idx == 0:
                cb, header_bottom_y = detect_page1_col_bounds(words, float(page.width))

            for w in words:
                dm_raw = re.search(r'\b(\d{2}/\d{2}/\d{4})\b', w.get('text', ''))
                if dm_raw:
                    dates_seen.add(dm_raw.group(1))

            words.sort(key=lambda w: (float(w['top']), float(w['x0'])))
            lines = []
            cur_line = []
            cur_top = None
            for w in words:
                top_v = float(w['top'])
                if cur_top is None or abs(top_v - cur_top) <= 3.5:
                    cur_line.append(w)
                    if cur_top is None:
                        cur_top = top_v
                else:
                    lines.append(sorted(cur_line, key=lambda x: float(x['x0'])))
                    cur_line = [w]
                    cur_top = top_v
            if cur_line:
                lines.append(sorted(cur_line, key=lambda x: float(x['x0'])))

            for line_words in lines:
                line_top = float(line_words[0]['top'])
                full_line = ' '.join(w['text'] for w in line_words).strip()
                full_l = full_line.lower()
                compact_l = re.sub(r'[^a-z]', '', full_l)
                if not full_line or re.match(r'^page\s*\d+\s*of\s*\d+', full_l):
                    continue
                if full_l.startswith('injury report:'):
                    continue
                if header_bottom_y > 0 and line_top <= (header_bottom_y + 1.5):
                    continue
                if ('gamedate' in compact_l and 'matchup' in compact_l) or ('playername' in compact_l and 'currentstatus' in compact_l):
                    continue

                buckets = {k: [] for k in cb}
                for w in line_words:
                    c_name = assign_word_to_column(float(w['x0']), cb)
                    buckets[c_name].append(w['text'])

                date_txt = ' '.join(buckets.get('date', [])).strip()
                team_txt = ' '.join(buckets.get('team', [])).strip()
                player_txt = ' '.join(buckets.get('player', [])).strip()
                status_txt = ' '.join(buckets.get('status', [])).strip()
                reason_txt = ' '.join(buckets.get('reason', [])).strip()

                dm = re.search(r'\b(\d{2}/\d{2}/\d{4})\b', date_txt)
                if dm:
                    flush_active()
                    pending_reason_parts = []
                    cur_date = dm.group(1)

                if team_txt:
                    matched_t = match_nba_full_team(team_txt)
                    if matched_t:
                        flush_active()
                        pending_reason_parts = []
                        cur_team = matched_t

                if cur_date != today_mmddyyyy or not cur_team:
                    continue

                combined_right_compact = re.sub(r'[^a-z]', '', f"{player_txt}{status_txt}{reason_txt}".lower())
                if 'notyetsubmitted' in combined_right_compact:
                    flush_active()
                    pending_reason_parts = []
                    not_yet_submitted_teams.add(cur_team)
                    continue

                status_l = re.sub(r'[^a-z]', '', status_txt.lower())
                if player_txt and status_l in valid_statuses:
                    flush_active()
                    submitted_teams.add(cur_team)
                    lead_reason = ''
                    if pending_reason_parts and pending_reason_top is not None and abs(line_top - pending_reason_top) <= 10.0:
                        lead_reason = ' '.join(pending_reason_parts)
                    pending_reason_parts = []
                    pending_reason_top = None
                    full_reason = f"{lead_reason} {reason_txt}".strip()
                    active_rec = {
                        'team': cur_team,
                        'name': convert_last_first_to_first_last(player_txt),
                        'status_raw': status_l,
                        'reason': full_reason,
                        'game_date': cur_date
                    }
                elif reason_txt and not player_txt and not status_txt:
                    # Either wrapped continuation of active player OR top line of vertically-centered next player
                    if active_rec is not None and active_rec['team'] == cur_team and not pending_reason_parts:
                        if '/' in reason_txt or '-' in reason_txt:
                            # Looks like start of a new injury reason right above the next player line
                            pending_reason_parts = [reason_txt]
                            pending_reason_top = line_top
                        else:
                            active_rec['reason'] = f"{active_rec['reason']} {reason_txt}".strip()
                    else:
                        pending_reason_parts.append(reason_txt)
                        pending_reason_top = line_top
                elif active_rec is not None and active_rec['team'] == cur_team and player_txt and not status_txt and not reason_txt:
                    active_rec['name'] = convert_last_first_to_first_last(f"{active_rec['name']} {player_txt}")

    flush_active()
    submitted_teams = submitted_teams - not_yet_submitted_teams
    return records, submitted_teams, not_yet_submitted_teams, dates_seen


def score_injury_record(
    name: str,
    team_abb: str,
    status_raw: str,
    desc: str,
    source: str,
    team_stats: dict,
    norm_team_stats: dict,
    global_stats: dict
) -> dict | None:
    status_l = str(status_raw).lower().strip()
    desc_l = expand_camel_spaces(str(desc)).lower().strip()

    if status_l in ('available', 'probable'):
        return None

    is_out = bool(OUT_STATUS_PATTERN.search(status_l))
    is_doubtful = 'doubtful' in status_l
    is_questionable = bool(Q_STATUS_PATTERN.search(status_l))
    if not (is_out or is_doubtful or is_questionable):
        return None

    is_probable_desc = ('probable' in desc_l and 'not probable' not in desc_l and 'improbable' not in desc_l)
    if is_questionable and not (is_out or is_doubtful) and is_probable_desc:
        return None

    is_chronic_keyword = any(kw in desc_l for kw in CHRONIC_KEYWORDS)
    p_info = lookup_player_team_info(name, team_abb, team_stats, norm_team_stats)

    q_risk = 0.0
    if p_info is None:
        g_info = lookup_global_player_info(name, global_stats)
        final_impact = 0.0
        tag = "BAKED IN"
        if g_info is not None and not is_chronic_keyword:
            desc_prefix = f"[New Team Imp {g_info['impact']:.1f}] "
            desc_l = f"{desc_prefix}{desc_l}"
    elif is_chronic_keyword:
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

    return {
        'TEAM_ABBREVIATION': team_abb,
        'PLAYER_NAME': name,
        'STATUS': tag,
        'POINT_IMPACT': final_impact,
        'Q_RISK': q_risk,
        'RETURN_BOOST': 0.0,
        'DESCRIPTION': desc_l[:80],
        'SOURCE': source
    }


def fetch_espn_team_injuries(
    session: requests.Session,
    team_slug: str,
    team_stats: dict,
    norm_team_stats: dict,
    global_stats: dict
) -> list[dict]:
    norm_t = normalize_team(team_slug)
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries?team={team_slug}"
    team_records = []
    try:
        r = session.get(url, timeout=6)
        if r.status_code != 200:
            return team_records
        injuries = r.json().get('injuries', [])
        if not isinstance(injuries, list):
            return team_records
        for item in injuries:
            athlete = item.get('athlete', {}) if isinstance(item.get('athlete'), dict) else {}
            name = (
                athlete.get('displayName') or
                athlete.get('fullName') or
                item.get('name') or
                item.get('athlete_name') or
                ''
            )
            if not name or name == 'Unknown':
                continue
            status_raw = str(item.get('status', '') or item.get('injuryStatus', '') or athlete.get('status', ''))
            desc = str(item.get('shortComment', '') or item.get('longComment', '') or item.get('details', ''))
            rec = score_injury_record(name, norm_t, status_raw, desc, 'ESPN', team_stats, norm_team_stats, global_stats)
            if rec is not None:
                team_records.append(rec)
    except Exception:
        pass
    return team_records


def is_on_team_roster(n_name: str, team_abb: str, active_rosters: dict[str, set[str]], roster_ok_teams: set[str]) -> bool:
    if team_abb not in roster_ok_teams:
        return True
    t_set = active_rosters.get(team_abb, set())
    return (n_name in t_set) or (strip_name_suffix(n_name) in t_set)


def fetch_live_injuries() -> pd.DataFrame:
    print("Fetching NBA Roster & Injury Truth Sync (Official NBA PDF + Live Rosters + ESPN Fallback)...")
    today_dt = datetime.now(TIMEZONE_ET)
    team_stats, norm_team_stats, global_stats = build_continuous_player_profiles(today_dt)
    session = create_pooled_session()

    active_rosters, player_to_team, roster_ok_teams = sync_live_rosters(session)

    # 1. Official NBA Injury Report PDF
    nba_records = []
    nba_submitted_teams = set()
    nba_not_submitted = set()
    pdf_url, pdf_bytes = find_latest_nba_injury_pdf(session, today_dt)
    if pdf_bytes:
        try:
            nba_records, nba_submitted_teams, nba_not_submitted, dates_seen = parse_nba_injury_pdf(pdf_bytes, today_dt)
            print(
                f"Official NBA PDF synced ({pdf_url.split('/')[-1]}): "
                f"{len(nba_records)} rows | {len(nba_submitted_teams)} submitted teams | {len(nba_not_submitted)} pending | dates={sorted(dates_seen)}."
            )
        except Exception as e:
            print(f"Official NBA PDF parse notice (falling back to ESPN): {e}")
    else:
        print("Official NBA PDF not yet posted for today; using ESPN + live rosters.")

    # 2. ESPN Fallback Injuries (for teams not yet submitted or when NBA PDF unavailable)
    espn_records_by_team = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch_espn_team_injuries, session, t, team_stats, norm_team_stats, global_stats): normalize_team(t)
            for t in ESPN_TEAM_SLUGS
        }
        for fut in as_completed(futures):
            t_abb = futures[fut]
            espn_records_by_team[t_abb] = fut.result()

    # 3. Truth Merge: Official NBA > ESPN, track cleared/reported players & NBA-reported team moves
    final_records = []
    reported_keys = set()
    nba_player_team_map = {}
    nba_available_keys = set()

    for nr in nba_records:
        t_abb = nr['team']
        name = nr['name']
        n_name = normalize_player_name(name)
        n_strip = strip_name_suffix(n_name)
        reported_keys.add((n_name, t_abb))
        if n_strip:
            reported_keys.add((n_strip, t_abb))
        nba_player_team_map[n_name] = t_abb
        if n_strip:
            nba_player_team_map[n_strip] = t_abb

        if nr['status_raw'] in ('available', 'probable'):
            nba_available_keys.add((n_name, t_abb))
            if n_strip:
                nba_available_keys.add((n_strip, t_abb))
            continue

        scored = score_injury_record(
            name, t_abb, nr['status_raw'], nr['reason'], 'NBA_OFFICIAL',
            team_stats, norm_team_stats, global_stats
        )
        if scored is not None:
            final_records.append(scored)

    for t_abb, e_recs in espn_records_by_team.items():
        if t_abb in nba_submitted_teams:
            continue
        for rec in e_recs:
            n_name = normalize_player_name(rec['PLAYER_NAME'])
            n_strip = strip_name_suffix(n_name)
            if not is_on_team_roster(n_name, t_abb, active_rosters, roster_ok_teams):
                continue
            moved_team = nba_player_team_map.get(n_name) or nba_player_team_map.get(n_strip)
            if moved_team and moved_team != t_abb:
                continue
            reported_keys.add((n_name, t_abb))
            if n_strip:
                reported_keys.add((n_strip, t_abb))
            final_records.append(rec)

    # 4. Verified Trade Departures (player still in team's rolling baseline, but confirmed moved to another team)
    for (p_name, t_abb), info in team_stats.items():
        n_name = normalize_player_name(p_name)
        n_strip = strip_name_suffix(n_name)
        if (n_name, t_abb) in reported_keys or (n_strip, t_abb) in reported_keys:
            continue
        if t_abb not in roster_ok_teams:
            continue
        if is_on_team_roster(n_name, t_abb, active_rosters, roster_ok_teams):
            continue

        new_team_nba = nba_player_team_map.get(n_name) or nba_player_team_map.get(n_strip)
        new_team_espn = player_to_team.get(n_name) or player_to_team.get(n_strip)
        confirmed_dest = new_team_nba if (new_team_nba and new_team_nba != t_abb) else (
            new_team_espn if (new_team_espn and new_team_espn != t_abb) else None
        )
        if confirmed_dest and info['games_played'] >= 3 and info['presence_wt'] >= 0.25 and info['impact'] >= 1.2:
            dep_impact = round(info['impact'] * info['presence_wt'], 1)
            if dep_impact >= 0.6:
                final_records.append({
                    'TEAM_ABBREVIATION': t_abb,
                    'PLAYER_NAME': p_name,
                    'STATUS': 'OUT',
                    'POINT_IMPACT': dep_impact,
                    'Q_RISK': 0.0,
                    'RETURN_BOOST': 0.0,
                    'DESCRIPTION': f"Traded to {confirmed_dest} (wt={info['presence_wt']:.2f}, imp={info['impact']:.1f})",
                    'SOURCE': 'ROSTER_SYNC'
                })
                reported_keys.add((n_name, t_abb))

    # 5. Roster-Verified Returning-Star Lag Recovery (never triggers on traded-away players!)
    for (p_name, t_abb), info in team_stats.items():
        n_name = normalize_player_name(p_name)
        n_strip = strip_name_suffix(n_name)
        if (n_name, t_abb) in reported_keys or (n_strip, t_abb) in reported_keys:
            continue
        if not is_on_team_roster(n_name, t_abb, active_rosters, roster_ok_teams):
            continue
        moved_team = nba_player_team_map.get(n_name) or nba_player_team_map.get(n_strip)
        if moved_team and moved_team != t_abb:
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
                final_records.append({
                    'TEAM_ABBREVIATION': t_abb,
                    'PLAYER_NAME': p_name,
                    'STATUS': 'RETURNING',
                    'POINT_IMPACT': 0.0,
                    'Q_RISK': 0.0,
                    'RETURN_BOOST': ret_boost,
                    'DESCRIPTION': f"Lag recovery (wt={info['presence_wt']:.2f}, imp={info['impact']:.1f})",
                    'SOURCE': 'ROSTER_SYNC'
                })

    # 6. Newly Traded Star Cleared "Available" on Official NBA Report for New Team
    for (n_name, t_abb) in nba_available_keys:
        if lookup_player_team_info(n_name, t_abb, team_stats, norm_team_stats) is not None:
            continue
        g_info = lookup_global_player_info(n_name, global_stats)
        if g_info and g_info['total_games'] >= 5 and g_info['impact'] >= 1.8 and g_info['mpg'] >= 22.0:
            ret_boost = round(g_info['impact'] * 0.85, 1)
            if ret_boost >= 0.8:
                final_records.append({
                    'TEAM_ABBREVIATION': t_abb,
                    'PLAYER_NAME': g_info['display_name'],
                    'STATUS': 'RETURNING',
                    'POINT_IMPACT': 0.0,
                    'Q_RISK': 0.0,
                    'RETURN_BOOST': ret_boost,
                    'DESCRIPTION': f"New-team cleared debut (imp={g_info['impact']:.1f})",
                    'SOURCE': 'NBA_OFFICIAL'
                })

    cols = ['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'Q_RISK', 'RETURN_BOOST', 'DESCRIPTION', 'SOURCE']
    df = pd.DataFrame(final_records)
    if df.empty:
        return pd.DataFrame(columns=cols)

    df['NORM_KEY'] = df['PLAYER_NAME'].map(normalize_player_name)
    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'NORM_KEY']).drop(columns=['NORM_KEY'])
    df = df.sort_values(by=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)

    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    q_watchlist = len(df[(df['STATUS'] == 'QUESTIONABLE') & (df['Q_RISK'] >= 1.5)])
    returning_cnt = len(df[df['STATUS'] == 'RETURNING'])
    ghosts = len(df[df['STATUS'] == 'BAKED IN'])
    nba_cnt = len(df[df['SOURCE'] == 'NBA_OFFICIAL'])
    print(
        f"Roster & Injury Truth Sync: {active_deductions} OUT/D | {returning_cnt} Returning/Debut Boosts | "
        f"{q_watchlist} Q-stars | {ghosts} baked-in ({nba_cnt} Official NBA rows)."
    )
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
from scipy.stats import norm, t as student_t
import config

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

# --- PORTFOLIO SLATE RISK BUDGETING & CORRELATION DISCOUNTING ---
MAX_SLATE_GAME_UNITS = 7.00
MAX_GAME_TOTAL_UNITS = 2.75
SAME_GAME_CORR_DISCOUNT = 0.85
MIN_PORTFOLIO_BET_UNITS = 0.25

PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

PRIOR_Q1_PTS = 28.5
PRIOR_H1_PTS = 56.5
PRIOR_Q1_SHARE = 0.256
PRIOR_H1_SHARE = 0.506
PERIOD_SHRINK_K = 8.0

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


def load_calibration_params() -> dict:
    cal = {
        'sp_df': 18.0, 'sp_scale': 12.8,
        'p_ot': 0.058, 'ot_mean_add': 22.0,
        'reg_tot_df': 20.0, 'reg_tot_scale': 14.5, 'ot_tot_sd': 18.0,
        'w_sp': 0.40, 'w_sp_same_su': 0.45, 'w_sp_su_flip': 0.20,
        'w_tot': 0.45, 'w_ml': 0.40,
        'mult_spread_inj': 0.50, 'mult_total_inj': 0.35,
        'prod_spread_sd': 13.5, 'prod_total_sd': 16.2
    }
    stats_path = config.MODELS_DIR / "calibration_stats.json"
    if stats_path.exists():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in list(cal.keys()):
                if data.get(k) is not None:
                    cal[k] = float(data[k])
        except Exception:
            pass
    cal['sp_df'] = max(cal['sp_df'], 4.0)
    cal['sp_scale'] = max(cal['sp_scale'], 8.0)
    cal['reg_tot_df'] = max(cal['reg_tot_df'], 4.0)
    cal['reg_tot_scale'] = max(cal['reg_tot_scale'], 9.0)
    cal['ot_tot_sd'] = max(cal['ot_tot_sd'], 10.0)
    cal['p_ot'] = float(np.clip(cal['p_ot'], 0.01, 0.12))
    cal['w_sp'] = float(np.clip(cal['w_sp'], 0.05, 0.85))
    cal['w_sp_same_su'] = float(np.clip(cal['w_sp_same_su'], 0.05, 0.85))
    cal['w_sp_su_flip'] = float(np.clip(cal['w_sp_su_flip'], 0.05, 0.85))
    cal['w_tot'] = float(np.clip(cal['w_tot'], 0.05, 0.85))
    cal['w_ml'] = float(np.clip(cal['w_ml'], 0.05, 0.85))
    cal['mult_spread_inj'] = float(np.clip(cal['mult_spread_inj'], 0.0, 1.50))
    cal['mult_total_inj'] = float(np.clip(cal['mult_total_inj'], 0.0, 0.90))
    return cal


def prob_spread_cover(fair_margin: float, line: float, cal: dict) -> float:
    return float(np.clip(student_t.cdf((fair_margin - line) / cal['sp_scale'], df=cal['sp_df']), 0.01, 0.99))


def prob_total_over(fair_tot: float, strike: float, cal: dict) -> float:
    cdf_reg = float(student_t.cdf((strike - fair_tot) / cal['reg_tot_scale'], df=cal['reg_tot_df']))
    cdf_ot = float(norm.cdf((strike - (fair_tot + cal['ot_mean_add'])) / cal['ot_tot_sd']))
    p_under = (1.0 - cal['p_ot']) * cdf_reg + cal['p_ot'] * cdf_ot
    return float(np.clip(1.0 - p_under, 0.01, 0.99))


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


def format_exch_action(ev_d: dict, q_lock: bool = False) -> str:
    act = ev_d['action']
    if act in ['BUY', 'LIMIT']:
        px = ev_d['ask_c'] if act == 'BUY' else ev_d['limit_c']
        if q_lock:
            return f"{act} {ev_d['side']} @ {px:.0f}¢ (+{ev_d['net_ev_c']:.1f}¢ • ⏳Q)"
        return f"{act} {ev_d['side']} @ {px:.0f}¢ (+{ev_d['net_ev_c']:.1f}¢ • {ev_d['kelly_u']:.1f}u)"
    return f"Ask {ev_d['ask_c']:.0f}¢ ({ev_d['side']})" if pd.notna(ev_d.get('ask_c')) else "—"


def rescale_exch_str_units(raw_s: str, factor: float) -> str:
    s = str(raw_s)
    if factor >= 0.999 or '•' not in s or 'u)' not in s:
        return s

    def _repl(m):
        u_new = max(MIN_PORTFOLIO_BET_UNITS, round(float(m.group(2)) * factor, 2))
        return f"{m.group(1)}{u_new:.1f}{m.group(3)}"

    return re.sub(r'(•\s+)([0-9.]+)(u\))', _repl, s)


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
                quotes[tid] = (max(valid_bids) if valid_bids else np.nan, min(valid_asks) if valid_asks else np.nan)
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
    use_bayes: bool = False,
    bayes_w: float = 0.45
) -> dict:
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
        p = (bayes_w * p_raw + (1.0 - bayes_w) * mid) if use_bayes else p_raw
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
        .agg(
            ortg_sum=('ORtg', 'sum'), ortg_cnt=('ORtg', 'count'),
            pace_sum=('PACE', 'sum'), pace_cnt=('PACE', 'count'),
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
    return pd.merge(df, daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']], on=['SEASON', 'GAME_DATE'], how='left')


def shrunk_period_rec(sample: pd.DataFrame, last_10: pd.DataFrame, last_5: pd.DataFrame, col: str, prior: float) -> float:
    valid = sample[col].dropna()
    cnt = float(len(valid))
    if cnt == 0:
        return prior
    s_m = float(valid.mean())
    l10_v = last_10[col].dropna()
    l5_v = last_5[col].dropna()
    l10_m = float(l10_v.mean()) if len(l10_v) > 0 else s_m
    l5_m = float(l5_v.mean()) if len(l5_v) > 0 else l10_m
    raw_blend = 0.35 * s_m + 0.40 * l10_m + 0.25 * l5_m
    return round((cnt * raw_blend + PERIOD_SHRINK_K * prior) / (cnt + PERIOD_SHRINK_K), 4)


def prepare_sos_team_ratings(history_df: pd.DataFrame, today_str: str) -> tuple[dict, float, float]:
    today = pd.to_datetime(today_str)
    df = history_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df[df['GAME_DATE'] < today].sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    period_path = config.PROCESSED_DATA_DIR / "period_scores.csv"
    if period_path.exists():
        per_df = pd.read_csv(period_path)
        per_df['GAME_ID'] = per_df['GAME_ID'].astype(str)
        per_cols = ['GAME_ID', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H']
        per_df = per_df[[c for c in per_cols if c in per_df.columns]].drop_duplicates(subset=['GAME_ID'])
        df = pd.merge(df, per_df, on='GAME_ID', how='left')
    else:
        for c in ['HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H']:
            df[c] = np.nan

    is_home = df['HOME_GAME'] == 1
    df['TEAM_Q1'] = np.where(is_home, df['HOME_Q1'], df['AWAY_Q1'])
    df['OPP_Q1'] = np.where(is_home, df['AWAY_Q1'], df['HOME_Q1'])
    df['TEAM_1H'] = np.where(is_home, df['HOME_1H'], df['AWAY_1H'])
    df['OPP_1H'] = np.where(is_home, df['AWAY_1H'], df['HOME_1H'])
    df = df.drop(columns=['HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H'])

    comb_pts = (df['PTS'] + df['OPP_PTS']).replace(0, np.nan)
    df['Q1_SHARE_RAW'] = ((df['TEAM_Q1'] + df['OPP_Q1']) / comb_pts).clip(0.18, 0.34)
    df['H1_SHARE_RAW'] = ((df['TEAM_1H'] + df['OPP_1H']) / comb_pts).clip(0.40, 0.62)

    curr_26 = df[df['SEASON'] == '2026-27']
    base_slice = curr_26 if not curr_26.empty else df
    league_eff = (PRIOR_WEIGHT * PRIOR_EFF + base_slice['ORtg'].sum()) / (PRIOR_WEIGHT + base_slice['ORtg'].count())
    league_pace = (PRIOR_WEIGHT * PRIOR_PACE + base_slice['PACE'].sum()) / (PRIOR_WEIGHT + base_slice['PACE'].count())

    df = add_within_season_league_baselines(df)

    df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)

    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    opp_reb = df[['GAME_ID', 'TEAM_ID', 'DREB']].copy().rename(columns={'TEAM_ID': 'OPP_ID_REB', 'DREB': 'OPP_DREB'})
    df = pd.merge(df, opp_reb, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_REB']].drop(columns=['OPP_ID_REB']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for raw_col, out_col in [('ORtg_CLEAN', 'ORtg_10G'), ('DRtg_CLEAN', 'DRtg_10G')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_col] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK', 'ORtg_10G': 'OPP_ORtg_TRAIL', 'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))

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
            'PACE_REC': 0.25 * sample['PACE_CLEAN'].mean() + 0.45 * last_10['PACE_CLEAN'].mean() + 0.30 * last_5['PACE_CLEAN'].mean(),
            'IS_B2B': 1 if days_rest == 0 else 0, 'DAYS_REST': days_rest, 'GAMES_7D': games_7d,
            'ADJ_ORtg_TOT': 0.50 * last_10['ADJ_ORtg'].mean() + 0.50 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_TOT': 0.50 * last_10['ADJ_DRtg'].mean() + 0.50 * last_5['ADJ_DRtg'].mean(),
            'PACE_TOT': 0.50 * last_10['PACE_CLEAN'].mean() + 0.50 * last_5['PACE_CLEAN'].mean(),
            'FG3A_RATE_REC': last_10['FG3A_RATE'].mean(),
            'FT_RATE_REC': last_10['FT_RATE'].mean(),
            'TOV_RATE_REC': last_10['TOV_RATE'].mean(),
            'OREB_PCT_REC': last_10['OREB_PCT'].mean(),
            'Q1_FOR_REC': shrunk_period_rec(sample, last_10, last_5, 'TEAM_Q1', PRIOR_Q1_PTS),
            'Q1_ALW_REC': shrunk_period_rec(sample, last_10, last_5, 'OPP_Q1', PRIOR_Q1_PTS),
            'Q1_SHARE_REC': shrunk_period_rec(sample, last_10, last_5, 'Q1_SHARE_RAW', PRIOR_Q1_SHARE),
            'H1_FOR_REC': shrunk_period_rec(sample, last_10, last_5, 'TEAM_1H', PRIOR_H1_PTS),
            'H1_ALW_REC': shrunk_period_rec(sample, last_10, last_5, 'OPP_1H', PRIOR_H1_PTS),
            'H1_SHARE_REC': shrunk_period_rec(sample, last_10, last_5, 'H1_SHARE_RAW', PRIOR_H1_SHARE),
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


def apply_portfolio_risk_budgeting(game_rows: list[dict]) -> tuple[list[dict], float, float]:
    """
    Applies Stage 1 within-game correlation discounting (0.85x) & single-game cap (2.75u),
    and Stage 2 slate-level portfolio capital budget scaling (7.00u max game-market risk).
    Also rescales displayed exchange action unit tags so UI strings match budgeted units.
    """
    pre_games = [r for r in game_rows if r.get('GAME_STATE') == 'pre' and not r.get('Q_LOCK', 0)]
    if not pre_games:
        for r in game_rows:
            r['PORTFOLIO_SCALE'] = 1.0
            r['SLATE_RISK_U'] = 0.0
        return game_rows, 0.0, 1.0

    game_factors = {}
    for r in pre_games:
        gid = str(r.get('GAME_ID', ''))
        sp_u = float(r.get('SPREAD_KELLY_U', 0.0) or 0.0)
        tot_u = float(r.get('TOT_KELLY_U', 0.0) or 0.0)
        ml_u = float(r.get('ML_KELLY_U', 0.0) or 0.0)

        g_factor = 1.0
        is_bivariate = (sp_u > 0 and tot_u > 0)
        if is_bivariate:
            sp_u = round(sp_u * SAME_GAME_CORR_DISCOUNT, 2)
            tot_u = round(tot_u * SAME_GAME_CORR_DISCOUNT, 2)
            g_factor *= SAME_GAME_CORR_DISCOUNT

        game_tot_u = sp_u + tot_u + ml_u
        if game_tot_u > MAX_GAME_TOTAL_UNITS:
            cap_scale = MAX_GAME_TOTAL_UNITS / game_tot_u
            sp_u = round(sp_u * cap_scale, 2)
            tot_u = round(tot_u * cap_scale, 2)
            ml_u = round(ml_u * cap_scale, 2)
            g_factor *= cap_scale

        r['SPREAD_KELLY_U'] = sp_u
        r['TOT_KELLY_U'] = tot_u
        r['ML_KELLY_U'] = ml_u
        r['SAME_GAME_CORR'] = int(is_bivariate)
        game_factors[gid] = g_factor

    unconstrained_sum = sum(
        float(r.get('SPREAD_KELLY_U', 0.0) or 0.0) +
        float(r.get('TOT_KELLY_U', 0.0) or 0.0) +
        float(r.get('ML_KELLY_U', 0.0) or 0.0)
        for r in pre_games
    )

    slate_scale = 1.0
    if unconstrained_sum > MAX_SLATE_GAME_UNITS:
        slate_scale = round(MAX_SLATE_GAME_UNITS / unconstrained_sum, 3)
        for r in pre_games:
            for k_field in ('SPREAD_KELLY_U', 'TOT_KELLY_U', 'ML_KELLY_U'):
                val = float(r.get(k_field, 0.0) or 0.0)
                if val > 0:
                    r[k_field] = max(MIN_PORTFOLIO_BET_UNITS, round(val * slate_scale, 2))

    for r in pre_games:
        comb_factor = game_factors.get(str(r.get('GAME_ID', '')), 1.0) * slate_scale
        if comb_factor < 0.999:
            for s_col in ('KALSHI_SP_STR', 'KALSHI_TOT_STR', 'KALSHI_ML_STR', 'POLY_SP_STR', 'POLY_TOT_STR', 'POLY_ML_STR'):
                if s_col in r:
                    r[s_col] = rescale_exch_str_units(r[s_col], comb_factor)

    final_slate_risk = round(sum(
        float(r.get('SPREAD_KELLY_U', 0.0) or 0.0) +
        float(r.get('TOT_KELLY_U', 0.0) or 0.0) +
        float(r.get('ML_KELLY_U', 0.0) or 0.0)
        for r in pre_games
    ), 2)

    for r in game_rows:
        r['PORTFOLIO_SCALE'] = slate_scale
        r['SLATE_RISK_U'] = final_slate_risk

    return game_rows, final_slate_risk, slate_scale


def generate_projections():
    print("Starting v6.0 Projections Engine (Student-t + OT Mixture + Dedicated 1Q/1H + Slate Risk Budgeting)...")
    cal = load_calibration_params()
    print(
        f"Loaded Calibration -> w_sp={cal['w_sp']:.2f} (SameSU={cal['w_sp_same_su']:.2f}/Flip={cal['w_sp_su_flip']:.2f}), "
        f"w_tot={cal['w_tot']:.2f}, w_ml={cal['w_ml']:.2f} | "
        f"Inj Mult: SP={cal['mult_spread_inj']:.2f}, TOT={cal['mult_total_inj']:.2f} | "
        f"SP t(df={cal['sp_df']:.1f}, s={cal['sp_scale']:.2f}) | OT={cal['p_ot']*100:.1f}% (+{cal['ot_mean_add']:.1f})"
    )

    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    todays_games = get_todays_games(today_str)
    if todays_games.empty:
        pd.DataFrame(columns=['GAME_DATE', 'MATCHUP']).to_csv(out_path, index=False)
        print(f"No NBA games scheduled for {today_str}; cleared {out_path}.")
        return

    kalshi_book = build_kalshi_book_map(today_str)
    poly_book = build_polymarket_book_map(today_str)

    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        return
    team_ratings, league_eff, league_pace = prepare_sos_team_ratings(pd.read_csv(data_path), today_str)

    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()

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

    q1_path = config.MODELS_DIR / 'model_1q_total.pkl'
    h1_path = config.MODELS_DIR / 'model_1h_total.pkl'
    model_1q_tot = pickle.load(open(q1_path, 'rb')) if q1_path.exists() else None
    model_1h_tot = pickle.load(open(h1_path, 'rb')) if h1_path.exists() else None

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
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]
    q1_cols = [
        'HOME_Q1_FOR_REC', 'HOME_Q1_ALW_REC', 'AWAY_Q1_FOR_REC', 'AWAY_Q1_ALW_REC',
        'Q1_MATCHUP_PROJ', 'COMB_Q1_SHARE', 'TOT_Q1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]
    h1_cols = [
        'HOME_H1_FOR_REC', 'HOME_H1_ALW_REC', 'AWAY_H1_FOR_REC', 'AWAY_H1_ALW_REC',
        'H1_MATCHUP_PROJ', 'COMB_H1_SHARE', 'TOT_H1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]

    k_ml_taker, k_ml_maker = kalshi_book['fees'].get('ml', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_sp_taker, k_sp_maker = kalshi_book['fees'].get('spread', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_tot_taker, k_tot_maker = kalshi_book['fees'].get('total', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))

    final_rows, pre_game_batch = [], []
    for _, game in todays_games.iterrows():
        home_abb, away_abb = game['HOME_TEAM'], game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        if game['GAME_STATE'] in ['in', 'post']:
            if matchup_str in locked_rows:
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
        tot_eff_pace_proj = round((exp_pace_tot / 100.0) * (h_eff_tot + a_eff_tot), 1)

        q1_matchup_proj = 0.5 * (h['Q1_FOR_REC'] + a['Q1_ALW_REC']) + 0.5 * (a['Q1_FOR_REC'] + h['Q1_ALW_REC'])
        h1_matchup_proj = 0.5 * (h['H1_FOR_REC'] + a['H1_ALW_REC']) + 0.5 * (a['H1_FOR_REC'] + h['H1_ALW_REC'])
        comb_q1_share = 0.5 * (h['Q1_SHARE_REC'] + a['Q1_SHARE_REC'])
        comb_h1_share = 0.5 * (h['H1_SHARE_REC'] + a['H1_SHARE_REC'])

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
            'TOT_EFF_PACE_PROJ': tot_eff_pace_proj,
            'COMB_FG3A_RATE': h['FG3A_RATE_REC'] + a['FG3A_RATE_REC'],
            'COMB_FT_RATE': h['FT_RATE_REC'] + a['FT_RATE_REC'],
            'COMB_TOV_RATE': h['TOV_RATE_REC'] + a['TOV_RATE_REC'],
            'COMB_OREB_PCT': h['OREB_PCT_REC'] + a['OREB_PCT_REC'],
            'MIN_REST': min(h['DAYS_REST'], a['DAYS_REST']),
            'COMB_GAMES_7D': h['GAMES_7D'] + a['GAMES_7D'],
            'PACE_MISMATCH': abs(h['PACE_TOT'] - a['PACE_TOT']),
            'HOME_REST_ADV': float(h['IS_B2B'] == 0 and a['IS_B2B'] == 1),
            'AWAY_REST_ADV': float(h['IS_B2B'] == 1 and a['IS_B2B'] == 0),
            'Q1_MATCHUP_PROJ': q1_matchup_proj,
            'H1_MATCHUP_PROJ': h1_matchup_proj,
            'COMB_Q1_SHARE': comb_q1_share,
            'COMB_H1_SHARE': comb_h1_share,
            'TOT_Q1_PACE_IMPLIED': tot_eff_pace_proj * comb_q1_share,
            'TOT_H1_PACE_IMPLIED': tot_eff_pace_proj * comb_h1_share,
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
        raw_1q_tots = model_1q_tot.predict(pred_df[q1_cols]) if model_1q_tot is not None else (0.258 * raw_totals)
        raw_1h_tots = model_1h_tot.predict(pred_df[h1_cols]) if model_1h_tot is not None else (0.508 * raw_totals)

        scored_pre_games = []
        for i, row in pred_df.iterrows():
            home_abb, away_abb = row['HOME_TEAM'], row['AWAY_TEAM']
            home_ded, home_notes = calculate_injury_impact(home_abb, injuries_df)
            away_ded, away_notes = calculate_injury_impact(away_abb, injuries_df)
            home_ret, home_ret_notes = calculate_returning_boost(home_abb, injuries_df)
            away_ret, away_ret_notes = calculate_returning_boost(away_abb, injuries_df)
            home_q_risk, home_q_notes = calculate_questionable_risk(home_abb, injuries_df)
            away_q_risk, away_q_notes = calculate_questionable_risk(away_abb, injuries_df)

            home_net_inj = home_ded - home_ret
            away_net_inj = away_ded - away_ret
            inj_sp_effect = away_net_inj - home_net_inj
            inj_tot_effect = (home_ret + away_ret) - (home_ded + away_ded)

            adj_spread = raw_spreads[i] + cal['mult_spread_inj'] * inj_sp_effect
            b_sp = row['BOOK_HOME_SPREAD']
            has_book_sp = pd.notna(b_sp) and str(row['BOOK_SPREAD_STR']) not in ['N/A', 'nan', 'None']
            if has_book_sp:
                raw_edge = adj_spread - float(b_sp)
                final_spread = float(b_sp) + np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0)) if abs(raw_edge) > 9.0 else adj_spread
            else:
                final_spread = adj_spread

            inj_tot_adj = cal['mult_total_inj'] * inj_tot_effect
            proj_tot = raw_totals[i] + inj_tot_adj
            sym_home, sym_away = round((proj_tot + final_spread) / 2.0, 1), round((proj_tot - final_spread) / 2.0, 1)
            final_sp, final_tot = round(sym_home - sym_away, 1), round(sym_home + sym_away, 1)
            final_1q_tot = round(float(raw_1q_tots[i]) + 0.258 * inj_tot_adj, 1)
            final_1h_tot = round(float(raw_1h_tots[i]) + 0.508 * inj_tot_adj, 1)

            b_tot = row['BOOK_TOTAL']
            has_book_tot = pd.notna(b_tot)
            tot_edge = round(final_tot - float(b_tot), 1) if has_book_tot else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if has_book_sp else np.nan

            if has_book_sp:
                b_sp_f = float(b_sp)
                is_su_flip_any = (b_sp_f > 0 and final_sp < 0) or (b_sp_f < 0 and final_sp > 0)
                is_same_su = (b_sp_f > 0 and final_sp > 0) or (b_sp_f < 0 and final_sp < 0)
                w_sp_use = cal['w_sp_su_flip'] if is_su_flip_any else (cal['w_sp_same_su'] if is_same_su else cal['w_sp'])
                fair_sp = b_sp_f + w_sp_use * (final_sp - b_sp_f)
            else:
                fair_sp = final_sp * cal['w_sp']
            fair_tot = (float(b_tot) + cal['w_tot'] * (final_tot - float(b_tot))) if has_book_tot else final_tot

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
                p_home_cov = prob_spread_cover(fair_sp, float(b_sp), cal)
                if sp_edge >= MIN_SPREAD_EDGE:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(p_home_cov, row['HOME_SP_ODDS'])
                else:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_home_cov, row['AWAY_SP_ODDS'])

            tot_kelly_u = 0.0
            tot_sb_ev = np.nan
            if pd.notna(tot_edge) and abs(tot_edge) >= MIN_TOTAL_EDGE:
                p_over_bk = prob_total_over(fair_tot, float(b_tot), cal)
                if tot_edge >= MIN_TOTAL_EDGE:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(p_over_bk, row['OVER_ODDS'])
                else:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_over_bk, row['UNDER_ODDS'])

            raw_tot_proj = float(row['TOT_EFF_PACE_PROJ']) + inj_tot_adj
            if has_book_tot and pd.notna(tot_edge):
                raw_tot_e = raw_tot_proj - float(b_tot)
                if (tot_edge >= MIN_TOTAL_EDGE and raw_tot_e >= 0.0) or (tot_edge <= -MIN_TOTAL_EDGE and raw_tot_e <= 0.0):
                    pace_confirm = "CONFIRMED"
                else:
                    pace_confirm = "MILD"
            else:
                pace_confirm = "N/A"

            if prob_calibrator is not None:
                h_prob = round(float(prob_calibrator.predict_proba(pd.DataFrame({'ML_SPREAD': [final_sp]}))[0][1]) * 100.0, 1)
            else:
                h_prob = round(prob_spread_cover(final_sp, 0.0, cal) * 100, 1)
            a_prob = round(100.0 - h_prob, 1)

            h_ml, a_ml = row.get('BOOK_HOME_ML'), row.get('BOOK_AWAY_ML')
            ml_kelly_u = 0.0
            ml_sb_ev_pct = np.nan
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp, a_imp = american_to_implied_prob(h_ml), american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_post = cal['w_ml'] * h_prob + (1.0 - cal['w_ml']) * ((h_imp / imp_sum) * 100.0)
                a_post = cal['w_ml'] * a_prob + (1.0 - cal['w_ml']) * ((a_imp / imp_sum) * 100.0)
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

            fav_team = home_abb if (has_book_sp and float(b_sp) > 0) else (away_abb if (has_book_sp and float(b_sp) < 0) else None)

            # --- KALSHI LIVE SYNC ---
            pair = (away_abb, home_abb)
            k_sp_str = k_tot_str = k_ml_str = "—"
            k_sp_act = k_tot_act = k_ml_act = "PASS"
            k_sp_ev = k_tot_ev = k_ml_ev = np.nan
            k_sp_ev_pct = k_tot_ev_pct = k_ml_ev_pct = -99.0
            k_matched = 0

            sp_mkts = kalshi_book['spread'].get(pair, [])
            if sp_mkts:
                fav_mkts = [x for x in sp_mkts if x['team'] == fav_team] if fav_team else sp_mkts
                if not fav_mkts:
                    fav_mkts = sp_mkts
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_m = min(fav_mkts, key=lambda x: abs(x['strike'] - target_s))
                tm, st = best_m['team'], best_m['strike']
                if tm == home_abb:
                    p_yes = prob_spread_cover(fair_sp, st, cal)
                    lbl_y, lbl_n = f"{home_abb} -{st:.1f}", f"{away_abb} +{st:.1f}"
                else:
                    p_yes = prob_spread_cover(-fair_sp, st, cal)
                    lbl_y, lbl_n = f"{away_abb} -{st:.1f}", f"{home_abb} +{st:.1f}"
                ev_r = eval_binary_book(p_yes, best_m['yb'], best_m['ya'], best_m['nb'], best_m['na'], lbl_y, lbl_n, k_sp_taker, k_sp_maker)
                k_matched += 1
                k_sp_act, k_sp_ev, k_sp_ev_pct = ev_r['action'], ev_r['net_ev_c'], ev_r['ev_pct']
                k_sp_str = format_exch_action(ev_r, q_lock)

            tot_mkts = kalshi_book['total'].get(pair, [])
            if tot_mkts:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                best_t = min(tot_mkts, key=lambda x: abs(x['strike'] - target_t))
                st = best_t['strike']
                p_over = prob_total_over(fair_tot, st, cal)
                ev_t = eval_binary_book(p_over, best_t['yb'], best_t['ya'], best_t['nb'], best_t['na'], f"O{st:.1f}", f"U{st:.1f}", k_tot_taker, k_tot_maker)
                k_matched += 1
                k_tot_act, k_tot_ev, k_tot_ev_pct = ev_t['action'], ev_t['net_ev_c'], ev_t['ev_pct']
                k_tot_str = format_exch_action(ev_t, q_lock)

            ml_mkt = kalshi_book['ml'].get(pair, {})
            if home_abb in ml_mkt:
                yb, ya, nb, na = ml_mkt[home_abb]
                ev_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, k_ml_taker, k_ml_maker, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True, bayes_w=cal['w_ml'])
                k_matched += 1
                k_ml_act, k_ml_ev, k_ml_ev_pct = ev_ml['action'], ev_ml['net_ev_c'], ev_ml['ev_pct']
                if ev_ml['action'] in ['BUY', 'LIMIT']:
                    k_ml_str = format_exch_action(ev_ml, q_lock)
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
                    ev_pm_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, pm_ml['taker_rate'], POLY_MAKER_RATE, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True, bayes_w=cal['w_ml'])
                    pm_ml_act, pm_ml_ev, pm_ml_ev_pct = ev_pm_ml['action'], ev_pm_ml['net_ev_c'], ev_pm_ml['ev_pct']
                    if ev_pm_ml['action'] in ['BUY', 'LIMIT']:
                        pm_ml_str = format_exch_action(ev_pm_ml, q_lock)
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
                if fav_team:
                    fav_pm_sps = [
                        x for x in pm_sps
                        if (x['team_a'] == fav_team and x['hcap_a'] < 0) or (x['team_b'] == fav_team and x['hcap_b'] < 0)
                    ]
                    if fav_pm_sps:
                        pm_sps = fav_pm_sps
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_ps = min(pm_sps, key=lambda x: abs(abs(x['hcap_a']) - target_s))
                ta, ha = best_ps['team_a'], best_ps['hcap_a']
                tb, hb = best_ps['team_b'], best_ps['hcap_b']
                p_cov_a = prob_spread_cover(fair_sp if ta == home_abb else -fair_sp, -ha, cal)
                lbl_a = f"{ta} {ha:+.1f}"
                lbl_b = f"{tb} {hb:+.1f}"
                ev_pm_sp = eval_binary_book(p_cov_a, best_ps['ab'], best_ps['aa'], best_ps['bb'], best_ps['ba'], lbl_a, lbl_b, best_ps['taker_rate'], POLY_MAKER_RATE)
                pm_sp_act, pm_sp_ev, pm_sp_ev_pct = ev_pm_sp['action'], ev_pm_sp['net_ev_c'], ev_pm_sp['ev_pct']
                pm_sp_str = format_exch_action(ev_pm_sp, q_lock)

            pm_tots = poly_book['total'].get(p_key, [])
            if pm_tots:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                bt_pm = min(pm_tots, key=lambda x: abs(x['strike'] - target_t))
                st = bt_pm['strike']
                if bt_pm['has_clob']:
                    p_over_pm = prob_total_over(fair_tot, st, cal)
                    ev_pm_tot = eval_binary_book(p_over_pm, bt_pm['ob'], bt_pm['oa'], bt_pm['ub'], bt_pm['ua'], f"O{st:.1f}", f"U{st:.1f}", bt_pm['taker_rate'], POLY_MAKER_RATE)
                    pm_tot_act, pm_tot_ev, pm_tot_ev_pct = ev_pm_tot['action'], ev_pm_tot['net_ev_c'], ev_pm_tot['ev_pct']
                    if ev_pm_tot['action'] in ['BUY', 'LIMIT']:
                        pm_tot_str = format_exch_action(ev_pm_tot, q_lock)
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

            scored_pre_games.append({
                'GAME_DATE': row['GAME_DATE'], 'GAME_ID': row['GAME_ID'], 'MATCHUP': row['MATCHUP'],
                'TIP_TIME': row['TIP_TIME'], 'GAME_STATE': row['GAME_STATE'], 'SORT_TS': row['SORT_TS'],
                'HOME_TEAM': home_abb, 'AWAY_TEAM': away_abb,
                'HOME_IS_B2B': int(row['HOME_IS_B2B']), 'AWAY_IS_B2B': int(row['AWAY_IS_B2B']),
                'PROJ_AWAY_PTS': sym_away, 'PROJ_HOME_PTS': sym_home,
                'RAW_SPREAD': round(float(raw_spreads[i]), 2),
                'RAW_TOTAL': round(float(raw_totals[i]), 2),
                'PROJ_TOTAL': final_tot, 'PROJ_1Q_TOT': final_1q_tot, 'PROJ_1H_TOT': final_1h_tot,
                'TOT_EFF_PACE_PROJ': round(raw_tot_proj, 1), 'PACE_CONFIRM': pace_confirm,
                'BOOK_TOTAL': b_tot, 'TOTAL_EDGE': tot_edge,
                'PROJ_SPREAD': final_sp, 'BOOK_SPREAD_STR': row['BOOK_SPREAD_STR'], 'SPREAD_EDGE': sp_edge,
                'BOOK_HOME_SPREAD': b_sp, 'AWAY_WIN_PROB': a_prob, 'HOME_WIN_PROB': h_prob,
                'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml, 'BOOK_ML_STR': ml_str,
                'ML_VALUE_PICK': ml_pick, 'ML_EDGE': ml_edge,
                'HOME_SP_ODDS': row['HOME_SP_ODDS'], 'AWAY_SP_ODDS': row['AWAY_SP_ODDS'],
                'OVER_ODDS': row['OVER_ODDS'], 'UNDER_ODDS': row['UNDER_ODDS'],
                'DOG_FILTERED': int(is_su_flip_big),
                'SPREAD_KELLY_U': spread_kelly_u, 'TOT_KELLY_U': tot_kelly_u, 'ML_KELLY_U': ml_kelly_u,
                'RAW_SPREAD_KELLY_U': spread_kelly_u, 'RAW_TOT_KELLY_U': tot_kelly_u, 'RAW_ML_KELLY_U': ml_kelly_u,
                'SAME_GAME_CORR': 0,
                'BEST_SIDE_PLAY': best_side_play, 'BEST_TOT_PLAY': best_tot_play,
                'HOME_INJ_NET': round(home_net_inj, 2),
                'AWAY_INJ_NET': round(away_net_inj, 2),
                'INJ_SPREAD_ADJ': round(inj_sp_effect, 2),
                'INJ_TOTAL_ADJ': round(inj_tot_effect, 2),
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

        scored_pre_games, slate_risk_u, slate_scale_f = apply_portfolio_risk_budgeting(scored_pre_games)
        print(f"Portfolio Slate Budget: Total Risk={slate_risk_u:.2f}u (Scale={slate_scale_f:.3f} | Cap={MAX_SLATE_GAME_UNITS:.1f}u)")
        final_rows.extend(scored_pre_games)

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
import re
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
        "\n### 4. Lineup Impact & Injury Adjustment Audit\n\n",
        "| Lineup Status | Spreads Record | Win % | Net Units | Totals Record | Win % | Net Units |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    has_sp_col = 'INJ_SPREAD_ADJ' in graded.columns
    if has_sp_col:
        inj_sp_games = graded[graded['INJ_SPREAD_ADJ'].fillna(0.0).abs() >= 1.0]
        no_inj_sp = graded[graded['INJ_SPREAD_ADJ'].fillna(0.0).abs() < 1.0]
    else:
        inj_mask = graded['INJURY_NOTES'].astype(str).str.contains(r'\(-[0-9.]+\)', regex=True)
        inj_sp_games = graded[inj_mask]
        no_inj_sp = graded[~inj_mask]

    r1_sp, p1_sp, u1_sp, _, _ = summarize_bucket(inj_sp_games[inj_sp_games['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE], 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
    r1_t, p1_t, u1_t, _, _ = summarize_bucket(inj_sp_games[(inj_sp_games['GAME_DATE'].astype(str) >= V25_START_DATE) & (inj_sp_games['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE)], 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
    lines.append(f"| Heavy Lineup Impact (|Adj| >= 1.0) | {r1_sp} | {p1_sp} | {u1_sp} | {r1_t} | {p1_t} | {u1_t} |\n")

    r0_sp, p0_sp, u0_sp, _, _ = summarize_bucket(no_inj_sp[no_inj_sp['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE], 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
    r0_t, p0_t, u0_t, _, _ = summarize_bucket(no_inj_sp[(no_inj_sp['GAME_DATE'].astype(str) >= V25_START_DATE) & (no_inj_sp['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE)], 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
    lines.append(f"| Baseline Strength (|Adj| < 1.0) | {r0_sp} | {p0_sp} | {u0_sp} | {r0_t} | {p0_t} | {u0_t} |\n")

    lines.extend([
        "\n### 5. Moneyline Value & Closing Line Value (CLV)\n\n",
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

    for inj_col in ['HOME_INJ_NET', 'AWAY_INJ_NET', 'INJ_SPREAD_ADJ', 'INJ_TOTAL_ADJ']:
        if inj_col not in hist_df.columns:
            hist_df[inj_col] = np.nan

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

    opp_box = df[['GAME_ID', 'TEAM_ID', 'OREB', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_FF', 'OREB': 'OPP_OREB', 'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_box, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_FF']].drop(columns=['OPP_ID_FF']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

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
    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.50 * r_10 + 0.50 * r_5

    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req = ['ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT', 'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC', 'OREB_PCT_REC']
    df = df.dropna(subset=req).reset_index(drop=True)

    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_df = home_df.rename(columns={c: f"HOME_{c}" for c in home_df.columns if c not in keys})
    away_df = away_df.rename(columns={c: f"AWAY_{c}" for c in away_df.columns if c not in keys})
    m = pd.merge(home_df, away_df, on=keys)

    m['EXP_PACE_TOT'] = (m['HOME_PACE_TOT'] * m['AWAY_PACE_TOT']) / m['LEAGUE_PACE']
    h_eff_tot = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    a_eff_tot = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    m['TOT_EFF_PACE_PROJ'] = (m['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)

    m['COMB_FG3A_RATE'] = m['HOME_FG3A_RATE_REC'] + m['AWAY_FG3A_RATE_REC']
    m['COMB_FT_RATE'] = m['HOME_FT_RATE_REC'] + m['AWAY_FT_RATE_REC']
    m['COMB_TOV_RATE'] = m['HOME_TOV_RATE_REC'] + m['AWAY_TOV_RATE_REC']
    m['COMB_OREB_PCT'] = m['HOME_OREB_PCT_REC'] + m['AWAY_OREB_PCT_REC']
    m['MIN_REST'] = np.minimum(m['HOME_DAYS_REST'], m['AWAY_DAYS_REST'])
    m['COMB_GAMES_7D'] = m['HOME_GAMES_7D'] + m['AWAY_GAMES_7D']
    m['PACE_MISMATCH'] = np.abs(m['HOME_PACE_TOT'] - m['AWAY_PACE_TOT'])
    m['HOME_REST_ADV'] = ((m['HOME_IS_B2B'] == 0) & (m['AWAY_IS_B2B'] == 1)).astype(float)
    m['AWAY_REST_ADV'] = ((m['HOME_IS_B2B'] == 1) & (m['AWAY_IS_B2B'] == 0)).astype(float)
    m['TARGET_TOTAL_PTS'] = m['HOME_PTS'] + m['AWAY_PTS']
    return m.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

def audit_totals_compression_and_shootout(hist_path) -> list[str]:
    lines = ["## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)\n\n"]
    if not hist_path.exists():
        return lines + ["- *No historical_projections.csv found.*\n\n"]
    h = pd.read_csv(hist_path)
    g = h[(h['ACTUAL_TOTAL'].notna()) & (h['GAME_DATE'].astype(str) >= V25_START_DATE)].copy()
    if g.empty:
        return lines + ["- *No graded v2.5+ games.*\n\n"]

    lines.append("### Model Compression by Book Total Bucket (Since Nov 30)\n\n")
    lines.append("| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
    for lbl, (lo, hi) in [("< 218.0", (0, 217.99)), ("218.0 – 225.5", (218.0, 225.99)), ("226.0 – 232.5", (226.0, 232.99)), ("233.0+", (233.0, 400.0))]:
        sub = g[g['BOOK_TOTAL'].between(lo, hi)]
        if not sub.empty:
            bias = (sub['PROJ_TOTAL'] - sub['BOOK_TOTAL']).mean()
            lines.append(f"| {lbl} | {len(sub)} | {sub['BOOK_TOTAL'].mean():.1f} | {sub['PROJ_TOTAL'].mean():.1f} | {sub['ACTUAL_TOTAL'].mean():.1f} | {bias:+.1f} |\n")

    lines.append("\n### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)\n\n")
    lines.append("| Segment | Record | Win % | Net Units | Avg Actual - Book |\n| :--- | :---: | :---: | :---: | :---: |\n")
    if 'PACE_CONFIRM' in g.columns:
        for lbl, mask in [
            ("SHOOTOUT_WARN (U233+)", g['PACE_CONFIRM'].astype(str) == 'SHOOTOUT_WARN'),
            ("Non-Warn Totals (4.5+)", (g['PACE_CONFIRM'].astype(str) != 'SHOOTOUT_WARN') & (g['TOTAL_EDGE'].abs() >= 4.5)),
            ("All 233+ Book Totals (Under edge 4.5+)", (g['BOOK_TOTAL'] >= 233.0) & (g['TOTAL_EDGE'] <= -4.5)),
            ("All <218 Book Totals (Over edge 4.5+)", (g['BOOK_TOTAL'] < 218.0) & (g['TOTAL_EDGE'] >= 4.5)),
        ]:
            sub = g[mask].copy()
            if not sub.empty:
                act_diff = (sub['ACTUAL_TOTAL'] - sub['BOOK_TOTAL']).mean()
                valid = sub[sub['TOTAL_EDGE'].abs() >= 4.5]
                if not valid.empty:
                    pick_over = valid['TOTAL_EDGE'] > 0
                    diff = valid['ACTUAL_TOTAL'] - valid['BOOK_TOTAL']
                    w = int(np.where(pick_over, diff > 0, diff < 0).sum())
                    l = int(np.where(pick_over, diff < 0, diff > 0).sum())
                    u = w * 1.0 - l * 1.1
                    pct = (w / (w + l) * 100.0) if (w + l) > 0 else 0.0
                    lines.append(f"| {lbl} | {w}W–{l}L | {pct:.1f}% | {u:+.2f}u | {act_diff:+.1f} |\n")
                else:
                    lines.append(f"| {lbl} | 0W–0L | 0.0% | +0.00u | {act_diff:+.1f} |\n")
    lines.append("\n")
    return lines

def fit_predict_total(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], alphas: np.ndarray, residual: bool = False, recency_wt: float = 1.0) -> np.ndarray:
    if residual:
        y_tr = (tr['TARGET_TOTAL_PTS'] - tr['TOT_EFF_PACE_PROJ']).values
    else:
        y_tr = tr['TARGET_TOTAL_PTS'].values

    w_tr = np.where(tr['SEASON'] == '2026-27', recency_wt, np.where(tr['SEASON'] == '2025-26', 1.0 + 0.35 * (recency_wt - 1.0), 1.0))
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr[feats])
    X_te = scaler.transform(te[feats])
    model = RidgeCV(alphas=alphas).fit(X_tr, y_tr, sample_weight=w_tr)
    preds = model.predict(X_te)
    if residual:
        return te['TOT_EFF_PACE_PROJ'].values + preds
    return preds

def run_totals_bakeoff(raw_df: pd.DataFrame) -> list[str]:
    df_std = build_candidate_features(raw_df, winsorize=False)
    df_win = build_candidate_features(raw_df, winsorize=True)

    base_tot = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]
    enh_tot = base_tot + ['COMB_OREB_PCT', 'HOME_REST_ADV', 'AWAY_REST_ADV']
    resid_feats = [
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]

    a_std = np.logspace(0, 3.5, 35)
    a_low = np.logspace(0, 1.8, 25)
    a_res = np.logspace(0.5, 4, 35)

    experiments = [
        ("v3.5 Raw Ridge (Current)", df_std, base_tot, a_std, False, 1.0),
        ("Low-Alpha Raw Ridge (1..63)", df_win, enh_tot, a_low, False, 1.0),
        ("Raw Ridge + Win + OREB% + Rest", df_win, enh_tot, a_std, False, 1.0),
        ("Raw Ridge + Win + OREB% + 2.5x Wt", df_win, enh_tot, a_std, False, 2.5),
        ("Pure TOT_EFF_PACE_PROJ (0 Ridge)", df_win, [], a_res, True, 1.0),
        ("Residual Ridge (y - TOT_PROJ)", df_win, resid_feats, a_res, True, 1.0),
        ("Residual Ridge + 2.5x Recency Wt", df_win, resid_feats, a_res, True, 2.5),
    ]

    lines = ["## 2. Raw vs. Residual Totals Model Bake-Off\n\n"]
    lines.append("| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: |\n")

    te_act = df_win[df_win['SEASON'] == '2026-27']['TARGET_TOTAL_PTS'].values
    act_width = float(np.percentile(te_act, 95) - np.percentile(te_act, 5)) if len(te_act) >= 20 else np.nan
    lines.append(f"| *Actual 2026-27 Totals* | *—* | *—* | *—* | *{act_width:.1f} pts* |\n")

    for name, dset, feats, alphas, is_res, wt in experiments:
        tr1 = dset[dset['SEASON'] == '2024-25']
        te1 = dset[dset['SEASON'] == '2025-26']
        tr2 = dset[dset['SEASON'].isin(['2024-25', '2025-26'])]
        te2 = dset[dset['SEASON'] == '2026-27'].copy()
        te2['WEEK'] = te2['GAME_DATE'].dt.to_period('W')

        if len(feats) == 0:
            p25 = te1['TOT_EFF_PACE_PROJ'].values
            wk_preds = te2['TOT_EFF_PACE_PROJ'].values
            wk_y = te2['TARGET_TOTAL_PTS'].values
        else:
            p25 = fit_predict_total(tr1, te1, feats, alphas, residual=is_res, recency_wt=1.0)
            wk_preds, wk_y = [], []
            for wk in sorted(te2['WEEK'].unique()):
                cur_te = te2[te2['WEEK'] == wk]
                cur_tr = pd.concat([tr2, te2[te2['WEEK'] < wk]], ignore_index=True)
                wk_preds.extend(fit_predict_total(cur_tr, cur_te, feats, alphas, residual=is_res, recency_wt=wt))
                wk_y.extend(cur_te['TARGET_TOTAL_PTS'].values)
            wk_preds = np.array(wk_preds)
            wk_y = np.array(wk_y)

        rmse_25 = float(np.sqrt(mean_squared_error(te1['TARGET_TOTAL_PTS'].values, p25)))
        rmse_26 = float(np.sqrt(mean_squared_error(wk_y, wk_preds)))
        bias_26 = float(np.mean(wk_y - wk_preds))
        width = float(np.percentile(wk_preds, 95) - np.percentile(wk_preds, 5)) if len(wk_preds) >= 20 else np.nan
        lines.append(f"| {name} | {rmse_25:.3f} | {rmse_26:.3f} | {bias_26:+.2f} | {width:.1f} pts |\n")

    lines.append("\n")
    return lines

def main():
    base_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    out_path = config.REPORTS_DIR / "backtest_report.md"

    lines = ["# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit\n\n"]
    lines.extend(audit_totals_compression_and_shootout(hist_path))
    if base_path.exists():
        raw_df = pd.read_csv(base_path)
        lines.extend(run_totals_bakeoff(raw_df))

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Residual Totals & SHOOTOUT_WARN audit written to {out_path}")

if __name__ == "__main__":
    main()
```

---

## FILE: `alpha_scanner.py`

```python
import json
import math
import re
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, norm, poisson, t as student_t

import config

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_SERIES_API = "https://api.elections.kalshi.com/trade-api/v2/series"
POLY_API = "https://gamma-api.polymarket.com/events"
POLY_CLOB_BOOKS_API = "https://clob.polymarket.com/books"

KALSHI_TAKER_BASE = 0.07
KALSHI_MAKER_BASE = 0.0175
POLY_TAKER_RATE = 0.05
MIN_POLY_NOTIONAL = 2.0

PROP_KELLY_MULT = 0.04
MIN_PROP_UNIT = 0.25
MAX_PROP_UNIT = 0.50
REAL_MONEY_MIN_EV_C = 4.5
MAX_PROPS_PER_GAME = 2
PRIOR_3PA_COUNT = 35.0

# --- PORTFOLIO PROPS RISK BUDGETING & CORRELATION DISCOUNTING ---
MAX_SLATE_PROPS_UNITS = 2.50
CROSS_MKT_PROP_DISCOUNT = 0.85
SAME_GAME_PROP_DISCOUNT = 0.90
MIN_SCALED_PROP_UNIT = 0.15

OVERDISPERSION_PRIOR = {
    'FG3M': 1.32,
    'REB': 1.25,
    'AST': 1.28,
}

RATE_BLEND_WEIGHTS = {
    'PTS': (0.50, 0.50),
    'REB': (0.60, 0.40),
    'AST': (0.60, 0.40),
    'PRA': (0.55, 0.45),
    'FG3A': (0.60, 0.40),
}

PROP_SERIES = {
    'KXNBAPTS': 'PTS',
    'KXNBAREB': 'REB',
    'KXNBAAST': 'AST',
    'KXNBA3PT': 'FG3M',
    'KXNBAPRA': 'PRA',
}

PERIOD_WATCH_SERIES = {
    '1H_TOT': 'KXNBA1HTOTAL',
    '1Q_TOT': 'KXNBA1QTOTAL',
}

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

CANONICAL_NAME_ALIASES = {
    'alexandre sarr': 'alex sarr',
    'nicolas claxton': 'nic claxton',
    'carlton carrington': 'bub carrington',
    'herbert jones': 'herb jones',
    'kenyon martin jr': 'kj martin',
    'ronald holland ii': 'ron holland ii',
}

SUFFIX_STRIP_PATTERN = re.compile(r'\b(jr|sr|ii|iii|iv|v)$')

SORTED_TEAM_PATTERNS = [
    (re.compile(r'\b' + re.escape(k) + r'\b'), v)
    for k, v in sorted(NAME_TO_ABB.items(), key=lambda kv: len(kv[0]), reverse=True)
]
POLY_SUBMARKET_EXCLUDES = ('1h', 'half', 'quarter', '1q', '2q', '3q', '4q', 'team total')


def load_calibration_params() -> dict:
    cal = {
        'prod_total_sd': 16.22,
        'w_sp': 0.40,
        'w_sp_same_su': 0.45,
        'w_sp_su_flip': 0.20,
        'w_tot': 0.45,
        'q1_tot_sd': 8.0,
        'q1_tot_df': 24.0,
        'q1_tot_scale': 7.8,
        'h1_tot_sd': 11.2,
        'h1_tot_df': 24.0,
        'h1_tot_scale': 10.9,
    }
    p = config.MODELS_DIR / "calibration_stats.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k in list(cal.keys()):
                if d.get(k) is not None:
                    cal[k] = float(d[k])
        except Exception:
            pass
    cal['prod_total_sd'] = max(cal['prod_total_sd'], 12.0)
    cal['q1_tot_df'] = max(cal['q1_tot_df'], 4.0)
    cal['q1_tot_scale'] = max(cal['q1_tot_scale'], 5.0)
    cal['h1_tot_df'] = max(cal['h1_tot_df'], 4.0)
    cal['h1_tot_scale'] = max(cal['h1_tot_scale'], 7.5)
    for wk in ('w_sp', 'w_sp_same_su', 'w_sp_su_flip', 'w_tot'):
        cal[wk] = float(np.clip(cal[wk], 0.05, 0.85))
    return cal


def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)


def normalize_name(name: str) -> str:
    if not name:
        return ''
    nfkd = unicodedata.normalize('NFKD', str(name))
    ascii_only = ''.join(ch for ch in nfkd if not unicodedata.combining(ch))
    normed = ' '.join(re.sub(r'[^a-z0-9\s]', '', ascii_only.lower()).split())
    return CANONICAL_NAME_ALIASES.get(normed, normed)


def strip_name_suffix(norm_name: str) -> str:
    return SUFFIX_STRIP_PATTERN.sub('', norm_name).strip()


def match_team_name(text: str) -> str:
    t = str(text).lower().strip()
    for pat, abb in SORTED_TEAM_PATTERNS:
        if pat.search(t):
            return abb
    return normalize_team(t) if len(t) <= 4 else ''


def extract_teams_from_text(text: str) -> list[str]:
    t = str(text).lower().strip()
    hits = []
    for pat, abb in SORTED_TEAM_PATTERNS:
        for m in pat.finditer(t):
            hits.append((m.start(), abb))
    hits.sort(key=lambda x: x[0])
    return list(dict.fromkeys(abb for _, abb in hits))


def safe_px(val) -> float:
    try:
        if val is None or val == '':
            return np.nan
        f = float(val)
        return f if 0.0 <= f <= 1.0 else np.nan
    except Exception:
        return np.nan


def parse_json_list_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            p = json.loads(val)
            return p if isinstance(p, list) else []
        except Exception:
            return []
    return []


def create_session() -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({'User-Agent': 'Mozilla/5.0'})
    return s


def fit_bayes_weights(log_path) -> tuple[float, dict]:
    """Learns regularized Brier-optimal model-vs-market Bayes weight bounded cleanly to [0.25, 0.55]."""
    default_w = 0.40
    cat_weights = {f"PROP_{sk}": default_w for sk in PROP_SERIES.values()}
    if not log_path.exists():
        return default_w, cat_weights
    try:
        df = pd.read_csv(log_path)
        if df.empty or 'RESULT' not in df.columns or 'CATEGORY' not in df.columns:
            return default_w, cat_weights
        p_df = df[df['CATEGORY'].astype(str).str.startswith('PROP_') & df['RESULT'].isin(['WIN', 'LOSS'])].copy()
        if len(p_df) < 25:
            return default_w, cat_weights

        pm = p_df['P_MODEL'].astype(float).values / 100.0
        pp = p_df['P_POST'].astype(float).values / 100.0
        if 'MARKET_MID' in p_df.columns:
            mm_raw = pd.to_numeric(p_df['MARKET_MID'], errors='coerce').values / 100.0
            mm_fallback = np.clip((pp - 0.40 * pm) / 0.60, 0.15, 0.85)
            mm = np.where(np.isnan(mm_raw), mm_fallback, mm_raw)
        else:
            mm = np.clip((pp - 0.40 * pm) / 0.60, 0.15, 0.85)
        y = (p_df['RESULT'] == 'WIN').astype(float).values

        grid = np.linspace(0.25, 0.55, 13)

        def best_w(mask, anchor_w: float, reg: float = 0.008) -> float:
            pm_s, mm_s, y_s = pm[mask], mm[mask], y[mask]
            if len(y_s) < 25:
                return anchor_w
            losses = [float(np.mean((w * pm_s + (1.0 - w) * mm_s - y_s) ** 2)) + reg * ((w - anchor_w) ** 2) for w in grid]
            return round(float(grid[int(np.argmin(losses))]), 3)

        global_w = best_w(np.ones(len(y), dtype=bool), default_w, reg=0.008)
        for cat in cat_weights:
            c_mask = (p_df['CATEGORY'].astype(str) == cat).values
            cat_weights[cat] = best_w(c_mask, global_w, reg=0.012)
        return global_w, cat_weights
    except Exception:
        return default_w, cat_weights


def fetch_kalshi_fees(session: requests.Session, series: str) -> tuple[float, float]:
    try:
        r = session.get(f"{KALSHI_SERIES_API}/{series}", timeout=5)
        if r.status_code == 200:
            s_obj = r.json().get('series', {}) or {}
            ft = str(s_obj.get('fee_type', 'quadratic_with_maker_fees')).lower()
            mult = float(s_obj.get('fee_multiplier', 1.0) or 1.0)
            if ft == 'flat':
                return 0.0, 0.0
            taker = KALSHI_TAKER_BASE * mult
            maker = 0.035 * mult if 'combo_maker' in ft else (KALSHI_MAKER_BASE * mult if 'maker' in ft else 0.0)
            return taker, maker
    except Exception:
        pass
    return KALSHI_TAKER_BASE, KALSHI_MAKER_BASE


def fetch_kalshi_markets(session: requests.Session, series: str, date_code: str, max_pages: int = 14) -> list:
    matched, cursor = [], None
    for _ in range(max_pages):
        params = {'status': 'open', 'series_ticker': series, 'mve_filter': 'exclude', 'limit': 200}
        if cursor:
            params['cursor'] = cursor
        try:
            r = session.get(KALSHI_API, params=params, timeout=7)
            if r.status_code == 429:
                time.sleep(0.5)
                continue
            if r.status_code != 200:
                break
            payload = r.json()
            markets = payload.get('markets', []) or []
            for m in markets:
                if date_code in str(m.get('event_ticker', '')).upper():
                    matched.append(m)
            cursor = payload.get('cursor')
            if not cursor or not markets:
                break
        except Exception:
            break
    return matched


def get_bbo(m: dict) -> tuple[float, float, float, float]:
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
    return yb, ya, nb, na


def calc_prop_kelly_u(p_post: float, all_in_cost: float) -> float:
    if all_in_cost <= 0.01 or all_in_cost >= 0.99 or p_post <= all_in_cost:
        return 0.0
    full_k = (p_post - all_in_cost) / (1.0 - all_in_cost)
    raw_u = PROP_KELLY_MULT * full_k * 100.0
    return round(min(MAX_PROP_UNIT, max(MIN_PROP_UNIT, raw_u)), 2)


def eval_prop_side(
    p_model_yes: float, yb: float, ya: float, nb: float, na: float,
    taker_r: float, maker_r: float, label_yes: str, label_no: str,
    bayes_w: float = 0.40, min_ev_c: float = 3.5,
    min_px: float = 0.30, max_px: float = 0.74,
    max_limit_spread: float = 0.04, allow_buy: bool = True, allow_limit: bool = True
) -> dict | None:
    best = None
    for side_code, lbl, p_raw, bid, ask in [('YES', label_yes, p_model_yes, yb, ya), ('NO', label_no, 1.0 - p_model_yes, nb, na)]:
        if pd.isna(ask) or ask < min_px or ask > max_px:
            continue
        if pd.isna(bid) or bid < (min_px - 0.05):
            continue
        spread = ask - bid
        if spread < 0 or spread > 0.05:
            continue
        mid = (ask + bid) / 2.0
        if abs(p_raw - mid) > 0.22:
            continue
        p = bayes_w * p_raw + (1.0 - bayes_w) * mid

        taker_fee = taker_r * ask * (1.0 - ask)
        taker_ev = p - ask - taker_fee

        limit_px = round(bid + 0.01, 2) if spread >= 0.02 else round(bid, 2)
        if spread >= 0.02:
            limit_px = min(limit_px, round(ask - 0.01, 2))
        maker_fee = maker_r * limit_px * (1.0 - limit_px)
        maker_ev = p - limit_px - maker_fee

        if allow_buy and taker_ev >= (min_ev_c / 100.0) and spread <= 0.03:
            act, ev_use, px_use, fee_use = 'BUY', taker_ev, ask, taker_fee
        elif allow_limit and maker_ev >= (min_ev_c / 100.0) and spread <= max_limit_spread:
            act, ev_use, px_use, fee_use = 'LIMIT', maker_ev, limit_px, maker_fee
        else:
            continue

        if best is None or ev_use > best['ev_f']:
            kelly_u = calc_prop_kelly_u(p, px_use + fee_use)
            best = {
                'action': act, 'side_code': side_code, 'label': lbl,
                'px_c': round(px_use * 100, 1), 'ask_c': round(ask * 100, 1),
                'bid_c': round(bid * 100, 1), 'fee_c': round(fee_use * 100, 2),
                'mid_c': round(mid * 100, 2),
                'ev_c': round(ev_use * 100, 1), 'ev_f': ev_use,
                'p_model': round(p_raw * 100, 1), 'p_post': round(p * 100, 1),
                'kelly_u': kelly_u, 'spread_c': round(spread * 100, 1)
            }
    return best


def discrete_prob_ge(stat_key: str, threshold: int, mu: float, emp_sd: float, n_games: int = 10) -> float:
    if mu <= 0.05:
        return 0.01
    if threshold <= 0:
        return 0.99
    if stat_key in OVERDISPERSION_PRIOR:
        disp_prior = OVERDISPERSION_PRIOR[stat_key]
        emp_var = max(emp_sd ** 2, 0.0)
        prior_var = disp_prior * mu
        w_emp = min(max(n_games, 0), 20) / (min(max(n_games, 0), 20) + 12.0)
        var_blend = w_emp * emp_var + (1.0 - w_emp) * prior_var
        min_var = (1.15 if stat_key == 'FG3M' else 1.06) * mu
        var_final = max(var_blend, min_var)
        if var_final <= mu * 1.01:
            return float(np.clip(poisson.sf(threshold - 1, mu), 0.01, 0.99))
        r = (mu ** 2) / (var_final - mu)
        p = mu / var_final
        return float(np.clip(nbinom.sf(threshold - 1, r, p), 0.01, 0.99))

    floor_sd = math.sqrt(max(mu, 1.0) * (2.2 if stat_key == 'PTS' else 2.7))
    sd = max(0.65 * emp_sd + 0.35 * floor_sd, 2.5)
    return float(np.clip(norm.sf(threshold - 0.5, loc=mu, scale=sd), 0.01, 0.99))


def build_opponent_stat_factors(t_26: pd.DataFrame) -> dict:
    if t_26.empty:
        return {}
    opp = t_26[['GAME_ID', 'TEAM_ABBREVIATION', 'PTS', 'REB', 'AST', 'FG3M']].copy().rename(columns={
        'TEAM_ABBREVIATION': 'OPP_OFF_TEAM',
        'PTS': 'OPP_PTS_ALW', 'REB': 'OPP_REB_ALW',
        'AST': 'OPP_AST_ALW', 'FG3M': 'OPP_FG3M_ALW'
    })
    merged = pd.merge(t_26[['GAME_ID', 'GAME_DATE_STR', 'TEAM_ABBREVIATION']], opp, on='GAME_ID', how='inner')
    merged = merged[merged['TEAM_ABBREVIATION'] != merged['OPP_OFF_TEAM']].reset_index(drop=True)
    if merged.empty:
        return {}

    lg_pts = max(float(merged['OPP_PTS_ALW'].mean()), 100.0)
    lg_reb = max(float(merged['OPP_REB_ALW'].mean()), 35.0)
    lg_ast = max(float(merged['OPP_AST_ALW'].mean()), 20.0)
    lg_fg3m = max(float(merged['OPP_FG3M_ALW'].mean()), 10.0)

    factors = {}
    for t_abb, grp in merged.groupby('TEAM_ABBREVIATION'):
        if len(grp) < 5:
            continue
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        l15 = grp.head(15)

        def shrunk_mult(col: str, lg_avg: float, lo: float = 0.93, hi: float = 1.07) -> float:
            val = 0.60 * float(l15[col].mean()) + 0.40 * float(grp[col].mean())
            ratio = val / lg_avg
            return float(np.clip(1.0 + 0.50 * (ratio - 1.0), lo, hi))

        m_pts = shrunk_mult('OPP_PTS_ALW', lg_pts)
        m_reb = shrunk_mult('OPP_REB_ALW', lg_reb)
        m_ast = shrunk_mult('OPP_AST_ALW', lg_ast)
        m_fg3m = shrunk_mult('OPP_FG3M_ALW', lg_fg3m, lo=0.92, hi=1.08)
        m_pra = float(np.clip(0.65 * m_pts + 0.20 * m_reb + 0.15 * m_ast, 0.93, 1.07))
        factors[t_abb] = {'PTS': m_pts, 'REB': m_reb, 'AST': m_ast, 'FG3M': m_fg3m, 'PRA': m_pra}
    return factors


def load_active_rosters() -> dict[str, set[str]]:
    roster_path = config.PROCESSED_DATA_DIR / "active_rosters_2026.csv"
    active_rosters = {}
    if not roster_path.exists():
        return active_rosters
    try:
        r_df = pd.read_csv(roster_path)
        for _, rr in r_df.iterrows():
            ta = normalize_team(rr.get('TEAM_ABBREVIATION', ''))
            nn = normalize_name(rr.get('PLAYER_NAME', ''))
            if ta and nn:
                s = active_rosters.setdefault(ta, set())
                s.add(nn)
                sn = strip_name_suffix(nn)
                if sn:
                    s.add(sn)
    except Exception:
        pass
    return active_rosters


def build_player_engine_data(today_str: str, inj_df: pd.DataFrame) -> tuple[dict, dict, set, dict, dict]:
    p_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    t_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not p_path.exists() or not t_path.exists():
        return {}, {}, set(), {}, {}

    p_df = pd.read_csv(p_path)
    t_df = pd.read_csv(t_path)
    if p_df.empty or t_df.empty:
        return {}, {}, set(), {}, {}

    active_rosters = load_active_rosters()

    p_df['GAME_ID'] = p_df['GAME_ID'].astype(str)
    p_df['GAME_DATE_STR'] = pd.to_datetime(p_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    p_df = p_df[p_df['GAME_DATE_STR'] < today_str].copy()
    p_df['TEAM_ABBREVIATION'] = p_df['TEAM_ABBREVIATION'].map(normalize_team)
    p_df['PRA'] = p_df['PTS'] + p_df['REB'] + p_df['AST']
    if 'FG3M' not in p_df.columns:
        p_df['FG3M'] = 0.0
    if 'FG3A' not in p_df.columns:
        p_df['FG3A'] = p_df['FG3M'] * 2.75
    p_df['NORM_NAME'] = p_df['PLAYER_NAME'].map(normalize_name)

    tot_3a = float(p_df['FG3A'].sum())
    tot_3m = float(p_df['FG3M'].sum())
    lg_fg3_pct = float(np.clip(tot_3m / tot_3a, 0.30, 0.42)) if tot_3a > 100.0 else 0.36

    t_df['GAME_ID'] = t_df['GAME_ID'].astype(str)
    t_df['GAME_DATE_STR'] = pd.to_datetime(t_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    t_df['TEAM_ABBREVIATION'] = t_df['TEAM_ABBREVIATION'].map(normalize_team)
    t_26 = t_df[(t_df['SEASON'] == '2026-27') & (t_df['GAME_DATE_STR'] < today_str)].copy()

    opp_factors = build_opponent_stat_factors(t_26)

    team_last3 = {}
    for t_abb, grp in t_26.groupby('TEAM_ABBREVIATION'):
        gids = list(grp.sort_values('GAME_DATE_STR', ascending=False)['GAME_ID'].unique())
        team_last3[t_abb] = set(gids[:3])

    blocked_players = set()
    out_stars_by_team = {}
    ret_stars_by_team = {}
    q_mates_by_team = {}
    if not inj_df.empty:
        for _, r in inj_df.iterrows():
            st = str(r.get('STATUS', '')).upper()
            t_abb = normalize_team(r.get('TEAM_ABBREVIATION', ''))
            p_raw = str(r.get('PLAYER_NAME', ''))
            n_name = normalize_name(p_raw)
            n_strip = strip_name_suffix(n_name)
            if st in ['OUT', 'DOUBTFUL', 'QUESTIONABLE', 'BAKED IN']:
                blocked_players.add((n_name, t_abb))
                if n_strip:
                    blocked_players.add((n_strip, t_abb))
            if st in ['OUT', 'DOUBTFUL'] and float(r.get('POINT_IMPACT', 0.0) or 0.0) >= 1.5:
                out_stars_by_team.setdefault(t_abb, []).append(n_name)
            if st == 'RETURNING' and float(r.get('RETURN_BOOST', 0.0) or 0.0) >= 0.8:
                ret_stars_by_team.setdefault(t_abb, []).append(n_name)
            if st == 'QUESTIONABLE' and float(r.get('Q_RISK', 0.0) or 0.0) >= 1.8:
                q_mates_by_team.setdefault(t_abb, []).append(p_raw.split()[-1])

    player_gids_map = {}
    for (nn, t_abb), grp in p_df.groupby(['NORM_NAME', 'TEAM_ABBREVIATION']):
        gids = set(grp['GAME_ID'].unique())
        player_gids_map[(nn, t_abb)] = gids
        sn = strip_name_suffix(nn)
        if sn and (sn, t_abb) not in player_gids_map:
            player_gids_map[(sn, t_abb)] = gids

    profiles = {}
    profile_aliases = {}
    for (n_name, t_abb), grp in p_df.groupby(['NORM_NAME', 'TEAM_ABBREVIATION']):
        if t_abb in active_rosters:
            r_set = active_rosters[t_abb]
            if (n_name not in r_set) and (strip_name_suffix(n_name) not in r_set):
                continue
        if len(grp) < 5:
            continue
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        l5, l10 = grp.head(5), grp.head(10)
        proj_min = float(0.60 * l5['MIN'].mean() + 0.40 * l10['MIN'].mean())
        if proj_min < 18.0:
            continue
        if len(set(grp['GAME_ID'].unique()) & team_last3.get(t_abb, set())) == 0:
            continue

        stat_mults = {k: 1.0 for k in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']}
        bump_tags = []
        ret_tags = []

        for mate in out_stars_by_team.get(t_abb, []):
            if mate == n_name or strip_name_suffix(mate) == strip_name_suffix(n_name):
                continue
            mate_gids = player_gids_map.get((mate, t_abb)) or player_gids_map.get((strip_name_suffix(mate), t_abb), set())
            wo = grp[~grp['GAME_ID'].isin(mate_gids)]
            wi = grp[grp['GAME_ID'].isin(mate_gids)]
            if len(wo) >= 2 and len(wi) >= 3:
                w = len(wo) / (len(wo) + 6.0)
                for sk in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']:
                    wi_m, wo_m = float(wi[sk].mean()), float(wo[sk].mean())
                    if wi_m > 0.5:
                        stat_mults[sk] *= min(max(1.0 + w * ((wo_m / wi_m) - 1.0), 0.88), 1.22)
                if stat_mults['PTS'] >= 1.05 or stat_mults['AST'] >= 1.07 or stat_mults['REB'] >= 1.07:
                    bump_tags.append(mate.split()[-1].title())

        for ret_star in ret_stars_by_team.get(t_abb, []):
            if ret_star == n_name or strip_name_suffix(ret_star) == strip_name_suffix(n_name):
                continue
            mate_gids = player_gids_map.get((ret_star, t_abb)) or player_gids_map.get((strip_name_suffix(ret_star), t_abb), set())
            wi = grp[grp['GAME_ID'].isin(mate_gids)]
            wo = grp[~grp['GAME_ID'].isin(mate_gids)]
            if len(wi) >= 3 and len(wo) >= 2:
                sh_l10 = len(l10[l10['GAME_ID'].isin(mate_gids)]) / max(len(l10), 1)
                sh_seas = len(wi) / max(len(grp), 1)
                already_priced = 0.60 * sh_l10 + 0.40 * sh_seas
                w = (len(wi) / (len(wi) + 6.0)) * max(0.0, 1.0 - already_priced)
                if w > 0.05:
                    moved = False
                    for sk in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']:
                        wo_m, wi_m = float(wo[sk].mean()), float(wi[sk].mean())
                        if wo_m > 0.5:
                            ratio = 1.0 + w * ((wi_m / wo_m) - 1.0)
                            ratio_c = min(max(ratio, 0.86), 1.14)
                            stat_mults[sk] *= ratio_c
                            if abs(ratio_c - 1.0) >= 0.04:
                                moved = True
                    if moved:
                        ret_tags.append(ret_star.split()[-1].title())

        l10_min_sum = max(float(l10['MIN'].sum()), 1.0)
        seas_min_sum = max(float(grp['MIN'].sum()), 1.0)
        recent_min_mean = max(float(grp.head(15)['MIN'].mean()), 1.0)
        min_scale = min(max(proj_min / recent_min_mean, 0.80), 1.30)

        stats = {}
        for sk in ['PTS', 'REB', 'AST', 'PRA']:
            w_l10, w_s = RATE_BLEND_WEIGHTS[sk]
            rate_l10 = float(l10[sk].sum()) / l10_min_sum
            rate_seas = float(grp[sk].sum()) / seas_min_sum
            mu = proj_min * (w_l10 * rate_l10 + w_s * rate_seas)
            mu_adj = mu * min(max(stat_mults[sk], 0.82), 1.25)
            raw_sd = float(grp.head(15)[sk].std(ddof=1)) if len(grp) >= 4 else max(mu * 0.45, 1.5)
            stats[sk] = (mu_adj, raw_sd * min_scale, len(grp))

        w_3a_l10, w_3a_s = RATE_BLEND_WEIGHTS['FG3A']
        fg3a_l10_r = float(l10['FG3A'].sum()) / l10_min_sum
        fg3a_s_r = float(grp['FG3A'].sum()) / seas_min_sum
        proj_fg3a = proj_min * (w_3a_l10 * fg3a_l10_r + w_3a_s * fg3a_s_r)
        p_fg3m_sum = float(grp['FG3M'].sum())
        p_fg3a_sum = float(grp['FG3A'].sum())
        shrunk_3p_pct = (p_fg3m_sum + PRIOR_3PA_COUNT * lg_fg3_pct) / (p_fg3a_sum + PRIOR_3PA_COUNT)
        mu_3m = proj_fg3a * shrunk_3p_pct * min(max(stat_mults['FG3M'], 0.82), 1.25)
        raw_3m_sd = float(grp.head(15)['FG3M'].std(ddof=1)) if len(grp) >= 4 else math.sqrt(max(mu_3m, 0.2) * 1.32)
        stats['FG3M'] = (mu_3m, raw_3m_sd * min_scale, len(grp))

        key = (n_name, t_abb)
        profiles[key] = {
            'display_name': str(grp.iloc[0]['PLAYER_NAME']),
            'base_min': proj_min,
            'stats': stats,
            'bump_tags': list(dict.fromkeys(bump_tags)),
            'ret_tags': list(dict.fromkeys(ret_tags))
        }
        s_name = strip_name_suffix(n_name)
        if s_name and (s_name, t_abb) not in profile_aliases:
            profile_aliases[(s_name, t_abb)] = key

    return profiles, profile_aliases, blocked_players, opp_factors, q_mates_by_team


def extract_prop_meta(m: dict, pair: tuple[str, str], profiles: dict, profile_aliases: dict) -> tuple[str, str, str, int] | None:
    title = str(m.get('title', '') or m.get('yes_sub_title', '') or '')
    yes_sub = str(m.get('yes_sub_title', '') or '')
    player_raw = ''
    if ':' in title:
        player_raw = title.split(':', 1)[0].strip()
    elif ':' in yes_sub:
        player_raw = yes_sub.split(':', 1)[0].strip()
    if not player_raw:
        return None
    n_name = normalize_name(player_raw)
    s_name = strip_name_suffix(n_name)

    matched_key = None
    for t_cand in pair:
        if (n_name, t_cand) in profiles:
            matched_key = (n_name, t_cand)
            break
        if (s_name, t_cand) in profile_aliases:
            matched_key = profile_aliases[(s_name, t_cand)]
            break
    if matched_key is None:
        return None

    fs = m.get('floor_strike')
    if fs is not None and fs != '':
        try:
            thr = math.floor(float(fs)) + 1
        except Exception:
            return None
    else:
        tm = re.search(r'(\d+)\+', title + ' ' + yes_sub)
        if not tm:
            return None
        thr = int(tm.group(1))
    return matched_key[0], matched_key[1], profiles[matched_key]['display_name'], thr


def fetch_polymarket_ladders(session: requests.Session, today_str: str) -> dict:
    book = {'spread': {}, 'total': {}}
    pending, token_ids = [], []
    try:
        r = session.get(POLY_API, params={'tag_slug': 'nba', 'active': 'true', 'closed': 'false', 'limit': 100}, timeout=8)
        if r.status_code != 200:
            return book
        for ev in r.json():
            slug = str(ev.get('slug', '')).lower()
            title = str(ev.get('title', ''))
            if today_str not in slug and today_str not in str(ev.get('startDate', '')) and today_str not in str(ev.get('endDate', '')):
                continue
            t_abbs = extract_teams_from_text(title)
            if len(t_abbs) != 2:
                continue
            key_p = tuple(sorted(t_abbs))
            for m in ev.get('markets', []):
                if m.get('closed') is True or m.get('acceptingOrders') is False:
                    continue
                q = str(m.get('question', '') or m.get('groupItemTitle', ''))
                q_l = q.lower()
                if any(ex in q_l for ex in POLY_SUBMARKET_EXCLUDES):
                    continue
                outcomes = parse_json_list_field(m.get('outcomes'))
                if len(outcomes) != 2:
                    continue
                ver = str(m.get('version', 'v1')).lower()
                tids = parse_json_list_field(m.get('positionIds') if ver == 'v2' else m.get('clobTokenIds'))
                if len(tids) != 2:
                    tids = parse_json_list_field(m.get('clobTokenIds')) or parse_json_list_field(m.get('positionIds'))
                if len(tids) != 2:
                    continue
                t_rate = POLY_TAKER_RATE if m.get('feesEnabled', True) is not False else 0.0
                s_type = str(m.get('sportsMarketType', '')).lower()
                o0_l, o1_l = str(outcomes[0]).lower(), str(outcomes[1]).lower()

                if s_type == 'totals' or 'o/u' in q_l or ('over' in o0_l and 'under' in o1_l):
                    sm = re.search(r'(\d{3}\.?\d*)', q)
                    st_val = float(sm.group(1)) if sm else (float(m['line']) if m.get('line') else np.nan)
                    if pd.notna(st_val) and st_val > 140.0:
                        oi = 0 if 'over' in o0_l else 1
                        ui = 1 - oi
                        token_ids.extend([str(tids[oi]), str(tids[ui])])
                        pending.append({'kind': 'total', 'key': key_p, 'strike': st_val, 'ta': str(tids[oi]), 'tb': str(tids[ui]), 'tr': t_rate})
                elif s_type == 'spreads' or 'spread' in q_l:
                    t0, t1 = match_team_name(outcomes[0]), match_team_name(outcomes[1])
                    if not t0 or not t1 or t0 == t1:
                        continue
                    h0 = h1 = np.nan
                    for pat, abb in SORTED_TEAM_PATTERNS:
                        for tm_m in pat.finditer(q_l):
                            nm = re.search(r'^\s*[:\(]?\s*([+-]\d+\.?\d*)', q_l[tm_m.end():tm_m.end() + 18])
                            if nm:
                                v = float(nm.group(1))
                                h0, h1 = (v, -v) if abb == t0 else (-v, v)
                                break
                        if pd.notna(h0):
                            break
                    if pd.notna(h0):
                        token_ids.extend([str(tids[0]), str(tids[1])])
                        pending.append({'kind': 'spread', 'key': key_p, 't0': t0, 'h0': h0, 't1': t1, 'h1': h1, 'ta': str(tids[0]), 'tb': str(tids[1]), 'tr': t_rate})

        quotes = {}
        uniq = list(dict.fromkeys(token_ids))
        for i in range(0, len(uniq), 80):
            r2 = session.post(POLY_CLOB_BOOKS_API, json=[{'token_id': t} for t in uniq[i:i + 80]], timeout=8)
            if r2.status_code != 200:
                continue
            for ob in r2.json() or []:
                tid = str(ob.get('asset_id', ''))
                asks = []
                for a in ob.get('asks', []) or []:
                    px = safe_px(a.get('price'))
                    sz = float(a.get('size', 0) or 0)
                    if pd.notna(px) and (px * sz) >= MIN_POLY_NOTIONAL:
                        asks.append(px)
                bids = []
                for b in ob.get('bids', []) or []:
                    px = safe_px(b.get('price'))
                    sz = float(b.get('size', 0) or 0)
                    if pd.notna(px) and (px * sz) >= MIN_POLY_NOTIONAL:
                        bids.append(px)
                quotes[tid] = (max(bids) if bids else np.nan, min(asks) if asks else np.nan)

        for pm in pending:
            ba, aa = quotes.get(pm['ta'], (np.nan, np.nan))
            bb, ab = quotes.get(pm['tb'], (np.nan, np.nan))
            if pd.isna(aa) and pd.notna(bb):
                aa = round(1.0 - bb, 4)
            if pd.isna(ab) and pd.notna(ba):
                ab = round(1.0 - ba, 4)
            if pm['kind'] == 'total':
                book['total'].setdefault(pm['key'], []).append({'strike': pm['strike'], 'oa': aa, 'ua': ab, 'tr': pm['tr']})
            else:
                book['spread'].setdefault(pm['key'], []).append({'t0': pm['t0'], 'h0': pm['h0'], 't1': pm['t1'], 'h1': pm['h1'], 'a0': aa, 'a1': ab, 'tr': pm['tr']})
    except Exception as e:
        print(f"Poly ladder notice: {e}")
    return book


def eval_total_middle(low_st: float, high_st: float, fair_tot: float, oa: float, ua: float, o_fee: float, u_fee: float, tot_sd: float) -> tuple[float, float, float] | None:
    if oa < 0.15 or ua < 0.15 or oa > 0.85 or ua > 0.85:
        return None
    cost = oa + o_fee + ua + u_fee
    if cost > 1.04:
        return None
    p_mid = float(norm.cdf((high_st - fair_tot) / tot_sd) - norm.cdf((low_st - fair_tot) / tot_sd))
    ev = p_mid - (cost - 1.0)
    if ev < 0.02:
        return None
    return cost, ev, p_mid


def scan_alt_ladders(session: requests.Session, date_code: str, today_str: str, pre_games: dict, tot_sd: float) -> tuple[list[dict], int, int]:
    signals = []
    k_tot_t, _ = fetch_kalshi_fees(session, 'KXNBATOTAL')
    k_sp_t, _ = fetch_kalshi_fees(session, 'KXNBASPREAD')
    k_tots = fetch_kalshi_markets(session, 'KXNBATOTAL', date_code, max_pages=10)
    k_sps = fetch_kalshi_markets(session, 'KXNBASPREAD', date_code, max_pages=10)
    pm = fetch_polymarket_ladders(session, today_str)

    k_tot_map, k_sp_map = {}, {}
    for m in k_tots:
        ev = str(m.get('event_ticker', '')).upper()
        parts = ev.split('-')
        if len(parts) < 2:
            continue
        seg = parts[1].replace(date_code, '')
        if len(seg) < 6:
            continue
        kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
        if kp not in pre_games:
            continue
        try:
            st = float(m.get('floor_strike'))
        except Exception:
            continue
        _, ya, _, na = get_bbo(m)
        k_tot_map.setdefault(kp, []).append({'strike': st, 'oa': ya, 'ua': na, 'tr': k_tot_t})

    for m in k_sps:
        ev, tk = str(m.get('event_ticker', '')).upper(), str(m.get('ticker', '')).upper()
        parts = ev.split('-')
        if len(parts) < 2:
            continue
        seg = parts[1].replace(date_code, '')
        if len(seg) < 6:
            continue
        t_pair = [normalize_team(seg[:3]), normalize_team(seg[3:6])]
        kp = tuple(sorted(t_pair))
        if kp not in pre_games:
            continue
        tm_m = re.match(r'^([A-Z]+)', tk.split('-')[-1])
        try:
            st = float(m.get('floor_strike'))
        except Exception:
            continue
        if not tm_m:
            continue
        tm = normalize_team(tm_m.group(1))
        opp = t_pair[1] if t_pair[0] == tm else t_pair[0]
        _, ya, _, na = get_bbo(m)
        k_sp_map.setdefault(kp, []).append({'t0': tm, 'h0': -st, 't1': opp, 'h1': st, 'a0': ya, 'a1': na, 'tr': k_sp_t})

    for kp, g in pre_games.items():
        fair_tot = g['FAIR_TOT']
        for km in k_tot_map.get(kp, []):
            for pm_m in pm['total'].get(kp, []):
                if pd.isna(km['oa']) or pd.isna(km['ua']) or pd.isna(pm_m['oa']) or pd.isna(pm_m['ua']):
                    continue
                k_ofee = km['tr'] * km['oa'] * (1 - km['oa'])
                k_ufee = km['tr'] * km['ua'] * (1 - km['ua'])
                p_ofee = pm_m['tr'] * pm_m['oa'] * (1 - pm_m['oa'])
                p_ufee = pm_m['tr'] * pm_m['ua'] * (1 - pm_m['ua'])
                if abs(km['strike'] - pm_m['strike']) < 0.01:
                    cost1 = km['oa'] + k_ofee + pm_m['ua'] + p_ufee
                    cost2 = pm_m['oa'] + p_ofee + km['ua'] + k_ufee
                    if cost1 < 0.995 or cost2 < 0.995:
                        best_c = min(cost1, cost2)
                        desc = f"K OVER {km['strike']:.1f}@{km['oa']*100:.0f}¢ + P UNDER@{pm_m['ua']*100:.0f}¢" if cost1 < cost2 else f"P OVER {pm_m['strike']:.1f}@{pm_m['oa']*100:.0f}¢ + K UNDER@{km['ua']*100:.0f}¢"
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_ARB', 'PICK_KEY': f"TOT_ARB_{km['strike']}", 'PICK_LABEL': desc, 'VENUE': 'K+P', 'ACTION': 'ARB', 'PRICE_C': round(best_c * 100, 1), 'EV_C': round((1.0 - best_c) * 100, 1), 'KELLY_U': 0.50, 'Q_MATE': 0, 'REAL_MONEY': 1, 'STAT_TYPE': 'ARB', 'THRESHOLD': km['strike'], 'TEAM': '', 'PLAYER': '', 'P_MODEL': 100.0, 'P_POST': 100.0, 'MARKET_MID': round(best_c * 100, 2), 'NOTES': f"Guaranteed +{(1-best_c)*100:.1f}¢"})
                    elif abs(km['oa'] - pm_m['oa']) >= 0.05 and min(km['oa'], pm_m['oa']) >= 0.25 and max(km['oa'], pm_m['oa']) <= 0.75:
                        lo_v, lo_px = ('Kalshi', km['oa']) if km['oa'] < pm_m['oa'] else ('Poly', pm_m['oa'])
                        hi_px = max(km['oa'], pm_m['oa'])
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_LAG', 'PICK_KEY': f"TOT_LAG_O{km['strike']}", 'PICK_LABEL': f"OVER {km['strike']:.1f} {lo_v}@{lo_px*100:.0f}¢ vs {hi_px*100:.0f}¢", 'VENUE': lo_v, 'ACTION': 'LAG', 'PRICE_C': round(lo_px * 100, 1), 'EV_C': round((hi_px - lo_px) * 100, 1), 'KELLY_U': 0.0, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'LAG_OVER', 'THRESHOLD': km['strike'], 'TEAM': '', 'PLAYER': '', 'P_MODEL': round(hi_px * 100, 1), 'P_POST': round(hi_px * 100, 1), 'MARKET_MID': round(lo_px * 100, 2), 'NOTES': f"Gap {(hi_px-lo_px)*100:.0f}¢"})
                elif 1.0 <= (pm_m['strike'] - km['strike']) <= 6.0:
                    m_res = eval_total_middle(km['strike'], pm_m['strike'], fair_tot, km['oa'], pm_m['ua'], k_ofee, p_ufee, tot_sd)
                    if m_res:
                        cost, ev, p_mid = m_res
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_MID', 'PICK_KEY': f"MID_{km['strike']}_{pm_m['strike']}", 'PICK_LABEL': f"K OVER {km['strike']:.1f}@{km['oa']*100:.0f}¢ + P UNDER {pm_m['strike']:.1f}@{pm_m['ua']*100:.0f}¢", 'VENUE': 'K+P', 'ACTION': 'MID', 'PRICE_C': round(cost * 100, 1), 'EV_C': round(ev * 100, 1), 'KELLY_U': 0.25, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'MID_TOT', 'THRESHOLD': km['strike'], 'TEAM': str(pm_m['strike']), 'PLAYER': '', 'P_MODEL': round(p_mid * 100, 1), 'P_POST': round(p_mid * 100, 1), 'MARKET_MID': round(cost * 100, 2), 'NOTES': f"P(mid) {p_mid*100:.1f}% • cost {cost*100:.1f}¢"})
                elif 1.0 <= (km['strike'] - pm_m['strike']) <= 6.0:
                    m_res = eval_total_middle(pm_m['strike'], km['strike'], fair_tot, pm_m['oa'], km['ua'], p_ofee, k_ufee, tot_sd)
                    if m_res:
                        cost, ev, p_mid = m_res
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_MID', 'PICK_KEY': f"MID_{pm_m['strike']}_{km['strike']}", 'PICK_LABEL': f"P OVER {pm_m['strike']:.1f}@{pm_m['oa']*100:.0f}¢ + K UNDER {km['strike']:.1f}@{km['ua']*100:.0f}¢", 'VENUE': 'K+P', 'ACTION': 'MID', 'PRICE_C': round(cost * 100, 1), 'EV_C': round(ev * 100, 1), 'KELLY_U': 0.25, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'MID_TOT', 'THRESHOLD': pm_m['strike'], 'TEAM': str(km['strike']), 'PLAYER': '', 'P_MODEL': round(p_mid * 100, 1), 'P_POST': round(p_mid * 100, 1), 'MARKET_MID': round(cost * 100, 2), 'NOTES': f"P(mid) {p_mid*100:.1f}% • cost {cost*100:.1f}¢"})

        for ks in k_sp_map.get(kp, []):
            for ps in pm['spread'].get(kp, []):
                if ks['t0'] == ps['t0'] and abs(ks['h0'] - ps['h0']) < 0.01:
                    if pd.notna(ks['a0']) and pd.notna(ps['a1']):
                        c1 = ks['a0'] + ks['tr'] * ks['a0'] * (1 - ks['a0']) + ps['a1'] + ps['tr'] * ps['a1'] * (1 - ps['a1'])
                        if c1 < 0.995:
                            signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_ARB', 'PICK_KEY': f"SP_ARB_{ks['t0']}_{ks['h0']}", 'PICK_LABEL': f"K {ks['t0']} {ks['h0']:+.1f} + P {ps['t1']} {ps['h1']:+.1f}", 'VENUE': 'K+P', 'ACTION': 'ARB', 'PRICE_C': round(c1 * 100, 1), 'EV_C': round((1 - c1) * 100, 1), 'KELLY_U': 0.50, 'Q_MATE': 0, 'REAL_MONEY': 1, 'STAT_TYPE': 'ARB', 'THRESHOLD': ks['h0'], 'TEAM': ks['t0'], 'PLAYER': '', 'P_MODEL': 100.0, 'P_POST': 100.0, 'MARKET_MID': round(c1 * 100, 2), 'NOTES': f"Guaranteed +{(1-c1)*100:.1f}¢"})
    return signals, len(k_tots) + len(k_sps), sum(len(v) for v in pm['total'].values()) + sum(len(v) for v in pm['spread'].values())


def apply_props_portfolio_budget(rm_df: pd.DataFrame, pre_games: dict) -> tuple[pd.DataFrame, float, float]:
    """
    Applies cross-market & within-game correlation discounting to promoted real-money props,
    then enforces the slate-level MAX_SLATE_PROPS_UNITS (2.50u) capital budget.
    """
    if rm_df.empty:
        return rm_df, 0.0, 1.0

    df = rm_df.copy()
    game_risk_by_gid = {g['GAME_ID']: float(g.get('GAME_RISK_U', 0.0)) for g in pre_games.values()}
    game_prop_counts = df['GAME_ID'].astype(str).value_counts().to_dict()

    adj_units = []
    for _, r in df.iterrows():
        gid = str(r['GAME_ID'])
        u = float(r['KELLY_U'])
        factor = 1.0
        if game_risk_by_gid.get(gid, 0.0) > 0:
            factor *= CROSS_MKT_PROP_DISCOUNT
        if game_prop_counts.get(gid, 0) >= 2:
            factor *= SAME_GAME_PROP_DISCOUNT
        adj_units.append(round(u * factor, 2))

    df['RAW_KELLY_U'] = df['KELLY_U'].astype(float)
    df['KELLY_U'] = adj_units

    total_u = float(df['KELLY_U'].sum())
    prop_scale = 1.0
    if total_u > MAX_SLATE_PROPS_UNITS and total_u > 0:
        prop_scale = round(MAX_SLATE_PROPS_UNITS / total_u, 3)
        df['KELLY_U'] = [max(MIN_SCALED_PROP_UNIT, round(float(u) * prop_scale, 2)) for u in df['KELLY_U']]

    final_u = round(float(df['KELLY_U'].sum()), 2)
    df['PORTFOLIO_SCALE'] = prop_scale
    df['SLATE_PROPS_RISK_U'] = final_u
    return df, final_u, prop_scale


def write_alpha_report(today_str: str, now_ct: str, new_df: pd.DataFrame, rm_df: pd.DataFrame, diag: str):
    report_path = config.REPORTS_DIR / "alpha_scanner.md"
    props_risk_u = float(rm_df['KELLY_U'].sum()) if (not rm_df.empty and 'KELLY_U' in rm_df.columns) else 0.0
    md = [
        "# 🧪 Phase 3 Alpha Lab & Real-Money Props (v6.0)\n\n",
        f"**Updated:** {today_str} • {now_ct} | **Real-Money Props:** {len(rm_df)} (`{props_risk_u:.2f}u` / `{MAX_SLATE_PROPS_UNITS:.2f}u` cap) | **Paper Watch:** {len(new_df) - len(rm_df)}\n\n",
        f"*{diag}*\n\n",
        "---\n\n"
    ]
    if new_df.empty:
        md.append("> No liquid signals cleared tight spread + fee-adjusted EV thresholds yet.\n")
    else:
        md.append("### 🎯 Promoted Real-Money Props (Portfolio-Budgeted • Max 2/Game • 1/Player)\n\n")
        if rm_df.empty:
            md.append("*No props cleared the +4.5¢ EV & Q-Mate guard yet.*\n\n")
        else:
            md.append("| Matchup | Prop | Act / Price | EV | Stake | Note |\n| :--- | :--- | :---: | :---: | :---: | :--- |\n")
            for _, r in rm_df.iterrows():
                md.append(f"| **{r['MATCHUP']}** | {r['PICK_LABEL']} | `{r['ACTION']}` {r['PRICE_C']:.0f}¢ | `+{r['EV_C']:.1f}¢` | {r['KELLY_U']:.2f}u | {r['NOTES']} |\n")
            md.append("\n")

        for cat_lbl, cats in [
            ("🔄 Cross-Venue Alt-Ladder (Arb / True +EV Middle / Lag)", ['ALT_ARB', 'ALT_MID', 'ALT_LAG']),
            ("🏀 Full Props Paper Scan (Top 10)", ['PROP_PTS', 'PROP_REB', 'PROP_AST', 'PROP_FG3M', 'PROP_PRA']),
            ("⏱️ Period Totals Paper Watch (1H / 1Q Dedicated Ridge)", ['1H_TOT', '1Q_TOT']),
        ]:
            sub = new_df[new_df['CATEGORY'].isin(cats)].sort_values('EV_C', ascending=False).head(10 if 'Prop' in cat_lbl else 8)
            md.append(f"### {cat_lbl}\n\n")
            if sub.empty:
                md.append("*No liquid signals above threshold.*\n\n")
                continue
            md.append("| Matchup | Play | Act / Price | EV | Note |\n| :--- | :--- | :---: | :---: | :--- |\n")
            for _, r in sub.iterrows():
                md.append(f"| **{r['MATCHUP']}** | {r['PICK_LABEL']} | `{r['ACTION']}` {r['PRICE_C']:.0f}¢ | `+{r['EV_C']:.1f}¢` | {r['NOTES']} |\n")
            md.append("\n")

    report_path.write_text("".join(md), encoding="utf-8")


def save_empty_todays_props(props_out_path):
    pd.DataFrame(columns=[
        'GAME_DATE', 'GAME_ID', 'MATCHUP', 'CATEGORY', 'PICK_LABEL',
        'VENUE', 'ACTION', 'PRICE_C', 'EV_C', 'KELLY_U', 'TEAM', 'PLAYER', 'NOTES',
        'PORTFOLIO_SCALE', 'SLATE_PROPS_RISK_U'
    ]).to_csv(props_out_path, index=False)


def run_alpha_scanner():
    print("Starting v6.0 Props & Alpha Lab Scanner (Portfolio-Budgeted + Roster-Synced + Overdispersed NegBin)...")
    cal = load_calibration_params()
    tot_sd = cal['prod_total_sd']
    proj_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    log_path = config.PROCESSED_DATA_DIR / "alpha_paper_log.csv"
    props_out_path = config.PROCESSED_DATA_DIR / "todays_props.csv"

    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    now_ct = datetime.now(TIMEZONE_CT).strftime('%I:%M %p CT').lstrip('0')
    date_code = datetime.strptime(today_str, '%Y-%m-%d').strftime('%y%b%d').upper()

    if not proj_path.exists():
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), "Diagnostics: todays_projections.csv not found.")
        return
    proj_df = pd.read_csv(proj_path)
    if proj_df.empty or 'GAME_DATE' not in proj_df.columns:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), "Diagnostics: Off-day (0 games in todays_projections.csv).")
        return
    pre_df = proj_df[(proj_df['GAME_DATE'].astype(str) == today_str) & (proj_df['GAME_STATE'].astype(str) == 'pre')].copy()
    if pre_df.empty:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), f"Diagnostics: 0 pre-game rows for {today_str}.")
        return

    pre_games = {}
    for _, r in pre_df.iterrows():
        has_book_sp = pd.notna(r.get('BOOK_HOME_SPREAD')) and str(r.get('BOOK_SPREAD_STR', 'N/A')) not in ['N/A', 'nan', 'None']
        has_book_tot = pd.notna(r.get('BOOK_TOTAL'))
        if not (has_book_sp and has_book_tot):
            continue
        h_t, a_t = normalize_team(r['HOME_TEAM']), normalize_team(r['AWAY_TEAM'])
        b_sp = float(r['BOOK_HOME_SPREAD'])
        b_tot = float(r['BOOK_TOTAL'])
        m_sp = float(r['PROJ_SPREAD'])
        m_tot = float(r['PROJ_TOTAL'])
        m_1q = float(r['PROJ_1Q_TOT']) if pd.notna(r.get('PROJ_1Q_TOT')) else (0.258 * m_tot)
        m_1h = float(r['PROJ_1H_TOT']) if pd.notna(r.get('PROJ_1H_TOT')) else (0.508 * m_tot)
        is_su_flip = ((b_sp > 0 and m_sp < 0) or (b_sp < 0 and m_sp > 0))
        w_sp_use = cal['w_sp_su_flip'] if is_su_flip else cal['w_sp_same_su']
        fair_sp = b_sp + w_sp_use * (m_sp - b_sp)
        fair_tot = b_tot + cal['w_tot'] * (m_tot - b_tot)
        fair_1q = m_1q + (1.0 - cal['w_tot']) * (b_tot - m_tot) * 0.258
        fair_1h = m_1h + (1.0 - cal['w_tot']) * (b_tot - m_tot) * 0.508

        game_risk_u = (
            (float(r['SPREAD_KELLY_U']) if pd.notna(r.get('SPREAD_KELLY_U')) else 0.0) +
            (float(r['TOT_KELLY_U']) if pd.notna(r.get('TOT_KELLY_U')) else 0.0) +
            (float(r['ML_KELLY_U']) if pd.notna(r.get('ML_KELLY_U')) else 0.0)
        )
        pre_games[tuple(sorted([h_t, a_t]))] = {
            'GAME_ID': str(r['GAME_ID']), 'MATCHUP': str(r['MATCHUP']),
            'HOME': h_t, 'AWAY': a_t,
            'FAIR_SP': fair_sp, 'FAIR_TOT': fair_tot,
            'FAIR_1Q': fair_1q, 'FAIR_1H': fair_1h,
            'RAW_1Q': m_1q, 'RAW_1H': m_1h,
            'GAME_RISK_U': game_risk_u,
            'PACE_MULT': min(max(fair_tot / 225.0, 0.90), 1.12),
            'BLOWOUT': abs(b_sp) >= 14.0
        }

    if not pre_games:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), f"Diagnostics ({date_code}): Waiting for pre-game Vegas spreads/totals.")
        return

    global_w, cat_bayes_w = fit_bayes_weights(log_path)
    inj_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()
    profiles, profile_aliases, blocked_players, opp_factors, q_mates_by_team = build_player_engine_data(today_str, inj_df)
    session = create_session()
    signals = []
    prop_mkts_seen = period_mkts_seen = 0

    def scan_prop_series(series_ticker: str, stat_key: str) -> tuple[list[dict], int]:
        out = []
        taker_r, maker_r = fetch_kalshi_fees(session, series_ticker)
        mkts = fetch_kalshi_markets(session, series_ticker, date_code, max_pages=14)
        cat_name = f"PROP_{stat_key}"
        w_use = cat_bayes_w.get(cat_name, global_w)
        allow_buy = (stat_key != 'FG3M')
        max_lim_sp = 0.03 if stat_key == 'REB' else 0.04

        for m in mkts:
            ev = str(m.get('event_ticker', '')).upper()
            parts = ev.split('-')
            if len(parts) < 2:
                continue
            seg = parts[1].replace(date_code, '')
            if len(seg) < 6:
                continue
            kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
            g = pre_games.get(kp)
            if not g:
                continue
            meta = extract_prop_meta(m, (g['AWAY'], g['HOME']), profiles, profile_aliases)
            if not meta:
                continue
            n_name, t_abb, disp_name, thr = meta
            if (n_name, t_abb) in blocked_players or (strip_name_suffix(n_name), t_abb) in blocked_players:
                continue
            prof = profiles[(n_name, t_abb)]
            mu_base, emp_sd, n_gms = prof['stats'][stat_key]
            b_mult = 0.94 if (g['BLOWOUT'] and ((t_abb == g['HOME'] and g['FAIR_SP'] > 0) or (t_abb == g['AWAY'] and g['FAIR_SP'] < 0))) else 1.0
            opp_team = g['AWAY'] if t_abb == g['HOME'] else g['HOME']
            opp_mult = opp_factors.get(opp_team, {}).get(stat_key, 1.0)
            mu_adj = mu_base * g['PACE_MULT'] * b_mult * opp_mult
            p_yes = discrete_prob_ge(stat_key, thr, mu_adj, emp_sd, n_games=n_gms)
            line_val = thr - 0.5
            lbl_over = f"{disp_name} OVER {line_val:.1f} {stat_key}"
            lbl_under = f"{disp_name} UNDER {line_val:.1f} {stat_key}"
            yb, ya, nb, na = get_bbo(m)
            res = eval_prop_side(
                p_yes, yb, ya, nb, na, taker_r, maker_r,
                lbl_over, lbl_under,
                bayes_w=w_use, min_ev_c=3.5, min_px=0.30, max_px=0.74,
                max_limit_spread=max_lim_sp, allow_buy=allow_buy, allow_limit=True
            )
            if res:
                aligned = (res['side_code'] == 'YES' and mu_adj > line_val) or (res['side_code'] == 'NO' and mu_adj < line_val)
                if not aligned:
                    continue
                q_mates = q_mates_by_team.get(t_abb, [])
                has_q_mate = 1 if (q_mates and res['side_code'] == 'NO') else 0
                note_parts = [f"proj {mu_adj:.1f} ({prof['base_min']:.0f}m)"]
                if prof['bump_tags']:
                    note_parts.append(f"Bump:{'/'.join(prof['bump_tags'])}")
                if prof['ret_tags']:
                    note_parts.append(f"Ret:{'/'.join(prof['ret_tags'])}")
                if abs(opp_mult - 1.0) >= 0.02:
                    note_parts.append(f"opp {(opp_mult-1)*100:+.0f}%")
                if has_q_mate:
                    note_parts.append(f"⏳Q:{'/'.join(q_mates)}")
                is_rm = int(res['ev_c'] >= REAL_MONEY_MIN_EV_C and has_q_mate == 0)
                out.append({
                    'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'],
                    'CATEGORY': cat_name, 'PICK_KEY': f"{series_ticker}_{n_name}_{thr}_{res['side_code']}",
                    'PICK_LABEL': res['label'], 'VENUE': 'Kalshi', 'ACTION': res['action'],
                    'PRICE_C': res['px_c'], 'EV_C': res['ev_c'], 'KELLY_U': res['kelly_u'],
                    'Q_MATE': has_q_mate, 'REAL_MONEY': is_rm,
                    'STAT_TYPE': f"{cat_name}_{res['side_code']}",
                    'THRESHOLD': float(thr), 'TEAM': t_abb, 'PLAYER': disp_name,
                    'P_MODEL': res['p_model'], 'P_POST': res['p_post'], 'MARKET_MID': res['mid_c'],
                    'NOTES': " • ".join(note_parts)
                })
        return out, len(mkts)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(scan_prop_series, st, sk) for st, sk in PROP_SERIES.items()]
        for f in as_completed(futs):
            try:
                res_list, cnt = f.result()
                signals.extend(res_list)
                prop_mkts_seen += cnt
            except Exception:
                pass

    for cat, series in PERIOD_WATCH_SERIES.items():
        pt_t, pt_m = fetch_kalshi_fees(session, series)
        is_1h = (cat == '1H_TOT')
        p_df_val = cal['h1_tot_df'] if is_1h else cal['q1_tot_df']
        p_sc_val = cal['h1_tot_scale'] if is_1h else cal['q1_tot_scale']
        p_mkts = fetch_kalshi_markets(session, series, date_code, max_pages=6)
        period_mkts_seen += len(p_mkts)
        for m in p_mkts:
            ev = str(m.get('event_ticker', '')).upper()
            parts = ev.split('-')
            if len(parts) < 2:
                continue
            seg = parts[1].replace(date_code, '')
            if len(seg) < 6:
                continue
            kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
            g = pre_games.get(kp)
            if not g:
                continue
            try:
                st = float(m.get('floor_strike'))
            except Exception:
                continue
            fair_pt = g['FAIR_1H'] if is_1h else g['FAIR_1Q']
            raw_pt = g['RAW_1H'] if is_1h else g['RAW_1Q']
            p_over = float(np.clip(student_t.sf((st - fair_pt) / p_sc_val, df=p_df_val), 0.01, 0.99))
            yb, ya, nb, na = get_bbo(m)
            res = eval_prop_side(p_over, yb, ya, nb, na, pt_t, pt_m, f"{cat[:2]} OVER {st:.1f}", f"{cat[:2]} UNDER {st:.1f}", bayes_w=0.45, min_ev_c=3.5, min_px=0.25, max_px=0.78)
            if res:
                signals.append({
                    'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'],
                    'CATEGORY': cat, 'PICK_KEY': f"{cat}_{st}_{res['side_code']}",
                    'PICK_LABEL': res['label'], 'VENUE': 'Kalshi', 'ACTION': res['action'],
                    'PRICE_C': res['px_c'], 'EV_C': res['ev_c'], 'KELLY_U': 0.0,
                    'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': f"{cat}_{res['side_code']}",
                    'THRESHOLD': st, 'TEAM': '', 'PLAYER': '',
                    'P_MODEL': res['p_model'], 'P_POST': res['p_post'], 'MARKET_MID': res['mid_c'],
                    'NOTES': f"proj {fair_pt:.1f} (mdl {raw_pt:.1f})"
                })

    alt_sigs, k_lad_cnt, p_lad_cnt = scan_alt_ladders(session, date_code, today_str, pre_games, tot_sd)
    signals.extend(alt_sigs)

    new_df = pd.DataFrame(signals)
    rm_df = pd.DataFrame()
    props_risk_u = 0.0
    props_scale = 1.0
    pre_gids = {g['GAME_ID'] for g in pre_games.values()}
    if not new_df.empty:
        new_df['SORT_SCORE'] = new_df['EV_C'] + np.where(new_df['ACTION'] == 'BUY', 1.5, 0.0)
        new_df = new_df.sort_values('SORT_SCORE', ascending=False).drop(columns=['SORT_SCORE'])
        new_df = new_df.drop_duplicates(subset=['GAME_ID', 'CATEGORY', 'PLAYER', 'TEAM']).reset_index(drop=True)

        # Real-Money Props: 1 per player + max 2 per game + correlation discount + 2.50u slate budget
        rm_cands = new_df[new_df['CATEGORY'].astype(str).str.startswith('PROP_') & (new_df['REAL_MONEY'] == 1)].copy()
        if not rm_cands.empty:
            rm_cands = rm_cands.drop_duplicates(subset=['GAME_ID', 'PLAYER'])
            rm_df = rm_cands.groupby('GAME_ID', sort=False, group_keys=False).head(MAX_PROPS_PER_GAME).head(8).reset_index(drop=True)
            rm_df, props_risk_u, props_scale = apply_props_portfolio_budget(rm_df, pre_games)
            rm_cols = [
                'GAME_DATE', 'GAME_ID', 'MATCHUP', 'CATEGORY', 'PICK_LABEL',
                'VENUE', 'ACTION', 'PRICE_C', 'EV_C', 'KELLY_U', 'TEAM', 'PLAYER', 'NOTES',
                'PORTFOLIO_SCALE', 'SLATE_PROPS_RISK_U'
            ]
            rm_df[rm_cols].to_csv(props_out_path, index=False)
        else:
            save_empty_todays_props(props_out_path)

        log_keep = new_df.groupby('CATEGORY', group_keys=False).head(8).reset_index(drop=True)
        if log_path.exists():
            old_log = pd.read_csv(log_path)
            is_today_pre_ungraded = (
                (old_log['GAME_DATE'].astype(str) == today_str) &
                (old_log['GAME_ID'].astype(str).isin(pre_gids)) &
                (old_log['RESULT'].isna() if 'RESULT' in old_log.columns else True)
            )
            kept_old = old_log[~is_today_pre_ungraded].copy()
            pd.concat([kept_old, log_keep], ignore_index=True).to_csv(log_path, index=False)
        else:
            log_keep.to_csv(log_path, index=False)
    else:
        save_empty_todays_props(props_out_path)

    w_summary = ", ".join(f"{k.replace('PROP_', '')}={v:.2f}" for k, v in sorted(cat_bayes_w.items()))
    diag = (
        f"Diagnostics ({date_code}): Pre-games={len(pre_games)} | Profiles={len(profiles)} | "
        f"Kalshi (Props={prop_mkts_seen}, 1H/1Q Tot={period_mkts_seen}, Lad={k_lad_cnt}) | Poly Lad={p_lad_cnt} | "
        f"Learned w: global={global_w:.2f} ({w_summary}) | 1Q s={cal['q1_tot_scale']:.2f} | "
        f"Props Risk={props_risk_u:.2f}u (Scale={props_scale:.3f})"
    )
    write_alpha_report(today_str, now_ct, new_df, rm_df, diag)
    print(f"v6.0 Props & Alpha Lab: {len(rm_df)} Real-Money Props ({props_risk_u:.2f}u, scale={props_scale:.3f}) | {len(new_df)} total signals. {diag}")


if __name__ == "__main__":
    try:
        run_alpha_scanner()
    except Exception as e:
        today_s = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
        now_c = datetime.now(TIMEZONE_CT).strftime('%I:%M %p CT').lstrip('0')
        err_msg = f"Scanner error: {e} | {traceback.format_exc(limit=2).strip()}"
        print(f"Alpha Lab notice (core pipeline unaffected): {err_msg}")
        save_empty_todays_props(config.PROCESSED_DATA_DIR / "todays_props.csv")
        write_alpha_report(today_s, now_c, pd.DataFrame(), pd.DataFrame(), err_msg)
```

---

## FILE: `alpha_grader.py`

```python
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import config

TIMEZONE_ET = ZoneInfo("America/New_York")

TEAM_ABBR_MAP = {
    'GS': 'GSW', 'GSW': 'GSW', 'NY': 'NYK', 'NYK': 'NYK',
    'NO': 'NOP', 'NOP': 'NOP', 'SA': 'SAS', 'SAS': 'SAS',
    'WSH': 'WAS', 'WAS': 'WAS', 'UTAH': 'UTA', 'UTA': 'UTA',
    'PHO': 'PHX', 'PHX': 'PHX', 'BK': 'BKN', 'BKN': 'BKN',
    'CHO': 'CHA', 'CHA': 'CHA'
}

def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)

def normalize_name(name: str) -> str:
    if not name:
        return ''
    nfkd = unicodedata.normalize('NFKD', str(name))
    ascii_only = ''.join(ch for ch in nfkd if not unicodedata.combining(ch))
    return ' '.join(re.sub(r'[^a-z0-9\s]', '', ascii_only.lower()).split())

def safe_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == '':
            return default
        return float(val)
    except Exception:
        return default

def parse_made(val: str) -> float:
    try:
        return safe_float(str(val).split('-')[0], 0.0)
    except Exception:
        return 0.0

def parse_minutes(min_val: str) -> float:
    try:
        s = str(min_val).strip()
        if ':' in s:
            m, sec = s.split(':')
            return float(m) + float(sec) / 60.0
        return float(s)
    except Exception:
        return 0.0

def fetch_event_outcomes(session: requests.Session, game_id: str) -> dict | None:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={game_id}"
    try:
        r = session.get(url, timeout=8)
        if r.status_code != 200:
            return None
        data = r.json()
        comp = data.get('header', {}).get('competitions', [{}])[0]
        state = comp.get('status', {}).get('type', {}).get('state', '')
        if state != 'post':
            return None

        teams = {}
        home_abb = away_abb = ''
        game_date_raw = str(comp.get('date', ''))[:10]
        for c in comp.get('competitors', []):
            abb = normalize_team(c.get('team', {}).get('abbreviation', ''))
            ls = c.get('linescores', []) or []
            q1 = safe_float(ls[0].get('value', ls[0].get('displayValue', 0))) if len(ls) >= 1 else np.nan
            q2 = safe_float(ls[1].get('value', ls[1].get('displayValue', 0))) if len(ls) >= 2 else np.nan
            q3 = safe_float(ls[2].get('value', ls[2].get('displayValue', 0))) if len(ls) >= 3 else np.nan
            q4 = safe_float(ls[3].get('value', ls[3].get('displayValue', 0))) if len(ls) >= 4 else np.nan
            h1 = (q1 + q2) if (pd.notna(q1) and pd.notna(q2)) else np.nan
            pts = safe_float(c.get('score', 0))
            teams[abb] = {'pts': pts, 'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4, 'h1': h1}
            if c.get('homeAway') == 'home':
                home_abb = abb
            elif c.get('homeAway') == 'away':
                away_abb = abb

        if not home_abb or not away_abb or len(teams) != 2:
            return None

        players = {}
        for p_team in data.get('boxscore', {}).get('players', []):
            t_abb = normalize_team(p_team.get('team', {}).get('abbreviation', ''))
            for sb in p_team.get('statistics', []):
                labels = [str(l).upper() for l in sb.get('labels', [])]
                imap = {lbl: i for i, lbl in enumerate(labels)}

                def gv(arr, *keys):
                    for k in keys:
                        if k in imap and len(arr) > imap[k]:
                            return arr[imap[k]]
                    return None

                for ath in sb.get('athletes', []):
                    if ath.get('didNotPlay', False):
                        continue
                    arr = ath.get('stats', [])
                    min_i = imap.get('MIN', 0)
                    if not arr or len(arr) <= min_i:
                        continue
                    mins = parse_minutes(arr[min_i])
                    if mins <= 0.0:
                        continue
                    nm = normalize_name(ath.get('athlete', {}).get('displayName', ''))
                    if not nm:
                        continue
                    pts = safe_float(gv(arr, 'PTS'))
                    reb = safe_float(gv(arr, 'REB'))
                    ast = safe_float(gv(arr, 'AST'))
                    fg3m = parse_made(gv(arr, '3PT') or '0-0')
                    players[(nm, t_abb)] = {'MIN': mins, 'PTS': pts, 'REB': reb, 'AST': ast, 'FG3M': fg3m, 'PRA': pts + reb + ast}

        return {
            'game_id': str(game_id),
            'game_date': game_date_raw,
            'home': home_abb,
            'away': away_abb,
            'teams': teams,
            'players': players,
        }
    except Exception:
        return None

def grade_row(row: pd.Series, ev: dict) -> tuple[str, float, float, float] | None:
    """Returns (RESULT, ACTUAL_VAL, PNL_DOLLARS_PER_CONTRACT, BRIER_SQ_ERR) or None."""
    st_type = str(row.get('STAT_TYPE', ''))
    thr = safe_float(row.get('THRESHOLD', 0.0))
    px = safe_float(row.get('PRICE_C', 50.0)) / 100.0
    p_post = safe_float(row.get('P_POST', 50.0)) / 100.0
    tm = normalize_team(row.get('TEAM', ''))
    home, away = ev['home'], ev['away']
    teams = ev['teams']
    full_tot = teams[home]['pts'] + teams[away]['pts']

    # 1. Player Props
    if st_type.startswith('PROP_'):
        parts = st_type.split('_')
        if len(parts) < 3:
            return None
        sk, side = parts[1], parts[2]
        p_key = (normalize_name(row.get('PLAYER', '')), tm)
        p_stat = ev['players'].get(p_key)
        if p_stat is None:
            return 'VOID', np.nan, 0.0, np.nan
        act = float(p_stat.get(sk, 0.0))
        won = (act >= thr) if side == 'YES' else (act < thr)
        pnl = round((1.0 - px) if won else (-px), 4)
        outcome_bin = 1.0 if won else 0.0
        brier = round((p_post - outcome_bin) ** 2, 4)
        return ('WIN' if won else 'LOSS'), act, pnl, brier

    # 2. Team Totals
    if st_type.startswith('TT_'):
        side = st_type.split('_')[1]
        if tm not in teams:
            return None
        act = float(teams[tm]['pts'])
        if act == thr:
            return 'PUSH', act, 0.0, np.nan
        won = (act > thr) if side == 'YES' else (act < thr)
        pnl = round((1.0 - px) if won else (-px), 4)
        brier = round((p_post - (1.0 if won else 0.0)) ** 2, 4)
        return ('WIN' if won else 'LOSS'), act, pnl, brier

    # 3. Period Markets (1H / 1Q)
    if st_type.startswith('1H_') or st_type.startswith('1Q_'):
        pkey = 'h1' if st_type.startswith('1H_') else 'q1'
        h_p, a_p = teams[home][pkey], teams[away][pkey]
        if pd.isna(h_p) or pd.isna(a_p):
            return None
        p_tot = float(h_p + a_p)
        parts = st_type.split('_')
        kind, side = parts[1], parts[2]

        if kind == 'TOT':
            if p_tot == thr:
                return 'PUSH', p_tot, 0.0, np.nan
            won = (p_tot > thr) if side == 'YES' else (p_tot < thr)
            pnl = round((1.0 - px) if won else (-px), 4)
            return ('WIN' if won else 'LOSS'), p_tot, pnl, round((p_post - (1.0 if won else 0.0)) ** 2, 4)

        if kind == 'SP':
            if tm not in teams:
                return None
            opp = away if tm == home else home
            margin = float(teams[tm][pkey] - teams[opp][pkey])
            if margin == thr:
                return 'PUSH', margin, 0.0, np.nan
            won = (margin > thr) if side == 'YES' else (margin < thr)
            pnl = round((1.0 - px) if won else (-px), 4)
            return ('WIN' if won else 'LOSS'), margin, pnl, round((p_post - (1.0 if won else 0.0)) ** 2, 4)

        if kind == 'ML':
            raw_tm = str(row.get('TEAM', '')).upper()
            if raw_tm == 'TIE':
                won = (h_p == a_p)
                act = float(h_p - a_p)
            else:
                if tm not in teams:
                    return None
                opp = away if tm == home else home
                act = float(teams[tm][pkey] - teams[opp][pkey])
                won = (act > 0)
            pnl = round((1.0 - px) if won else (-px), 4)
            return ('WIN' if won else 'LOSS'), act, pnl, round((p_post - (1.0 if won else 0.0)) ** 2, 4)

    # 4. Cross-Venue Alt-Ladder Markets
    if st_type == 'MID_TOT':
        hi_st = safe_float(row.get('TEAM', 0.0))
        if hi_st <= thr:
            return None
        hit_mid = (thr < full_tot < hi_st)
        payout = 2.0 if hit_mid else 1.0
        pnl = round(payout - px, 4)
        return ('WIN' if hit_mid else 'MISS'), full_tot, pnl, np.nan

    if st_type == 'LAG_OVER':
        won = full_tot > thr
        pnl = round((1.0 - px) if won else (-px), 4)
        return ('WIN' if won else 'LOSS'), full_tot, pnl, round((p_post - (1.0 if won else 0.0)) ** 2, 4)

    if st_type == 'ARB':
        pnl = round(1.0 - px, 4)
        return 'WIN', full_tot, pnl, np.nan

    return None

def save_period_scores(outcomes: dict):
    p_path = config.PROCESSED_DATA_DIR / "period_scores_2026.csv"
    rows = []
    for gid, ev in outcomes.items():
        h, a = ev['home'], ev['away']
        th, ta = ev['teams'][h], ev['teams'][a]
        if pd.notna(th['h1']) and pd.notna(ta['h1']):
            rows.append({
                'GAME_ID': gid, 'GAME_DATE': ev['game_date'],
                'HOME_TEAM': h, 'AWAY_TEAM': a,
                'HOME_Q1': th['q1'], 'AWAY_Q1': ta['q1'],
                'HOME_1H': th['h1'], 'AWAY_1H': ta['h1'],
                'HOME_PTS': th['pts'], 'AWAY_PTS': ta['pts']
            })
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if p_path.exists():
        old_df = pd.read_csv(p_path)
        old_df['GAME_ID'] = old_df['GAME_ID'].astype(str)
        comb = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=['GAME_ID']).reset_index(drop=True)
    else:
        comb = new_df
    comb.to_csv(p_path, index=False)

def format_score_row(label: str, sub: pd.DataFrame) -> str | None:
    if sub.empty:
        return None
    w = int((sub['RESULT'] == 'WIN').sum())
    l = int(sub['RESULT'].isin(['LOSS', 'MISS']).sum())
    tot = w + l
    if tot == 0:
        return None
    pnl = float(sub['PNL'].sum())
    risked = float((sub['PRICE_C'] / 100.0).sum())
    roi = (pnl / risked * 100.0) if risked > 0 else 0.0
    b_vals = sub['BRIER'].dropna() if 'BRIER' in sub.columns else pd.Series(dtype=float)
    b_str = f"{b_vals.mean():.3f}" if not b_vals.empty else "—"
    return f"| {label} | {w}W–{l}L | {w/tot*100:.1f}% | {pnl:+.2f} | {roi:+.1f}% | {b_str} |\n"

def prepend_scorecard_to_report(log_df: pd.DataFrame):
    report_path = config.REPORTS_DIR / "alpha_scanner.md"
    graded = log_df[log_df['RESULT'].isin(['WIN', 'LOSS', 'MISS', 'PUSH'])].copy() if ('RESULT' in log_df.columns and not log_df.empty) else pd.DataFrame()

    sc = [
        "### 📊 Live Paper-Trade P&L Scorecard (Real ESPN Grading)\n\n",
    ]
    if graded.empty:
        sc.append("*Grading initializes automatically after today's games finish (aim for ~100 graded picks per category before real money).*\n\n---\n\n")
    else:
        sc.append("| Category | W–L | Win % | Net ($) / 1c | ROI | Brier |\n| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for cat in sorted(graded['CATEGORY'].unique()):
            row_str = format_score_row(f"`{cat}`", graded[graded['CATEGORY'] == cat])
            if row_str:
                sc.append(row_str)

        props = graded[graded['CATEGORY'].astype(str).str.startswith('PROP_')].copy()
        if not props.empty and 'ACTION' in props.columns:
            sc.append("\n### 🎯 Player Props Fill-Honesty Check (BUY vs. LIMIT)\n\n")
            sc.append("| Slice | W–L | Win % | Net ($) / 1c | ROI | Brier |\n| :--- | :---: | :---: | :---: | :---: | :---: |\n")
            for lbl, sub in [
                ("**ALL PROPS — BUY (Instant Fill)**", props[props['ACTION'].astype(str) == 'BUY']),
                ("**ALL PROPS — LIMIT (Resting Bid)**", props[props['ACTION'].astype(str) == 'LIMIT']),
                ("**ALL PROPS — Combined**", props),
            ]:
                r_str = format_score_row(lbl, sub)
                if r_str:
                    sc.append(r_str)
            for cat in sorted(props['CATEGORY'].unique()):
                for act in ['BUY', 'LIMIT']:
                    r_str = format_score_row(f"`{cat}` ({act})", props[(props['CATEGORY'] == cat) & (props['ACTION'].astype(str) == act)])
                    if r_str:
                        sc.append(r_str)

        sc.append("\n*(`Net ($)` = $1 payout per contract won minus entry price; `ROI` = Net / Total Risked.)*\n\n---\n\n")

    scorecard_txt = "".join(sc)
    if report_path.exists():
        raw = report_path.read_text(encoding='utf-8')
        raw = re.sub(r'### 📊 Live Paper-Trade P&L Scorecard[\s\S]*?---\n\n', '', raw, count=1)
        if "---\n\n" in raw:
            head, body = raw.split("---\n\n", 1)
            report_path.write_text(head + "---\n\n" + scorecard_txt + body, encoding='utf-8')
        else:
            report_path.write_text(scorecard_txt + raw, encoding='utf-8')
    else:
        report_path.write_text("# 🧪 Phase 3 Alpha Lab Scanner (Paper-Trading)\n\n---\n\n" + scorecard_txt, encoding='utf-8')

def run_alpha_grader():
    print("Grading Phase 3 Alpha Lab Paper Log...")
    log_path = config.PROCESSED_DATA_DIR / "alpha_paper_log.csv"
    if not log_path.exists():
        print("No alpha_paper_log.csv yet; skipping.")
        return

    df = pd.read_csv(log_path)
    if df.empty:
        return

    for col in ['RESULT']:
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype(object)
    for col in ['ACTUAL_VAL', 'PNL', 'BRIER']:
        if col not in df.columns:
            df[col] = np.nan

    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    ungraded = df[df['RESULT'].isna() & (df['GAME_DATE'].astype(str) <= today_str)]
    if not ungraded.empty:
        gids = [str(g) for g in ungraded['GAME_ID'].dropna().unique()]
        session = requests.Session()
        session.headers.update({'User-Agent': 'Mozilla/5.0'})
        outcomes = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(fetch_event_outcomes, session, gid): gid for gid in gids}
            for f in as_completed(futs):
                res = f.result()
                if res:
                    outcomes[res['game_id']] = res

        if outcomes:
            save_period_scores(outcomes)
            graded_cnt = 0
            for idx in ungraded.index:
                gid = str(df.at[idx, 'GAME_ID'])
                ev = outcomes.get(gid)
                if not ev:
                    continue
                g = grade_row(df.loc[idx], ev)
                if g is not None:
                    df.at[idx, 'RESULT'] = g[0]
                    df.at[idx, 'ACTUAL_VAL'] = g[1]
                    df.at[idx, 'PNL'] = g[2]
                    df.at[idx, 'BRIER'] = g[3]
                    graded_cnt += 1
            print(f"Alpha Grader: Graded {graded_cnt} completed paper signals.")

    df.to_csv(log_path, index=False)
    prepend_scorecard_to_report(df)

if __name__ == "__main__":
    try:
        run_alpha_grader()
    except Exception as e:
        print(f"Alpha Grader notice (core pipeline unaffected): {e}")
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
MAX_SLATE_GAME_UNITS = 7.00
MAX_SLATE_PROPS_UNITS = 2.50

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
    "alpha_scanner.py",
    "alpha_grader.py",
    "signals.py"
]


def generate_code_bundle():
    """Bundles all production files into CODE_BUNDLE.md only when code hashes change."""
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
    s = str(raw_str).strip()
    m = re.search(r'^(BUY|LIMIT)\s+(.+?)\s+@\s+(\d+¢)\s+\(\+([0-9.]+¢)(?:\s+•\s+([0-9.]+u))?\)', s)
    if not m:
        return "", "", "", ""
    mode = "TAKE" if m.group(1) == "BUY" else "LIM"
    side = m.group(2).strip()
    px = m.group(3).strip()
    units = m.group(5) or ""
    return mode, side, f"{venue} {mode} {px}", units


def pick_best_exchange(row: pd.Series, prefix_k: str, prefix_p: str) -> tuple[str, str, float, str]:
    candidates = []
    for venue, pfx in [("Kalshi", prefix_k), ("Poly", prefix_p)]:
        act = str(row.get(f"{pfx}_ACT", "PASS"))
        ev = row.get(f"{pfx}_EV")
        raw = str(row.get(f"{pfx}_STR", "—"))
        if act in ["BUY", "LIMIT"] and pd.notna(ev) and raw not in ["—", "nan", "None", ""]:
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

    # 1. Spread Value Play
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

    # 2. Total Value Play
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

    # 3. Model Winner / Moneyline
    ml_pick_raw = str(row.get('ML_VALUE_PICK', 'Pass'))
    ml_edge = row.get('ML_EDGE')
    ml_u = float(row.get('ML_KELLY_U', 0.0)) if pd.notna(row.get('ML_KELLY_U')) else 0.0
    ex_venue, ex_act, ex_ev, ex_raw = pick_best_exchange(row, 'KALSHI_ML', 'POLY_ML')

    has_ml_val = ml_pick_raw not in ['Pass', 'N/A', 'nan'] and pd.notna(ml_edge) and float(ml_edge) >= MIN_ML_EV
    ml_is_live_play = False
    if has_ml_val and not q_lock:
        ml_is_live_play = True
        if ex_act in ['BUY', 'LIMIT'] and ex_ev >= 3.5:
            _, ex_side, ex_lbl, ex_u = parse_exch_str(ex_venue, ex_raw)
            u_txt = f" ({ex_u})" if ex_u else (f" ({ml_u:.1f}u)" if ml_u > 0 else "")
            winner_col = f"👑 **{ex_side} ML** • {ex_lbl}{u_txt}"
        else:
            u_txt = f" ({ml_u:.1f}u)" if ml_u > 0 else ""
            winner_col = f"👑 **{ml_pick_raw}** • `+{float(ml_edge):.1f}%`{u_txt}"
    elif not q_lock and ex_act == 'BUY' and ex_ev >= EXCH_SOLO_BUY_EV_C:
        ml_is_live_play = True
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
        'has_play': sp_is_live_play or tot_is_live_play or ml_is_live_play,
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


def get_props_stats_row() -> tuple[str, str, str, str] | None:
    log_path = config.PROCESSED_DATA_DIR / "alpha_paper_log.csv"
    if not log_path.exists():
        return None
    try:
        df = pd.read_csv(log_path)
        if df.empty or 'RESULT' not in df.columns or 'CATEGORY' not in df.columns:
            return None
        props = df[df['CATEGORY'].astype(str).str.startswith('PROP_') & df['RESULT'].isin(['WIN', 'LOSS'])].copy()
        if props.empty:
            return None
        w = int((props['RESULT'] == 'WIN').sum())
        l = int((props['RESULT'] == 'LOSS').sum())
        tot = w + l
        pnl = float(props['PNL'].sum())
        risked = float((props['PRICE_C'] / 100.0).sum())
        roi = (pnl / risked * 100.0) if risked > 0 else 0.0
        return f"{w}W – {l}L", f"{w/tot*100:.1f}%", f"{'+' if pnl>=0 else ''}${pnl:.2f}", f"{'+' if roi>=0 else ''}{roi:.1f}%"
    except Exception:
        return None


def format_open_spread_str(open_sp: float, home_team: str, away_team: str) -> str:
    if pd.isna(open_sp):
        return ""
    if open_sp > 0:
        return f"{home_team} -{open_sp:.1f}"
    if open_sp < 0:
        return f"{away_team} -{abs(open_sp):.1f}"
    return "PK"


def load_alpha_lab_embed() -> str:
    alpha_path = config.REPORTS_DIR / "alpha_scanner.md"
    if not alpha_path.exists():
        return ""
    txt = alpha_path.read_text(encoding='utf-8').strip()
    lines = txt.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).lstrip()


def get_injury_source_tag() -> str:
    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    if not inj_path.exists():
        return ""
    try:
        df = pd.read_csv(inj_path)
        if not df.empty and 'SOURCE' in df.columns:
            has_nba = (df['SOURCE'] == 'NBA_OFFICIAL').any()
            return " (Official NBA + Rosters)" if has_nba else " (ESPN + Rosters)"
    except Exception:
        pass
    return ""


def generate_signals_report():
    generate_code_bundle()

    print("Generating v6.0 Clean Mobile NBA Dashboard...")
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    props_path = config.PROCESSED_DATA_DIR / "todays_props.csv"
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

    open_lines_map = {}
    if not hist_df.empty and 'GAME_DATE' in hist_df.columns and 'MATCHUP' in hist_df.columns:
        hist_today = hist_df[hist_df['GAME_DATE'].astype(str) == today_iso]
        for _, hr in hist_today.iterrows():
            open_lines_map[str(hr['MATCHUP'])] = (hr.get('OPEN_SPREAD', np.nan), hr.get('OPEN_TOTAL', np.nan))

    active_rows = []
    other_rows = []
    all_today_rows = []
    pre_gids = set()
    game_risk_u = 0.0
    slate_scale = 1.0
    if not today_rows.empty:
        if 'PORTFOLIO_SCALE' in today_rows.columns:
            sc_vals = pd.to_numeric(today_rows['PORTFOLIO_SCALE'], errors='coerce').dropna()
            if not sc_vals.empty:
                slate_scale = float(sc_vals.iloc[0])

        for _, row in today_rows.iterrows():
            sig = derive_actionable_signals(row)
            state = str(row.get('GAME_STATE', 'pre'))
            if state == 'pre':
                pre_gids.add(str(row.get('GAME_ID', '')))
                game_risk_u += (
                    (float(row['SPREAD_KELLY_U']) if pd.notna(row.get('SPREAD_KELLY_U')) else 0.0) +
                    (float(row['TOT_KELLY_U']) if pd.notna(row.get('TOT_KELLY_U')) else 0.0) +
                    (float(row['ML_KELLY_U']) if pd.notna(row.get('ML_KELLY_U')) else 0.0)
                )
            tip_str = str(row.get('TIP_TIME', ''))
            tip_clean = tip_str.replace(' CT', '') if tip_str and tip_str != 'nan' else ''
            tip_display = f" *({tip_clean})*" if tip_clean else ""
            item = {
                'row': row,
                'matchup_display': f"**{row['MATCHUP']}**{tip_display}",
                'sig': sig,
                'max_edge': sig['max_edge'],
                'state': state,
                'sort_ts': int(row.get('SORT_TS', 0)) if pd.notna(row.get('SORT_TS')) else 0
            }
            all_today_rows.append(item)
            if state == 'pre' and sig['has_play']:
                active_rows.append(item)
            else:
                other_rows.append(item)

        active_rows.sort(key=lambda x: (-x['max_edge'], x['sort_ts']))
        other_rows.sort(key=lambda x: (0 if x['state'] == 'pre' else (1 if x['state'] == 'in' else 2), x['sort_ts']))
        all_today_rows = active_rows + other_rows

    # Pre-game Real-Money Promoted Props
    active_props = pd.DataFrame()
    props_risk_u = 0.0
    props_scale = 1.0
    if props_path.exists() and pre_gids:
        try:
            p_df = pd.read_csv(props_path)
            if not p_df.empty and 'GAME_DATE' in p_df.columns:
                active_props = p_df[
                    (p_df['GAME_DATE'].astype(str) == today_iso) &
                    (p_df['GAME_ID'].astype(str).isin(pre_gids))
                ].copy()
                if not active_props.empty:
                    props_risk_u = float(pd.to_numeric(active_props['KELLY_U'], errors='coerce').fillna(0.0).sum())
                    if 'PORTFOLIO_SCALE' in active_props.columns:
                        ps_vals = pd.to_numeric(active_props['PORTFOLIO_SCALE'], errors='coerce').dropna()
                        if not ps_vals.empty:
                            props_scale = float(ps_vals.iloc[0])
        except Exception:
            pass

    slate_lbl = f"{len(active_rows)} Plays / {len(all_today_rows)} Games" if all_today_rows else "0 Games (Off-Day)"
    risk_lbl = ""
    if pre_gids and (game_risk_u > 0 or props_risk_u > 0):
        cap_tag = " • Capped" if (slate_scale < 0.999 or props_scale < 0.999) else ""
        risk_lbl = f" &nbsp;|&nbsp; **Risk:** {game_risk_u:.1f}u + {props_risk_u:.1f}u props{cap_tag}"

    md = []
    md.append("# 🏀 NBA Predictive Analytics Dashboard\n")
    md.append(f"🟢 **LIVE v6.0** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **{slate_lbl}**{risk_lbl}\n\n")
    md.append("---\n\n")

    # Yesterday summary prep
    last_date = None
    last_slate = pd.DataFrame()
    y_recap_line = ""
    if hist_path.exists() and not graded.empty:
        past_graded = graded[graded['GAME_DATE'].astype(str) < today_iso]
        if not past_graded.empty:
            last_date = str(past_graded['GAME_DATE'].max())
            last_slate = past_graded[past_graded['GAME_DATE'].astype(str) == last_date]
            sp_w = int((last_slate['ATS_RESULT'] == 'WIN').sum())
            sp_l = int((last_slate['ATS_RESULT'] == 'LOSS').sum())
            ou_w = int((last_slate['OU_RESULT'] == 'WIN').sum())
            ou_l = int((last_slate['OU_RESULT'] == 'LOSS').sum())
            su_w = int((last_slate['SU_RESULT'] == 'WIN').sum())
            su_l = int((last_slate['SU_RESULT'] == 'LOSS').sum())
            y_recap_line = f"📅 **Yesterday ({last_date}):** Spreads **{sp_w}W–{sp_l}L** • Totals **{ou_w}W–{ou_l}L** • SU **{su_w}W–{su_l}L**\n\n"

    if not graded.empty:
        all_sp_rec, all_sp_pct, all_sp_u, all_sp_roi = calc_stats_block(graded, 'ATS_RESULT', 'ATS_UNITS')
        sw_df = graded[graded['SPREAD_EDGE'].abs().between(2.0, 5.9)] if 'SPREAD_EDGE' in graded else pd.DataFrame()
        sw_rec, sw_pct, sw_u, sw_roi = calc_stats_block(sw_df, 'ATS_RESULT', 'ATS_UNITS')
        v25_totals = graded[graded['GAME_DATE'].astype(str) >= '2026-11-30']
        v25_ou_rec, v25_ou_pct, v25_ou_u, v25_ou_roi = calc_stats_block(v25_totals, 'OU_RESULT', 'OU_UNITS')
        props_row = get_props_stats_row()

        md.append("### 📈 Live Performance\n\n")
        md.append("| Segment | Record | Win % | Net | ROI |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: |\n")
        md.append(f"| ⭐ **Sweet Spot (2.0–5.9)** | **{sw_rec}** | **{sw_pct}** | **{sw_u}** | **{sw_roi}** |\n")
        md.append(f"| 🛡️ **All Spreads ATS** | **{all_sp_rec}** | **{all_sp_pct}** | **{all_sp_u}** | **{all_sp_roi}** |\n")
        md.append(f"| 🔺 **Totals (Since Nov 30)** | **{v25_ou_rec}** | **{v25_ou_pct}** | **{v25_ou_u}** | **{v25_ou_roi}** |\n")
        if props_row:
            p_rec, p_pct, p_u, p_roi = props_row
            md.append(f"| 🏀 **Player Props (1u=$1)** | **{p_rec}** | **{p_pct}** | **{p_u}** | **{p_roi}** |\n")
        md.append("\n")
        if y_recap_line:
            md.append(y_recap_line)
        md.append(f"*(Audited: {len(graded)} games • Spread MAE: {graded['SPREAD_MAE'].mean():.2f} • Total MAE: {graded['TOTAL_MAE'].mean():.2f} • [Edge Audit](reports/edge_audit.md) • [Backtest](reports/backtest_report.md) • [Alpha Lab](reports/alpha_scanner.md))*\n\n")
        md.append("---\n\n")

    md.append("### 🎯 Today's Best Plays (CT)\n\n")
    if active_rows:
        md.append("| Matchup | Spread | Total | Winner |\n")
        md.append("| :--- | :--- | :--- | :---: |\n")
        for item in active_rows:
            sig = item['sig']
            md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
        md.append(f"\n> **Key:** `TAKE` buy ask • `LIM` resting bid • `💎` 7.0+ • `⭐` 4.5+ • `🔥` Total 4.5+ • `(Xu)` Portfolio Kelly (`{MAX_SLATE_GAME_UNITS:.0f}u` slate cap) • `⏳WAIT(Q)` Hold\n\n---\n\n")
    elif all_today_rows:
        md.append("> All remaining games today are PASS, LIVE, or FINAL—expand dropdowns below for details.\n\n---\n\n")
    else:
        md.append("> 😴 **No NBA games scheduled today.** Next slate loads automatically tomorrow morning.\n\n---\n\n")

    if not active_props.empty:
        md.append(f"### 🏀 Today's Top Props ({props_risk_u:.2f}u / {MAX_SLATE_PROPS_UNITS:.2f}u cap • 1 Per Player)\n\n")
        md.append("| Matchup | Prop | Venue / Price | EV / Note |\n")
        md.append("| :--- | :--- | :---: | :--- |\n")
        for _, pr in active_props.iterrows():
            act_tag = "TAKE" if str(pr['ACTION']) == 'BUY' else "LIM"
            v_lbl = f"{pr['VENUE']} {act_tag} {float(pr['PRICE_C']):.0f}¢ ({float(pr['KELLY_U']):.2f}u)"
            md.append(f"| **{pr['MATCHUP']}** | **{pr['PICK_LABEL']}** | {v_lbl} | `+{float(pr['EV_C']):.1f}¢` • {pr['NOTES']} |\n")
        md.append("\n---\n\n")

    # Collapsed Dropdowns (Clean on iPhone, 100% present in Raw copy!)
    if other_rows:
        md.append(f"<details>\n<summary><b>⏭️ Passed / Live / Final Today ({len(other_rows)})</b></summary>\n\n")
        md.append("| Matchup | Spread | Total | Winner |\n")
        md.append("| :--- | :--- | :--- | :---: |\n")
        for item in other_rows:
            sig = item['sig']
            md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
        md.append("\n</details>\n\n")

    if not last_slate.empty:
        md.append(f"<details>\n<summary><b>📅 Yesterday’s Box Scores ({last_date})</b></summary>\n\n")
        md.append("| Matchup | Score | Spread | Total | Winner |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: |\n")
        for _, gr in last_slate.iterrows():
            sc_str, sp_lbl, ou_lbl, su_lbl = format_graded_result(gr)
            md.append(f"| **{gr['MATCHUP']}** | {sc_str} | {sp_lbl} | {ou_lbl} | {su_lbl} |\n")
        md.append("\n</details>\n\n")

    if all_today_rows:
        inj_src_tag = get_injury_source_tag()
        md.append(f"<details>\n<summary><b>🚨 Active Injuries, Returning Stars & Q-Watchlist{inj_src_tag}</b></summary>\n\n")
        md.append("| Matchup | Sidelined / Returning | Questionable |\n")
        md.append("| :--- | :--- | :--- |\n")
        for item in all_today_rows:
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
        for item in all_today_rows:
            r = item['row']
            vals = [str(r.get(c, '—')) for c in ['KALSHI_SP_STR', 'KALSHI_TOT_STR', 'KALSHI_ML_STR', 'POLY_SP_STR', 'POLY_TOT_STR', 'POLY_ML_STR']]
            vals = ['—' if v in ['nan', 'None', ''] else v for v in vals]
            md.append(f"| **{r['MATCHUP']}** | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {vals[5]} |\n")
        md.append("\n</details>\n\n")

        md.append("<details>\n<summary><b>🔬 Full Math, Projections, Odds & Line Moves</b></summary>\n\n")
        md.append("| Matchup | Proj Score | Model Tot | Book Tot | Tot Edge | Model SP | Book SP | Book ML | Home % |\n")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for item in all_today_rows:
            row = item['row']
            matchup = str(row['MATCHUP'])
            away_t, home_t = extract_teams(row)
            op_sp, op_tot = open_lines_map.get(matchup, (np.nan, np.nan))

            score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
            model_total = f"{row['PROJ_TOTAL']:.1f}"
            if pd.notna(row.get('BOOK_TOTAL')):
                bt_val = float(row['BOOK_TOTAL'])
                book_tot = f"{bt_val:.1f}"
                if pd.notna(op_tot) and abs(bt_val - float(op_tot)) >= 0.5:
                    book_tot += f" *(op {float(op_tot):.1f})*"
            else:
                book_tot = "N/A"

            ev = row.get('TOTAL_EDGE', 0.0)
            tot_edge = f"O +{ev:.1f}" if ev > 0 else (f"U {ev:.1f}" if ev < 0 else "0.0") if pd.notna(row.get('TOTAL_EDGE')) else "N/A"
            mod_sp = f"H +{row['PROJ_SPREAD']:.1f}" if row['PROJ_SPREAD'] > 0 else (f"A +{abs(row['PROJ_SPREAD']):.1f}" if row['PROJ_SPREAD'] < 0 else "PK")
            raw_bsp = str(row.get('BOOK_SPREAD_STR', 'N/A'))
            bsp = "N/A" if raw_bsp in ['nan', 'None'] else raw_bsp
            if bsp != "N/A" and pd.notna(op_sp) and pd.notna(row.get('BOOK_HOME_SPREAD')) and abs(float(row['BOOK_HOME_SPREAD']) - float(op_sp)) >= 0.5:
                bsp += f" *(op {format_open_spread_str(float(op_sp), home_t, away_t)})*"

            ml_str = str(row.get('BOOK_ML_STR', 'N/A'))
            ml_str = "N/A" if ml_str in ['nan', 'None'] else ml_str
            md.append(f"| **{matchup}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_sp} | {bsp} | `{ml_str}` | {row['HOME_WIN_PROB']:.1f}% |\n")
        md.append("\n</details>\n\n")

    alpha_body = load_alpha_lab_embed()
    if alpha_body:
        md.append("<details>\n<summary><b>🧪 Alpha Lab Props, BUY vs LIMIT & Paper Scorecard</b></summary>\n\n")
        md.append(alpha_body)
        md.append("\n\n</details>\n")

    content = "".join(md)
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(content)
    with open(readme_path, "w", encoding='utf-8') as f:
        f.write(content)

    print(f"v6.0 Dashboard synced to {readme_path} and {report_path}")


if __name__ == "__main__":
    generate_signals_report()
```

---

<!-- BUNDLE_HASH: 25d994e0180ffc9b -->
