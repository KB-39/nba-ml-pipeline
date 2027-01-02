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
