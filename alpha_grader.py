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
