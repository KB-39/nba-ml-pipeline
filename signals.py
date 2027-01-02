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
