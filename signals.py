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
    "alpha_scanner.py",
    "alpha_grader.py",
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
    md.append(f"🟢 **LIVE v4.5** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **Slate:** {slate_lbl}\n\n")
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
        md.append(f"*(Audited: {len(graded)} games • Spread MAE: {graded['SPREAD_MAE'].mean():.2f} • Total MAE: {graded['TOTAL_MAE'].mean():.2f} • [Edge Audit](reports/edge_audit.md) • [Backtest](reports/backtest_report.md) • [Alpha Lab](reports/alpha_scanner.md))*\n\n")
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
