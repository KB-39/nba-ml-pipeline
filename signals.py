import hashlib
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
        f"# 📦 COMPLETE NBA ML PRODUCTION CODEBASE BUNDLE\n",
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

def format_venue_line(venue: str, act: str, txt: str, icon_buy: str, icon_lim: str) -> str:
    act, txt = str(act), str(txt)
    if act == 'BUY' and txt not in ['—', 'nan', 'None', '']:
        return f"<br>↳ {icon_buy} *{venue}: {txt}*"
    if act == 'LIMIT' and txt not in ['—', 'nan', 'None', '']:
        return f"<br>↳ {icon_lim} *{venue}: {txt}*"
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

    pm_sp_act, pm_sp_str = str(row.get('POLY_SP_ACT', 'PASS')), str(row.get('POLY_SP_STR', '—'))
    pm_tot_act, pm_tot_str = str(row.get('POLY_TOT_ACT', 'PASS')), str(row.get('POLY_TOT_STR', '—'))
    pm_ml_act, pm_ml_str = str(row.get('POLY_ML_ACT', 'PASS')), str(row.get('POLY_ML_STR', '—'))

    pace_confirm = str(row.get('PACE_CONFIRM', 'N/A'))
    q_lock = int(row.get('Q_LOCK', 0)) == 1 if pd.notna(row.get('Q_LOCK')) else False
    dog_filtered = int(row.get('DOG_FILTERED', 0)) == 1 if pd.notna(row.get('DOG_FILTERED')) else False
    q_tag = " ⏳WAIT(Q)" if q_lock else ""
    best_side = str(row.get('BEST_SIDE_PLAY', 'PASS'))
    best_tot = str(row.get('BEST_TOT_PLAY', 'PASS'))

    # 1. Model Winner + Real Book Moneyline + Kalshi/Polymarket ML
    ml_pick_raw = str(row.get('ML_VALUE_PICK', 'Pass'))
    ml_edge = row.get('ML_EDGE')
    ml_u = float(row.get('ML_KELLY_U', 0.0)) if pd.notna(row.get('ML_KELLY_U')) else 0.0

    if ml_pick_raw not in ['Pass', 'N/A', 'nan'] and pd.notna(ml_edge) and float(ml_edge) >= MIN_ML_EV:
        icon = "🐶 " if ("+" in ml_pick_raw) else "👑 "
        badge = " ⭐" if float(ml_edge) >= 6.0 else ""
        u_txt = f" ({ml_u:.1f}u)" if ml_u > 0 else ""
        winner_col = f"{icon}**{ml_pick_raw}** • `+{float(ml_edge):.1f}% EV`{u_txt}{badge}{q_tag}"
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

    winner_col += format_venue_line("Kalshi", k_ml_act, k_ml_str, "🟢", "🟡")
    if pm_ml_act in ['BUY', 'LIMIT']:
        winner_col += format_venue_line("Poly", pm_ml_act, pm_ml_str, "🟣", "🔵")
    elif pm_ml_str not in ['—', 'nan', 'None', '']:
        winner_col += f"<br>↳ *Poly: {pm_ml_str}*"

    # 2. Spread Value Pick (Favs 2.0+ & Small Dogs <4.0; +4.0+ Dogs Filtered)
    spread_pick, abs_sp_edge = "—", 0.0
    sp_u = float(row.get('SPREAD_KELLY_U', 0.0)) if pd.notna(row.get('SPREAD_KELLY_U')) else 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        raw_abs_sp = abs(sp_edge)
        home_line, away_line = -book_home_spread, book_home_spread

        if dog_filtered:
            spread_pick = "— *(Dog4+ Skip)*"
            abs_sp_edge = 0.0
        else:
            abs_sp_edge = raw_abs_sp if raw_abs_sp >= MIN_SPREAD_EDGE else 0.0
            if raw_abs_sp >= 7.0:
                badge = " 💎"
            elif raw_abs_sp >= 4.5:
                badge = " ⭐"
            elif raw_abs_sp >= MIN_SPREAD_EDGE:
                badge = " 🟡"
            else:
                badge = ""

            h_odds_str = format_odds_num(row.get('HOME_SP_ODDS'))
            a_odds_str = format_odds_num(row.get('AWAY_SP_ODDS'))
            u_txt = f" ({sp_u:.1f}u)" if sp_u > 0 else ""

            if sp_edge >= MIN_SPREAD_EDGE:
                line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
                icon = "🛡️ " if home_line > 0 else "⚔️ "
                spread_pick = f"{icon}**{home_team} {line_str}** ({h_odds_str}) • `+{sp_edge:.1f}`{u_txt}{badge}{q_tag}"
            elif sp_edge <= -MIN_SPREAD_EDGE:
                line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
                icon = "🛡️ " if away_line > 0 else "⚔️ "
                spread_pick = f"{icon}**{away_team} {line_str}** ({a_odds_str}) • `+{raw_abs_sp:.1f}`{u_txt}{badge}{q_tag}"

        k_sp_tag = "" if (dog_filtered and '+' in k_sp_str) else format_venue_line("Kalshi", k_sp_act, k_sp_str, "🟢", "🟡")
        p_sp_tag = "" if (dog_filtered and '+' in pm_sp_str) else format_venue_line("Poly", pm_sp_act, pm_sp_str, "🟣", "🔵")
        if spread_pick == "—" and (k_sp_tag or p_sp_tag):
            spread_pick = "Book Pass"
        spread_pick += k_sp_tag + p_sp_tag
        if best_side not in ['PASS', 'Book Spread', 'nan', 'None'] and spread_pick != "—" and "Dog4+ Skip" not in spread_pick:
            spread_pick += f"<br>↳ ★ *Best Side: {best_side}*"

    # 3. Total Value Pick (Strict 4.5+ Edge Floor)
    tot_pick, abs_tot_edge = "—", 0.0
    is_shootout_warn = (pace_confirm == 'SHOOTOUT_WARN')
    tot_u = float(row.get('TOT_KELLY_U', 0.0)) if pd.notna(row.get('TOT_KELLY_U')) else 0.0
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        raw_abs_tot = abs(edge)
        abs_tot_edge = raw_abs_tot if raw_abs_tot >= MIN_TOTAL_EDGE else 0.0

        if is_shootout_warn:
            badge = " ⚠️Shootout"
        elif raw_abs_tot >= 8.0:
            badge = " 💎"
        elif raw_abs_tot >= 4.5:
            badge = " 🔥"
        else:
            badge = ""

        o_odds_str = format_odds_num(row.get('OVER_ODDS'))
        u_odds_str = format_odds_num(row.get('UNDER_ODDS'))
        u_txt = f" ({tot_u:.1f}u)" if tot_u > 0 else ""

        if edge >= MIN_TOTAL_EDGE:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** ({o_odds_str}) • `+{edge:.1f}`{u_txt}{badge}{q_tag}"
        elif edge <= -MIN_TOTAL_EDGE:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({u_odds_str}) • `{edge:.1f}`{u_txt}{badge}{q_tag}"

        if not is_shootout_warn:
            k_tot_tag = format_venue_line("Kalshi", k_tot_act, k_tot_str, "🟢", "🟡")
            p_tot_tag = format_venue_line("Poly", pm_tot_act, pm_tot_str, "🟣", "🔵")
            if tot_pick == "—" and (k_tot_tag or p_tot_tag):
                tot_pick = "Book Pass"
            tot_pick += k_tot_tag + p_tot_tag
            if best_tot not in ['PASS', 'Book Total', 'nan', 'None'] and tot_pick != "—":
                tot_pick += f"<br>↳ ★ *Best Total: {best_tot}*"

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

    if not todays_path.exists():
        return
    todays_df = pd.read_csv(todays_path)
    if todays_df.empty:
        return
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
    md.append("# 🏀 NBA Predictive Analytics Dashboard\n")
    md.append(f"🟢 **LIVE v4.0** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **Slate:** {len(processed_rows)} Games\n\n")
    md.append("*Empirical Ridge • Favs & Small Dogs (<4.0) • 4.5+ Totals • Real-Fee Kalshi/Polymarket CLOB • 0.15x Kelly*\n\n")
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
        md.append(f"| 🛡️ **All Spreads ATS (Live Ledger)** | **{all_sp_rec}** | **{all_sp_pct}** | **{all_sp_u}** | **{all_sp_roi}** |\n")
        md.append(f"| 🔺 **Dedicated Totals (Since Nov 30)** | **{v25_ou_rec}** | **{v25_ou_pct}** | **{v25_ou_u}** | **{v25_ou_roi}** |\n\n")
        md.append(f"*(Audited: {len(graded)} games &nbsp;•&nbsp; Spread MAE: {graded['SPREAD_MAE'].mean():.2f} pts &nbsp;•&nbsp; Total MAE: {graded['TOTAL_MAE'].mean():.2f} pts &nbsp;•&nbsp; [Edge & CLV Audit](reports/edge_audit.md) &nbsp;•&nbsp; [Phase 2 Backtest](reports/backtest_report.md))*\n\n")
        md.append("---\n\n")

    md.append("### 🎯 Today's Action Board\n\n")
    md.append("| Matchup (CT) | Spread Value Play | Total Value Play | Model Winner |\n")
    md.append("| :--- | :--- | :--- | :---: |\n")
    for item in processed_rows:
        sig = item['sig']
        md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
    md.append("\n")
    md.append("> **Key:** ⭐ Strong &nbsp;•&nbsp; 💎 Diamond (7.0+) &nbsp;•&nbsp; 🔥 High Total (4.5+) &nbsp;•&nbsp; ⏳WAIT(Q) Questionable Star &nbsp;•&nbsp; 🟢/🟡 Kalshi &nbsp;•&nbsp; 🟣/🔵 Poly &nbsp;•&nbsp; `(Xu)` 0.15x Kelly &nbsp;•&nbsp; `—` Pass\n\n---\n\n")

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

    md.append("<details>\n<summary><b>🚨 Active Line-Moving Injuries & Questionable Watchlist</b></summary>\n\n")
    md.append("| Matchup | Active Sidelined Impact | Questionable Star Risk |\n")
    md.append("| :--- | :--- | :--- |\n")
    for item in processed_rows:
        r = item['row']
        notes = str(r.get('INJURY_NOTES', 'No Fresh Lineup Impacts'))
        if notes in ['nan', 'None', '', 'Full Strength']:
            notes = 'No Fresh Lineup Impacts'
        q_notes = str(r.get('Q_NOTES', ''))
        if q_notes in ['nan', 'None', '']:
            q_notes = '—'
        else:
            q_notes = f"⏳ {q_notes}"
        md.append(f"| **{r['MATCHUP']}** | {notes} | {q_notes} |\n")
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
        if ml_str in ['nan', 'None']:
            ml_str = "N/A"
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
