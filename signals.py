import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.stats import norm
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
    
    if proj_spread > 0:
        icon = "👑 " if home_prob >= 62.0 else ""
        winner_col = f"{icon}{home_team} ({home_prob:.0f}%)"
    elif proj_spread < 0:
        icon = "👑 " if away_prob >= 62.0 else ""
        winner_col = f"{icon}{away_team} ({away_prob:.0f}%)"
    else:
        winner_col = "PK"
        
    spread_pick, abs_sp_edge = "—", 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        home_line, away_line = -book_home_spread, book_home_spread
        
        cover_pct = min(max(norm.cdf((abs_sp_edge * 0.65) / NBA_SPREAD_SD) * 100, 51.0), 67.5)
        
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
            
    return {
        'winner_col': winner_col, 'spread_pick': spread_pick, 'tot_pick': tot_pick,
        'abs_sp_edge': abs_sp_edge, 'abs_tot_edge': abs_tot_edge,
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

def fmt_dist(series: pd.Series) -> str:
    s = pd.to_numeric(series, errors='coerce').dropna()
    return "N/A" if len(s) < 2 else f"{s.min():.1f} / **{s.mean():.1f}** / {s.max():.1f} *(SD {s.std():.2f})*"

def build_calibration_drawer(todays_df: pd.DataFrame, hist_df: pd.DataFrame, graded: pd.DataFrame, today_iso: str) -> str:
    lines = ["<details>\n<summary><b>🧪 Calibration, Model Eval & Diagnostics (All-in-One Audit)</b></summary>\n\n"]
    eval_path = config.REPORTS_DIR / "model_evaluation.md"
    if eval_path.exists():
        lines.append(f"### 1. Offline Holdout Evaluation (`model_evaluation.md`)\n\n```markdown\n{eval_path.read_text().strip()}\n```\n\n")
        
    lines.append("### 2. Today's Distribution & Compression Check\n\n| Metric | Min / Mean / Max *(SD)* |\n| :--- | :---: |\n")
    lines.append(f"| Model Total | {fmt_dist(todays_df['PROJ_TOTAL'])} |\n")
    if 'TOT_EFF_PACE_PROJ' in todays_df.columns:
        lines.append(f"| Raw Pace×Eff Total | {fmt_dist(todays_df['TOT_EFF_PACE_PROJ'])} |\n")
    lines.append(f"| Book Total | {fmt_dist(todays_df['BOOK_TOTAL'])} |\n")
    lines.append(f"| Model Spread | {fmt_dist(todays_df['PROJ_SPREAD'])} |\n")
    lines.append(f"| Book Home Spread | {fmt_dist(todays_df['BOOK_HOME_SPREAD'])} |\n\n")
    
    if not graded.empty:
        lines.append("### 3. Stratified Live Calibration Buckets\n\n| Bucket | Record | Win % | Profit (ROI) |\n| :--- | :---: | :---: | :---: |\n")
        if 'SPREAD_EDGE' in graded.columns:
            sa = graded['SPREAD_EDGE'].abs()
            for lbl, m in [("Spread Edge 2.0–4.4", sa.between(2.0, 4.49)), ("Spread Edge 4.5–6.9", sa.between(4.5, 6.99)), ("Spread Edge 7.0+", sa >= 7.0)]:
                r, p, u, roi = calc_stats_block(graded[m], 'ATS_RESULT', 'ATS_UNITS')
                lines.append(f"| {lbl} | {r} | {p} | {u} ({roi}) |\n")
            ph, bhs = graded['SPREAD_EDGE'] > 0, pd.to_numeric(graded['BOOK_HOME_SPREAD'], errors='coerce')
            for lbl, m in [("Spread Side: Dog (+)", (ph & (bhs < 0)) | (~ph & (bhs > 0))), ("Spread Side: Fav (−)", (ph & (bhs > 0)) | (~ph & (bhs < 0)))]:
                r, p, u, roi = calc_stats_block(graded[m], 'ATS_RESULT', 'ATS_UNITS')
                lines.append(f"| {lbl} | {r} | {p} | {u} ({roi}) |\n")
        v25_tot = graded[graded['GAME_DATE'] >= '2026-11-30'].copy()
        if not v25_tot.empty and 'TOTAL_EDGE' in v25_tot.columns:
            bt, te = pd.to_numeric(v25_tot['BOOK_TOTAL'], errors='coerce'), pd.to_numeric(v25_tot['TOTAL_EDGE'], errors='coerce')
            for lbl, m in [("Totals v2.5+: OVER", te >= 2.5), ("Totals v2.5+: UNDER", te <= -2.5), ("Totals Line ≤217.5", bt <= 217.5), ("Totals Line 218–229.5", bt.between(218.0, 229.5)), ("Totals Line ≥230.0", bt >= 230.0)]:
                r, p, u, roi = calc_stats_block(v25_tot[m], 'OU_RESULT', 'OU_UNITS')
                lines.append(f"| {lbl} | {r} | {p} | {u} ({roi}) |\n")
        if 'ML_VALUE_RESULT' in graded.columns:
            ml_g = graded[graded['ML_VALUE_RESULT'].isin(['WIN', 'LOSS'])]
            if not ml_g.empty:
                for lbl, m in [("ML Pre-v3.5 (< Dec 19)", ml_g['GAME_DATE'] < '2026-12-19'), ("ML v3.5+ Bayesian (≥ Dec 19)", ml_g['GAME_DATE'] >= '2026-12-19')]:
                    r, p, u, roi = calc_stats_block(ml_g[m], 'ML_VALUE_RESULT', 'ML_UNITS')
                    lines.append(f"| {lbl} | {r} | {p} | {u} ({roi}) |\n")
        if 'HOME_IS_B2B' in graded.columns and 'AWAY_IS_B2B' in graded.columns and 'SPREAD_EDGE' in graded.columns:
            hb, ab = pd.to_numeric(graded['HOME_IS_B2B'], errors='coerce'), pd.to_numeric(graded['AWAY_IS_B2B'], errors='coerce')
            has_b = hb.notna() & ab.notna()
            if has_b.any():
                bs = graded[has_b]
                ph = bs['SPREAD_EDGE'] > 0
                for lbl, m in [("ATS Backing B2B Team", (ph & (hb[has_b]==1)) | (~ph & (ab[has_b]==1))), ("ATS Fading B2B Team", (ph & (ab[has_b]==1) & (hb[has_b]==0)) | (~ph & (hb[has_b]==1) & (ab[has_b]==0)))]:
                    r, p, u, roi = calc_stats_block(bs[m], 'ATS_RESULT', 'ATS_UNITS')
                    lines.append(f"| {lbl} | {r} | {p} | {u} ({roi}) |\n")
        lines.append("\n")
        
    lines.append("### 4. Pipeline & Data Integrity Health\n\n")
    bp = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if bp.exists():
        bdf = pd.read_csv(bp)
        b26 = bdf[bdf['SEASON'] == '2026-27']
        lines.append(f"- **Team Game Logs:** `{len(bdf)}` rows · `{len(b26)//2}` real 2026–27 games · Latest: `{b26['GAME_DATE'].max() if not b26.empty else 'N/A'}` · Mean ORtg: `{b26['ORtg'].mean():.1f}` · Mean Pace: `{b26['PACE'].mean():.1f}`\n")
    pp = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    if pp.exists():
        pdf = pd.read_csv(pp)
        lines.append(f"- **Player Box Logs (2026–27):** `{len(pdf)}` rows · `{pdf['PLAYER_NAME'].nunique()}` players · Latest: `{pdf['GAME_DATE'].max()}`\n")
    if not hist_df.empty:
        lines.append(f"- **Forward Log Integrity:** `{len(hist_df)}` total rows · `{len(graded)}` graded · `{len(hist_df[(hist_df['ACTUAL_TOTAL'].isna()) & (hist_df['GAME_DATE'] >= today_iso)])}` pending today · `{len(hist_df[(hist_df['ACTUAL_TOTAL'].isna()) & (hist_df['GAME_DATE'] < today_iso)])}` stale past ungraded\n")
    if 'KALSHI_MATCHED' in todays_df.columns:
        kg = int((todays_df['KALSHI_MATCHED'] > 0).sum())
        kb = int((todays_df.get('KALSHI_SP_ACT','')=='BUY').sum() + (todays_df.get('KALSHI_TOT_ACT','')=='BUY').sum() + (todays_df.get('KALSHI_ML_ACT','')=='BUY').sum())
        kl = int((todays_df.get('KALSHI_SP_ACT','')=='LIMIT').sum() + (todays_df.get('KALSHI_TOT_ACT','')=='LIMIT').sum() + (todays_df.get('KALSHI_ML_ACT','')=='LIMIT').sum())
        pm_cnt = int((todays_df.get('POLY_ML_STR','—').astype(str) != '—').sum()) if 'POLY_ML_STR' in todays_df.columns else 0
        lines.append(f"- **Prediction Markets Sync:** Kalshi `{kg}/{len(todays_df)}` games (`{kb}` BUY · `{kl}` LIMIT) · Polymarket `{pm_cnt}/{len(todays_df)}` ML\n")
    if not graded.empty:
        lines.append(f"- **Live Errors (MAE):** Spread `{graded['SPREAD_MAE'].mean():.2f}` pts · Total `{graded['TOTAL_MAE'].mean():.2f}` pts\n")
    lines.append("\n</details>\n")
    return "".join(lines)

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
    md.append("*Real 2026–27 Box Scores • Anchored RidgeCV • Strength-of-Schedule (SOS) • Empirical Player Impact*\n\n")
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
    md.append("| Matchup (CT) | Spread Value Play | Total Value Play | Moneyline Value | Model Winner |\n")
    md.append("| :--- | :--- | :--- | :--- | :---: |\n")
    for item in processed_rows:
        sig = item['sig']
        md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['ml_pick']} | {sig['winner_col']} |\n")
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
