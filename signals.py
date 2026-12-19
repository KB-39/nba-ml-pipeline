import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.stats import norm
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")
NBA_SPREAD_SD = 12.5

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

def derive_actionable_signals(row: pd.Series) -> dict:
    away_team, home_team = extract_teams(row)
    
    proj_spread = float(row.get('PROJ_SPREAD', 0.0))
    home_prob = float(row.get('HOME_WIN_PROB', 50.0))
    away_prob = float(row.get('AWAY_WIN_PROB', 50.0))
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    
    h_ml = row.get('BOOK_HOME_ML')
    a_ml = row.get('BOOK_AWAY_ML')
    
    # 1. Model Winner + Calibrated +EV Moneyline
    ml_pick_raw = str(row.get('ML_VALUE_PICK', 'Pass'))
    ml_edge = row.get('ML_EDGE')
    
    if ml_pick_raw not in ['Pass', 'N/A', 'nan'] and pd.notna(ml_edge) and float(ml_edge) >= 2.5:
        icon = "🐶 " if ("+" in ml_pick_raw) else "👑 "
        badge = " ⭐" if float(ml_edge) >= 5.0 else ""
        winner_col = f"{icon}**{ml_pick_raw}** • `+{float(ml_edge):.1f}% EV`{badge}"
        raw_ml_top = f"{ml_pick_raw} (+{float(ml_edge):.1f}% EV)"
    else:
        raw_ml_top = ""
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
            
    # 2. Spread Value Pick (4.5+ aligned with High-Conviction 61%+ Tier!)
    spread_pick = "—"
    raw_sp_top = ""
    abs_sp_edge = 0.0
    is_high_conv = False
    
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        home_line = -book_home_spread
        away_line = book_home_spread
        
        if abs_sp_edge >= 7.0:
            badge = " 💎"
            is_high_conv = True
        elif abs_sp_edge >= 4.5:
            badge = " ⭐"
            is_high_conv = True
        elif abs_sp_edge >= 2.0:
            badge = " 🟡"
        else:
            badge = ""
            
        h_odds_str = format_odds_num(row.get('HOME_SP_ODDS'))
        a_odds_str = format_odds_num(row.get('AWAY_SP_ODDS'))
        
        if sp_edge >= 2.0:
            line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
            icon = "🛡️ " if home_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{home_team} {line_str}** ({h_odds_str}) • `+{sp_edge:.1f}`{badge}"
            raw_sp_top = f"{home_team} {line_str} ({h_odds_str}) • +{sp_edge:.1f} pts{badge}"
        elif sp_edge <= -2.0:
            line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
            icon = "🛡️ " if away_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{away_team} {line_str}** ({a_odds_str}) • `+{abs_sp_edge:.1f}`{badge}"
            raw_sp_top = f"{away_team} {line_str} ({a_odds_str}) • +{abs_sp_edge:.1f} pts{badge}"
            
    # 3. Total Value Pick
    tot_pick = "—"
    raw_tot_top = ""
    abs_tot_edge = 0.0
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        abs_tot_edge = abs(edge)
        
        if abs_tot_edge >= 7.0:
            badge = " 💎"
        elif abs_tot_edge >= 4.5:
            badge = " 🔥"
        elif abs_tot_edge >= 2.5:
            badge = " 🟡"
        else:
            badge = ""
            
        o_odds_str = format_odds_num(row.get('OVER_ODDS'))
        u_odds_str = format_odds_num(row.get('UNDER_ODDS'))
        
        if edge >= 2.5:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** ({o_odds_str}) • `+{edge:.1f}`{badge}"
            raw_tot_top = f"{away_team}/{home_team} OVER {book_tot:.1f} ({o_odds_str}) • +{edge:.1f} pts{badge}"
        elif edge <= -2.5:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({u_odds_str}) • `{edge:.1f}`{badge}"
            raw_tot_top = f"{away_team}/{home_team} UNDER {book_tot:.1f} ({u_odds_str}) • {edge:.1f} pts{badge}"
            
    return {
        'winner_col': winner_col,
        'spread_pick': spread_pick,
        'tot_pick': tot_pick,
        'raw_sp_top': raw_sp_top,
        'raw_tot_top': raw_tot_top,
        'raw_ml_top': raw_ml_top,
        'abs_sp_edge': abs_sp_edge,
        'abs_tot_edge': abs_tot_edge,
        'ml_edge': float(ml_edge) if pd.notna(ml_edge) else 0.0,
        'max_edge': max(abs_sp_edge, abs_tot_edge),
        'is_high_conv': is_high_conv
    }

def format_graded_result(row: pd.Series) -> tuple[str, str, str, str]:
    away_team, home_team = extract_teams(row)
    act_away = int(row['ACTUAL_AWAY_PTS'])
    act_home = int(row['ACTUAL_HOME_PTS'])
    score_str = f"{away_team} {act_away} – {home_team} {act_home}"
    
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
    w = len(valid[valid[res_col] == 'WIN'])
    l = len(valid[valid[res_col] == 'LOSS'])
    p = len(valid[valid[res_col] == 'PUSH'])
    tot = w + l
    pct = (w / tot * 100) if tot > 0 else 0.0
    
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    if units_col and units_col in valid.columns:
        units = valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()
    else:
        units = default_u.sum()
        
    risked = tot * 1.10
    roi = (units / risked * 100) if risked > 0 else 0.0
    if abs(units) < 0.005:
        units = 0.0
    if abs(roi) < 0.05:
        roi = 0.0
    sign = "+" if units >= 0 else ""
    roi_sign = "+" if roi >= 0 else ""
    return f"{w}W – {l}L ({p}P)", f"{pct:.1f}%", f"{sign}{units:.2f}u", f"{roi_sign}{roi:.1f}%"

def generate_signals_report():
    print("Generating v3.5 True Calibration Dashboard...")
    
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
        
    processed_rows = []
    high_conv_tops, all_sp_tops, tot_tops, ml_tops = [], [], [], []
    
    for _, row in todays_df.iterrows():
        sig = derive_actionable_signals(row)
        away_team, home_team = extract_teams(row)
        is_final = 1 if str(row.get('GAME_STATE', 'pre')) == 'post' else 0
        
        tip_str = str(row.get('TIP_TIME', ''))
        b2b_parts = []
        if pd.notna(row.get('AWAY_IS_B2B')) and int(row['AWAY_IS_B2B']) == 1:
            b2b_parts.append(f"⚠️{away_team} B2B")
        if pd.notna(row.get('HOME_IS_B2B')) and int(row['HOME_IS_B2B']) == 1:
            b2b_parts.append(f"⚠️{home_team} B2B")
            
        meta_parts = [p for p in [tip_str if tip_str and tip_str != 'nan' else '', " / ".join(b2b_parts)] if p]
        meta_display = f" *({' · '.join(meta_parts)})*" if meta_parts else ""
        
        if is_final == 0:
            if sig['is_high_conv'] and sig['raw_sp_top']:
                high_conv_tops.append((sig['abs_sp_edge'], sig['raw_sp_top']))
            elif sig['raw_sp_top']:
                all_sp_tops.append((sig['abs_sp_edge'], sig['raw_sp_top']))
                
            if sig['raw_tot_top']:
                tot_tops.append((sig['abs_tot_edge'], sig['raw_tot_top']))
            if sig['raw_ml_top']:
                ml_tops.append((sig['ml_edge'], sig['raw_ml_top']))
                
        processed_rows.append({
            'row': row,
            'matchup_display': f"**{row['MATCHUP']}**{meta_display}",
            'sig': sig,
            'max_edge': sig['max_edge'],
            'is_final': is_final
        })
        
    processed_rows.sort(key=lambda x: (x['is_final'], -x['max_edge']))
    
    md = []
    
    md.append(f"# 🏀 NBA Predictive Analytics Dashboard\n")
    md.append(f"🟢 **LIVE** &nbsp;|&nbsp; **{today_str}** &nbsp;|&nbsp; **Updated:** {core_sync_ct} &nbsp;|&nbsp; **Slate:** {len(processed_rows)} Games\n\n")
    md.append("*v3.5 True Calibration • Direct Spread RidgeCV • 10-Feature Orthogonal Totals • Bayesian Market-Blended +EV*\n\n")
    md.append("---\n\n")
    
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
        graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()]
        
        if not graded.empty:
            all_sp_rec, all_sp_pct, all_sp_u, all_sp_roi = calc_stats_block(graded, 'ATS_RESULT', 'ATS_UNITS')
            # High Conviction 4.5+ Tier (Aligned with actual 251-game truth!)
            hc_df = graded[graded['SPREAD_EDGE'].abs() >= 4.5] if 'SPREAD_EDGE' in graded else pd.DataFrame()
            hc_rec, hc_pct, hc_u, hc_roi = calc_stats_block(hc_df, 'ATS_RESULT', 'ATS_UNITS')
            v25_totals = graded[graded['GAME_DATE'] >= '2026-11-30']
            v25_ou_rec, v25_ou_pct, v25_ou_u, v25_ou_roi = calc_stats_block(v25_totals, 'OU_RESULT', 'OU_UNITS')
            
            md.append("### 📈 Live Model Performance & P&L\n\n")
            md.append("| Model Segment | Record | Win % | Net Profit | ROI |\n")
            md.append("| :--- | :---: | :---: | :---: | :---: |\n")
            md.append(f"| ⭐ **High-Conviction Spreads (4.5+)** | **{hc_rec}** | **{hc_pct}** | **{hc_u}** | **{hc_roi}** |\n")
            md.append(f"| 🛡️ **All Spreads ATS (Unbroken)** | **{all_sp_rec}** | **{all_sp_pct}** | **{all_sp_u}** | **{all_sp_roi}** |\n")
            md.append(f"| 🔺 **Dedicated Totals (Since Nov 30)** | **{v25_ou_rec}** | **{v25_ou_pct}** | **{v25_ou_u}** | **{v25_ou_roi}** |\n")
            
            if 'ML_VALUE_RESULT' in graded.columns:
                ml_valid = graded[graded['ML_VALUE_RESULT'].isin(['WIN', 'LOSS'])]
                if not ml_valid.empty:
                    ml_rec, ml_pct, ml_u, ml_roi = calc_stats_block(ml_valid, 'ML_VALUE_RESULT', 'ML_UNITS')
                    md.append(f"| 🐶 **+EV Moneylines (Real Odds)** | **{ml_rec}** | **{ml_pct}** | **{ml_u}** | **{ml_roi}** |\n")
                    
            all_su_w = len(graded[graded['SU_RESULT'] == 'WIN'])
            all_su_l = len(graded[graded['SU_RESULT'] == 'LOSS'])
            su_pct = (all_su_w / (all_su_w + all_su_l) * 100) if (all_su_w + all_su_l) > 0 else 0.0
            md.append(f"\n*(Audited: {len(graded)} games • Outright Winners: {all_su_w}W–{all_su_l}L [{su_pct:.1f}%] • Spread Error: {graded['SPREAD_MAE'].mean():.2f} pts)*\n\n")
            md.append("---\n\n")
            
    md.append("### ⚡ Today's Top Edges\n")
    if high_conv_tops:
        high_conv_tops.sort(key=lambda x: -x[0])
        sp_txt = high_conv_tops[0][1]
    elif all_sp_tops:
        all_sp_tops.sort(key=lambda x: -x[0])
        sp_txt = all_sp_tops[0][1]
    else:
        sp_txt = "No high-edge spreads right now"
        
    if tot_tops:
        tot_tops.sort(key=lambda x: -x[0])
        tot_txt = tot_tops[0][1]
    else:
        tot_txt = "No high-edge totals right now"
        
    if ml_tops:
        ml_tops.sort(key=lambda x: -x[0])
        ml_txt = ml_tops[0][1]
    else:
        ml_txt = "No positive-EV moneyline mismatches"
        
    md.append(f"- 💎 **Best Spread:** {sp_txt}\n")
    md.append(f"- 💎 **Best Total:** {tot_txt}\n")
    md.append(f"- 💰 **Best Moneyline Value:** {ml_txt}\n\n")
    
    md.append("### 🎯 Today's Action Board\n\n")
    md.append("| Matchup (CT) | Spread Play (Juice) | Total Play (Juice) | Winner & Book ML |\n")
    md.append("| :--- | :--- | :--- | :---: |\n")
    for item in processed_rows:
        sig = item['sig']
        md.append(f"| {item['matchup_display']} | {sig['spread_pick']} | {sig['tot_pick']} | {sig['winner_col']} |\n")
    md.append("\n")
    md.append("> **Legend:** 💎 Diamond (7.0+) • ⭐ High-Conviction (4.5–6.9) • 🔥 Strong Total (4.5–6.9) • 🟡 Lean (2.0–4.4) • 🛡️ Dog Pts • ⚔️ Fav Pts • ⚠️ B2B Fatigue • `—` Pass\n\n")
    md.append("---\n\n")
    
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
    
    md.append("<details>\n<summary><b>🔬 Full Model Math, Projections & Real Book Odds</b></summary>\n\n")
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
    with open(report_path, "w") as f:
        f.write(content)
    with open(readme_path, "w") as f:
        f.write(content)
        
    print(f"v3.5 True Calibration Dashboard synced to {readme_path} and {report_path}")

if __name__ == "__main__":
    generate_signals_report()
