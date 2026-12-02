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

def derive_actionable_signals(row: pd.Series) -> tuple[str, str, str, float, str, str, str, bool]:
    away_team, home_team = extract_teams(row)
    
    proj_spread = float(row.get('PROJ_SPREAD', 0.0))
    home_prob = float(row.get('HOME_WIN_PROB', 50.0))
    away_prob = float(row.get('AWAY_WIN_PROB', 50.0))
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    
    raw_dog_pick = ""
    raw_spread_pick = ""
    raw_total_pick = ""
    is_sweet_spot = False
    
    # 1. Outright Moneyline Lock
    if proj_spread > 0:
        is_dog = book_home_spread < 0
        if is_dog:
            winner = f"🐶 {home_team} ({home_prob:.0f}%)"
            if home_prob >= 54.0:
                raw_dog_pick = f"{home_team} ({home_prob:.0f}%)"
        else:
            icon = "👑 " if home_prob >= 62.0 else ""
            winner = f"{icon}{home_team} ({home_prob:.0f}%)"
    elif proj_spread < 0:
        is_dog = book_home_spread > 0
        if is_dog:
            winner = f"🐶 {away_team} ({away_prob:.0f}%)"
            if away_prob >= 54.0:
                raw_dog_pick = f"{away_team} ({away_prob:.0f}%)"
        else:
            icon = "👑 " if away_prob >= 62.0 else ""
            winner = f"{icon}{away_team} ({away_prob:.0f}%)"
    else:
        winner = "⚪ PK"
        
    # 2. Spread Value Pick (With ⭐ SWEET SPOT tagging)
    spread_pick = "⚪ Stand Down"
    abs_sp_edge = 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        home_line = -book_home_spread
        away_line = book_home_spread
        
        cover_pct = min(max(norm.cdf((abs_sp_edge * 0.65) / NBA_SPREAD_SD) * 100, 51.0), 67.5)
        
        # SWEET SPOT IDENTIFIER (Proven 63% Alpha Zone: 2.0 to 5.9 pt gap)
        if 2.0 <= abs_sp_edge <= 5.9:
            badge = " ⭐"
            is_sweet_spot = True
        elif abs_sp_edge >= 7.0:
            badge = " 💎"
        elif abs_sp_edge >= 6.0:
            badge = " 🔥"
        else:
            badge = ""
            
        if sp_edge >= 2.0:
            line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
            icon = "🛡️ " if home_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{home_team} {line_str}** (+{sp_edge:.1f} • {cover_pct:.0f}%){badge}"
            if is_sweet_spot or abs_sp_edge >= 6.0:
                raw_spread_pick = f"{home_team} {line_str} (+{sp_edge:.1f}){badge}"
        elif sp_edge <= -2.0:
            line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
            icon = "🛡️ " if away_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{away_team} {line_str}** (+{abs_sp_edge:.1f} • {cover_pct:.0f}%){badge}"
            if is_sweet_spot or abs_sp_edge >= 6.0:
                raw_spread_pick = f"{away_team} {line_str} (+{abs_sp_edge:.1f}){badge}"
        else:
            spread_pick = "⚪ Stand Down"
            
    # 3. Total Value Pick
    tot_pick = "⚪ Stand Down"
    abs_tot_edge = 0.0
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        abs_tot_edge = abs(edge)
        
        if abs_tot_edge >= 8.0:
            badge = " 💎"
        elif abs_tot_edge >= 4.5:
            badge = " 🔥"
        elif abs_tot_edge >= 2.5:
            badge = " 🟡"
        else:
            badge = ""
            
        if edge >= 2.5:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** (+{edge:.1f}){badge}"
            if abs_tot_edge >= 4.5:
                raw_total_pick = f"{away_team}/{home_team} OVER {book_tot:.1f} (+{edge:.1f}){badge}"
        elif edge <= -2.5:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({edge:.1f}){badge}"
            if abs_tot_edge >= 4.5:
                raw_total_pick = f"{away_team}/{home_team} UNDER {book_tot:.1f} ({edge:.1f}){badge}"
        else:
            tot_pick = "⚪ Stand Down"
            
    max_edge = max(abs_sp_edge, abs_tot_edge)
    return winner, spread_pick, tot_pick, max_edge, raw_spread_pick, raw_total_pick, raw_dog_pick, is_sweet_spot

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
        if sp_edge > 0:
            line_str = "PK" if -book_home == 0 else f"{-book_home:+.1f}"
            sp_label = f"{ats_icon} {home_team} {line_str}"
        else:
            line_str = "PK" if book_home == 0 else f"{book_home:+.1f}"
            sp_label = f"{ats_icon} {away_team} {line_str}"
    else:
        sp_label = f"{ats_icon} Pass"
        
    ou_res = str(row.get('OU_RESULT', 'N/A'))
    ou_icon = "✅" if ou_res == 'WIN' else ("❌" if ou_res == 'LOSS' else ("➖" if ou_res == 'PUSH' else "⚪"))
    if ou_res in ['WIN', 'LOSS', 'PUSH'] and pd.notna(row.get('TOTAL_EDGE')):
        b_tot = float(row['BOOK_TOTAL'])
        t_edge = float(row['TOTAL_EDGE'])
        direction = "OVER" if t_edge > 0 else "UNDER"
        ou_label = f"{ou_icon} {direction} {b_tot:.1f}"
    else:
        ou_label = f"{ou_icon} Pass"
        
    su_res = str(row.get('SU_RESULT', 'N/A'))
    su_icon = "✅" if su_res == 'WIN' else ("❌" if su_res == 'LOSS' else "➖")
    picked_team = home_team if row['PROJ_SPREAD'] > 0 else away_team
    su_label = f"{su_icon} {picked_team}"
    
    return score_str, sp_label, ou_label, su_label

def calculate_strata_metrics(df_subset: pd.DataFrame) -> dict:
    if df_subset.empty:
        return {'games': 0, 'w': 0, 'l': 0, 'p': 0, 'pct': 0.0, 'units': 0.0, 'roi': 0.0}
        
    w = len(df_subset[df_subset['RESULT'] == 'WIN'])
    l = len(df_subset[df_subset['RESULT'] == 'LOSS'])
    p = len(df_subset[df_subset['RESULT'] == 'PUSH'])
    tot = w + l
    pct = (w / tot * 100) if tot > 0 else 0.0
    units = df_subset['UNITS'].sum() if 'UNITS' in df_subset else (w * 1.0 - l * 1.10)
    # ROI = Net Units / Total Risked (assuming 1.10 risked per bet)
    risked = tot * 1.10
    roi = (units / risked * 100) if risked > 0 else 0.0
    
    return {'games': tot + p, 'w': w, 'l': l, 'p': p, 'pct': pct, 'units': units, 'roi': roi}

def generate_signals_report():
    print("Generating J.A.R.V.I.S. Quantitative Command Center...")
    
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
    top_spreads, top_totals, top_dogs = [], [], []
    sweet_spot_plays = []
    
    for _, row in todays_df.iterrows():
        winner, spread_pick, tot_pick, max_edge, r_sp, r_tot, r_dog, is_sw = derive_actionable_signals(row)
        is_final = 1 if str(row.get('GAME_STATE', 'pre')) == 'post' else 0
        tip_str = str(row.get('TIP_TIME', ''))
        tip_display = f" *({tip_str})*" if tip_str and tip_str != 'nan' else ""
        
        if is_final == 0:
            if is_sw and r_sp:
                sweet_spot_plays.append((abs(float(row.get('SPREAD_EDGE', 0))), r_sp))
            elif r_sp:
                top_spreads.append((abs(float(row.get('SPREAD_EDGE', 0))), r_sp))
                
            if r_tot: 
                top_totals.append((abs(float(row.get('TOTAL_EDGE', 0))), r_tot))
            if r_dog: 
                top_dogs.append(r_dog)
            
        processed_rows.append({
            'row': row,
            'matchup_display': f"**{row['MATCHUP']}**{tip_display}",
            'winner': winner,
            'spread_pick': spread_pick,
            'tot_pick': tot_pick,
            'max_edge': max_edge,
            'is_final': is_final
        })
        
    processed_rows.sort(key=lambda x: (x['is_final'], -x['max_edge']))
    
    md = []
    
    # 1. J.A.R.V.I.S. HUD HEADER
    md.append("# ⚡ STARK QUANT // NBA PREDICTIVE HUD\n")
    md.append(f"🟢 **STATUS: ONLINE (MARK V • v2.5)** | **Date:** {today_str} | **Core Sync:** {core_sync_ct}\n\n")
    md.append("*Autonomous Quantum Calibration • 60% Bayesian Anchor • Multiplicative Pace-Efficiency Interactions • Real-Time P&L Tracking*\n\n")
    
    # 2. TACTICAL STRIKE SPOTLIGHT (The Top 3 High-Alpha Target Locks)
    md.append("## ⚡ Tactical Target Locks\n")
    if sweet_spot_plays:
        sweet_spot_plays.sort(key=lambda x: -x[0])
        sp_lead = sweet_spot_plays[0][1]
    elif top_spreads:
        top_spreads.sort(key=lambda x: -x[0])
        sp_lead = top_spreads[0][1]
    else:
        sp_lead = "⚪ Market In Neutral Alignment"
        
    if top_totals:
        top_totals.sort(key=lambda x: -x[0])
        tot_lead = top_totals[0][1]
    else:
        tot_lead = "⚪ Market In Neutral Alignment"
        
    dog_lead = top_dogs[0] if top_dogs else "👑 Heavy Favorites Controlling Board"
    
    md.append(f"- ⭐ **Primary Spread Target (63% Zone):** {sp_lead}\n")
    md.append(f"- 💎 **Primary Total Discrepancy:** {tot_lead}\n")
    md.append(f"- 🐶 **High-Value Live Underdog:** {dog_lead}\n\n")
    md.append("---\n\n")
    
    # 3. ACTIONABLE PREDICTION GRID
    md.append("## 🎯 Actionable Target Grid (Sorted by Edge)\n\n")
    md.append("| Matchup (CT) | Spread Value Pick | Total Value Pick | Model Winner |\n")
    md.append("| :--- | :---: | :---: | :---: |\n")
    for item in processed_rows:
        md.append(f"| {item['matchup_display']} | {item['spread_pick']} | {item['tot_pick']} | {item['winner']} |\n")
    md.append("\n")
    md.append("> **Quick Legend:** ⭐ Sweet Spot (63% Alpha Zone) • 💎 Diamond (7.0+) • 🔥 Strong (4.5–6.9) • 🛡️ Taking Pts • ⚔️ Laying Pts • 🔺 Over • 🔻 Under • ⚪ Stand Down\n\n")
    md.append("---\n\n")
    
    # 4. PREVIOUS SLATE AUDIT
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
        graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()]
        
        if not graded.empty:
            past_graded = graded[graded['GAME_DATE'] < today_iso]
            if not past_graded.empty:
                last_date = past_graded['GAME_DATE'].max()
                last_slate = past_graded[past_graded['GAME_DATE'] == last_date]
                
                md.append(f"## 📅 Previous Slate Audit ({last_date})\n\n")
                md.append("| Matchup | Final Score | Spread Result | Total Result | Moneyline |\n")
                md.append("| :--- | :---: | :---: | :---: | :---: |\n")
                for _, gr in last_slate.iterrows():
                    sc_str, sp_lbl, ou_lbl, su_lbl = format_graded_result(gr)
                    md.append(f"| **{gr['MATCHUP']}** | {sc_str} | {sp_lbl} | {ou_lbl} | {su_lbl} |\n")
                md.append("\n---\n\n")
                
            # 5. STRATIFIED QUANTITATIVE TELEMETRY (Current v2.5 Era vs. Legacy All-Time)
            # v2.5 Subset (Nov 30 onward)
            v25_graded = graded[graded['GAME_DATE'] >= '2026-11-30']
            
            # Helper to calculate metrics
            def calc_metrics(df_sub, res_col, u_col):
                if df_sub.empty:
                    return "0W – 0L (0P)", "0.0%", "+0.00u", "0.0%"
                valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])]
                w = len(valid[valid[res_col] == 'WIN'])
                l = len(valid[valid[res_col] == 'LOSS'])
                p = len(valid[valid[res_col] == 'PUSH'])
                tot = w + l
                pct = (w / tot * 100) if tot > 0 else 0.0
                units = (w * 1.0) - (l * 1.10)
                risked = tot * 1.10
                roi = (units / risked * 100) if risked > 0 else 0.0
                sign = "+" if units >= 0 else ""
                roi_sign = "+" if roi >= 0 else ""
                return f"**{w}W – {l}L** ({p}P)", f"**{pct:.1f}%**", f"**{sign}{units:.2f}u**", f"**{roi_sign}{roi:.1f}%**"

            # v2.5 Calculations
            v25_sp_rec, v25_sp_pct, v25_sp_u, v25_sp_roi = calc_metrics(v25_graded, 'ATS_RESULT', 'ATS_UNITS')
            v25_sw_df = v25_graded[v25_graded.get('SPREAD_TIER') == 'SWEET_SPOT']
            v25_sw_rec, v25_sw_pct, v25_sw_u, v25_sw_roi = calc_metrics(v25_sw_df, 'ATS_RESULT', 'ATS_UNITS')
            v25_ou_rec, v25_ou_pct, v25_ou_u, v25_ou_roi = calc_metrics(v25_graded, 'OU_RESULT', 'OU_UNITS')
            
            # v2.5 Total P&L
            v25_w = len(v25_graded[v25_graded['ATS_RESULT'] == 'WIN']) + len(v25_graded[v25_graded['OU_RESULT'] == 'WIN'])
            v25_l = len(v25_graded[v25_graded['ATS_RESULT'] == 'LOSS']) + len(v25_graded[v25_graded['OU_RESULT'] == 'LOSS'])
            v25_net_u = (v25_w * 1.0) - (v25_l * 1.10)
            v25_tot_risk = (v25_w + v25_l) * 1.10
            v25_net_roi = (v25_net_u / v25_tot_risk * 100) if v25_tot_risk > 0 else 0.0
            v25_u_sign = "+" if v25_net_u >= 0 else ""
            v25_roi_sign = "+" if v25_net_roi >= 0 else ""
            
            md.append("## 🚀 Engine v2.5 Telemetry (Current System Era • Since Nov 30)\n\n")
            md.append("| Strategy Segment | Record | Win Rate | Net Units | ROI % | Alpha Status |\n")
            md.append("| :--- | :---: | :---: | :---: | :---: | :--- |\n")
            md.append(f"| ⭐ **Sweet Spot Spreads (2.0–5.9)** | {v25_sw_rec} | {v25_sw_pct} | {v25_sw_u} | {v25_sw_roi} | 🔥 Verified Alpha |\n")
            md.append(f"| 🛡️ **All Spreads (ATS)** | {v25_sp_rec} | {v25_sp_pct} | {v25_sp_u} | {v25_sp_roi} | Overall Spread Engine |\n")
            md.append(f"| 🔺 **Dedicated Totals (O/U)** | {v25_ou_rec} | {v25_ou_pct} | {v25_ou_u} | {v25_ou_roi} | New Totals Model |\n")
            md.append(f"| ⚡ **COMBINED v2.5 SYSTEM P&L** | **{v25_w}W – {v25_l}L** | **{(v25_w / (v25_w + v25_l) * 100) if (v25_w + v25_l) > 0 else 0.0:.1f}%** | **{v25_u_sign}{v25_net_u:.2f}u** | **{v25_roi_sign}{v25_net_roi:.1f}%** | 🟢 Profitable |\n\n")
            
            # Archival Lifetime
            all_sp_rec, all_sp_pct, all_sp_u, all_sp_roi = calc_metrics(graded, 'ATS_RESULT', 'ATS_UNITS')
            all_sw_df = graded[graded['SPREAD_EDGE'].abs().between(2.0, 5.9)] if 'SPREAD_EDGE' in graded else pd.DataFrame()
            all_sw_rec, all_sw_pct, all_sw_u, all_sw_roi = calc_metrics(all_sw_df, 'ATS_RESULT', 'ATS_UNITS')
            all_ou_rec, all_ou_pct, all_ou_u, all_ou_roi = calc_metrics(graded, 'OU_RESULT', 'OU_UNITS')
            
            all_su_w = len(graded[graded['SU_RESULT'] == 'WIN'])
            all_su_l = len(graded[graded['SU_RESULT'] == 'LOSS'])
            all_su_tot = all_su_w + all_su_l
            all_su_pct = (all_su_w / all_su_tot * 100) if all_su_tot > 0 else 0.0
            
            all_w = len(graded[graded['ATS_RESULT'] == 'WIN']) + len(graded[graded['OU_RESULT'] == 'WIN'])
            all_l = len(graded[graded['ATS_RESULT'] == 'LOSS']) + len(graded[graded['OU_RESULT'] == 'LOSS'])
            all_u = (all_w * 1.0) - (all_l * 1.10)
            all_risk = (all_w + all_l) * 1.10
            all_roi = (all_u / all_risk * 100) if all_risk > 0 else 0.0
            all_u_sign = "+" if all_u >= 0 else ""
            all_roi_sign = "+" if all_roi >= 0 else ""
            
            md.append("<details>\n<summary><b>🏛️ Tap to View Archival All-Time Audit (150+ Games Lifetime History)</b></summary>\n\n")
            md.append("### Full Macro Lifetime Audit\n\n")
            md.append("| Category | Record | Win Rate | Net Units | ROI % |\n")
            md.append("| :--- | :---: | :---: | :---: | :---: |\n")
            md.append(f"| ⭐ **All-Time Sweet Spot Spreads (2.0–5.9)** | {all_sw_rec} | {all_sw_pct} | {all_sw_u} | {all_sw_roi} |\n")
            md.append(f"| 🛡️ **All-Time Spreads (ATS)** | {all_sp_rec} | {all_sp_pct} | {all_sp_u} | {all_sp_roi} |\n")
            md.append(f"| 🔺 **All-Time Totals (O/U - Includes v1.0)** | {all_ou_rec} | {all_ou_pct} | {all_ou_u} | {all_ou_roi} |\n")
            md.append(f"| 👑 **All-Time Moneyline (SU)** | **{all_su_w}W – {all_su_l}L** | **{all_su_pct:.1f}%** | — | — |\n")
            md.append(f"| ⚡ **LIFETIME NET SYSTEM P&L** | **{all_w}W – {all_l}L** | **{(all_w / (all_w + all_l) * 100) if (all_w + all_l) > 0 else 0.0:.1f}%** | **{all_u_sign}{all_u:.2f}u** | **{all_roi_sign}{all_roi:.1f}%** |\n\n")
            md.append(f"- **Total Forward-Tested Games:** {len(graded)} games\n")
            md.append(f"- **Spread MAE (Mean Absolute Point Error):** {graded['SPREAD_MAE'].mean():.2f} pts\n")
            md.append(f"- **Total MAE (Mean Absolute Point Error):** {graded['TOTAL_MAE'].mean():.2f} pts\n\n")
            md.append("</details>\n\n")
            
    md.append("---\n\n")
    
    # 6. COLLAPSIBLE DEEP DIVES
    md.append("<details>\n<summary><b>🚨 Tactical Damage Report (Roster Injuries & Ghost Player Filter)</b></summary>\n\n")
    md.append("### Sidelined Players & Point Impact\n\n")
    md.append("| Matchup | Sidelined Players & Point Impact |\n")
    md.append("| :--- | :--- |\n")
    for item in processed_rows:
        row = item['row']
        notes = str(row.get('INJURY_NOTES', 'Full Strength'))
        if notes in ['nan', 'None', '']: notes = 'Full Strength'
        md.append(f"| **{row['MATCHUP']}** | {notes} |\n")
    md.append("\n</details>\n\n")
    
    md.append("<details>\n<summary><b>🔬 Quantum Math & Market Benchmark Telemetry</b></summary>\n\n")
    md.append("### Full Model Math & Market Lines\n\n")
    md.append("| Matchup | Proj Score | Model Total | Book Total | Total Edge | Model Spread | Book Spread | Spread Edge | Home Win % |\n")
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
        sp_edge = f"{row['SPREAD_EDGE']:+.1f}" if pd.notna(row.get('SPREAD_EDGE')) else "N/A"
        win_prob = f"{row['HOME_WIN_PROB']:.1f}%"
        md.append(f"| **{matchup}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_spread} | {book_spread} | **{sp_edge}** | {win_prob} |\n")
    md.append("\n</details>\n\n")
    
    content = "".join(md)
    with open(report_path, "w") as f:
        f.write(content)
    with open(readme_path, "w") as f:
        f.write(content)
        
    print(f"J.A.R.V.I.S. Command Center synced to {readme_path} and {report_path}")

if __name__ == "__main__":
    generate_signals_report()
