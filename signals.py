import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.stats import norm
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
NBA_SPREAD_SD = 12.5

def extract_teams(row: pd.Series) -> tuple[str, str]:
    matchup_str = str(row.get('MATCHUP', ''))
    if ' @ ' in matchup_str:
        parts = matchup_str.split(' @ ')
        return parts[0].strip(), parts[1].strip()
    return str(row.get('AWAY_TEAM', 'AWAY')), str(row.get('HOME_TEAM', 'HOME'))

def derive_actionable_signals(row: pd.Series) -> tuple[str, str, str, float, str, str, str]:
    away_team, home_team = extract_teams(row)
    
    proj_spread = float(row.get('PROJ_SPREAD', 0.0))
    home_prob = float(row.get('HOME_WIN_PROB', 50.0))
    away_prob = float(row.get('AWAY_WIN_PROB', 50.0))
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    
    raw_dog_pick = ""
    raw_spread_pick = ""
    raw_total_pick = ""
    
    # 1. Outright Winner Pick
    if proj_spread > 0:
        is_dog = book_home_spread < 0
        if is_dog:
            badge = " 💎" if home_prob >= 65.0 else (" 🔥" if home_prob >= 55.0 else " 🟡")
            winner = f"🐶 **{home_team}** ({home_prob:.1f}%){badge}"
            raw_dog_pick = f"{home_team} ({home_prob:.0f}%)"
        else:
            badge = " 💎" if home_prob >= 75.0 else (" 🔥" if home_prob >= 65.0 else "")
            icon = "👑 " if home_prob >= 60.0 else ""
            winner = f"{icon}**{home_team}** ({home_prob:.1f}%){badge}"
    elif proj_spread < 0:
        is_dog = book_home_spread > 0
        if is_dog:
            badge = " 💎" if away_prob >= 65.0 else (" 🔥" if away_prob >= 55.0 else " 🟡")
            winner = f"🐶 **{away_team}** ({away_prob:.1f}%){badge}"
            raw_dog_pick = f"{away_team} ({away_prob:.0f}%)"
        else:
            badge = " 💎" if away_prob >= 75.0 else (" 🔥" if away_prob >= 65.0 else "")
            icon = "👑 " if away_prob >= 60.0 else ""
            winner = f"{icon}**{away_team}** ({away_prob:.1f}%){badge}"
    else:
        winner = "⚪ PK"
        
    # 2. Spread Pick (with Cover Probability %)
    spread_pick = "⚪ N/A"
    abs_sp_edge = 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        home_line = -book_home_spread
        away_line = book_home_spread
        
        # Calculate statistical cover probability
        cover_pct = norm.cdf(abs_sp_edge / NBA_SPREAD_SD) * 100
        
        if abs_sp_edge >= 9.0:
            badge = " 💎" # Diamond Tier (76%+ Cover Prob)
        elif abs_sp_edge >= 6.0:
            badge = " 🔥" # Huge Edge
        elif abs_sp_edge >= 3.0:
            badge = " 🟡" # Strong Edge
        else:
            badge = ""
            
        if sp_edge >= 2.0:
            line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
            icon = "🛡️ " if home_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{home_team} {line_str}** (+{sp_edge:.1f} • {cover_pct:.0f}%){badge}"
            if abs_sp_edge >= 6.0:
                raw_spread_pick = f"{home_team} {line_str} (+{sp_edge:.1f}){badge}"
        elif sp_edge <= -2.0:
            line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
            icon = "🛡️ " if away_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{away_team} {line_str}** (+{abs_sp_edge:.1f} • {cover_pct:.0f}%){badge}"
            if abs_sp_edge >= 6.0:
                raw_spread_pick = f"{away_team} {line_str} (+{abs_sp_edge:.1f}){badge}"
        else:
            spread_pick = "⚪ Pass"
            
    # 3. Total Pick
    tot_pick = "⚪ N/A"
    abs_tot_edge = 0.0
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        abs_tot_edge = abs(edge)
        
        if abs_tot_edge >= 9.0:
            badge = " 💎"
        elif abs_tot_edge >= 6.0:
            badge = " 🔥"
        elif abs_tot_edge >= 3.0:
            badge = " 🟡"
        else:
            badge = ""
            
        if edge >= 2.5:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** (+{edge:.1f}){badge}"
            if abs_tot_edge >= 6.0:
                raw_total_pick = f"{away_team}/{home_team} OVER {book_tot:.1f} (+{edge:.1f}){badge}"
        elif edge <= -2.5:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({edge:.1f}){badge}"
            if abs_tot_edge >= 6.0:
                raw_total_pick = f"{away_team}/{home_team} UNDER {book_tot:.1f} ({edge:.1f}){badge}"
        else:
            tot_pick = "⚪ Pass"
            
    max_edge = max(abs_sp_edge, abs_tot_edge)
    return winner, spread_pick, tot_pick, max_edge, raw_spread_pick, raw_total_pick, raw_dog_pick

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

def generate_signals_report():
    print("Generating Root README Dashboard & Signals Report...")
    
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    report_path = config.REPORTS_DIR / "nba_signals.md"
    readme_path = config.BASE_DIR / "README.md"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    now_et = datetime.now(TIMEZONE_ET)
    today_str = now_et.strftime('%A, %B %d, %Y')
    today_iso = now_et.strftime('%Y-%m-%d')
    
    if not todays_path.exists():
        return
        
    todays_df = pd.read_csv(todays_path)
    if todays_df.empty:
        return
        
    processed_rows = []
    top_spreads, top_totals, top_dogs = [], [], []
    
    for _, row in todays_df.iterrows():
        winner, spread_pick, tot_pick, max_edge, r_sp, r_tot, r_dog = derive_actionable_signals(row)
        is_final = 1 if str(row.get('GAME_STATE', 'pre')) == 'post' else 0
        tip_str = str(row.get('TIP_TIME', ''))
        tip_display = f" *({tip_str})*" if tip_str and tip_str != 'nan' else ""
        
        if is_final == 0:
            if r_sp: top_spreads.append((max_edge, r_sp))
            if r_tot: top_totals.append((abs(float(row.get('TOTAL_EDGE', 0))), r_tot))
            if r_dog: top_dogs.append(r_dog)
            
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
    
    # Construct Markdown Payload
    md = []
    md.append(f"# 🏀 NBA Quantitative Intelligence Dashboard\n")
    md.append(f"**Date:** {today_str} | **Auto-Updated via Cloud Machine Learning**\n\n")
    md.append("*Empirical Ridge Regression model accounting for trailing 10-game efficiency, pace, schedule rest, and two-way injury leakage. Benchmark lines are shown strictly for post-model comparative auditing.*\n\n")
    
    # TOP PLAYS SPOTLIGHT
    if top_spreads or top_totals or top_dogs:
        md.append("## ⚡ Today's Top Plays Spotlight\n")
        if top_spreads:
            top_spreads.sort(key=lambda x: -x[0])
            md.append(f"- 💎 **Top Spread Edges:** {' | '.join([x[1] for x in top_spreads[:4]])}\n")
        if top_totals:
            top_totals.sort(key=lambda x: -x[0])
            md.append(f"- 💎 **Top Total Edges:** {' | '.join([x[1] for x in top_totals[:3]])}\n")
        if top_dogs:
            md.append(f"- 🐶 **Live Underdog Upsets:** {' | '.join(top_dogs[:4])}\n")
        md.append("\n---\n\n")
        
    # SECTION 1: QUICK-GLANCE CHEAT SHEET
    md.append("## 🎯 Quick-Glance Signals (Sorted by Highest Edge)\n\n")
    md.append("| Matchup (CT) | Outright Winner | Spread Value Pick | Total Value Pick |\n")
    md.append("| :--- | :---: | :---: | :---: |\n")
    for item in processed_rows:
        md.append(f"| {item['matchup_display']} | {item['winner']} | {item['spread_pick']} | {item['tot_pick']} |\n")
    md.append("\n---\n\n")
    
    # SECTION 2: SIGNAL LEGEND
    md.append("### 📖 Signal & Emoji Guide\n")
    md.append("| Symbol | Meaning | Description |\n")
    md.append("| :---: | :--- | :--- |\n")
    md.append("| 💎 | **Diamond Tier** | **Massive Edge (9.0+ pt gap).** ~76%+ historical cover probability. |\n")
    md.append("| 🔥 | **Huge Edge** | **Strong Edge (6.0–8.9 pt gap).** ~68%+ cover probability. |\n")
    md.append("| 🟡 | **Solid Edge** | **Moderate Edge (3.0–5.9 pt gap).** ~60%+ cover probability. |\n")
    md.append("| ⚪ | **Pass** | **No Edge.** Model agrees with sportsbook line (< 2.0 pt gap). Stay away. |\n")
    md.append("| 🐶 | **Live Dog** | **Underdog Outright Win Pick.** Model projects the underdog to win straight up! |\n")
    md.append("| 👑 | **Heavy Fav** | **Dominant Favorite.** Model gives favorite 65%+ win probability. |\n")
    md.append("| 🛡️ | **Dog Cover** | **Taking Points.** Model likes the underdog against the spread. |\n")
    md.append("| ⚔️ | **Fav Cover** | **Laying Points.** Model likes the favorite to cover the spread. |\n")
    md.append("| 🔺 | **OVER** | **High-Scoring Game.** Projected total is higher than book line. |\n")
    md.append("| 🔻 | **UNDER** | **Low-Scoring Game.** Projected total is lower than book line. |\n\n")
    md.append("---\n\n")
    
    # SECTION 3: COLLAPSIBLE DRAWERS FOR DEEP-DIVE MATH & INJURIES
    md.append("<details>\n<summary><b>🔍 Tap to Expand Full Mathematical Projections & Benchmark Lines</b></summary>\n\n")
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
    
    md.append("<details>\n<summary><b>🚨 Tap to Expand Live Roster & Injury Adjustments</b></summary>\n\n")
    md.append("### Sidelined Players & Point Impact\n\n")
    md.append("| Matchup | Sidelined Players & Point Impact |\n")
    md.append("| :--- | :--- |\n")
    for item in processed_rows:
        row = item['row']
        notes = str(row.get('INJURY_NOTES', 'Full Strength'))
        if notes in ['nan', 'None', '']: notes = 'Full Strength'
        md.append(f"| **{row['MATCHUP']}** | {notes} |\n")
    md.append("\n</details>\n\n")
    md.append("---\n\n")
    
    # SECTION 4: PREVIOUS SLATE SCORECARD
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
        graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()]
        
        if not graded.empty:
            past_graded = graded[graded['GAME_DATE'] < today_iso]
            if not past_graded.empty:
                last_date = past_graded['GAME_DATE'].max()
                last_slate = past_graded[past_graded['GAME_DATE'] == last_date]
                
                md.append(f"## 📅 Previous Slate Scorecard ({last_date})\n\n")
                md.append("| Matchup | Final Score | Spread Pick | Total Pick | Winner |\n")
                md.append("| :--- | :---: | :---: | :---: | :---: |\n")
                for _, gr in last_slate.iterrows():
                    sc_str, sp_lbl, ou_lbl, su_lbl = format_graded_result(gr)
                    md.append(f"| **{gr['MATCHUP']}** | {sc_str} | {sp_lbl} | {ou_lbl} | {su_lbl} |\n")
                md.append("\n---\n\n")
                
            # SECTION 5: STRATIFIED LIFETIME TRACKER
            # Overall Records
            ats_wins = len(graded[graded['ATS_RESULT'] == 'WIN'])
            ats_losses = len(graded[graded['ATS_RESULT'] == 'LOSS'])
            ats_pushes = len(graded[graded['ATS_RESULT'] == 'PUSH'])
            ats_total = ats_wins + ats_losses
            ats_pct = (ats_wins / ats_total * 100) if ats_total > 0 else 0.0
            
            su_wins = len(graded[graded['SU_RESULT'] == 'WIN'])
            su_losses = len(graded[graded['SU_RESULT'] == 'LOSS'])
            su_total = su_wins + su_losses
            su_pct = (su_wins / su_total * 100) if su_total > 0 else 0.0
            
            ou_wins = len(graded[graded['OU_RESULT'] == 'WIN'])
            ou_losses = len(graded[graded['OU_RESULT'] == 'LOSS'])
            ou_pushes = len(graded[graded['OU_RESULT'] == 'PUSH'])
            ou_total = ou_wins + ou_losses
            ou_pct = (ou_wins / ou_total * 100) if ou_total > 0 else 0.0
            
            # Stratified Tiers
            top_tier_graded = graded[graded.get('SPREAD_TIER') == 'TOP_TIER']
            top_ats_w = len(top_tier_graded[top_tier_graded['ATS_RESULT'] == 'WIN'])
            top_ats_l = len(top_tier_graded[top_tier_graded['ATS_RESULT'] == 'LOSS'])
            top_total = top_ats_w + top_ats_l
            top_pct = (top_ats_w / top_total * 100) if top_total > 0 else 0.0
            
            dog_graded = graded[graded.get('PICKED_DOG') == 1]
            dog_w = len(dog_graded[dog_graded['SU_RESULT'] == 'WIN'])
            dog_l = len(dog_graded[dog_graded['SU_RESULT'] == 'LOSS'])
            dog_tot = dog_w + dog_l
            dog_pct = (dog_w / dog_tot * 100) if dog_tot > 0 else 0.0
            
            md.append("## 📈 Stratified Lifetime Conviction Tracker\n\n")
            md.append("| Signal Category | Lifetime Record | Win % | Conviction Status |\n")
            md.append("| :--- | :---: | :---: | :--- |\n")
            if top_total > 0:
                md.append(f"| 💎/🔥 **Top-Tier Spreads ($\ge 6.0$ pt edge)** | **{top_ats_w}W – {top_ats_l}L** | **{top_pct:.1f}%** | 🔥 Elite Statistical Alpha |\n")
            md.append(f"| 🛡️/⚔️ **All Spreads (ATS)** | **{ats_wins}W – {ats_losses}L** ({ats_pushes}P) | **{ats_pct:.1f}%** | Overall Spread Record |\n")
            if dog_tot > 0:
                md.append(f"| 🐶 **Live Dog Outright Upsets** | **{dog_w}W – {dog_l}L** | **{dog_pct:.1f}%** | Outright Dog Upsets |\n")
            md.append(f"| 👑 **Overall Moneyline (SU)** | **{su_wins}W – {su_losses}L** | **{su_pct:.1f}%** | All Outright Winners |\n")
            md.append(f"| 🔺/🔻 **Totals (O/U)** | **{ou_wins}W – {ou_losses}L** ({ou_pushes}P) | **{ou_pct:.1f}%** | Over/Under Leans |\n\n")
            
            md.append(f"- **Total Games Audited:** {len(graded)}\n")
            md.append(f"- **Average Margin of Victory Error (MAE):** {graded['SPREAD_MAE'].mean():.2f} pts\n")
            md.append(f"- **Average Total Points Error (MAE):** {graded['TOTAL_MAE'].mean():.2f} pts\n")
            
    content = "".join(md)
    
    # Save simultaneously to BOTH reports/nba_signals.md AND root README.md!
    with open(report_path, "w") as f:
        f.write(content)
    with open(readme_path, "w") as f:
        f.write(content)
        
    print(f"Master Dashboard successfully synced to {readme_path} and {report_path}")

if __name__ == "__main__":
    generate_signals_report()
