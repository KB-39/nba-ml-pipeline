import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

def derive_actionable_signals(row: pd.Series) -> tuple[str, str, str]:
    matchup_str = str(row.get('MATCHUP', ''))
    if ' @ ' in matchup_str:
        parts = matchup_str.split(' @ ')
        away_team = parts[0].strip()
        home_team = parts[1].strip()
    else:
        away_team = str(row.get('AWAY_TEAM', 'AWAY'))
        home_team = str(row.get('HOME_TEAM', 'HOME'))
    
    proj_spread = row.get('PROJ_SPREAD', 0.0)
    home_prob = row.get('HOME_WIN_PROB', 50.0)
    away_prob = row.get('AWAY_WIN_PROB', 50.0)
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    
    # 1. Outright Winner Pick
    if proj_spread > 0:
        is_dog = book_home_spread < 0
        if is_dog:
            badge = " 🔥" if home_prob >= 55.0 else " 🟡"
            winner = f"🐶 **{home_team}** ({home_prob:.1f}%){badge}"
        else:
            badge = " 🔥" if home_prob >= 70.0 else ""
            icon = "👑 " if home_prob >= 60.0 else ""
            winner = f"{icon}**{home_team}** ({home_prob:.1f}%){badge}"
    elif proj_spread < 0:
        is_dog = book_home_spread > 0
        if is_dog:
            badge = " 🔥" if away_prob >= 55.0 else " 🟡"
            winner = f"🐶 **{away_team}** ({away_prob:.1f}%){badge}"
        else:
            badge = " 🔥" if away_prob >= 70.0 else ""
            icon = "👑 " if away_prob >= 60.0 else ""
            winner = f"{icon}**{away_team}** ({away_prob:.1f}%){badge}"
    else:
        winner = "⚪ PK"
        
    # 2. Spread Pick
    spread_pick = "⚪ N/A"
    if pd.notna(row.get('SPREAD_EDGE')) and str(row.get('BOOK_SPREAD_STR')) not in ['N/A', 'nan']:
        sp_edge = float(row['SPREAD_EDGE'])
        abs_sp_edge = abs(sp_edge)
        
        home_line = -book_home_spread
        away_line = book_home_spread
        
        if abs_sp_edge >= 7.0:
            tier_badge = " 🔥"
        elif abs_sp_edge >= 4.0:
            tier_badge = " 🟡"
        else:
            tier_badge = ""
            
        if sp_edge >= 2.0:
            line_str = "PK" if home_line == 0 else f"{home_line:+.1f}"
            icon = "🛡️ " if home_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{home_team} {line_str}** (+{sp_edge:.1f}){tier_badge}"
        elif sp_edge <= -2.0:
            line_str = "PK" if away_line == 0 else f"{away_line:+.1f}"
            icon = "🛡️ " if away_line > 0 else "⚔️ "
            spread_pick = f"{icon}**{away_team} {line_str}** (+{abs_sp_edge:.1f}){tier_badge}"
        else:
            spread_pick = "⚪ Pass"
            
    # 3. Total Pick
    tot_pick = "⚪ N/A"
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        edge = float(row['TOTAL_EDGE'])
        abs_tot_edge = abs(edge)
        
        if abs_tot_edge >= 7.0:
            tier_badge = " 🔥"
        elif abs_tot_edge >= 4.0:
            tier_badge = " 🟡"
        else:
            tier_badge = ""
            
        if edge >= 2.5:
            tot_pick = f"🔺 **OVER {book_tot:.1f}** (+{edge:.1f}){tier_badge}"
        elif edge <= -2.5:
            tot_pick = f"🔻 **UNDER {book_tot:.1f}** ({edge:.1f}){tier_badge}"
        else:
            tot_pick = "⚪ Pass"
            
    return winner, spread_pick, tot_pick

def generate_signals_report():
    print("Generating Actionable Visual Daily Signals Report...")
    
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    report_path = config.REPORTS_DIR / "nba_signals.md"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    today_str = datetime.now(TIMEZONE_ET).strftime('%A, %B %d, %Y')
    
    with open(report_path, "w") as f:
        f.write(f"# NBA Actionable Projections & Market Benchmarks\n")
        f.write(f"**Date:** {today_str}\n\n")
        f.write("*Note: Pure mathematical model based on 10-game trailing efficiencies, pace, and live two-way injury adjustments. Consensus lines are shown strictly as post-model benchmark comparisons. No odds are scraped or used in model training.*\n\n")
        
        if not todays_path.exists():
            f.write("### No games scheduled for today.\n")
            return
            
        todays_df = pd.read_csv(todays_path)
        if todays_df.empty:
            f.write("### No games scheduled for today.\n")
            return
            
        # SECTION 1: QUICK-GLANCE SIGNALS RIGHT AT THE TOP
        f.write("## 🎯 Quick-Glance Signals (What the Model Likes)\n\n")
        f.write("| Matchup | Outright Winner | Spread Pick | Total Pick |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        
        for _, row in todays_df.iterrows():
            matchup = row['MATCHUP']
            winner, spread_pick, tot_pick = derive_actionable_signals(row)
            f.write(f"| **{matchup}** | {winner} | {spread_pick} | {tot_pick} |\n")
            
        f.write("\n---\n")
        
        # SECTION 2: CLEAN SYMBOL GUIDE TABLE
        f.write("## 📖 How to Read Your Signals\n\n")
        f.write("| Symbol | Category | What It Means (In Plain English) |\n")
        f.write("| :---: | :--- | :--- |\n")
        f.write("| 🔥 | **Strength** | **Huge Edge (7.0+ pt gap).** The model's strongest, highest-conviction signal. |\n")
        f.write("| 🟡 | **Strength** | **Strong Edge (4.0–6.9 pt gap).** Solid mathematical disagreement with the book. |\n")
        f.write("| ⚪ | **Strength** | **Pass / No Edge.** Model agrees with the book line (< 2.0 pt gap). Stay away. |\n")
        f.write("| 🐶 | **Winner** | **Live Underdog Alert.** Model picks the underdog to win the game outright! |\n")
        f.write("| 👑 | **Winner** | **Heavy Favorite.** Model gives the favorite a 60%+ chance to win outright. |\n")
        f.write("| 🛡️ | **Spread** | **Taking Points.** Model likes the underdog catching points (e.g., SAC +10.5). |\n")
        f.write("| ⚔️ | **Spread** | **Laying Points.** Model likes the favorite to win by blowout (e.g., MIA -2.5). |\n")
        f.write("| 🔺 | **Total** | **OVER.** Model projects a higher-scoring game than the book total. |\n")
        f.write("| 🔻 | **Total** | **UNDER.** Model projects a lower-scoring game than the book total. |\n")
        f.write("\n---\n")
        
        # SECTION 3: FULL BENCHMARK TABLE
        f.write("## 🏀 Full Model Math & Market Benchmark Lines\n\n")
        f.write("| Matchup | Proj Score | Model Total | Book Total | Total Edge | Model Spread | Book Spread | Spread Edge | Home Win % |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        
        for _, row in todays_df.iterrows():
            matchup = row['MATCHUP']
            score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
            model_total = f"{row['PROJ_TOTAL']:.1f}"
            
            book_tot = f"{row['BOOK_TOTAL']:.1f}" if pd.notna(row.get('BOOK_TOTAL')) else "N/A"
            edge_val = row.get('TOTAL_EDGE', 0.0)
            if pd.notna(row.get('TOTAL_EDGE')):
                tot_edge = f"Over +{edge_val:.1f}" if edge_val > 0 else (f"Under {edge_val:.1f}" if edge_val < 0 else "0.0")
            else:
                tot_edge = "N/A"
                
            mod_spread = f"Home +{row['PROJ_SPREAD']:.1f}" if row['PROJ_SPREAD'] > 0 else (f"Away +{abs(row['PROJ_SPREAD']):.1f}" if row['PROJ_SPREAD'] < 0 else "PK")
            raw_b_spread = str(row.get('BOOK_SPREAD_STR', 'N/A'))
            book_spread = "N/A" if raw_b_spread in ['nan', 'None'] else raw_b_spread
            sp_edge = f"{row['SPREAD_EDGE']:+.1f}" if pd.notna(row.get('SPREAD_EDGE')) else "N/A"
            win_prob = f"{row['HOME_WIN_PROB']:.1f}%"
            
            f.write(f"| **{matchup}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_spread} | {book_spread} | **{sp_edge}** | {win_prob} |\n")
            
        f.write("\n---\n")
        
        # SECTION 4: INJURY REPORT
        f.write("## 🚨 Active Injury Adjustments\n\n")
        f.write("| Matchup | Sidelined Players & Point Impact |\n")
        f.write("| :--- | :--- |\n")
        for _, row in todays_df.iterrows():
            notes = str(row.get('INJURY_NOTES', 'Full Strength'))
            if notes in ['nan', 'None', '']:
                notes = 'Full Strength'
            f.write(f"| **{row['MATCHUP']}** | {notes} |\n")
            
        f.write("\n---\n")
        
        # SECTION 5: HISTORICAL AUDIT & LIFETIME RECORD CARD
        if hist_path.exists():
            hist_df = pd.read_csv(hist_path)
            graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()]
            
            if not graded.empty:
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
                
                f.write("## 📈 Lifetime Model Performance Tracker\n\n")
                f.write("| Category | Lifetime Record | Win % | Status |\n")
                f.write("| :--- | :---: | :---: | :--- |\n")
                f.write(f"| **Spreads (ATS)** | **{ats_wins}W – {ats_losses}L** ({ats_pushes}P) | **{ats_pct:.1f}%** | {'🔥 Elite Edge' if ats_pct >= 60 else 'Active'} |\n")
                f.write(f"| **Moneyline (SU)** | **{su_wins}W – {su_losses}L** | **{su_pct:.1f}%** | Outright Winners |\n")
                f.write(f"| **Totals (O/U)** | **{ou_wins}W – {ou_losses}L** ({ou_pushes}P) | **{ou_pct:.1f}%** | Over/Under Leans |\n\n")
                f.write(f"- **Total Games Forward-Tested:** {len(graded)}\n")
                f.write(f"- **Average Margin of Victory Error (MAE):** {graded['SPREAD_MAE'].mean():.2f} pts\n")
                f.write(f"- **Average Total Points Error (MAE):** {graded['TOTAL_MAE'].mean():.2f} pts\n")
                
    print(f"Report successfully written to {report_path}")

if __name__ == "__main__":
    generate_signals_report()
