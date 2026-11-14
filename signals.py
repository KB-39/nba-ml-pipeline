import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

def derive_actionable_signals(row: pd.Series) -> tuple[str, str, str, str]:
    """
    Translates complex raw metrics into clear, human-readable picks:
    - Outright Winner (Team + Prob)
    - Spread Value Pick (Team + Line + Edge)
    - Total Value Pick (Over/Under + Line + Edge)
    - Edge Tier (Fire, Moderate, Pass)
    """
    # 1. Outright Winner
    away_team = row['AWAY_TEAM']
    home_team = row['HOME_TEAM']
    
    if row['PROJ_SPREAD'] > 0:
        winner = f"**{home_team}** ({row['HOME_WIN_PROB']:.1f}%)"
    elif row['PROJ_SPREAD'] < 0:
        winner = f"**{away_team}** ({row['AWAY_WIN_PROB']:.1f}%)"
    else:
        winner = "PK / Coin Flip"
        
    # 2. Total Pick
    tot_pick = "N/A"
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = row['BOOK_TOTAL']
        edge = row['TOTAL_EDGE']
        if edge >= 2.5:
            tot_pick = f"**OVER {book_tot:.1f}** (+{edge:.1f})"
        elif edge <= -2.5:
            tot_pick = f"**UNDER {book_tot:.1f}** ({edge:.1f})"
        else:
            tot_pick = f"Pass ({book_tot:.1f})"
            
    # 3. Spread Value Pick
    spread_pick = "N/A"
    abs_sp_edge = 0.0
    if pd.notna(row.get('SPREAD_EDGE')) and row.get('BOOK_SPREAD_STR') not in ['N/A', 'nan']:
        sp_edge = row['SPREAD_EDGE']
        abs_sp_edge = abs(sp_edge)
        book_spread = str(row['BOOK_SPREAD_STR'])
        
        # SPREAD_EDGE > 0 means model likes Home more than book does
        # SPREAD_EDGE < 0 means model likes Away more than book does
        if sp_edge >= 2.0:
            spread_pick = f"**{home_team}** (+{sp_edge:.1f} edge)"
        elif sp_edge <= -2.0:
            spread_pick = f"**{away_team}** (+{abs_sp_edge:.1f} edge)"
        else:
            spread_pick = f"Pass ({book_spread})"
            
    # 4. Edge Strength Tier
    tot_abs_edge = abs(row.get('TOTAL_EDGE', 0.0)) if pd.notna(row.get('TOTAL_EDGE')) else 0.0
    max_edge = max(abs_sp_edge, tot_abs_edge)
    
    if max_edge >= 7.0:
        tier = "🔥 **Huge Edge**"
    elif max_edge >= 4.0:
        tier = "🟡 **Strong Edge**"
    else:
        tier = "⚪ Moderate / Lean"
        
    return winner, spread_pick, tot_pick, tier

def generate_signals_report():
    print("Generating Actionable Daily Signals Report...")
    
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
            
        # --- SECTION 1: THE QUICK-ACTION CHEAT SHEET ---
        f.write("## 🎯 Quick-Glance Signals (What the Model is Taking)\n\n")
        f.write("| Matchup | Outright Winner Pick | Spread Value Pick | Total Value Pick | Edge Tier |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        
        for _, row in todays_df.iterrows():
            matchup = row['MATCHUP']
            winner, spread_pick, tot_pick, tier = derive_actionable_signals(row)
            f.write(f"| **{matchup}** | {winner} | {spread_pick} | {tot_pick} | {tier} |\n")
            
        f.write("\n---\n")
        
        # --- SECTION 2: DETAILED TECHNICAL BREAKDOWN ---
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
        
        # --- SECTION 3: INJURY REPORT ---
        f.write("## 🚨 Active Injury Adjustments\n\n")
        f.write("| Matchup | Sidelined Players & Point Impact |\n")
        f.write("| :--- | :--- |\n")
        for _, row in todays_df.iterrows():
            notes = str(row.get('INJURY_NOTES', 'Full Strength'))
            if notes in ['nan', 'None', '']:
                notes = 'Full Strength'
            f.write(f"| **{row['MATCHUP']}** | {notes} |\n")
            
        f.write("\n---\n")
        
        # --- SECTION 4: HISTORICAL AUDIT ---
        if hist_path.exists():
            hist_df = pd.read_csv(hist_path)
            graded = hist_df.dropna(subset=['ACTUAL_TOTAL'])
            if not graded.empty:
                avg_total_err = graded['TOTAL_MAE'].mean()
                avg_spread_err = graded['SPREAD_MAE'].mean()
                f.write("## 📈 Model Performance Tracker\n")
                f.write(f"- **Games Forward-Tested:** {len(graded)}\n")
                f.write(f"- **Total Points Average Error (MAE):** {avg_total_err:.2f} pts\n")
                f.write(f"- **Spread / Margin Average Error (MAE):** {avg_spread_err:.2f} pts\n")
                
    print(f"Report successfully written to {report_path}")

if __name__ == "__main__":
    generate_signals_report()
