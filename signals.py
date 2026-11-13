import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

def generate_signals_report():
    print("Generating Daily Signals Markdown Report...")
    
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    report_path = config.REPORTS_DIR / "nba_signals.md"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    # Strictly format date in US Eastern Time
    today_str = datetime.now(TIMEZONE_ET).strftime('%A, %B %d, %Y')
    
    with open(report_path, "w") as f:
        f.write(f"# NBA Mathematical Projections vs. Market Benchmarks\n")
        f.write(f"**Date:** {today_str}\n\n")
        f.write("*Note: Pure mathematical model based on 10-game trailing efficiencies, pace, and live two-way injury adjustments. Consensus lines are shown strictly as post-model benchmark comparisons. No odds are scraped or used in model training.*\n\n")
        
        if not todays_path.exists():
            f.write("### No games scheduled for today.\n")
            return
            
        todays_df = pd.read_csv(todays_path)
        if todays_df.empty:
            f.write("### No games scheduled for today.\n")
            return
            
        f.write("## 🏀 Matchup Projections & Market Benchmarks\n\n")
        f.write("| Matchup | Proj Score | Model Total | Book Total | Total Edge | Model Spread | Book Spread | Spread Edge | Home Win % |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        
        for _, row in todays_df.iterrows():
            matchup = row['MATCHUP']
            score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
            model_total = f"{row['PROJ_TOTAL']:.1f}"
            
            # Format Book Total & Edge
            if pd.notna(row.get('BOOK_TOTAL')):
                book_tot = f"{row['BOOK_TOTAL']:.1f}"
                edge_val = row.get('TOTAL_EDGE', 0.0)
                if edge_val > 0:
                    tot_edge = f"Over +{edge_val:.1f}"
                elif edge_val < 0:
                    tot_edge = f"Under {edge_val:.1f}"
                else:
                    tot_edge = "0.0"
            else:
                book_tot = "N/A (Pre-Tip)"
                tot_edge = "N/A"
                
            # Model Spread formatting
            if row['PROJ_SPREAD'] > 0:
                mod_spread = f"Home +{row['PROJ_SPREAD']:.1f}"
            elif row['PROJ_SPREAD'] < 0:
                mod_spread = f"Away +{abs(row['PROJ_SPREAD']):.1f}"
            else:
                mod_spread = "PK"
                
            # Book Spread formatting
            raw_b_spread = str(row.get('BOOK_SPREAD_STR', 'N/A'))
            book_spread = "N/A" if raw_b_spread in ['nan', 'None'] else raw_b_spread
            
            # Spread Edge formatting
            if pd.notna(row.get('SPREAD_EDGE')):
                sp_edge = f"{row['SPREAD_EDGE']:+.1f}"
            else:
                sp_edge = "N/A"
                
            win_prob = f"{row['HOME_WIN_PROB']:.1f}%"
            
            f.write(f"| **{matchup}** | {score} | {model_total} | {book_tot} | **{tot_edge}** | {mod_spread} | {book_spread} | **{sp_edge}** | {win_prob} |\n")
            
        f.write("\n---\n")
        
        f.write("## 🚨 Active Injury Adjustments\n\n")
        f.write("| Matchup | Sidelined Players & Point Impact |\n")
        f.write("| :--- | :--- |\n")
        for _, row in todays_df.iterrows():
            notes = str(row.get('INJURY_NOTES', 'Full Strength'))
            if notes in ['nan', 'None', '']:
                notes = 'Full Strength'
            f.write(f"| **{row['MATCHUP']}** | {notes} |\n")
            
        f.write("\n---\n")
        
        # Model Performance Tracker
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
