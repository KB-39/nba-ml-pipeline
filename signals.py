import pandas as pd
from datetime import datetime
import config

def generate_signals_report():
    print("Generating Daily Signals Markdown Report...")
    
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    report_path = config.REPORTS_DIR / "nba_signals.md"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    
    today_str = datetime.now().strftime('%A, %B %d, %Y')
    
    with open(report_path, "w") as f:
        f.write(f"# NBA Mathematical Projections (Injury-Adjusted)\n")
        f.write(f"**Date:** {today_str}\n\n")
        f.write("*Note: This model uses 10-game trailing efficiencies and dynamically deducts points based on live player injury & rest reports. No betting odds are used in these calculations.*\n\n")
        
        if not todays_path.exists():
            f.write("### No games scheduled for today.\n")
            return
            
        todays_df = pd.read_csv(todays_path)
        if todays_df.empty:
            f.write("### No games scheduled for today.\n")
            return
            
        f.write("## 🏀 Tonight's Matchups\n\n")
        f.write("| Matchup | Fair Total | Proj. Final Score | Model Spread | Home Win % |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        
        for _, row in todays_df.iterrows():
            matchup = row['MATCHUP']
            total = f"{row['PROJ_TOTAL']:.1f}"
            score = f"{row['PROJ_AWAY_PTS']:.1f} - {row['PROJ_HOME_PTS']:.1f}"
            
            if row['PROJ_SPREAD'] > 0:
                spread = f"Home +{row['PROJ_SPREAD']:.1f}"
            elif row['PROJ_SPREAD'] < 0:
                spread = f"Away +{abs(row['PROJ_SPREAD']):.1f}"
            else:
                spread = "PK (0.0)"
                
            win_prob = f"{row['HOME_WIN_PROB']:.1f}%"
            f.write(f"| **{matchup}** | {total} | {score} | {spread} | {win_prob} |\n")
            
        f.write("\n---\n")
        
        # Section for Sidelined Key Players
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
