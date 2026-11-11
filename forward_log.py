import pandas as pd
import numpy as np
import os
import config

def update_historical_log():
    print("Updating forward-tested historical log...")
    
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    actuals_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    
    # 1. Load today's projections
    if not todays_path.exists():
        print("No daily projections found. Run project.py first.")
        return
    todays_df = pd.read_csv(todays_path)
    
    # 2. Load or initialize historical log
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
    else:
        # Create empty DataFrame with today's columns plus actuals/grading columns
        cols = list(todays_df.columns) + [
            'ACTUAL_AWAY_PTS', 'ACTUAL_HOME_PTS', 'ACTUAL_TOTAL', 'ACTUAL_SPREAD', 
            'TOTAL_MAE', 'SPREAD_MAE', 'HOME_WON', 'BRIER_SCORE'
        ]
        hist_df = pd.DataFrame(columns=cols)
        
    # 3. Append new projections (avoid duplicates by checking GAME_ID)
    new_games = todays_df[~todays_df['GAME_ID'].isin(hist_df['GAME_ID'])]
    if not new_games.empty:
        hist_df = pd.concat([hist_df, new_games], ignore_index=True)
        print(f"Appended {len(new_games)} new games to the historical log.")
        
    # 4. Grade past games (if actuals are available)
    if actuals_path.exists():
        actuals_df = pd.read_csv(actuals_path)
        
        # We need actual HOME_PTS and AWAY_PTS from the base gamelogs
        # Create a lookup dataset of strictly Home games to get final scores
        home_actuals = actuals_df[actuals_df['HOME_GAME'] == 1][['GAME_ID', 'PTS']].rename(columns={'PTS': 'ACTUAL_HOME_PTS'})
        away_actuals = actuals_df[actuals_df['HOME_GAME'] == 0][['GAME_ID', 'PTS']].rename(columns={'PTS': 'ACTUAL_AWAY_PTS'})
        
        actual_scores = pd.merge(home_actuals, away_actuals, on='GAME_ID')
        actual_scores['ACTUAL_TOTAL'] = actual_scores['ACTUAL_HOME_PTS'] + actual_scores['ACTUAL_AWAY_PTS']
        actual_scores['ACTUAL_SPREAD'] = actual_scores['ACTUAL_HOME_PTS'] - actual_scores['ACTUAL_AWAY_PTS']
        
        # Update missing actuals in historical log
        for idx, row in hist_df.iterrows():
            if pd.isna(row['ACTUAL_TOTAL']): # If we haven't graded this game yet
                match = actual_scores[actual_scores['GAME_ID'] == row['GAME_ID']]
                if not match.empty:
                    # Fill in actual scores
                    hist_df.at[idx, 'ACTUAL_HOME_PTS'] = match['ACTUAL_HOME_PTS'].values[0]
                    hist_df.at[idx, 'ACTUAL_AWAY_PTS'] = match['ACTUAL_AWAY_PTS'].values[0]
                    hist_df.at[idx, 'ACTUAL_TOTAL'] = match['ACTUAL_TOTAL'].values[0]
                    hist_df.at[idx, 'ACTUAL_SPREAD'] = match['ACTUAL_SPREAD'].values[0]
                    
                    # Calculate Grading Metrics
                    # Mean Absolute Error (MAE)
                    hist_df.at[idx, 'TOTAL_MAE'] = abs(row['PROJ_TOTAL'] - match['ACTUAL_TOTAL'].values[0])
                    hist_df.at[idx, 'SPREAD_MAE'] = abs(row['PROJ_SPREAD'] - match['ACTUAL_SPREAD'].values[0])
                    
                    # Brier Score for Win Probability ( (Prob - Actual)^2 )
                    # Actual is 1 if Home won, 0 if Away won
                    home_won = 1 if match['ACTUAL_SPREAD'].values[0] > 0 else 0
                    hist_df.at[idx, 'HOME_WON'] = home_won
                    
                    prob = row['HOME_WIN_PROB'] / 100.0
                    hist_df.at[idx, 'BRIER_SCORE'] = (prob - home_won) ** 2

    # 5. Save back to disk
    hist_df.to_csv(hist_path, index=False)
    
    # Print brief summary of model performance to console
    graded = hist_df.dropna(subset=['ACTUAL_TOTAL'])
    if not graded.empty:
        avg_total_err = graded['TOTAL_MAE'].mean()
        avg_spread_err = graded['SPREAD_MAE'].mean()
        avg_brier = graded['BRIER_SCORE'].mean()
        print("\n--- MODEL LIFETIME PERFORMANCE ---")
        print(f"Games Graded:  {len(graded)}")
        print(f"Total Pt MAE:  {avg_total_err:.2f} pts")
        print(f"Spread MAE:    {avg_spread_err:.2f} pts")
        print(f"Brier Score:   {avg_brier:.4f} (Closer to 0 is better)")
    
    print("\nForward log updated successfully.")

if __name__ == "__main__":
    update_historical_log()
