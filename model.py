import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import config

def define_features():
    """Defines the input features (X) for the machine learning models."""
    home_features = [
        'HOME_ORtg_10G', 'HOME_DRtg_10G', 'HOME_eFG_pct_10G', 'HOME_PACE_10G',
        'HOME_IS_B2B', 'HOME_DAYS_REST'
    ]
    away_features = [
        'AWAY_ORtg_10G', 'AWAY_DRtg_10G', 'AWAY_eFG_pct_10G', 'AWAY_PACE_10G',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST'
    ]
    return home_features + away_features

def calculate_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates a baseline prediction to prove our ML model is actually learning.
    Baseline = (Trailing ORtg) * (Trailing Pace / 100)
    """
    df_eval = df.copy()
    
    # Naive Home Points = Home Offense Efficiency * Home Pace
    df_eval['BASELINE_HOME_PTS'] = df_eval['HOME_ORtg_10G'] * (df_eval['HOME_PACE_10G'] / 100.0)
    
    # Naive Away Points = Away Offense Efficiency * Away Pace
    df_eval['BASELINE_AWAY_PTS'] = df_eval['AWAY_ORtg_10G'] * (df_eval['AWAY_PACE_10G'] / 100.0)
    
    df_eval['BASELINE_TOTAL'] = df_eval['BASELINE_HOME_PTS'] + df_eval['BASELINE_AWAY_PTS']
    df_eval['BASELINE_SPREAD'] = df_eval['BASELINE_HOME_PTS'] - df_eval['BASELINE_AWAY_PTS']
    
    return df_eval

def train_and_evaluate():
    print("Loading features dataset...")
    input_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    if not input_path.exists():
        print(f"Error: {input_path} not found.")
        return
        
    df = pd.read_csv(input_path)
    
    # Split into Train and Test using our predefined seasons
    train_df = df[df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    test_df = df[df['SEASON'].isin(config.TEST_SEASONS)].copy()
    
    print(f"Training on {len(train_df)} games...")
    print(f"Testing on {len(test_df)} holdout games...")
    
    features = define_features()
    
    X_train = train_df[features]
    y_train_home = train_df['TARGET_HOME_PTS']
    y_train_away = train_df['TARGET_AWAY_PTS']
    
    X_test = test_df[features]
    y_test_home = test_df['TARGET_HOME_PTS']
    y_test_away = test_df['TARGET_AWAY_PTS']
    
    # Train Ridge Regression Models (alpha=1.0 for L2 Regularization)
    model_home = Ridge(alpha=1.0)
    model_home.fit(X_train, y_train_home)
    
    model_away = Ridge(alpha=1.0)
    model_away.fit(X_train, y_train_away)
    
    # Save the trained models mathematically
    with open(config.MODELS_DIR / 'model_home.pkl', 'wb') as f:
        pickle.dump(model_home, f)
    with open(config.MODELS_DIR / 'model_away.pkl', 'wb') as f:
        pickle.dump(model_away, f)
        
    print("Models saved successfully.")
    
    # --- EVALUATION ---
    print("Evaluating models against holdout data...")
    test_df = calculate_naive_baseline(test_df)
    
    # Generate ML Predictions
    test_df['ML_HOME_PTS'] = model_home.predict(X_test)
    test_df['ML_AWAY_PTS'] = model_away.predict(X_test)
    test_df['ML_TOTAL'] = test_df['ML_HOME_PTS'] + test_df['ML_AWAY_PTS']
    test_df['ML_SPREAD'] = test_df['ML_HOME_PTS'] - test_df['ML_AWAY_PTS']
    
    # Calculate Root Mean Squared Error (RMSE)
    # Lower is better. We want ML RMSE < Baseline RMSE
    metrics = {}
    
    # Totals RMSE
    metrics['baseline_total_rmse'] = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    metrics['ml_total_rmse'] = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    
    # Spread RMSE
    metrics['baseline_spread_rmse'] = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    metrics['ml_spread_rmse'] = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))
    
    # Write Evaluation Report
    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA Machine Learning Model Evaluation\n\n")
        f.write(f"**Training Seasons:** {', '.join(config.TRAIN_SEASONS)}\n")
        f.write(f"**Holdout Test Seasons:** {', '.join(config.TEST_SEASONS)}\n")
        f.write(f"**Test Sample Size:** {len(test_df)} Games\n\n")
        
        f.write("### Game Totals (RMSE)\n")
        f.write(f"- **Naive Baseline:** {metrics['baseline_total_rmse']:.2f} points\n")
        f.write(f"- **ML Model:** {metrics['ml_total_rmse']:.2f} points\n\n")
        
        f.write("### Margin of Victory / Spread (RMSE)\n")
        f.write(f"- **Naive Baseline:** {metrics['baseline_spread_rmse']:.2f} points\n")
        f.write(f"- **ML Model:** {metrics['ml_spread_rmse']:.2f} points\n\n")
        
        f.write("*Note: RMSE (Root Mean Squared Error) represents the average point error of the predictions. Lower is better. The ML model should consistently beat the naive baseline by learning from defense, rest advantages, and opponent context.*\n")
    
    print(f"Evaluation report generated at {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
