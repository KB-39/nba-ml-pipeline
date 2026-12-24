import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import config

V25_START_DATE = "2026-11-30"
PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

def compute_games_7d(dates_series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates_series).values.astype('datetime64[D]')
    counts = np.zeros(len(dates), dtype=float)
    for i in range(len(dates)):
        diff = (dates[i] - dates[:i]).astype(int)
        counts[i] = np.sum((diff >= 1) & (diff <= 7))
    return pd.Series(counts, index=dates_series.index)

def add_within_season_baselines(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(ortg_sum=('ORtg', 'sum'), ortg_cnt=('ORtg', 'count'),
             pace_sum=('PACE', 'sum'), pace_cnt=('PACE', 'count'))
        .sort_values(['SEASON', 'GAME_DATE'])
        .reset_index(drop=True)
    )
    for k in ['ortg', 'pace']:
        daily[f'cum_{k}_sum'] = daily.groupby('SEASON')[f'{k}_sum'].cumsum()
        daily[f'cum_{k}_cnt'] = daily.groupby('SEASON')[f'{k}_cnt'].cumsum()
        daily[f'prev_{k}_sum'] = daily.groupby('SEASON')[f'cum_{k}_sum'].shift(1).fillna(0.0)
        daily[f'prev_{k}_cnt'] = daily.groupby('SEASON')[f'cum_{k}_cnt'].shift(1).fillna(0.0)
    daily['LEAGUE_EFF'] = (PRIOR_WEIGHT * PRIOR_EFF + daily['prev_ortg_sum']) / (PRIOR_WEIGHT + daily['prev_ortg_cnt'])
    daily['LEAGUE_PACE'] = (PRIOR_WEIGHT * PRIOR_PACE + daily['prev_pace_sum']) / (PRIOR_WEIGHT + daily['prev_pace_cnt'])
    return pd.merge(df, daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']], on=['SEASON', 'GAME_DATE'], how='left')

def build_candidate_features(raw_df: pd.DataFrame, winsorize: bool = False) -> pd.DataFrame:
    df = raw_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df = add_within_season_baselines(df)
    if winsorize:
        df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
        df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
        df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)
    else:
        df['ORtg_CLEAN'] = df['ORtg']
        df['DRtg_CLEAN'] = df['DRtg']
        df['PACE_CLEAN'] = df['PACE']

    df['GAMES_7D'] = df.groupby(['SEASON', 'TEAM_ID'])['GAME_DATE'].transform(compute_games_7d)
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    opp_box = df[['GAME_ID', 'TEAM_ID', 'OREB', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_FF', 'OREB': 'OPP_OREB', 'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_box, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_FF']].drop(columns=['OPP_ID_FF']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col in ['ORtg_CLEAN', 'DRtg_CLEAN']:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[f'{col}_TRAIL'] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    opp_tr = df[['GAME_ID', 'TEAM_ID', 'ORtg_CLEAN_TRAIL', 'DRtg_CLEAN_TRAIL']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_TR', 'ORtg_CLEAN_TRAIL': 'OPP_ORtg_TR', 'DRtg_CLEAN_TRAIL': 'OPP_DRtg_TR'
    })
    df = pd.merge(df, opp_tr, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_TR']].drop(columns=['OPP_ID_TR']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TR'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TR'].fillna(df['LEAGUE_EFF']))

    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.50 * r_10 + 0.50 * r_5

    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req = ['ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT', 'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC', 'OREB_PCT_REC']
    df = df.dropna(subset=req).reset_index(drop=True)

    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_df = home_df.rename(columns={c: f"HOME_{c}" for c in home_df.columns if c not in keys})
    away_df = away_df.rename(columns={c: f"AWAY_{c}" for c in away_df.columns if c not in keys})
    m = pd.merge(home_df, away_df, on=keys)

    m['EXP_PACE_TOT'] = (m['HOME_PACE_TOT'] * m['AWAY_PACE_TOT']) / m['LEAGUE_PACE']
    h_eff_tot = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    a_eff_tot = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    m['TOT_EFF_PACE_PROJ'] = (m['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)

    m['COMB_FG3A_RATE'] = m['HOME_FG3A_RATE_REC'] + m['AWAY_FG3A_RATE_REC']
    m['COMB_FT_RATE'] = m['HOME_FT_RATE_REC'] + m['AWAY_FT_RATE_REC']
    m['COMB_TOV_RATE'] = m['HOME_TOV_RATE_REC'] + m['AWAY_TOV_RATE_REC']
    m['COMB_OREB_PCT'] = m['HOME_OREB_PCT_REC'] + m['AWAY_OREB_PCT_REC']
    m['MIN_REST'] = np.minimum(m['HOME_DAYS_REST'], m['AWAY_DAYS_REST'])
    m['COMB_GAMES_7D'] = m['HOME_GAMES_7D'] + m['AWAY_GAMES_7D']
    m['PACE_MISMATCH'] = np.abs(m['HOME_PACE_TOT'] - m['AWAY_PACE_TOT'])
    m['HOME_REST_ADV'] = ((m['HOME_IS_B2B'] == 0) & (m['AWAY_IS_B2B'] == 1)).astype(float)
    m['AWAY_REST_ADV'] = ((m['HOME_IS_B2B'] == 1) & (m['AWAY_IS_B2B'] == 0)).astype(float)
    m['TARGET_TOTAL_PTS'] = m['HOME_PTS'] + m['AWAY_PTS']
    return m.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

def audit_totals_compression_and_shootout(hist_path) -> list[str]:
    lines = ["## 1. Totals Compression & SHOOTOUT_WARN Audit (Real Book Lines)\n\n"]
    if not hist_path.exists():
        return lines + ["- *No historical_projections.csv found.*\n\n"]
    h = pd.read_csv(hist_path)
    g = h[(h['ACTUAL_TOTAL'].notna()) & (h['GAME_DATE'].astype(str) >= V25_START_DATE)].copy()
    if g.empty:
        return lines + ["- *No graded v2.5+ games.*\n\n"]

    lines.append("### Model Compression by Book Total Bucket (Since Nov 30)\n\n")
    lines.append("| Book Total Bucket | Games | Mean Book | Mean Model | Mean Actual | Model-Book Bias |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
    for lbl, (lo, hi) in [("< 218.0", (0, 217.99)), ("218.0 – 225.5", (218.0, 225.99)), ("226.0 – 232.5", (226.0, 232.99)), ("233.0+", (233.0, 400.0))]:
        sub = g[g['BOOK_TOTAL'].between(lo, hi)]
        if not sub.empty:
            bias = (sub['PROJ_TOTAL'] - sub['BOOK_TOTAL']).mean()
            lines.append(f"| {lbl} | {len(sub)} | {sub['BOOK_TOTAL'].mean():.1f} | {sub['PROJ_TOTAL'].mean():.1f} | {sub['ACTUAL_TOTAL'].mean():.1f} | {bias:+.1f} |\n")

    lines.append("\n### SHOOTOUT_WARN Counterfactual Check (Since Nov 30)\n\n")
    lines.append("| Segment | Record | Win % | Net Units | Avg Actual - Book |\n| :--- | :---: | :---: | :---: | :---: |\n")
    if 'PACE_CONFIRM' in g.columns:
        for lbl, mask in [
            ("SHOOTOUT_WARN (U233+)", g['PACE_CONFIRM'].astype(str) == 'SHOOTOUT_WARN'),
            ("Non-Warn Totals (4.5+)", (g['PACE_CONFIRM'].astype(str) != 'SHOOTOUT_WARN') & (g['TOTAL_EDGE'].abs() >= 4.5)),
            ("All 233+ Book Totals (Under edge 4.5+)", (g['BOOK_TOTAL'] >= 233.0) & (g['TOTAL_EDGE'] <= -4.5)),
            ("All <218 Book Totals (Over edge 4.5+)", (g['BOOK_TOTAL'] < 218.0) & (g['TOTAL_EDGE'] >= 4.5)),
        ]:
            sub = g[mask].copy()
            if not sub.empty:
                act_diff = (sub['ACTUAL_TOTAL'] - sub['BOOK_TOTAL']).mean()
                valid = sub[sub['TOTAL_EDGE'].abs() >= 4.5]
                if not valid.empty:
                    pick_over = valid['TOTAL_EDGE'] > 0
                    diff = valid['ACTUAL_TOTAL'] - valid['BOOK_TOTAL']
                    w = int(np.where(pick_over, diff > 0, diff < 0).sum())
                    l = int(np.where(pick_over, diff < 0, diff > 0).sum())
                    u = w * 1.0 - l * 1.1
                    pct = (w / (w + l) * 100.0) if (w + l) > 0 else 0.0
                    lines.append(f"| {lbl} | {w}W–{l}L | {pct:.1f}% | {u:+.2f}u | {act_diff:+.1f} |\n")
                else:
                    lines.append(f"| {lbl} | 0W–0L | 0.0% | +0.00u | {act_diff:+.1f} |\n")
    lines.append("\n")
    return lines

def fit_predict_total(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], alphas: np.ndarray, residual: bool = False, recency_wt: float = 1.0) -> np.ndarray:
    if residual:
        y_tr = (tr['TARGET_TOTAL_PTS'] - tr['TOT_EFF_PACE_PROJ']).values
    else:
        y_tr = tr['TARGET_TOTAL_PTS'].values

    w_tr = np.where(tr['SEASON'] == '2026-27', recency_wt, np.where(tr['SEASON'] == '2025-26', 1.0 + 0.35 * (recency_wt - 1.0), 1.0))
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr[feats])
    X_te = scaler.transform(te[feats])
    model = RidgeCV(alphas=alphas).fit(X_tr, y_tr, sample_weight=w_tr)
    preds = model.predict(X_te)
    if residual:
        return te['TOT_EFF_PACE_PROJ'].values + preds
    return preds

def run_totals_bakeoff(raw_df: pd.DataFrame) -> list[str]:
    df_std = build_candidate_features(raw_df, winsorize=False)
    df_win = build_candidate_features(raw_df, winsorize=True)

    base_tot = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]
    enh_tot = base_tot + ['COMB_OREB_PCT', 'HOME_REST_ADV', 'AWAY_REST_ADV']
    resid_feats = [
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]

    a_std = np.logspace(0, 3.5, 35)
    a_low = np.logspace(0, 1.8, 25)
    a_res = np.logspace(0.5, 4, 35)

    experiments = [
        ("v3.5 Raw Ridge (Current)", df_std, base_tot, a_std, False, 1.0),
        ("Low-Alpha Raw Ridge (1..63)", df_win, enh_tot, a_low, False, 1.0),
        ("Raw Ridge + Win + OREB% + Rest", df_win, enh_tot, a_std, False, 1.0),
        ("Raw Ridge + Win + OREB% + 2.5x Wt", df_win, enh_tot, a_std, False, 2.5),
        ("Pure TOT_EFF_PACE_PROJ (0 Ridge)", df_win, [], a_res, True, 1.0),
        ("Residual Ridge (y - TOT_PROJ)", df_win, resid_feats, a_res, True, 1.0),
        ("Residual Ridge + 2.5x Recency Wt", df_win, resid_feats, a_res, True, 2.5),
    ]

    lines = ["## 2. Raw vs. Residual Totals Model Bake-Off\n\n"]
    lines.append("| Experiment | 25-26 RMSE | 26-27 (Wk) RMSE | 26-27 Wk Bias | 26-27 Pred Width (P95-P5) |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: |\n")

    te_act = df_win[df_win['SEASON'] == '2026-27']['TARGET_TOTAL_PTS'].values
    act_width = float(np.percentile(te_act, 95) - np.percentile(te_act, 5)) if len(te_act) >= 20 else np.nan
    lines.append(f"| *Actual 2026-27 Totals* | *—* | *—* | *—* | *{act_width:.1f} pts* |\n")

    for name, dset, feats, alphas, is_res, wt in experiments:
        tr1 = dset[dset['SEASON'] == '2024-25']
        te1 = dset[dset['SEASON'] == '2025-26']
        tr2 = dset[dset['SEASON'].isin(['2024-25', '2025-26'])]
        te2 = dset[dset['SEASON'] == '2026-27'].copy()
        te2['WEEK'] = te2['GAME_DATE'].dt.to_period('W')

        if len(feats) == 0:
            p25 = te1['TOT_EFF_PACE_PROJ'].values
            wk_preds = te2['TOT_EFF_PACE_PROJ'].values
            wk_y = te2['TARGET_TOTAL_PTS'].values
        else:
            p25 = fit_predict_total(tr1, te1, feats, alphas, residual=is_res, recency_wt=1.0)
            wk_preds, wk_y = [], []
            for wk in sorted(te2['WEEK'].unique()):
                cur_te = te2[te2['WEEK'] == wk]
                cur_tr = pd.concat([tr2, te2[te2['WEEK'] < wk]], ignore_index=True)
                wk_preds.extend(fit_predict_total(cur_tr, cur_te, feats, alphas, residual=is_res, recency_wt=wt))
                wk_y.extend(cur_te['TARGET_TOTAL_PTS'].values)
            wk_preds = np.array(wk_preds)
            wk_y = np.array(wk_y)

        rmse_25 = float(np.sqrt(mean_squared_error(te1['TARGET_TOTAL_PTS'].values, p25)))
        rmse_26 = float(np.sqrt(mean_squared_error(wk_y, wk_preds)))
        bias_26 = float(np.mean(wk_y - wk_preds))
        width = float(np.percentile(wk_preds, 95) - np.percentile(wk_preds, 5)) if len(wk_preds) >= 20 else np.nan
        lines.append(f"| {name} | {rmse_25:.3f} | {rmse_26:.3f} | {bias_26:+.2f} | {width:.1f} pts |\n")

    lines.append("\n")
    return lines

def main():
    base_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    out_path = config.REPORTS_DIR / "backtest_report.md"

    lines = ["# 🧪 Totals Compression, SHOOTOUT_WARN & Residual Ridge Audit\n\n"]
    lines.extend(audit_totals_compression_and_shootout(hist_path))
    if base_path.exists():
        raw_df = pd.read_csv(base_path)
        lines.extend(run_totals_bakeoff(raw_df))

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Residual Totals & SHOOTOUT_WARN audit written to {out_path}")

if __name__ == "__main__":
    main()
