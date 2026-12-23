import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LinearRegression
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

    # Merge opponent box stats for Defensive Four Factors & rebounding rates
    opp_box = df[['GAME_ID', 'TEAM_ID', 'eFG_pct', 'TOV_RATE', 'FT_RATE', 'OREB', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_FF', 'eFG_pct': 'OPP_EFG_ALLOWED', 'TOV_RATE': 'OPP_TOV_FORCED',
        'FT_RATE': 'OPP_FTR_ALLOWED', 'OREB': 'OPP_OREB', 'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_box, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_FF']].drop(columns=['OPP_ID_FF']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)
    df['OPP_OREB_PCT'] = df['OPP_OREB'] / (df['OPP_OREB'] + df['DREB']).replace(0, np.nan)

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
    df['ADJ_NET'] = df['ADJ_ORtg'] - df['ADJ_DRtg']

    df = df.sort_values(['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_REC'), ('ADJ_DRtg', 'ADJ_DRtg_REC'), ('eFG_pct', 'eFG_pct_REC'), ('PACE_CLEAN', 'PACE_REC')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    for col, out in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out] = 0.50 * r_10 + 0.50 * r_5

    ff_cols = ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT', 'OPP_EFG_ALLOWED', 'OPP_TOV_FORCED', 'OPP_FTR_ALLOWED', 'OPP_OREB_PCT']
    for col in ff_cols:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    # Leakage-free Home/Away shrunk venue splits
    df['ADJ_NET_REC'] = df['ADJ_ORtg_REC'] - df['ADJ_DRtg_REC']
    df['H_NET_RAW'] = np.where(df['HOME_GAME'] == 1, df['ADJ_NET'], np.nan)
    df['A_NET_RAW'] = np.where(df['HOME_GAME'] == 0, df['ADJ_NET'], np.nan)
    h_sum = df.groupby(['SEASON', 'TEAM_ID'])['H_NET_RAW'].transform(lambda x: x.fillna(0.0).cumsum().shift(1)).fillna(0.0)
    h_cnt = df.groupby(['SEASON', 'TEAM_ID'])['H_NET_RAW'].transform(lambda x: x.notna().astype(float).cumsum().shift(1)).fillna(0.0)
    a_sum = df.groupby(['SEASON', 'TEAM_ID'])['A_NET_RAW'].transform(lambda x: x.fillna(0.0).cumsum().shift(1)).fillna(0.0)
    a_cnt = df.groupby(['SEASON', 'TEAM_ID'])['A_NET_RAW'].transform(lambda x: x.notna().astype(float).cumsum().shift(1)).fillna(0.0)
    df['VENUE_HOME_NET'] = (h_sum + 8.0 * df['ADJ_NET_REC']) / (h_cnt + 8.0)
    df['VENUE_AWAY_NET'] = (a_sum + 8.0 * df['ADJ_NET_REC']) / (a_cnt + 8.0)

    req = ['ADJ_ORtg_REC', 'ADJ_DRtg_REC', 'eFG_pct_REC', 'PACE_REC', 'ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT'] + [f'{c}_REC' for c in ff_cols]
    df = df.dropna(subset=req).reset_index(drop=True)

    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()
    keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_df = home_df.rename(columns={c: f"HOME_{c}" for c in home_df.columns if c not in keys})
    away_df = away_df.rename(columns={c: f"AWAY_{c}" for c in away_df.columns if c not in keys})
    m = pd.merge(home_df, away_df, on=keys)

    m['NET_ADJ_EDGE'] = (m['HOME_ADJ_ORtg_REC'] - m['HOME_ADJ_DRtg_REC']) - (m['AWAY_ADJ_ORtg_REC'] - m['AWAY_ADJ_DRtg_REC'])
    m['EFG_DIFF'] = m['HOME_eFG_pct_REC'] - m['AWAY_eFG_pct_REC']
    m['REST_DIFF'] = m['HOME_DAYS_REST'] - m['AWAY_DAYS_REST']
    m['B2B_DIFF'] = m['HOME_IS_B2B'] - m['AWAY_IS_B2B']
    m['FATIGUE_DIFF'] = m['HOME_GAMES_7D'] - m['AWAY_GAMES_7D']

    exp_sp = (m['HOME_PACE_REC'] * m['AWAY_PACE_REC']) / m['LEAGUE_PACE']
    h_eff_sp = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_REC'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_REC'] - m['LEAGUE_EFF'])
    a_eff_sp = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_REC'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_REC'] - m['LEAGUE_EFF'])
    m['SPREAD_INTERACTION_RAW'] = (exp_sp / 100.0) * (h_eff_sp - a_eff_sp)

    # Candidate Phase 2 features
    m['VENUE_NET_DIFF'] = m['HOME_VENUE_HOME_NET'] - m['AWAY_VENUE_AWAY_NET']
    m['OPP_EFG_DIFF'] = m['HOME_OPP_EFG_ALLOWED_REC'] - m['AWAY_OPP_EFG_ALLOWED_REC']
    m['TOV_EDGE_DIFF'] = (m['AWAY_TOV_RATE_REC'] - m['HOME_TOV_RATE_REC']) + (m['HOME_OPP_TOV_FORCED_REC'] - m['AWAY_OPP_TOV_FORCED_REC'])
    m['OREB_EDGE_DIFF'] = (m['HOME_OREB_PCT_REC'] - m['AWAY_OPP_OREB_PCT_REC']) - (m['AWAY_OREB_PCT_REC'] - m['HOME_OPP_OREB_PCT_REC'])
    m['HOME_REST_ADV'] = ((m['HOME_IS_B2B'] == 0) & (m['AWAY_IS_B2B'] == 1)).astype(float)
    m['AWAY_REST_ADV'] = ((m['HOME_IS_B2B'] == 1) & (m['AWAY_IS_B2B'] == 0)).astype(float)

    m['EXP_PACE_TOT'] = (m['HOME_PACE_TOT'] * m['AWAY_PACE_TOT']) / m['LEAGUE_PACE']
    h_eff_tot = m['LEAGUE_EFF'] + (m['HOME_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['AWAY_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    a_eff_tot = m['LEAGUE_EFF'] + (m['AWAY_ADJ_ORtg_TOT'] - m['LEAGUE_EFF']) + (m['HOME_ADJ_DRtg_TOT'] - m['LEAGUE_EFF'])
    m['TOT_EFF_PACE_PROJ'] = (m['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)
    m['COMB_FG3A_RATE'] = m['HOME_FG3A_RATE_REC'] + m['AWAY_FG3A_RATE_REC']
    m['COMB_FT_RATE'] = m['HOME_FT_RATE_REC'] + m['AWAY_FT_RATE_REC']
    m['COMB_TOV_RATE'] = m['HOME_TOV_RATE_REC'] + m['AWAY_TOV_RATE_REC']
    m['MIN_REST'] = np.minimum(m['HOME_DAYS_REST'], m['AWAY_DAYS_REST'])
    m['COMB_GAMES_7D'] = m['HOME_GAMES_7D'] + m['AWAY_GAMES_7D']
    m['PACE_MISMATCH'] = np.abs(m['HOME_PACE_TOT'] - m['AWAY_PACE_TOT'])
    m['COMB_OREB_PCT'] = m['HOME_OREB_PCT_REC'] + m['AWAY_OREB_PCT_REC']
    m['COMB_OPP_EFG_ALLOWED'] = m['HOME_OPP_EFG_ALLOWED_REC'] + m['AWAY_OPP_EFG_ALLOWED_REC']

    m['TARGET_TOTAL_PTS'] = m['HOME_PTS'] + m['AWAY_PTS']
    m['TARGET_SPREAD'] = m['HOME_PTS'] - m['AWAY_PTS']
    return m.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

def summarize_hist(df_sub: pd.DataFrame, res_col: str, units_col: str) -> str:
    if df_sub.empty:
        return "0W–0L | 0.0% | +0.00u | 0.0%"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w = int((valid[res_col] == 'WIN').sum())
    l = int((valid[res_col] == 'LOSS').sum())
    tot = w + l
    if tot == 0:
        return "0W–0L | 0.0% | +0.00u | 0.0%"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    u = float(valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()) if units_col in valid.columns else float(default_u.sum())
    roi = (u / (tot * 1.10)) * 100.0
    return f"{w}W–{l}L | {w/tot*100:.1f}% | {'+' if u>=0 else ''}{u:.2f}u | {'+' if roi>=0 else ''}{roi:.1f}%"

def run_historical_policy_audit(hist_path) -> list[str]:
    lines = ["## 1. Real Historical Line Audit (Fav/Dog & Policy Simulations)\n\n"]
    if not hist_path.exists():
        return lines + ["- *No historical_projections.csv found.*\n\n"]
    h = pd.read_csv(hist_path)
    g = h[h['ACTUAL_TOTAL'].notna()].copy()
    if g.empty:
        return lines + ["- *No graded games yet.*\n\n"]

    g['ABS_SP_EDGE'] = g['SPREAD_EDGE'].abs()
    g['ABS_TOT_EDGE'] = g['TOTAL_EDGE'].abs()
    g['BOOK_LINE_MAG'] = g['BOOK_HOME_SPREAD'].abs()
    g['SIDE_ROLE'] = np.where(
        ((g['PROJ_SPREAD'] > 0) & (g['BOOK_HOME_SPREAD'] > 0)) | ((g['PROJ_SPREAD'] < 0) & (g['BOOK_HOME_SPREAD'] < 0)),
        'FAV',
        np.where(((g['PROJ_SPREAD'] > 0) & (g['BOOK_HOME_SPREAD'] < 0)) | ((g['PROJ_SPREAD'] < 0) & (g['BOOK_HOME_SPREAD'] > 0)), 'DOG', 'PK')
    )

    lines.append("### Favorites vs. Underdogs ATS by Edge Bucket\n\n")
    lines.append("| Segment | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    for role in ['FAV', 'DOG']:
        for lbl, (lo, hi) in [("2.0–3.9", (2.0, 3.999)), ("4.0–5.9", (4.0, 5.999)), ("6.0–7.9", (6.0, 7.999)), ("8.0+", (8.0, 999.0)), ("All 2.0+", (2.0, 999.0))]:
            sub = g[(g['SIDE_ROLE'] == role) & (g['ABS_SP_EDGE'].between(lo, hi))]
            stats = summarize_hist(sub, 'ATS_RESULT', 'ATS_UNITS').split(' | ')
            lines.append(f"| {role} ({lbl}) | {stats[0]} | {stats[1]} | {stats[2]} | {stats[3]} |\n")

    lines.append("\n### Favorites vs. Underdogs by Book Line Magnitude\n\n")
    lines.append("| Book Spread | Fav ATS | Dog ATS |\n| :--- | :---: | :---: |\n")
    for lbl, (lo, hi) in [("Small (0.5–3.5)", (0.5, 3.9)), ("Medium (4.0–7.5)", (4.0, 7.9)), ("Large (8.0+)", (8.0, 99.0))]:
        f_s = summarize_hist(g[(g['SIDE_ROLE'] == 'FAV') & (g['BOOK_LINE_MAG'].between(lo, hi)) & (g['ABS_SP_EDGE'] >= 2.0)], 'ATS_RESULT', 'ATS_UNITS')
        d_s = summarize_hist(g[(g['SIDE_ROLE'] == 'DOG') & (g['BOOK_LINE_MAG'].between(lo, hi)) & (g['ABS_SP_EDGE'] >= 2.0)], 'ATS_RESULT', 'ATS_UNITS')
        lines.append(f"| {lbl} | {f_s} | {d_s} |\n")

    v25 = g[g['GAME_DATE'].astype(str) >= V25_START_DATE]
    lines.append("\n### Totals Over vs. Under (Since Nov 30)\n\n")
    lines.append("| Segment | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    for d_lbl, cond in [("OVER 2.5–4.4", (v25['TOTAL_EDGE'].between(2.5, 4.499))),
                        ("OVER 4.5+", (v25['TOTAL_EDGE'] >= 4.5)),
                        ("UNDER 2.5–4.4", (v25['TOTAL_EDGE'].between(-4.499, -2.5))),
                        ("UNDER 4.5+", (v25['TOTAL_EDGE'] <= -4.5))]:
        stats = summarize_hist(v25[cond], 'OU_RESULT', 'OU_UNITS').split(' | ')
        lines.append(f"| {d_lbl} | {stats[0]} | {stats[1]} | {stats[2]} | {stats[3]} |\n")

    lines.append("\n### Policy Counterfactuals (Real Historical Lines)\n\n")
    lines.append("| Policy | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    policies = [
        ("Current Spreads (All 2.0+)", g[g['ABS_SP_EDGE'] >= 2.0], 'ATS_RESULT', 'ATS_UNITS'),
        ("Asymmetric Spreads (Fav 2.0+ or Dog 6.0+)", g[((g['SIDE_ROLE'] != 'DOG') & (g['ABS_SP_EDGE'] >= 2.0)) | ((g['SIDE_ROLE'] == 'DOG') & (g['ABS_SP_EDGE'] >= 6.0))], 'ATS_RESULT', 'ATS_UNITS'),
        ("Favorites Only (Fav 2.0+)", g[(g['SIDE_ROLE'] == 'FAV') & (g['ABS_SP_EDGE'] >= 2.0)], 'ATS_RESULT', 'ATS_UNITS'),
        ("Current Totals (All 2.5+, Nov 30+)", v25[v25['ABS_TOT_EDGE'] >= 2.5], 'OU_RESULT', 'OU_UNITS'),
        ("Strict Totals (4.5+, Nov 30+)", v25[v25['ABS_TOT_EDGE'] >= 4.5], 'OU_RESULT', 'OU_UNITS'),
    ]
    for p_name, sub, r_col, u_col in policies:
        stats = summarize_hist(sub, r_col, u_col).split(' | ')
        lines.append(f"| {p_name} | {stats[0]} | {stats[1]} | {stats[2]} | {stats[3]} |\n")
    lines.append("\n")
    return lines

def eval_walkforward(df_m: pd.DataFrame, spread_feats: list[str], total_feats: list[str], alphas_sp: np.ndarray, alphas_tot: np.ndarray) -> dict:
    tr1 = df_m[df_m['SEASON'].isin(['2024-25'])]
    te1 = df_m[df_m['SEASON'].isin(['2025-26'])]
    tr2 = df_m[df_m['SEASON'].isin(['2024-25', '2025-26'])]
    te2 = df_m[df_m['SEASON'].isin(['2026-27'])]

    m_sp1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr1[spread_feats], tr1['TARGET_SPREAD'])
    p_sp1 = m_sp1.predict(te1[spread_feats])
    m_tot1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr1[total_feats], tr1['TARGET_TOTAL_PTS'])
    p_tot1 = m_tot1.predict(te1[total_feats])

    m_sp2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr2[spread_feats], tr2['TARGET_SPREAD'])
    p_sp2 = m_sp2.predict(te2[spread_feats])
    m_tot2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr2[total_feats], tr2['TARGET_TOTAL_PTS'])
    p_tot2 = m_tot2.predict(te2[total_feats])

    slope_reg = LinearRegression().fit(p_sp1.reshape(-1, 1), te1['TARGET_SPREAD'])
    p_sp2_deshrunk = slope_reg.predict(p_sp2.reshape(-1, 1))

    return {
        'sp_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_SPREAD'], p_sp1))),
        'sp_rmse_26': float(np.sqrt(mean_squared_error(te2['TARGET_SPREAD'], p_sp2))),
        'sp_rmse_26_deshrunk': float(np.sqrt(mean_squared_error(te2['TARGET_SPREAD'], p_sp2_deshrunk))),
        'tot_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_TOTAL_PTS'], p_tot1))),
        'tot_rmse_26': float(np.sqrt(mean_squared_error(te2['TARGET_TOTAL_PTS'], p_tot2))),
        'oof_slope_25': float(slope_reg.coef_[0]),
        'oof_intercept_25': float(slope_reg.intercept_),
        'alpha_sp_25': float(m_sp1.named_steps['ridgecv'].alpha_),
        'p_sp1': p_sp1,
        'y_sp1': te1['TARGET_SPREAD'].values
    }

def main():
    base_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    out_path = config.REPORTS_DIR / "backtest_report.md"

    lines = ["# 🧪 Phase 2 Walk-Forward Backtest & Shrinkage Audit\n\n"]
    lines.extend(run_historical_policy_audit(hist_path))

    if not base_path.exists():
        with open(out_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return

    raw_df = pd.read_csv(base_path)
    df_std = build_candidate_features(raw_df, winsorize=False)
    df_win = build_candidate_features(raw_df, winsorize=True)

    base_sp = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF', 'SPREAD_INTERACTION_RAW'
    ]
    base_tot = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST', 'COMB_GAMES_7D', 'PACE_MISMATCH'
    ]
    p2_sp = base_sp + ['VENUE_NET_DIFF', 'OPP_EFG_DIFF', 'TOV_EDGE_DIFF', 'OREB_EDGE_DIFF', 'HOME_REST_ADV', 'AWAY_REST_ADV']
    p2_tot = base_tot + ['COMB_OREB_PCT', 'COMB_OPP_EFG_ALLOWED', 'HOME_REST_ADV', 'AWAY_REST_ADV']

    alphas_sp = np.logspace(0, 4, 40)
    alphas_tot = np.logspace(0, 3.5, 35)
    alphas_sp_low = np.logspace(-1, 3, 40)

    experiments = [
        ("v3.5 Baseline", df_std, base_sp, base_tot, alphas_sp, alphas_tot),
        ("+ Winsorized Outliers", df_win, base_sp, base_tot, alphas_sp, alphas_tot),
        ("+ Def Four Factors & Splits", df_std, p2_sp, p2_tot, alphas_sp, alphas_tot),
        ("+ Winsorized + Four Factors + Splits", df_win, p2_sp, p2_tot, alphas_sp, alphas_tot),
        ("+ Lower Alpha Grid + Phase 2", df_win, p2_sp, p2_tot, alphas_sp_low, alphas_tot),
    ]

    lines.append("## 2. Out-of-Sample Walk-Forward Model Bake-Off\n\n")
    lines.append("| Experiment | 2025-26 Spread RMSE | 2026-27 Spread RMSE | 2026-27 De-Shrunk | 2025-26 Total RMSE | 2026-27 Total RMSE | OOF Slope |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")

    baseline_res = None
    for name, dset, sp_f, tot_f, a_sp, a_tot in experiments:
        res = eval_walkforward(dset, sp_f, tot_f, a_sp, a_tot)
        if baseline_res is None:
            baseline_res = res
        lines.append(
            f"| {name} | {res['sp_rmse_25']:.3f} | {res['sp_rmse_26']:.3f} | {res['sp_rmse_26_deshrunk']:.3f} | "
            f"{res['tot_rmse_25']:.3f} | {res['tot_rmse_26']:.3f} | {res['oof_slope_25']:.3f} |\n"
        )

    lines.append("\n### 3. Ridge Spread Magnitude Calibration Check (2025-26 OOF)\n\n")
    lines.append(f"*Baseline Learned Spread Alpha: `{baseline_res['alpha_sp_25']:.1f}` | OOF Regression: `Actual = {baseline_res['oof_intercept_25']:+.2f} + {baseline_res['oof_slope_25']:.3f} * ML_SPREAD`*\n\n")
    lines.append("| |ML_SPREAD| Bucket | Count | Mean |Pred| | Mean |Actual| (Signed Align) |\n| :--- | :---: | :---: | :---: |\n")
    p_abs = np.abs(baseline_res['p_sp1'])
    y_aligned = baseline_res['y_sp1'] * np.sign(baseline_res['p_sp1'])
    for lbl, (lo, hi) in [("0 – 3 pts", (0.0, 3.0)), ("3 – 6 pts", (3.0, 6.0)), ("6 – 9 pts", (6.0, 9.0)), ("9+ pts", (9.0, 99.0))]:
        mask = (p_abs >= lo) & (p_abs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            lines.append(f"| {lbl} | {cnt} | {p_abs[mask].mean():.2f} | {y_aligned[mask].mean():.2f} |\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Walk-forward backtest report generated at {out_path}")

if __name__ == "__main__":
    main()
