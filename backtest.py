import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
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
    m['HOME_REST_ADV'] = ((m['HOME_IS_B2B'] == 0) & (m['AWAY_IS_B2B'] == 1)).astype(float)
    m['AWAY_REST_ADV'] = ((m['HOME_IS_B2B'] == 1) & (m['AWAY_IS_B2B'] == 0)).astype(float)

    m['TARGET_TOTAL_PTS'] = m['HOME_PTS'] + m['AWAY_PTS']
    m['TARGET_SPREAD'] = m['HOME_PTS'] - m['AWAY_PTS']
    return m.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

def summarize_hist_cols(df_sub: pd.DataFrame, res_col: str, units_col: str) -> tuple[str, str, str, str]:
    if df_sub.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w = int((valid[res_col] == 'WIN').sum())
    l = int((valid[res_col] == 'LOSS').sum())
    tot = w + l
    if tot == 0:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    u = float(valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()) if units_col in valid.columns else float(default_u.sum())
    roi = (u / (tot * 1.10)) * 100.0
    return f"{w}W–{l}L", f"{w / tot * 100:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%"

def summarize_cf_spreads(df_sub: pd.DataFrame) -> tuple[str, str, str, str]:
    if df_sub.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    valid = df_sub[(df_sub['SPREAD_EDGE'].abs() >= 2.0) & df_sub['ACTUAL_SPREAD'].notna() & df_sub['BOOK_HOME_SPREAD'].notna()].copy()
    if valid.empty:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    cm = valid['ACTUAL_SPREAD'] - valid['BOOK_HOME_SPREAD']
    ph = valid['SPREAD_EDGE'] >= 2.0
    w = int(np.where(ph, cm > 0, cm < 0).sum())
    l = int(np.where(ph, cm < 0, cm > 0).sum())
    tot = w + l
    if tot == 0:
        return "0W–0L", "0.0%", "+0.00u", "0.0%"
    u = float(w * 1.00 - l * 1.10)
    roi = (u / (tot * 1.10)) * 100.0
    return f"{w}W–{l}L", f"{w / tot * 100:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%"

def run_historical_policy_audit(hist_path) -> list[str]:
    lines = ["## 1. Real Historical Line Audit (Counterfactuals & ML Splits)\n\n"]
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
    g['IS_SU_FLIP_4'] = (
        (g['ABS_SP_EDGE'] >= 2.0) &
        (g['BOOK_LINE_MAG'] >= 4.0) &
        (g['SIDE_ROLE'] == 'DOG')
    )

    lines.append("### Same-SU Winner vs. SU-Flip by Book Line Magnitude\n\n")
    lines.append("| Book Spread | Same-SU Winner ATS | SU-Flip ATS |\n| :--- | :---: | :---: |\n")
    for lbl, (lo, hi) in [("Small (0.5–3.5)", (0.5, 3.9)), ("Medium (4.0–7.5)", (4.0, 7.9)), ("Large (8.0+)", (8.0, 99.0))]:
        f_s = " • ".join(summarize_cf_spreads(g[(g['SIDE_ROLE'] == 'FAV') & (g['BOOK_LINE_MAG'].between(lo, hi))]))
        d_s = " • ".join(summarize_cf_spreads(g[(g['SIDE_ROLE'] == 'DOG') & (g['BOOK_LINE_MAG'].between(lo, hi))]))
        lines.append(f"| {lbl} | {f_s} | {d_s} |\n")

    lines.append("\n### ML Value Picks Breakdown (Fav vs. Dog & EV Bucket)\n\n")
    lines.append("| ML Segment | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    ml_g = g[g['ML_VALUE_RESULT'].isin(['WIN', 'LOSS'])].copy()
    ml_g['ML_IS_DOG'] = ml_g['ML_VALUE_PICK'].astype(str).str.contains(r'\+')
    for lbl, sub in [
        ("ML Favorite Picks (-Odds)", ml_g[~ml_g['ML_IS_DOG']]),
        ("ML Underdog Picks (+Odds)", ml_g[ml_g['ML_IS_DOG']]),
        ("ML Edge 2.5% – 3.9%", ml_g[ml_g['ML_EDGE'].between(2.5, 3.999)]),
        ("ML Edge 4.0%+", ml_g[ml_g['ML_EDGE'] >= 4.0]),
        ("All ML Value Picks", ml_g),
    ]:
        rec, pct, u, roi = summarize_hist_cols(sub, 'ML_VALUE_RESULT', 'ML_UNITS')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} |\n")

    v25 = g[g['GAME_DATE'].astype(str) >= V25_START_DATE]
    lines.append("\n### Policy Counterfactuals (All-History Real Lines)\n\n")
    lines.append("| Policy | Record | Win % | Net Units | ROI |\n| :--- | :---: | :---: | :---: | :---: |\n")
    for p_name, stats in [
        ("v3.5 Spreads (All 2.0+)", summarize_cf_spreads(g[g['ABS_SP_EDGE'] >= 2.0])),
        ("v4.0 Clean Spreads (Same-SU OR <4.0 Line)", summarize_cf_spreads(g[(g['ABS_SP_EDGE'] >= 2.0) & (~g['IS_SU_FLIP_4'])])),
        ("Filtered Watchlist (SU-Flip on 4.0+ Line)", summarize_cf_spreads(g[(g['ABS_SP_EDGE'] >= 2.0) & (g['IS_SU_FLIP_4'])])),
        ("v3.5 Totals (2.5+, Nov 30+)", summarize_hist_cols(v25[v25['ABS_TOT_EDGE'] >= 2.5], 'OU_RESULT', 'OU_UNITS')),
        ("v4.0 Strict Totals (4.5+, Nov 30+)", summarize_hist_cols(v25[v25['ABS_TOT_EDGE'] >= 4.5], 'OU_RESULT', 'OU_UNITS')),
    ]:
        lines.append(f"| {p_name} | {stats[0]} | {stats[1]} | {stats[2]} | {stats[3]} |\n")
    lines.append("\n")
    return lines

def eval_walkforward(df_m: pd.DataFrame, spread_feats: list[str], total_feats: list[str], alphas_sp: np.ndarray, alphas_tot: np.ndarray) -> dict:
    tr1 = df_m[df_m['SEASON'].isin(['2024-25'])]
    te1 = df_m[df_m['SEASON'].isin(['2025-26'])]
    tr2 = df_m[df_m['SEASON'].isin(['2024-25', '2025-26'])]
    te2 = df_m[df_m['SEASON'].isin(['2026-27'])]
    te2_mid = te2[te2['GAME_DATE'] >= '2026-11-15']

    m_sp1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr1[spread_feats], tr1['TARGET_SPREAD'])
    p_sp1 = m_sp1.predict(te1[spread_feats])
    m_tot1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr1[total_feats], tr1['TARGET_TOTAL_PTS'])
    p_tot1 = m_tot1.predict(te1[total_feats])

    m_sp2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)).fit(tr2[spread_feats], tr2['TARGET_SPREAD'])
    p_sp2 = m_sp2.predict(te2[spread_feats])
    m_tot2 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot)).fit(tr2[total_feats], tr2['TARGET_TOTAL_PTS'])
    p_tot2 = m_tot2.predict(te2[total_feats])
    p_tot2_mid = m_tot2.predict(te2_mid[total_feats]) if not te2_mid.empty else np.array([])

    return {
        'sp_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_SPREAD'], p_sp1))),
        'sp_rmse_26': float(np.sqrt(mean_squared_error(te2['TARGET_SPREAD'], p_sp2))),
        'tot_rmse_25': float(np.sqrt(mean_squared_error(te1['TARGET_TOTAL_PTS'], p_tot1))),
        'tot_rmse_26': float(np.sqrt(mean_squared_error(te2['TARGET_TOTAL_PTS'], p_tot2))),
        'tot_rmse_26_mid': float(np.sqrt(mean_squared_error(te2_mid['TARGET_TOTAL_PTS'], p_tot2_mid))) if not te2_mid.empty else np.nan,
        'tot_bias_26': float(np.mean(te2['TARGET_TOTAL_PTS'] - p_tot2)),
        'alpha_tot_26': float(m_tot2.named_steps['ridgecv'].alpha_),
    }

def main():
    base_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    out_path = config.REPORTS_DIR / "backtest_report.md"

    lines = ["# 🧪 Phase 2 Walk-Forward Backtest & 1-by-1 Ablation\n\n"]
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

    alphas_sp = np.logspace(0, 4, 40)
    alphas_tot = np.logspace(0, 3.5, 35)

    experiments = [
        ("v3.5 Baseline", df_std, base_sp, base_tot),
        ("+ Winsorized Outliers", df_win, base_sp, base_tot),
        ("+ Win + COMB_OREB_PCT", df_win, base_sp, base_tot + ['COMB_OREB_PCT']),
        ("+ Win + COMB_OPP_EFG_ALLOWED", df_win, base_sp, base_tot + ['COMB_OPP_EFG_ALLOWED']),
        ("+ Win + REST_ADV (Totals)", df_win, base_sp, base_tot + ['HOME_REST_ADV', 'AWAY_REST_ADV']),
        ("+ Win + All 3 Totals FF/Rest", df_win, base_sp, base_tot + ['COMB_OREB_PCT', 'COMB_OPP_EFG_ALLOWED', 'HOME_REST_ADV', 'AWAY_REST_ADV']),
    ]

    lines.append("## 2. 1-by-1 Totals & Winsorization Ablation Bake-Off\n\n")
    lines.append("| Experiment | 25-26 SP RMSE | 26-27 SP RMSE | 25-26 TOT RMSE | 26-27 TOT (All) | 26-27 TOT (Nov 15+) | 26-27 Bias | TOT Alpha |\n")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

    for name, dset, sp_f, tot_f in experiments:
        res = eval_walkforward(dset, sp_f, tot_f, alphas_sp, alphas_tot)
        lines.append(
            f"| {name} | {res['sp_rmse_25']:.3f} | {res['sp_rmse_26']:.3f} | "
            f"{res['tot_rmse_25']:.3f} | {res['tot_rmse_26']:.3f} | {res['tot_rmse_26_mid']:.3f} | {res['tot_bias_26']:+.2f} | {res['alpha_tot_26']:.1f} |\n"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Walk-forward 1-by-1 backtest report generated at {out_path}")

if __name__ == "__main__":
    main()
