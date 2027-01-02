import pandas as pd
import numpy as np
import config

PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

PRIOR_Q1_PTS = 28.5
PRIOR_H1_PTS = 56.5
PRIOR_Q1_SHARE = 0.256
PRIOR_H1_SHARE = 0.506
PERIOD_SHRINK_K = 8.0

TEAM_ABBR_MAP = {
    'GS': 'GSW', 'GSW': 'GSW',
    'NY': 'NYK', 'NYK': 'NYK',
    'NO': 'NOP', 'NOP': 'NOP',
    'SA': 'SAS', 'SAS': 'SAS',
    'WSH': 'WAS', 'WAS': 'WAS',
    'UTAH': 'UTA', 'UTA': 'UTA',
    'PHO': 'PHX', 'PHX': 'PHX',
    'BK': 'BKN', 'BKN': 'BKN',
    'CHO': 'CHA', 'CHA': 'CHA'
}


def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)


def clean_game_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def compute_games_7d(dates_series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates_series).values.astype('datetime64[D]')
    counts = np.zeros(len(dates), dtype=float)
    for i in range(len(dates)):
        diff = (dates[i] - dates[:i]).astype(int)
        counts[i] = np.sum((diff >= 1) & (diff <= 7))
    return pd.Series(counts, index=dates_series.index)


def add_within_season_league_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly pre-date, game-weighted within-season LEAGUE_EFF and LEAGUE_PACE."""
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(
            ortg_sum=('ORtg', 'sum'),
            ortg_cnt=('ORtg', 'count'),
            pace_sum=('PACE', 'sum'),
            pace_cnt=('PACE', 'count'),
        )
        .sort_values(['SEASON', 'GAME_DATE'])
        .reset_index(drop=True)
    )
    daily['cum_ortg_sum'] = daily.groupby('SEASON')['ortg_sum'].cumsum()
    daily['cum_ortg_cnt'] = daily.groupby('SEASON')['ortg_cnt'].cumsum()
    daily['cum_pace_sum'] = daily.groupby('SEASON')['pace_sum'].cumsum()
    daily['cum_pace_cnt'] = daily.groupby('SEASON')['pace_cnt'].cumsum()

    daily['prev_ortg_sum'] = daily.groupby('SEASON')['cum_ortg_sum'].shift(1).fillna(0.0)
    daily['prev_ortg_cnt'] = daily.groupby('SEASON')['cum_ortg_cnt'].shift(1).fillna(0.0)
    daily['prev_pace_sum'] = daily.groupby('SEASON')['cum_pace_sum'].shift(1).fillna(0.0)
    daily['prev_pace_cnt'] = daily.groupby('SEASON')['cum_pace_cnt'].shift(1).fillna(0.0)

    daily['LEAGUE_EFF'] = (PRIOR_WEIGHT * PRIOR_EFF + daily['prev_ortg_sum']) / (PRIOR_WEIGHT + daily['prev_ortg_cnt'])
    daily['LEAGUE_PACE'] = (PRIOR_WEIGHT * PRIOR_PACE + daily['prev_pace_sum']) / (PRIOR_WEIGHT + daily['prev_pace_cnt'])

    return pd.merge(
        df,
        daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']],
        on=['SEASON', 'GAME_DATE'],
        how='left'
    )


def add_period_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges multi-season Q1/1H/OT scores by GAME_ID first, then falls back to
    (GAME_DATE +/- 1d, TEAM_ABBREVIATION, PTS, OPP_PTS) so legacy IDs match 100%.
    """
    period_path = config.PROCESSED_DATA_DIR / "period_scores.csv"
    df['GAME_ID'] = clean_game_id_series(df['GAME_ID'])
    df['GAME_DATE_STR'] = pd.to_datetime(df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    df['TEAM_NORM'] = df['TEAM_ABBREVIATION'].map(normalize_team)
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df['TEAM_Q1'] = np.nan
    df['OPP_Q1'] = np.nan
    df['TEAM_1H'] = np.nan
    df['OPP_1H'] = np.nan
    df['IS_OT'] = 0

    if period_path.exists():
        per_df = pd.read_csv(period_path)
        per_df['GAME_ID'] = clean_game_id_series(per_df['GAME_ID'])
        per_df['GAME_DATE_DT'] = pd.to_datetime(per_df['GAME_DATE'])
        per_df['HOME_NORM'] = per_df['HOME_TEAM'].map(normalize_team)
        per_df['AWAY_NORM'] = per_df['AWAY_TEAM'].map(normalize_team)
        if 'IS_OT' not in per_df.columns:
            per_df['IS_OT'] = 0
        per_df['IS_OT'] = pd.to_numeric(per_df['IS_OT'], errors='coerce').fillna(0).astype(int)

        # 1. Direct GAME_ID merge
        by_id = per_df[['GAME_ID', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H', 'IS_OT']].drop_duplicates(subset=['GAME_ID'])
        m1 = pd.merge(df[['GAME_ID', 'HOME_GAME']], by_id, on='GAME_ID', how='left')
        is_home = m1['HOME_GAME'] == 1
        tq1 = np.where(is_home, m1['HOME_Q1'], m1['AWAY_Q1']).astype(float)
        oq1 = np.where(is_home, m1['AWAY_Q1'], m1['HOME_Q1']).astype(float)
        t1h = np.where(is_home, m1['HOME_1H'], m1['AWAY_1H']).astype(float)
        o1h = np.where(is_home, m1['AWAY_1H'], m1['HOME_1H']).astype(float)
        iot = m1['IS_OT'].fillna(0).astype(int).values

        # 2. Score-verified team-date lookup across 0, -1, +1 day offsets for UTC/ET drift
        home_side = per_df[['GAME_DATE_DT', 'HOME_NORM', 'HOME_PTS', 'AWAY_PTS', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H', 'IS_OT']].rename(columns={
            'HOME_NORM': 'TEAM_NORM', 'HOME_PTS': 'P_PTS', 'AWAY_PTS': 'P_OPPS',
            'HOME_Q1': 'FB_TQ1', 'AWAY_Q1': 'FB_OQ1', 'HOME_1H': 'FB_T1H', 'AWAY_1H': 'FB_O1H', 'IS_OT': 'FB_OT'
        })
        away_side = per_df[['GAME_DATE_DT', 'AWAY_NORM', 'AWAY_PTS', 'HOME_PTS', 'AWAY_Q1', 'HOME_Q1', 'AWAY_1H', 'HOME_1H', 'IS_OT']].rename(columns={
            'AWAY_NORM': 'TEAM_NORM', 'AWAY_PTS': 'P_PTS', 'HOME_PTS': 'P_OPPS',
            'AWAY_Q1': 'FB_TQ1', 'HOME_Q1': 'FB_OQ1', 'AWAY_1H': 'FB_T1H', 'HOME_1H': 'FB_O1H', 'IS_OT': 'FB_OT'
        })
        per_team = pd.concat([home_side, away_side], ignore_index=True)
        per_team['P_PTS_INT'] = pd.to_numeric(per_team['P_PTS'], errors='coerce').round().astype('Int64')
        per_team['P_OPPS_INT'] = pd.to_numeric(per_team['P_OPPS'], errors='coerce').round().astype('Int64')

        df_pts_int = pd.to_numeric(df['PTS'], errors='coerce').round().astype('Int64')
        df_opps_int = pd.to_numeric(df['OPP_PTS'], errors='coerce').round().astype('Int64')

        for day_shift in (0, -1, 1):
            missing_mask = np.isnan(tq1)
            if not missing_mask.any():
                break
            shifted = per_team.copy()
            shifted['MATCH_DATE_STR'] = (shifted['GAME_DATE_DT'] + pd.Timedelta(days=day_shift)).dt.strftime('%Y-%m-%d')
            shifted = shifted.drop_duplicates(subset=['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT'])

            probe_df = pd.DataFrame({
                'MATCH_DATE_STR': df['GAME_DATE_STR'],
                'TEAM_NORM': df['TEAM_NORM'],
                'P_PTS_INT': df_pts_int,
                'P_OPPS_INT': df_opps_int,
            })
            m_sh = pd.merge(
                probe_df,
                shifted[['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT', 'FB_TQ1', 'FB_OQ1', 'FB_T1H', 'FB_O1H', 'FB_OT']],
                on=['MATCH_DATE_STR', 'TEAM_NORM', 'P_PTS_INT', 'P_OPPS_INT'],
                how='left'
            )
            fill_mask = missing_mask & m_sh['FB_TQ1'].notna().values
            tq1[fill_mask] = m_sh['FB_TQ1'].values[fill_mask]
            oq1[fill_mask] = m_sh['FB_OQ1'].values[fill_mask]
            t1h[fill_mask] = m_sh['FB_T1H'].values[fill_mask]
            o1h[fill_mask] = m_sh['FB_O1H'].values[fill_mask]
            iot[fill_mask] = m_sh['FB_OT'].fillna(0).astype(int).values[fill_mask]

        df['TEAM_Q1'] = tq1
        df['OPP_Q1'] = oq1
        df['TEAM_1H'] = t1h
        df['OPP_1H'] = o1h
        df['IS_OT'] = iot

        matched_games = int(df.loc[df['TEAM_Q1'].notna(), 'GAME_ID'].nunique())
        print(f"Period merge (ID + Score/Date +/-1d): {matched_games}/{df['GAME_ID'].nunique()} games matched.")

    df = df.drop(columns=['GAME_DATE_STR', 'TEAM_NORM'])

    comb_pts = (df['PTS'] + df['OPP_PTS']).replace(0, np.nan)
    df['Q1_SHARE_RAW'] = ((df['TEAM_Q1'] + df['OPP_Q1']) / comb_pts).clip(0.18, 0.34)
    df['H1_SHARE_RAW'] = ((df['TEAM_1H'] + df['OPP_1H']) / comb_pts).clip(0.40, 0.62)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    specs = [
        ('TEAM_Q1', 'Q1_FOR_REC', PRIOR_Q1_PTS),
        ('OPP_Q1', 'Q1_ALW_REC', PRIOR_Q1_PTS),
        ('TEAM_1H', 'H1_FOR_REC', PRIOR_H1_PTS),
        ('OPP_1H', 'H1_ALW_REC', PRIOR_H1_PTS),
        ('Q1_SHARE_RAW', 'Q1_SHARE_REC', PRIOR_Q1_SHARE),
        ('H1_SHARE_RAW', 'H1_SHARE_REC', PRIOR_H1_SHARE),
    ]
    for raw_col, out_col, prior in specs:
        grp = df.groupby(['SEASON', 'TEAM_ID'])[raw_col]
        cnt = grp.transform(lambda x: x.expanding().count().shift(1)).fillna(0.0)
        s_avg = grp.transform(lambda x: x.expanding(min_periods=1).mean().shift(1)).fillna(prior)
        r_10 = grp.transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1)).fillna(s_avg)
        r_5 = grp.transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1)).fillna(r_10)
        raw_blend = 0.35 * s_avg + 0.40 * r_10 + 0.25 * r_5
        df[out_col] = ((cnt * raw_blend + PERIOD_SHRINK_K * prior) / (cnt + PERIOD_SHRINK_K)).round(4)

    return df


def calculate_sos_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Computing v4.5 Winsorized SOS + OREB% + Rest Asymmetry + Q1/1H features...")
    df['GAME_ID'] = clean_game_id_series(df['GAME_ID'])
    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    df = add_within_season_league_baselines(df)
    df = add_period_rolling_features(df)

    # Winsorize single-game blowout / multi-OT outliers before rolling windows
    df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)

    df['GAMES_7D'] = df.groupby(['SEASON', 'TEAM_ID'])['GAME_DATE'].transform(compute_games_7d)
    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    # Join opponent DREB for true OREB%
    opp_reb = df[['GAME_ID', 'TEAM_ID', 'DREB']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_REB',
        'DREB': 'OPP_DREB'
    })
    df = pd.merge(df, opp_reb, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_REB']].drop(columns=['OPP_ID_REB']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for raw_col, out_col in [('ORtg_CLEAN', 'ORtg_10G'), ('DRtg_CLEAN', 'DRtg_10G')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_col] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5)

    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK',
        'ORtg_10G': 'OPP_ORtg_TRAIL',
        'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for col, out_name in [('ADJ_ORtg', 'ADJ_ORtg_REC'), ('ADJ_DRtg', 'ADJ_DRtg_REC'), ('eFG_pct', 'eFG_pct_REC'), ('PACE_CLEAN', 'PACE_REC')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_name] = (0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5).round(4)

    for col, out_name in [('ADJ_ORtg', 'ADJ_ORtg_TOT'), ('ADJ_DRtg', 'ADJ_DRtg_TOT'), ('PACE_CLEAN', 'PACE_TOT')]:
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_name] = (0.50 * r_10 + 0.50 * r_5).round(2)

    for col in ['FG3A_RATE', 'FT_RATE', 'TOV_RATE', 'OREB_PCT']:
        df[f'{col}_REC'] = df.groupby(['SEASON', 'TEAM_ID'])[col].transform(
            lambda x: x.rolling(10, min_periods=1).mean().shift(1)
        ).round(4)

    df['PACE_10G'] = df.groupby(['SEASON', 'TEAM_ID'])['PACE_CLEAN'].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))

    req_cols = [
        'ADJ_ORtg_REC', 'ADJ_DRtg_REC', 'eFG_pct_REC', 'PACE_REC',
        'ADJ_ORtg_TOT', 'ADJ_DRtg_TOT', 'PACE_TOT',
        'FG3A_RATE_REC', 'FT_RATE_REC', 'TOV_RATE_REC', 'OREB_PCT_REC',
        'ORtg_10G', 'PACE_10G'
    ]
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    return df


def build_matchup_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Building matchup dataset with v4.5 Totals + Dedicated 1Q/1H Period features...")
    home_df = df[df['HOME_GAME'] == 1].copy()
    away_df = df[df['HOME_GAME'] == 0].copy()

    merge_keys = ['GAME_ID', 'GAME_DATE', 'SEASON', 'LEAGUE_EFF', 'LEAGUE_PACE']
    home_cols = {c: f"HOME_{c}" for c in home_df.columns if c not in merge_keys}
    away_cols = {c: f"AWAY_{c}" for c in away_df.columns if c not in merge_keys}

    home_df = home_df.rename(columns=home_cols)
    away_df = away_df.rename(columns=away_cols)
    matchup_df = pd.merge(home_df, away_df, on=merge_keys)

    # 1. Direct Spread Differentials
    matchup_df['NET_ADJ_EDGE'] = (matchup_df['HOME_ADJ_ORtg_REC'] - matchup_df['HOME_ADJ_DRtg_REC']) - (matchup_df['AWAY_ADJ_ORtg_REC'] - matchup_df['AWAY_ADJ_DRtg_REC'])
    matchup_df['EFG_DIFF'] = matchup_df['HOME_eFG_pct_REC'] - matchup_df['AWAY_eFG_pct_REC']
    matchup_df['REST_DIFF'] = matchup_df['HOME_DAYS_REST'] - matchup_df['AWAY_DAYS_REST']
    matchup_df['B2B_DIFF'] = matchup_df['HOME_IS_B2B'] - matchup_df['AWAY_IS_B2B']
    matchup_df['FATIGUE_DIFF'] = matchup_df['HOME_GAMES_7D'] - matchup_df['AWAY_GAMES_7D']

    exp_pace_sp = (matchup_df['HOME_PACE_REC'] * matchup_df['AWAY_PACE_REC']) / matchup_df['LEAGUE_PACE']
    h_eff_sp = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ADJ_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_ADJ_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    a_eff_sp = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ADJ_ORtg_REC'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_ADJ_DRtg_REC'] - matchup_df['LEAGUE_EFF'])
    h_raw = (exp_pace_sp / 100.0) * h_eff_sp
    a_raw = (exp_pace_sp / 100.0) * a_eff_sp
    matchup_df['SPREAD_INTERACTION_RAW'] = h_raw - a_raw

    # 2. Orthogonal Totals Features (+ OREB% + Rest Asymmetry)
    matchup_df['EXP_PACE_TOT'] = (matchup_df['HOME_PACE_TOT'] * matchup_df['AWAY_PACE_TOT']) / matchup_df['LEAGUE_PACE']
    h_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['HOME_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['AWAY_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    a_eff_tot = matchup_df['LEAGUE_EFF'] + (matchup_df['AWAY_ADJ_ORtg_TOT'] - matchup_df['LEAGUE_EFF']) + (matchup_df['HOME_ADJ_DRtg_TOT'] - matchup_df['LEAGUE_EFF'])
    matchup_df['TOT_EFF_PACE_PROJ'] = (matchup_df['EXP_PACE_TOT'] / 100.0) * (h_eff_tot + a_eff_tot)

    matchup_df['COMB_FG3A_RATE'] = matchup_df['HOME_FG3A_RATE_REC'] + matchup_df['AWAY_FG3A_RATE_REC']
    matchup_df['COMB_FT_RATE'] = matchup_df['HOME_FT_RATE_REC'] + matchup_df['AWAY_FT_RATE_REC']
    matchup_df['COMB_TOV_RATE'] = matchup_df['HOME_TOV_RATE_REC'] + matchup_df['AWAY_TOV_RATE_REC']
    matchup_df['COMB_OREB_PCT'] = matchup_df['HOME_OREB_PCT_REC'] + matchup_df['AWAY_OREB_PCT_REC']
    matchup_df['MIN_REST'] = np.minimum(matchup_df['HOME_DAYS_REST'], matchup_df['AWAY_DAYS_REST'])
    matchup_df['COMB_GAMES_7D'] = matchup_df['HOME_GAMES_7D'] + matchup_df['AWAY_GAMES_7D']
    matchup_df['PACE_MISMATCH'] = np.abs(matchup_df['HOME_PACE_TOT'] - matchup_df['AWAY_PACE_TOT'])
    matchup_df['HOME_REST_ADV'] = ((matchup_df['HOME_IS_B2B'] == 0) & (matchup_df['AWAY_IS_B2B'] == 1)).astype(float)
    matchup_df['AWAY_REST_ADV'] = ((matchup_df['HOME_IS_B2B'] == 1) & (matchup_df['AWAY_IS_B2B'] == 0)).astype(float)

    # 3. Dedicated 1Q & 1H Matchup Features + Targets
    matchup_df['Q1_MATCHUP_PROJ'] = (
        0.5 * (matchup_df['HOME_Q1_FOR_REC'] + matchup_df['AWAY_Q1_ALW_REC']) +
        0.5 * (matchup_df['AWAY_Q1_FOR_REC'] + matchup_df['HOME_Q1_ALW_REC'])
    )
    matchup_df['H1_MATCHUP_PROJ'] = (
        0.5 * (matchup_df['HOME_H1_FOR_REC'] + matchup_df['AWAY_H1_ALW_REC']) +
        0.5 * (matchup_df['AWAY_H1_FOR_REC'] + matchup_df['HOME_H1_ALW_REC'])
    )
    matchup_df['COMB_Q1_SHARE'] = 0.5 * (matchup_df['HOME_Q1_SHARE_REC'] + matchup_df['AWAY_Q1_SHARE_REC'])
    matchup_df['COMB_H1_SHARE'] = 0.5 * (matchup_df['HOME_H1_SHARE_REC'] + matchup_df['AWAY_H1_SHARE_REC'])
    matchup_df['TOT_Q1_PACE_IMPLIED'] = matchup_df['TOT_EFF_PACE_PROJ'] * matchup_df['COMB_Q1_SHARE']
    matchup_df['TOT_H1_PACE_IMPLIED'] = matchup_df['TOT_EFF_PACE_PROJ'] * matchup_df['COMB_H1_SHARE']

    matchup_df['TARGET_TOTAL_PTS'] = matchup_df['HOME_PTS'] + matchup_df['AWAY_PTS']
    matchup_df['TARGET_SPREAD'] = matchup_df['HOME_PTS'] - matchup_df['AWAY_PTS']
    matchup_df['TARGET_1Q_TOTAL'] = matchup_df['HOME_TEAM_Q1'] + matchup_df['AWAY_TEAM_Q1']
    matchup_df['TARGET_1H_TOTAL'] = matchup_df['HOME_TEAM_1H'] + matchup_df['AWAY_TEAM_1H']
    matchup_df['IS_OT'] = np.maximum(
        matchup_df.get('HOME_IS_OT', 0),
        matchup_df.get('AWAY_IS_OT', 0)
    ).astype(int)

    cols_to_drop = [
        'HOME_HOME_GAME', 'AWAY_HOME_GAME', 'HOME_MATCHUP', 'AWAY_MATCHUP',
        'HOME_PREV_GAME_DATE', 'AWAY_PREV_GAME_DATE', 'HOME_IS_OT', 'AWAY_IS_OT'
    ]
    matchup_df = matchup_df.drop(columns=[c for c in cols_to_drop if c in matchup_df.columns])
    return matchup_df


def main():
    input_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not input_path.exists():
        return

    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

    df_featured = calculate_sos_and_rolling_features(df)
    matchup_df = build_matchup_dataset(df_featured)
    matchup_df = matchup_df.sort_values(by=['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    output_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    matchup_df.to_csv(output_path, index=False)
    q1_valid = int(matchup_df['TARGET_1Q_TOTAL'].notna().sum()) if 'TARGET_1Q_TOTAL' in matchup_df.columns else 0
    ot_cnt = int(matchup_df['IS_OT'].sum()) if 'IS_OT' in matchup_df.columns else 0
    print(f"v4.5 + Period features saved ({len(matchup_df)} real matchups | {q1_valid} with Q1/1H targets | {ot_cnt} OT games).")


if __name__ == "__main__":
    main()
