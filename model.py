import json
import re
import pandas as pd
import numpy as np
import pickle
from scipy.stats import t as student_t, norm
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, brier_score_loss, log_loss
import config

RECENCY_WEIGHT_CURR = 2.5
V25_START_DATE = "2026-11-30"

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


def define_spread_features():
    return [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF',
        'SPREAD_INTERACTION_RAW'
    ]


def define_total_features():
    return [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def define_1q_total_features():
    return [
        'HOME_Q1_FOR_REC', 'HOME_Q1_ALW_REC', 'AWAY_Q1_FOR_REC', 'AWAY_Q1_ALW_REC',
        'Q1_MATCHUP_PROJ', 'COMB_Q1_SHARE', 'TOT_Q1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def define_1h_total_features():
    return [
        'HOME_H1_FOR_REC', 'HOME_H1_ALW_REC', 'AWAY_H1_FOR_REC', 'AWAY_H1_ALW_REC',
        'H1_MATCHUP_PROJ', 'COMB_H1_SHARE', 'TOT_H1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]


def make_recency_weights(seasons: pd.Series) -> np.ndarray:
    mid_wt = 1.0 + 0.35 * (RECENCY_WEIGHT_CURR - 1.0)
    return np.where(seasons == '2026-27', RECENCY_WEIGHT_CURR, np.where(seasons == '2025-26', mid_wt, 1.0))


def fit_weighted_ridge_pipeline(X: pd.DataFrame, y: pd.Series, alphas: np.ndarray, sample_weight: np.ndarray) -> Pipeline:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(X_scaled, y, sample_weight=sample_weight)
    return Pipeline([('scaler', scaler), ('ridgecv', ridge)])


def calculate_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    df_eval = df.copy()
    df_eval['BASELINE_HOME_PTS'] = df_eval['HOME_ORtg_10G'] * (df_eval['HOME_PACE_10G'] / 100.0)
    df_eval['BASELINE_AWAY_PTS'] = df_eval['AWAY_ORtg_10G'] * (df_eval['AWAY_PACE_10G'] / 100.0)
    df_eval['BASELINE_TOTAL'] = df_eval['BASELINE_HOME_PTS'] + df_eval['BASELINE_AWAY_PTS']
    df_eval['BASELINE_SPREAD'] = df_eval['BASELINE_HOME_PTS'] - df_eval['BASELINE_AWAY_PTS']
    return df_eval


def american_to_prob_vec(odds: np.ndarray) -> np.ndarray:
    out = np.full(len(odds), np.nan, dtype=float)
    neg = odds < 0
    pos = odds > 0
    out[neg] = np.abs(odds[neg]) / (np.abs(odds[neg]) + 100.0)
    out[pos] = 100.0 / (odds[pos] + 100.0)
    return out


def fit_heavy_tail_distributions(df: pd.DataFrame, oof_sp: np.ndarray, oof_tot: np.ndarray) -> dict:
    """Fits Student-t for spreads and a 2-component Regulation(Student-t) + OT(Normal) mixture for totals."""
    sp_res = df['TARGET_SPREAD'].values - oof_sp
    sp_df_fit, _, sp_scale_fit = student_t.fit(sp_res, floc=0.0)
    sp_df_val = float(np.clip(sp_df_fit, 4.0, 50.0))
    sp_scale_val = float(np.clip(sp_scale_fit, 9.0, 18.0))

    tot_res = df['TARGET_TOTAL_PTS'].values - oof_tot
    min_arr = np.full(len(df), 240.0)
    if 'HOME_MIN_NUM' in df.columns:
        min_arr = pd.to_numeric(df['HOME_MIN_NUM'], errors='coerce').fillna(240.0).values
    elif 'HOME_MIN' in df.columns:
        min_arr = pd.to_numeric(df['HOME_MIN'], errors='coerce').fillna(240.0).values

    ot_flag = (pd.to_numeric(df['IS_OT'], errors='coerce').fillna(0).values == 1) if 'IS_OT' in df.columns else np.zeros(len(df), dtype=bool)
    is_ot = ot_flag | (min_arr > 245.0)
    n_ot = int(is_ot.sum())
    if n_ot >= 15 and int((~is_ot).sum()) >= 50:
        p_ot = float(np.clip(n_ot / len(df), 0.02, 0.12))
        reg_res = tot_res[~is_ot]
        ot_res = tot_res[is_ot]
        reg_mean = float(np.mean(reg_res))
        reg_res_centered = reg_res - reg_mean
        rt_df, _, rt_scale = student_t.fit(reg_res_centered, floc=0.0)
        reg_tot_df = float(np.clip(rt_df, 4.0, 50.0))
        reg_tot_scale = float(np.clip(rt_scale, 10.0, 22.0))
        ot_mean_add = float(np.clip(np.mean(ot_res) - reg_mean, 10.0, 38.0))
        ot_tot_sd = float(np.clip(np.std(ot_res, ddof=1), 12.0, 30.0))
    else:
        p_ot = 0.058
        rt_df, _, rt_scale = student_t.fit(tot_res, floc=0.0)
        reg_tot_df = float(np.clip(rt_df, 4.0, 50.0))
        reg_tot_scale = float(np.clip(rt_scale, 10.0, 22.0))
        ot_mean_add = 22.0
        ot_tot_sd = 18.0

    tot_sd_gauss = float(np.std(tot_res, ddof=1))
    y_p15 = (tot_res > 15.0).astype(int)
    g_p15 = np.full(len(tot_res), float(np.clip(norm.sf(15.0, loc=0.0, scale=tot_sd_gauss), 1e-4, 1 - 1e-4)))
    m_p15_val = 1.0 - ((1.0 - p_ot) * student_t.cdf(15.0 / reg_tot_scale, df=reg_tot_df) + p_ot * norm.cdf((15.0 - ot_mean_add) / ot_tot_sd))
    m_p15 = np.full(len(tot_res), float(np.clip(m_p15_val, 1e-4, 1 - 1e-4)))
    ll_gauss_t15 = float(log_loss(y_p15, g_p15))
    ll_mix_t15 = float(log_loss(y_p15, m_p15))

    return {
        'sp_df': round(sp_df_val, 2),
        'sp_scale': round(sp_scale_val, 3),
        'p_ot': round(p_ot, 4),
        'ot_mean_add': round(ot_mean_add, 2),
        'reg_tot_df': round(reg_tot_df, 2),
        'reg_tot_scale': round(reg_tot_scale, 3),
        'ot_tot_sd': round(ot_tot_sd, 3),
        'll_gauss_tail15': round(ll_gauss_t15, 4),
        'll_mix_tail15': round(ll_mix_t15, 4),
        'n_ot_games': n_ot
    }


def parse_notes_injury_vector(notes_str: str) -> tuple[float, float, float, float]:
    """
    Parses INJURY_NOTES string and returns (home_ded, home_ret, away_ded, away_ret).
    """
    if pd.isna(notes_str) or not str(notes_str).strip():
        return 0.0, 0.0, 0.0, 0.0
    text = str(notes_str).strip()
    if text in ('nan', 'None', 'Full Strength', 'No Fresh Lineup Impacts'):
        return 0.0, 0.0, 0.0, 0.0

    team_blocks = text.split(' ; ')
    w_ded = [1.00, 0.85, 0.70, 0.50]
    w_ret = [1.00, 0.70, 0.50]

    h_ded = h_ret = a_ded = a_ret = 0.0
    for block in team_blocks:
        if ':' not in block:
            continue
        tm_part, pl_part = block.split(':', 1)
        tm_abb = normalize_team(tm_part.strip())

        deds = [float(x) for x in re.findall(r'\(-\s*([0-9.]+)\)', pl_part)]
        boosts = [float(x) for x in re.findall(r'\(\+\s*([0-9.]+)\)', pl_part)]

        tot_d = sum(d * (w_ded[i] if i < len(w_ded) else 0.30) for i, d in enumerate(sorted(deds, reverse=True)))
        tot_b = sum(b * (w_ret[i] if i < len(w_ret) else 0.30) for i, b in enumerate(sorted(boosts, reverse=True)))

        tot_d = min(tot_d, 8.5)
        tot_b = min(tot_b, 5.0)

        # Team identification occurs against HOME/AWAY context in caller
        # Here we encode by team abbreviation dict
        if tm_abb:
            pass

    return h_ded, h_ret, a_ded, a_ret


def learn_injury_multipliers() -> dict:
    """
    Learns empirical point-spread and total injury impact multipliers from historical_projections.csv.
    Uses Bayesian Ridge regression anchored at prior (1.25 for spread, 0.55 for totals).
    """
    defaults = {
        'mult_spread_inj': 1.25,
        'mult_total_inj': 0.55,
        'n_inj_games': 0,
        'spread_inj_rmse_raw': None,
        'spread_inj_rmse_adj': None,
        'total_inj_rmse_raw': None,
        'total_inj_rmse_adj': None
    }
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    if not hist_path.exists():
        return defaults

    try:
        h = pd.read_csv(hist_path)
        g = h[h['ACTUAL_SPREAD'].notna() & h['PROJ_SPREAD'].notna()].copy()
        if len(g) < 60:
            return defaults

        w_ded = [1.00, 0.85, 0.70, 0.50]
        w_ret = [1.00, 0.70, 0.50]

        sp_xs, sp_ys = [], []
        tot_xs, tot_ys = [], []

        for _, r in g.iterrows():
            # If explicit columns exist from project.py
            if pd.notna(r.get('INJ_SPREAD_ADJ')) and pd.notna(r.get('INJ_TOTAL_ADJ')):
                x_sp_eff = float(r['INJ_SPREAD_ADJ'])
                x_tot_eff = float(r['INJ_TOTAL_ADJ'])
            else:
                notes = str(r.get('INJURY_NOTES', ''))
                if not notes or notes in ('nan', 'None', 'No Fresh Lineup Impacts'):
                    continue
                home_abb = normalize_team(r.get('HOME_TEAM', ''))
                away_abb = normalize_team(r.get('AWAY_TEAM', ''))
                if not home_abb or not away_abb:
                    continue

                h_d = h_r = a_d = a_r = 0.0
                for block in notes.split(' ; '):
                    if ':' not in block:
                        continue
                    tm, pls = block.split(':', 1)
                    t_clean = normalize_team(tm.strip())
                    deds = [float(x) for x in re.findall(r'\(-\s*([0-9.]+)\)', pls)]
                    boosts = [float(x) for x in re.findall(r'\(\+\s*([0-9.]+)\)', pls)]
                    td = min(sum(d * (w_ded[i] if i < len(w_ded) else 0.30) for i, d in enumerate(sorted(deds, reverse=True))), 8.5)
                    tb = min(sum(b * (w_ret[i] if i < len(w_ret) else 0.30) for i, b in enumerate(sorted(boosts, reverse=True))), 5.0)
                    if t_clean == home_abb:
                        h_d, h_r = td, tb
                    elif t_clean == away_abb:
                        a_d, a_r = td, tb

                x_sp_eff = (a_d - a_r) - (h_d - h_r)
                x_tot_eff = (h_r + a_r) - (h_d + a_d)

            # Reconstruct raw baseline projection by reversing previous 1.25 / 0.55 adjustment
            raw_sp_base = float(r['PROJ_SPREAD']) - 1.25 * x_sp_eff
            y_sp_target = float(r['ACTUAL_SPREAD']) - raw_sp_base

            raw_tot_base = float(r['PROJ_TOTAL']) - 0.55 * x_tot_eff
            y_tot_target = float(r['ACTUAL_TOTAL']) - raw_tot_base

            if abs(x_sp_eff) > 0.1 or abs(x_tot_eff) > 0.1:
                sp_xs.append(x_sp_eff)
                sp_ys.append(y_sp_target)
                tot_xs.append(x_tot_eff)
                tot_ys.append(y_tot_target)

        n_inj = len(sp_xs)
        if n_inj < 40:
            return defaults

        sp_x = np.array(sp_xs)
        sp_y = np.array(sp_ys)
        tot_x = np.array(tot_xs)
        tot_y = np.array(tot_ys)

        # Bayesian Ridge closed-form solution: k* = (sum(x*y) + lambda*k0) / (sum(x^2) + lambda)
        lambda_reg = 25.0
        k_sp_hat = float((np.sum(sp_x * sp_y) + lambda_reg * 1.25) / (np.sum(sp_x ** 2) + lambda_reg))
        k_tot_hat = float((np.sum(tot_x * tot_y) + lambda_reg * 0.55) / (np.sum(tot_x ** 2) + lambda_reg))

        k_sp_final = round(float(np.clip(k_sp_hat, 0.80, 1.60)), 3)
        k_tot_final = round(float(np.clip(k_tot_hat, 0.30, 0.85)), 3)

        sp_rmse_raw = round(float(np.sqrt(np.mean(sp_y ** 2))), 2)
        sp_rmse_adj = round(float(np.sqrt(np.mean((sp_y - k_sp_final * sp_x) ** 2))), 2)
        tot_rmse_raw = round(float(np.sqrt(np.mean(tot_y ** 2))), 2)
        tot_rmse_adj = round(float(np.sqrt(np.mean((tot_y - k_tot_final * tot_x) ** 2))), 2)

        defaults.update({
            'mult_spread_inj': k_sp_final,
            'mult_total_inj': k_tot_final,
            'n_inj_games': n_inj,
            'spread_inj_rmse_raw': sp_rmse_raw,
            'spread_inj_rmse_adj': sp_rmse_adj,
            'total_inj_rmse_raw': tot_rmse_raw,
            'total_inj_rmse_adj': tot_rmse_adj
        })
    except Exception as e:
        print(f"Notice learning injury multipliers: {e}")

    return defaults


def learn_market_weights() -> dict:
    """Learns 5-fold CV optimal market-vs-model blend weights from real Vegas lines in historical_projections.csv."""
    defaults = {
        'w_sp': 0.40, 'w_tot': 0.45, 'w_ml': 0.40,
        'n_sp_lines': 0, 'n_tot_lines': 0, 'n_ml_lines': 0,
        'w_sp_same_su': 0.45, 'w_sp_su_flip': 0.20,
        'sp_mse_book': None, 'sp_mse_blend': None,
        'tot_mse_book': None, 'tot_mse_blend': None,
        'ml_ll_book': None, 'ml_ll_blend': None
    }
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"
    if not hist_path.exists():
        return defaults
    try:
        h = pd.read_csv(hist_path)
        g = h[h['ACTUAL_TOTAL'].notna()].copy()
        if len(g) < 50:
            return defaults

        grid = np.linspace(0.05, 0.85, 33)

        def cv_best_mse_weight(y, mkt, mdl, anchor=0.40, reg=0.35):
            if len(y) < 40:
                return anchor, None, None
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            oof_pred = np.zeros(len(y), dtype=float)
            ws = []
            for tr, va in kf.split(y):
                diff_tr = mdl[tr] - mkt[tr]
                losses = [float(np.mean((y[tr] - (mkt[tr] + w * diff_tr)) ** 2)) + reg * ((w - anchor) ** 2) for w in grid]
                wb = float(grid[int(np.argmin(losses))])
                ws.append(wb)
                oof_pred[va] = mkt[va] + wb * (mdl[va] - mkt[va])
            w_final = round(float(np.mean(ws)), 3)
            mse_book = round(float(np.mean((y - mkt) ** 2)), 2)
            mse_blend = round(float(np.mean((y - oof_pred) ** 2)), 2)
            return w_final, mse_book, mse_blend

        # 1. Spreads
        sp_valid = g[
            g['ACTUAL_SPREAD'].notna() &
            g['BOOK_HOME_SPREAD'].notna() &
            g['PROJ_SPREAD'].notna() &
            (~g['BOOK_SPREAD_STR'].astype(str).isin(['N/A', 'nan', 'None']))
        ].copy()
        if len(sp_valid) >= 40:
            y_sp = sp_valid['ACTUAL_SPREAD'].astype(float).values
            mkt_sp = sp_valid['BOOK_HOME_SPREAD'].astype(float).values
            mdl_sp = sp_valid['PROJ_SPREAD'].astype(float).values
            w_sp, sp_mb, sp_mbl = cv_best_mse_weight(y_sp, mkt_sp, mdl_sp, anchor=0.40, reg=0.40)
            defaults.update({'w_sp': w_sp, 'n_sp_lines': int(len(sp_valid)), 'sp_mse_book': sp_mb, 'sp_mse_blend': sp_mbl})

            same_su = ((mkt_sp > 0) & (mdl_sp > 0)) | ((mkt_sp < 0) & (mdl_sp < 0))
            su_flip = ((mkt_sp > 0) & (mdl_sp < 0)) | ((mkt_sp < 0) & (mdl_sp > 0))
            if same_su.sum() >= 30:
                ws1, _, _ = cv_best_mse_weight(y_sp[same_su], mkt_sp[same_su], mdl_sp[same_su], anchor=0.45, reg=0.40)
                defaults['w_sp_same_su'] = ws1
            if su_flip.sum() >= 30:
                ws2, _, _ = cv_best_mse_weight(y_sp[su_flip], mkt_sp[su_flip], mdl_sp[su_flip], anchor=0.25, reg=0.40)
                defaults['w_sp_su_flip'] = ws2

        # 2. Totals (v2.5+ only for honest current-engine weight)
        tot_valid = g[
            (g['GAME_DATE'].astype(str) >= V25_START_DATE) &
            g['ACTUAL_TOTAL'].notna() &
            g['BOOK_TOTAL'].notna() &
            g['PROJ_TOTAL'].notna()
        ].copy()
        if len(tot_valid) >= 40:
            y_t = tot_valid['ACTUAL_TOTAL'].astype(float).values
            mkt_t = tot_valid['BOOK_TOTAL'].astype(float).values
            mdl_t = tot_valid['PROJ_TOTAL'].astype(float).values
            w_tot, t_mb, t_mbl = cv_best_mse_weight(y_t, mkt_t, mdl_t, anchor=0.45, reg=0.50)
            defaults.update({'w_tot': w_tot, 'n_tot_lines': int(len(tot_valid)), 'tot_mse_book': t_mb, 'tot_mse_blend': t_mbl})

        # 3. Moneyline (Log-Loss optimal vig-free blend)
        ml_valid = g[
            g['ACTUAL_SPREAD'].notna() & (g['ACTUAL_SPREAD'] != 0) &
            g['BOOK_HOME_ML'].notna() & g['BOOK_AWAY_ML'].notna() &
            g['HOME_WIN_PROB'].notna()
        ].copy()
        if len(ml_valid) >= 40:
            h_imp = american_to_prob_vec(ml_valid['BOOK_HOME_ML'].astype(float).values)
            a_imp = american_to_prob_vec(ml_valid['BOOK_AWAY_ML'].astype(float).values)
            ok = (~np.isnan(h_imp)) & (~np.isnan(a_imp)) & ((h_imp + a_imp) > 0)
            if ok.sum() >= 40:
                p_mkt = (h_imp[ok] / (h_imp[ok] + a_imp[ok]))
                p_mdl = np.clip(ml_valid['HOME_WIN_PROB'].astype(float).values[ok] / 100.0, 0.01, 0.99)
                y_win = (ml_valid['ACTUAL_SPREAD'].astype(float).values[ok] > 0).astype(int)
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                oof_p = np.zeros(len(y_win), dtype=float)
                ws_ml = []
                for tr, va in kf.split(y_win):
                    losses = [
                        float(log_loss(y_win[tr], np.clip(w * p_mdl[tr] + (1.0 - w) * p_mkt[tr], 1e-4, 1 - 1e-4))) + 0.005 * ((w - 0.40) ** 2)
                        for w in grid
                    ]
                    wb = float(grid[int(np.argmin(losses))])
                    ws_ml.append(wb)
                    oof_p[va] = np.clip(wb * p_mdl[va] + (1.0 - wb) * p_mkt[va], 1e-4, 1 - 1e-4)
                defaults['w_ml'] = round(float(np.mean(ws_ml)), 3)
                defaults['n_ml_lines'] = int(len(y_win))
                defaults['ml_ll_book'] = round(float(log_loss(y_win, np.clip(p_mkt, 1e-4, 1 - 1e-4))), 4)
                defaults['ml_ll_blend'] = round(float(log_loss(y_win, oof_p)), 4)
    except Exception as e:
        print(f"Notice learning market weights: {e}")
    return defaults


def train_and_evaluate_period_models(df: pd.DataFrame, eval_total_model, oof_prod_total: np.ndarray) -> dict:
    """
    Trains dedicated 1Q_TOT and 1H_TOT RidgeCV models with high regularization, benchmarks strictly
    out-of-sample vs naive 0.258*TOT / 0.508*TOT, auto-gates deployment, and fits empirical OOF Student-t.
    """
    stats = {
        'q1_tot_sd': 8.0, 'q1_tot_df': 24.0, 'q1_tot_scale': 7.8,
        'h1_tot_sd': 11.2, 'h1_tot_df': 24.0, 'h1_tot_scale': 10.9,
        'q1_eval_rmse': None, 'q1_naive_rmse': None, 'q1_eval_mae': None, 'q1_model_active': False,
        'h1_eval_rmse': None, 'h1_naive_rmse': None, 'h1_eval_mae': None, 'h1_model_active': False,
        'n_period_games': 0
    }
    q1_feats = define_1q_total_features()
    h1_feats = define_1h_total_features()
    needed = list(set(q1_feats + h1_feats + ['TARGET_1Q_TOTAL', 'TARGET_1H_TOTAL']))
    if not all(c in df.columns for c in needed):
        return stats

    df_work = df.copy()
    df_work['_OOF_FULL_TOT'] = oof_prod_total
    p_df = df_work.dropna(subset=needed).reset_index(drop=True)
    if len(p_df) < 120:
        return stats

    stats['n_period_games'] = int(len(p_df))
    alphas_p = np.logspace(2.2, 4.8, 30)
    total_feats = define_total_features()

    p_train = p_df[p_df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    p_test = p_df[p_df['SEASON'].isin(config.TEST_SEASONS)].copy()

    use_q1_model = False
    use_h1_model = False
    if len(p_train) >= 120 and len(p_test) >= 100:
        eval_q1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_p))
        eval_q1.fit(p_train[q1_feats], p_train['TARGET_1Q_TOTAL'])
        pred_q1_te = eval_q1.predict(p_test[q1_feats])

        eval_h1 = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_p))
        eval_h1.fit(p_train[h1_feats], p_train['TARGET_1H_TOTAL'])
        pred_h1_te = eval_h1.predict(p_test[h1_feats])

        full_tot_te = eval_total_model.predict(p_test[total_feats])
        q1_naive_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1Q_TOTAL'], 0.258 * full_tot_te)))
        q1_eval_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1Q_TOTAL'], pred_q1_te)))
        h1_naive_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1H_TOTAL'], 0.508 * full_tot_te)))
        h1_eval_rmse = float(np.sqrt(mean_squared_error(p_test['TARGET_1H_TOTAL'], pred_h1_te)))

        use_q1_model = q1_eval_rmse <= q1_naive_rmse
        use_h1_model = h1_eval_rmse <= h1_naive_rmse

        stats['q1_naive_rmse'] = round(q1_naive_rmse, 3)
        stats['q1_eval_rmse'] = round(q1_eval_rmse, 3)
        stats['q1_eval_mae'] = round(float(np.mean(np.abs(p_test['TARGET_1Q_TOTAL'] - pred_q1_te))), 3)
        stats['q1_model_active'] = use_q1_model

        stats['h1_naive_rmse'] = round(h1_naive_rmse, 3)
        stats['h1_eval_rmse'] = round(h1_eval_rmse, 3)
        stats['h1_eval_mae'] = round(float(np.mean(np.abs(p_test['TARGET_1H_TOTAL'] - pred_h1_te))), 3)
        stats['h1_model_active'] = use_h1_model

    w_p = make_recency_weights(p_df['SEASON'])
    oof_q1_ridge = np.zeros(len(p_df), dtype=float)
    oof_h1_ridge = np.zeros(len(p_df), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)
    for tr_idx, va_idx in kf.split(p_df):
        f_q1 = fit_weighted_ridge_pipeline(p_df.iloc[tr_idx][q1_feats], p_df.iloc[tr_idx]['TARGET_1Q_TOTAL'], alphas_p, w_p[tr_idx])
        f_h1 = fit_weighted_ridge_pipeline(p_df.iloc[tr_idx][h1_feats], p_df.iloc[tr_idx]['TARGET_1H_TOTAL'], alphas_p, w_p[tr_idx])
        oof_q1_ridge[va_idx] = f_q1.predict(p_df.iloc[va_idx][q1_feats])
        oof_h1_ridge[va_idx] = f_h1.predict(p_df.iloc[va_idx][h1_feats])

    oof_q1_used = oof_q1_ridge if use_q1_model else (0.258 * p_df['_OOF_FULL_TOT'].values)
    oof_h1_used = oof_h1_ridge if use_h1_model else (0.508 * p_df['_OOF_FULL_TOT'].values)

    q1_res = p_df['TARGET_1Q_TOTAL'].values - oof_q1_used
    h1_res = p_df['TARGET_1H_TOTAL'].values - oof_h1_used

    q1_sd = float(np.clip(np.std(q1_res, ddof=1), 6.0, 12.0))
    q1_df_fit, _, q1_sc_fit = student_t.fit(q1_res, floc=0.0)
    h1_sd = float(np.clip(np.std(h1_res, ddof=1), 8.5, 16.0))
    h1_df_fit, _, h1_sc_fit = student_t.fit(h1_res, floc=0.0)

    stats.update({
        'q1_tot_sd': round(q1_sd, 3),
        'q1_tot_df': round(float(np.clip(q1_df_fit, 4.0, 50.0)), 2),
        'q1_tot_scale': round(float(np.clip(q1_sc_fit, 5.5, 11.5)), 3),
        'h1_tot_sd': round(h1_sd, 3),
        'h1_tot_df': round(float(np.clip(h1_df_fit, 4.0, 50.0)), 2),
        'h1_tot_scale': round(float(np.clip(h1_sc_fit, 8.0, 15.0)), 3),
    })

    q1_pkl = config.MODELS_DIR / 'model_1q_total.pkl'
    h1_pkl = config.MODELS_DIR / 'model_1h_total.pkl'
    if use_q1_model:
        prod_q1 = fit_weighted_ridge_pipeline(p_df[q1_feats], p_df['TARGET_1Q_TOTAL'], alphas_p, w_p)
        with open(q1_pkl, 'wb') as f:
            pickle.dump(prod_q1, f)
    elif q1_pkl.exists():
        q1_pkl.unlink()

    if use_h1_model:
        prod_h1 = fit_weighted_ridge_pipeline(p_df[h1_feats], p_df['TARGET_1H_TOTAL'], alphas_p, w_p)
        with open(h1_pkl, 'wb') as f:
            pickle.dump(prod_h1, f)
    elif h1_pkl.exists():
        h1_pkl.unlink()

    return stats


def train_and_evaluate():
    input_path = config.PROCESSED_DATA_DIR / "nba_features.csv"
    if not input_path.exists():
        return

    df = pd.read_csv(input_path)
    spread_feats = define_spread_features()
    total_feats = define_total_features()
    df = df.dropna(subset=list(set(spread_feats + total_feats))).reset_index(drop=True)

    train_df = df[df['SEASON'].isin(config.TRAIN_SEASONS)].copy()
    test_df = df[df['SEASON'].isin(config.TEST_SEASONS)].copy()

    alphas_sp = np.logspace(1.0, 4.0, 35)
    alphas_tot = np.logspace(0, 3.5, 35)

    # 1. Spread Model Evaluation
    eval_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    eval_spread.fit(train_df[spread_feats], train_df['TARGET_SPREAD'])

    # 2. v4.5 Totals Evaluation (Winsorized + OREB% + Rest Asymmetry)
    eval_total = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_tot))
    eval_total.fit(train_df[total_feats], train_df['TARGET_TOTAL_PTS'])

    test_df = calculate_naive_baseline(test_df)
    test_df['ML_SPREAD'] = eval_spread.predict(test_df[spread_feats])
    test_df['ML_TOTAL'] = eval_total.predict(test_df[total_feats])

    b_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['BASELINE_TOTAL']))
    m_tot_rmse = np.sqrt(mean_squared_error(test_df['TARGET_TOTAL_PTS'], test_df['ML_TOTAL']))
    b_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['BASELINE_SPREAD']))
    m_spd_rmse = np.sqrt(mean_squared_error(test_df['TARGET_SPREAD'], test_df['ML_SPREAD']))

    eval_spread_sd = float(np.std(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'], ddof=1))
    eval_total_sd = float(np.std(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'], ddof=1))
    eval_spread_mae = float(np.mean(np.abs(test_df['TARGET_SPREAD'] - test_df['ML_SPREAD'])))
    eval_total_mae = float(np.mean(np.abs(test_df['TARGET_TOTAL_PTS'] - test_df['ML_TOTAL'])))

    # 3. Strictly Out-of-Sample Brier Evaluation
    oof_train_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        train_df[spread_feats],
        train_df['TARGET_SPREAD'],
        cv=5
    )
    y_train_win = (train_df['TARGET_SPREAD'] > 0).astype(int)
    eval_calibrator = LogisticRegression(fit_intercept=False)
    eval_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_train_spread}), y_train_win)

    y_test_win = (test_df['TARGET_SPREAD'] > 0).astype(int)
    oof_probs = eval_calibrator.predict_proba(test_df[['ML_SPREAD']])[:, 1]
    oof_brier = float(brier_score_loss(y_test_win, oof_probs))

    # 4. Production Fit (Recency-Weighted Totals + Full Spread Fit + OOF Heavy-Tail Calibration)
    prod_spread = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp))
    prod_spread.fit(df[spread_feats], df['TARGET_SPREAD'])

    w_all = make_recency_weights(df['SEASON'])
    prod_total = fit_weighted_ridge_pipeline(df[total_feats], df['TARGET_TOTAL_PTS'], alphas_tot, w_all)

    oof_prod_spread = cross_val_predict(
        make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_sp)),
        df[spread_feats],
        df['TARGET_SPREAD'],
        cv=5
    )

    oof_prod_total = np.zeros(len(df), dtype=float)
    kf = KFold(n_splits=5, shuffle=False)
    for tr_idx, va_idx in kf.split(df):
        fold_tot = fit_weighted_ridge_pipeline(
            df.iloc[tr_idx][total_feats],
            df.iloc[tr_idx]['TARGET_TOTAL_PTS'],
            alphas_tot,
            w_all[tr_idx]
        )
        oof_prod_total[va_idx] = fold_tot.predict(df.iloc[va_idx][total_feats])

    prod_spread_sd = float(np.std(df['TARGET_SPREAD'].values - oof_prod_spread, ddof=1))
    prod_total_sd = float(np.std(df['TARGET_TOTAL_PTS'].values - oof_prod_total, ddof=1))

    tail_stats = fit_heavy_tail_distributions(df, oof_prod_spread, oof_prod_total)
    mkt_weights = learn_market_weights()
    inj_multipliers = learn_injury_multipliers()
    period_stats = train_and_evaluate_period_models(df, eval_total, oof_prod_total)

    y_all_win = (df['TARGET_SPREAD'] > 0).astype(int)
    prob_calibrator = LogisticRegression(fit_intercept=False)
    prob_calibrator.fit(pd.DataFrame({'ML_SPREAD': oof_prod_spread}), y_all_win)

    with open(config.MODELS_DIR / 'model_spread.pkl', 'wb') as f:
        pickle.dump(prod_spread, f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'wb') as f:
        pickle.dump(prod_total, f)
    with open(config.MODELS_DIR / 'model_win_prob.pkl', 'wb') as f:
        pickle.dump(prob_calibrator, f)

    calib_stats = {
        'eval_spread_sd': round(eval_spread_sd, 3),
        'eval_total_sd': round(eval_total_sd, 3),
        'prod_spread_sd': round(prod_spread_sd, 3),
        'prod_total_sd': round(prod_total_sd, 3),
        'eval_spread_mae': round(eval_spread_mae, 3),
        'eval_total_mae': round(eval_total_mae, 3),
        'oof_brier': round(oof_brier, 5),
        'n_prod_games': int(len(df)),
        **tail_stats,
        **mkt_weights,
        **inj_multipliers,
        **period_stats
    }
    with open(config.MODELS_DIR / 'calibration_stats.json', 'w', encoding='utf-8') as f:
        json.dump(calib_stats, f, indent=2)

    report_path = config.REPORTS_DIR / "model_evaluation.md"
    with open(report_path, "w") as f:
        f.write("# NBA v6.0 True Calibration & Market-Weight Evaluation\n\n")
        f.write(f"**Out-of-Sample Training:** {', '.join(config.TRAIN_SEASONS)} ({len(train_df)} real games)\n")
        f.write(f"**Out-of-Sample Holdout:** {', '.join(config.TEST_SEASONS)} ({len(test_df)} real games)\n")
        f.write(f"**Production Fit Total:** {len(df)} real NBA games through yesterday *(Totals 2.5x recency-weighted)*\n\n")
        f.write("### Direct Point Spread / Margin (RMSE & Student-t Tails)\n")
        f.write(f"- **Naive Baseline:** {b_spd_rmse:.2f} points\n")
        f.write(f"- **Spread Model:** {m_spd_rmse:.2f} points (MAE: {eval_spread_mae:.2f} | OOF SD: {prod_spread_sd:.2f})\n")
        f.write(f"- **Fitted Student-t:** `df = {tail_stats['sp_df']}` | `scale = {tail_stats['sp_scale']}`\n\n")
        f.write("### Winsorized Orthogonal Totals (Reg Student-t + OT Mixture)\n")
        f.write(f"- **Naive Baseline:** {b_tot_rmse:.2f} points\n")
        f.write(f"- **Total Model:** {m_tot_rmse:.2f} points (MAE: {eval_total_mae:.2f} | OOF SD: {prod_total_sd:.2f})\n")
        f.write(f"- **OT Mixture ({tail_stats['n_ot_games']} OT games):** `p_ot = {tail_stats['p_ot']*100:.1f}%` | `ot_add = +{tail_stats['ot_mean_add']:.1f} pts` | `reg_df = {tail_stats['reg_tot_df']}` | `reg_scale = {tail_stats['reg_tot_scale']}` | `ot_sd = {tail_stats['ot_tot_sd']}`\n")
        f.write(f"- **+15 pt Right-Tail Log-Loss:** Gaussian `{tail_stats['ll_gauss_tail15']}` vs OT-Mixture `{tail_stats['ll_mix_tail15']}`\n\n")
        f.write("### Dedicated Period Totals (`1Q_TOT` & `1H_TOT` RidgeCV Gate)\n")
        f.write(f"- **Period Sample:** {period_stats['n_period_games']} real games\n")
        f.write(f"- **1Q Total (`2025-26`):** Naive `0.258*TOT` RMSE `{period_stats['q1_naive_rmse']}` vs Ridge `{period_stats['q1_eval_rmse']}` (Active: `{period_stats['q1_model_active']}` | MAE: `{period_stats['q1_eval_mae']}` | OOF SD: `{period_stats['q1_tot_sd']}` | t df=`{period_stats['q1_tot_df']}`, scale=`{period_stats['q1_tot_scale']}`)\n")
        f.write(f"- **1H Total (`2025-26`):** Naive `0.508*TOT` RMSE `{period_stats['h1_naive_rmse']}` vs Ridge `{period_stats['h1_eval_rmse']}` (Active: `{period_stats['h1_model_active']}` | MAE: `{period_stats['h1_eval_mae']}` | OOF SD: `{period_stats['h1_tot_sd']}` | t df=`{period_stats['h1_tot_df']}`, scale=`{period_stats['h1_tot_scale']}`)\n\n")
        f.write("### Empirical Injury Replacement Multipliers (Ridge Bayesian Closed-Form)\n")
        f.write(f"- **Sample:** {inj_multipliers['n_inj_games']} games with lineup adjustments\n")
        f.write(f"- **Spread Multiplier:** `k_sp = {inj_multipliers['mult_spread_inj']}` *(RMSE raw: `{inj_multipliers['spread_inj_rmse_raw']}` -> adj: `{inj_multipliers['spread_inj_rmse_adj']}`)*\n")
        f.write(f"- **Total Multiplier:** `k_tot = {inj_multipliers['mult_total_inj']}` *(RMSE raw: `{inj_multipliers['total_inj_rmse_raw']}` -> adj: `{inj_multipliers['total_inj_rmse_adj']}`)*\n\n")
        f.write("### Learned 5-Fold CV Market-vs-Model Weights (Real Vegas Lines)\n")
        f.write(f"- **Spread (`n={mkt_weights['n_sp_lines']}`):** `w_sp = {mkt_weights['w_sp']}` *(MSE Book: `{mkt_weights['sp_mse_book']}` -> Blend: `{mkt_weights['sp_mse_blend']}`)* | Diagnostic: Same-SU `{mkt_weights['w_sp_same_su']}` vs SU-Flip `{mkt_weights['w_sp_su_flip']}`\n")
        f.write(f"- **Totals (`n={mkt_weights['n_tot_lines']}`, v2.5+):** `w_tot = {mkt_weights['w_tot']}` *(MSE Book: `{mkt_weights['tot_mse_book']}` -> Blend: `{mkt_weights['tot_mse_blend']}`)*\n")
        f.write(f"- **Moneyline (`n={mkt_weights['n_ml_lines']}`):** `w_ml = {mkt_weights['w_ml']}` *(Log-Loss Book: `{mkt_weights['ml_ll_book']}` -> Blend: `{mkt_weights['ml_ll_blend']}`)*\n\n")
        f.write("### Empirical Win Probability Calibration\n")
        f.write(f"- **Out-of-Sample Brier Score:** {oof_brier:.4f}\n\n")
        f.write(f"*Learned Alphas -> Spread: {prod_spread.named_steps['ridgecv'].alpha_:.1f} | Total: {prod_total.named_steps['ridgecv'].alpha_:.1f}*\n")

    print(
        f"v6.0 Models trained ({len(df)} games) | Spread RMSE: {m_spd_rmse:.2f} (t df={tail_stats['sp_df']}) | "
        f"Total RMSE: {m_tot_rmse:.2f} (OT={tail_stats['p_ot']*100:.1f}%) | "
        f"Inj Multipliers: SP={inj_multipliers['mult_spread_inj']}, TOT={inj_multipliers['mult_total_inj']} | "
        f"Learned w: SP={mkt_weights['w_sp']}, TOT={mkt_weights['w_tot']}, ML={mkt_weights['w_ml']}"
    )


if __name__ == "__main__":
    train_and_evaluate()
