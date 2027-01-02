import json
import math
import re
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, norm, poisson, t as student_t

import config

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_SERIES_API = "https://api.elections.kalshi.com/trade-api/v2/series"
POLY_API = "https://gamma-api.polymarket.com/events"
POLY_CLOB_BOOKS_API = "https://clob.polymarket.com/books"

KALSHI_TAKER_BASE = 0.07
KALSHI_MAKER_BASE = 0.0175
POLY_TAKER_RATE = 0.05
MIN_POLY_NOTIONAL = 2.0

PROP_KELLY_MULT = 0.04
MIN_PROP_UNIT = 0.25
MAX_PROP_UNIT = 0.50
REAL_MONEY_MIN_EV_C = 4.5
REAL_MONEY_MAX_PX_C = 68.0
MAX_PROPS_PER_GAME = 2
PRIOR_3PA_COUNT = 35.0

# --- AUTO-PROMOTION GATE FOR 1Q_TOT ---
Q1_MIN_GRADED_N = 35
Q1_MIN_WIN_PCT = 55.0
Q1_MIN_ROI_PCT = 5.0
Q1_PROMO_UNIT = 0.25

# --- PORTFOLIO PROPS RISK BUDGETING & CORRELATION DISCOUNTING ---
MAX_SLATE_PROPS_UNITS = 2.50
CROSS_MKT_PROP_DISCOUNT = 0.85
SAME_GAME_PROP_DISCOUNT = 0.90
MIN_SCALED_PROP_UNIT = 0.15

OVERDISPERSION_PRIOR = {
    'FG3M': 1.32,
    'REB': 1.25,
    'AST': 1.28,
}

RATE_BLEND_WEIGHTS = {
    'PTS': (0.50, 0.50),
    'REB': (0.60, 0.40),
    'AST': (0.60, 0.40),
    'PRA': (0.55, 0.45),
    'FG3A': (0.60, 0.40),
}

PROP_SERIES = {
    'KXNBAPTS': 'PTS',
    'KXNBAREB': 'REB',
    'KXNBAAST': 'AST',
    'KXNBA3PT': 'FG3M',
    'KXNBAPRA': 'PRA',
}

PERIOD_WATCH_SERIES = {
    '1H_TOT': 'KXNBA1HTOTAL',
    '1Q_TOT': 'KXNBA1QTOTAL',
}

TEAM_ABBR_MAP = {
    'GS': 'GSW', 'GSW': 'GSW', 'NY': 'NYK', 'NYK': 'NYK',
    'NO': 'NOP', 'NOP': 'NOP', 'SA': 'SAS', 'SAS': 'SAS',
    'WSH': 'WAS', 'WAS': 'WAS', 'UTAH': 'UTA', 'UTA': 'UTA',
    'PHO': 'PHX', 'PHX': 'PHX', 'BK': 'BKN', 'BKN': 'BKN',
    'CHO': 'CHA', 'CHA': 'CHA'
}

NAME_TO_ABB = {
    'hawks': 'ATL', 'atlanta': 'ATL', 'celtics': 'BOS', 'boston': 'BOS',
    'nets': 'BKN', 'brooklyn': 'BKN', 'hornets': 'CHA', 'charlotte': 'CHA',
    'bulls': 'CHI', 'chicago': 'CHI', 'cavaliers': 'CLE', 'cavs': 'CLE', 'cleveland': 'CLE',
    'mavericks': 'DAL', 'mavs': 'DAL', 'dallas': 'DAL', 'nuggets': 'DEN', 'denver': 'DEN',
    'pistons': 'DET', 'detroit': 'DET', 'warriors': 'GSW', 'golden state': 'GSW',
    'rockets': 'HOU', 'houston': 'HOU', 'pacers': 'IND', 'indiana': 'IND',
    'clippers': 'LAC', 'lakers': 'LAL', 'grizzlies': 'MEM', 'memphis': 'MEM',
    'heat': 'MIA', 'miami': 'MIA', 'bucks': 'MIL', 'milwaukee': 'MIL',
    'timberwolves': 'MIN', 'wolves': 'MIN', 'minnesota': 'MIN',
    'pelicans': 'NOP', 'new orleans': 'NOP', 'knicks': 'NYK', 'new york': 'NYK',
    'thunder': 'OKC', 'oklahoma city': 'OKC', 'magic': 'ORL', 'orlando': 'ORL',
    '76ers': 'PHI', 'sixers': 'PHI', 'philadelphia': 'PHI', 'suns': 'PHX', 'phoenix': 'PHX',
    'trail blazers': 'POR', 'blazers': 'POR', 'portland': 'POR', 'kings': 'SAC', 'sacramento': 'SAC',
    'spurs': 'SAS', 'san antonio': 'SAS', 'raptors': 'TOR', 'toronto': 'TOR',
    'jazz': 'UTA', 'utah': 'UTA', 'wizards': 'WAS', 'washington': 'WAS'
}

CANONICAL_NAME_ALIASES = {
    'alexandre sarr': 'alex sarr',
    'nicolas claxton': 'nic claxton',
    'carlton carrington': 'bub carrington',
    'herbert jones': 'herb jones',
    'kenyon martin jr': 'kj martin',
    'ronald holland ii': 'ron holland ii',
}

SUFFIX_STRIP_PATTERN = re.compile(r'\b(jr|sr|ii|iii|iv|v)$')

SORTED_TEAM_PATTERNS = [
    (re.compile(r'\b' + re.escape(k) + r'\b'), v)
    for k, v in sorted(NAME_TO_ABB.items(), key=lambda kv: len(kv[0]), reverse=True)
]
POLY_SUBMARKET_EXCLUDES = ('1h', 'half', 'quarter', '1q', '2q', '3q', '4q', 'team total')


def load_calibration_params() -> dict:
    cal = {
        'prod_total_sd': 16.22,
        'w_sp': 0.40,
        'w_sp_same_su': 0.45,
        'w_sp_su_flip': 0.20,
        'w_tot': 0.45,
        'q1_tot_sd': 8.0,
        'q1_tot_df': 24.0,
        'q1_tot_scale': 7.8,
        'h1_tot_sd': 11.2,
        'h1_tot_df': 24.0,
        'h1_tot_scale': 10.9,
    }
    p = config.MODELS_DIR / "calibration_stats.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k in list(cal.keys()):
                if d.get(k) is not None:
                    cal[k] = float(d[k])
        except Exception:
            pass
    cal['prod_total_sd'] = max(cal['prod_total_sd'], 12.0)
    cal['q1_tot_df'] = max(cal['q1_tot_df'], 4.0)
    cal['q1_tot_scale'] = max(cal['q1_tot_scale'], 5.0)
    cal['h1_tot_df'] = max(cal['h1_tot_df'], 4.0)
    cal['h1_tot_scale'] = max(cal['h1_tot_scale'], 7.5)
    for wk in ('w_sp', 'w_sp_same_su', 'w_sp_su_flip', 'w_tot'):
        cal[wk] = float(np.clip(cal[wk], 0.05, 0.85))
    return cal


def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)


def normalize_name(name: str) -> str:
    if not name:
        return ''
    nfkd = unicodedata.normalize('NFKD', str(name))
    ascii_only = ''.join(ch for ch in nfkd if not unicodedata.combining(ch))
    normed = ' '.join(re.sub(r'[^a-z0-9\s]', '', ascii_only.lower()).split())
    return CANONICAL_NAME_ALIASES.get(normed, normed)


def strip_name_suffix(norm_name: str) -> str:
    return SUFFIX_STRIP_PATTERN.sub('', norm_name).strip()


def match_team_name(text: str) -> str:
    t = str(text).lower().strip()
    for pat, abb in SORTED_TEAM_PATTERNS:
        if pat.search(t):
            return abb
    return normalize_team(t) if len(t) <= 4 else ''


def extract_teams_from_text(text: str) -> list[str]:
    t = str(text).lower().strip()
    hits = []
    for pat, abb in SORTED_TEAM_PATTERNS:
        for m in pat.finditer(t):
            hits.append((m.start(), abb))
    hits.sort(key=lambda x: x[0])
    return list(dict.fromkeys(abb for _, abb in hits))


def safe_px(val) -> float:
    try:
        if val is None or val == '':
            return np.nan
        f = float(val)
        return f if 0.0 <= f <= 1.0 else np.nan
    except Exception:
        return np.nan


def parse_json_list_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            p = json.loads(val)
            return p if isinstance(p, list) else []
        except Exception:
            return []
    return []


def create_session() -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({'User-Agent': 'Mozilla/5.0'})
    return s


def fit_bayes_weights(log_path) -> tuple[float, dict]:
    """Learns regularized Brier-optimal model-vs-market Bayes weight bounded cleanly to [0.25, 0.55]."""
    default_w = 0.40
    cat_weights = {f"PROP_{sk}": default_w for sk in PROP_SERIES.values()}
    if not log_path.exists():
        return default_w, cat_weights
    try:
        df = pd.read_csv(log_path)
        if df.empty or 'RESULT' not in df.columns or 'CATEGORY' not in df.columns:
            return default_w, cat_weights
        p_df = df[df['CATEGORY'].astype(str).str.startswith('PROP_') & df['RESULT'].isin(['WIN', 'LOSS'])].copy()
        if len(p_df) < 25:
            return default_w, cat_weights

        pm = p_df['P_MODEL'].astype(float).values / 100.0
        pp = p_df['P_POST'].astype(float).values / 100.0
        if 'MARKET_MID' in p_df.columns:
            mm_raw = pd.to_numeric(p_df['MARKET_MID'], errors='coerce').values / 100.0
            mm_fallback = np.clip((pp - 0.40 * pm) / 0.60, 0.15, 0.85)
            mm = np.where(np.isnan(mm_raw), mm_fallback, mm_raw)
        else:
            mm = np.clip((pp - 0.40 * pm) / 0.60, 0.15, 0.85)
        y = (p_df['RESULT'] == 'WIN').astype(float).values

        grid = np.linspace(0.25, 0.55, 13)

        def best_w(mask, anchor_w: float, reg: float = 0.008) -> float:
            pm_s, mm_s, y_s = pm[mask], mm[mask], y[mask]
            if len(y_s) < 25:
                return anchor_w
            losses = [float(np.mean((w * pm_s + (1.0 - w) * mm_s - y_s) ** 2)) + reg * ((w - anchor_w) ** 2) for w in grid]
            return round(float(grid[int(np.argmin(losses))]), 3)

        global_w = best_w(np.ones(len(y), dtype=bool), default_w, reg=0.008)
        for cat in cat_weights:
            c_mask = (p_df['CATEGORY'].astype(str) == cat).values
            cat_weights[cat] = best_w(c_mask, global_w, reg=0.012)
        return global_w, cat_weights
    except Exception:
        return default_w, cat_weights


def load_performance_gates(log_path) -> tuple[set[tuple[str, str]], bool, int]:
    """
    Dynamically blocks real-money prop (CATEGORY, ACTION) slices with n>=20 and negative ROI
    (keeping them active in Paper Watch!), and auto-gates 1Q_TOT real-money promotion at n>=35.
    """
    blocked_slices = set()
    q1_rm_active = False
    q1_n = 0
    if not log_path.exists():
        return blocked_slices, q1_rm_active, q1_n
    try:
        df = pd.read_csv(log_path)
        if df.empty or 'RESULT' not in df.columns or 'CATEGORY' not in df.columns:
            return blocked_slices, q1_rm_active, q1_n
        graded = df[df['RESULT'].isin(['WIN', 'LOSS'])].copy()
        if graded.empty:
            return blocked_slices, q1_rm_active, q1_n

        props = graded[graded['CATEGORY'].astype(str).str.startswith('PROP_')].copy()
        if not props.empty and 'ACTION' in props.columns and 'PNL' in props.columns:
            for (cat, act), grp in props.groupby(['CATEGORY', 'ACTION']):
                if len(grp) >= 20:
                    pnl = float(grp['PNL'].sum())
                    risked = float((pd.to_numeric(grp['PRICE_C'], errors='coerce') / 100.0).sum())
                    roi = (pnl / risked * 100.0) if risked > 0 else 0.0
                    if roi < 0.0:
                        blocked_slices.add((str(cat), str(act)))

        q1 = graded[graded['CATEGORY'].astype(str) == '1Q_TOT'].copy()
        q1_n = len(q1)
        if q1_n >= Q1_MIN_GRADED_N and 'PNL' in q1.columns:
            w = int((q1['RESULT'] == 'WIN').sum())
            win_pct = (w / q1_n) * 100.0
            pnl = float(q1['PNL'].sum())
            risked = float((pd.to_numeric(q1['PRICE_C'], errors='coerce') / 100.0).sum())
            roi = (pnl / risked * 100.0) if risked > 0 else 0.0
            if win_pct >= Q1_MIN_WIN_PCT and roi >= Q1_MIN_ROI_PCT:
                q1_rm_active = True
    except Exception:
        pass
    return blocked_slices, q1_rm_active, q1_n


def fit_overdispersion_priors(p_df: pd.DataFrame) -> dict:
    """Fits empirical variance-to-mean ratios for FG3M/REB/AST from rotation player box scores."""
    learned = dict(OVERDISPERSION_PRIOR)
    if p_df.empty:
        return learned
    rot = p_df[pd.to_numeric(p_df['MIN'], errors='coerce').fillna(0.0) >= 18.0].copy()
    if len(rot) < 500:
        return learned
    for sk, prior_val in OVERDISPERSION_PRIOR.items():
        if sk not in rot.columns:
            continue
        ratios = []
        for _, grp in rot.groupby(['NORM_NAME', 'TEAM_ABBREVIATION']):
            if len(grp) < 8:
                continue
            vals = pd.to_numeric(grp[sk], errors='coerce').dropna().values
            if len(vals) < 8:
                continue
            mu = float(np.mean(vals))
            if mu >= 0.8:
                var = float(np.var(vals, ddof=1))
                ratios.append(float(np.clip(var / mu, 0.80, 2.50)))
        if len(ratios) >= 40:
            emp_med = float(np.median(ratios))
            blended = 0.70 * emp_med + 0.30 * prior_val
            learned[sk] = round(float(np.clip(blended, 1.05, 1.85)), 3)
    return learned


def fetch_kalshi_fees(session: requests.Session, series: str) -> tuple[float, float]:
    try:
        r = session.get(f"{KALSHI_SERIES_API}/{series}", timeout=5)
        if r.status_code == 200:
            s_obj = r.json().get('series', {}) or {}
            ft = str(s_obj.get('fee_type', 'quadratic_with_maker_fees')).lower()
            mult = float(s_obj.get('fee_multiplier', 1.0) or 1.0)
            if ft == 'flat':
                return 0.0, 0.0
            taker = KALSHI_TAKER_BASE * mult
            maker = 0.035 * mult if 'combo_maker' in ft else (KALSHI_MAKER_BASE * mult if 'maker' in ft else 0.0)
            return taker, maker
    except Exception:
        pass
    return KALSHI_TAKER_BASE, KALSHI_MAKER_BASE


def fetch_kalshi_markets(session: requests.Session, series: str, date_code: str, max_pages: int = 14) -> list:
    matched, cursor = [], None
    for _ in range(max_pages):
        params = {'status': 'open', 'series_ticker': series, 'mve_filter': 'exclude', 'limit': 200}
        if cursor:
            params['cursor'] = cursor
        try:
            r = session.get(KALSHI_API, params=params, timeout=7)
            if r.status_code == 429:
                time.sleep(0.5)
                continue
            if r.status_code != 200:
                break
            payload = r.json()
            markets = payload.get('markets', []) or []
            for m in markets:
                if date_code in str(m.get('event_ticker', '')).upper():
                    matched.append(m)
            cursor = payload.get('cursor')
            if not cursor or not markets:
                break
        except Exception:
            break
    return matched


def get_bbo(m: dict) -> tuple[float, float, float, float]:
    yb, ya = safe_px(m.get('yes_bid_dollars')), safe_px(m.get('yes_ask_dollars'))
    nb, na = safe_px(m.get('no_bid_dollars')), safe_px(m.get('no_ask_dollars'))
    if pd.isna(na) and pd.notna(yb):
        na = round(1.0 - yb, 4)
    if pd.isna(nb) and pd.notna(ya):
        nb = round(1.0 - ya, 4)
    if pd.isna(ya) and pd.notna(nb):
        ya = round(1.0 - nb, 4)
    if pd.isna(yb) and pd.notna(na):
        yb = round(1.0 - na, 4)
    return yb, ya, nb, na


def calc_prop_kelly_u(p_post: float, all_in_cost: float) -> float:
    if all_in_cost <= 0.01 or all_in_cost >= 0.99 or p_post <= all_in_cost:
        return 0.0
    full_k = (p_post - all_in_cost) / (1.0 - all_in_cost)
    raw_u = PROP_KELLY_MULT * full_k * 100.0
    return round(min(MAX_PROP_UNIT, max(MIN_PROP_UNIT, raw_u)), 2)


def eval_prop_side(
    p_model_yes: float, yb: float, ya: float, nb: float, na: float,
    taker_r: float, maker_r: float, label_yes: str, label_no: str,
    bayes_w: float = 0.40, min_ev_c: float = 3.5,
    min_px: float = 0.30, max_px: float = 0.74,
    max_limit_spread: float = 0.04, allow_buy: bool = True, allow_limit: bool = True
) -> dict | None:
    best = None
    for side_code, lbl, p_raw, bid, ask in [('YES', label_yes, p_model_yes, yb, ya), ('NO', label_no, 1.0 - p_model_yes, nb, na)]:
        if pd.isna(ask) or ask < min_px or ask > max_px:
            continue
        if pd.isna(bid) or bid < (min_px - 0.05):
            continue
        spread = ask - bid
        if spread < 0 or spread > 0.05:
            continue
        mid = (ask + bid) / 2.0
        if abs(p_raw - mid) > 0.22:
            continue
        p = bayes_w * p_raw + (1.0 - bayes_w) * mid

        taker_fee = taker_r * ask * (1.0 - ask)
        taker_ev = p - ask - taker_fee

        limit_px = round(bid + 0.01, 2) if spread >= 0.02 else round(bid, 2)
        if spread >= 0.02:
            limit_px = min(limit_px, round(ask - 0.01, 2))
        maker_fee = maker_r * limit_px * (1.0 - limit_px)
        maker_ev = p - limit_px - maker_fee

        if allow_buy and taker_ev >= (min_ev_c / 100.0) and spread <= 0.03:
            act, ev_use, px_use, fee_use = 'BUY', taker_ev, ask, taker_fee
        elif allow_limit and maker_ev >= (min_ev_c / 100.0) and spread <= max_limit_spread:
            act, ev_use, px_use, fee_use = 'LIMIT', maker_ev, limit_px, maker_fee
        else:
            continue

        if best is None or ev_use > best['ev_f']:
            kelly_u = calc_prop_kelly_u(p, px_use + fee_use)
            best = {
                'action': act, 'side_code': side_code, 'label': lbl,
                'px_c': round(px_use * 100, 1), 'ask_c': round(ask * 100, 1),
                'bid_c': round(bid * 100, 1), 'fee_c': round(fee_use * 100, 2),
                'mid_c': round(mid * 100, 2),
                'ev_c': round(ev_use * 100, 1), 'ev_f': ev_use,
                'p_model': round(p_raw * 100, 1), 'p_post': round(p * 100, 1),
                'kelly_u': kelly_u, 'spread_c': round(spread * 100, 1)
            }
    return best


def discrete_prob_ge(stat_key: str, threshold: int, mu: float, emp_sd: float, n_games: int = 10, disp_map: dict = None) -> float:
    if mu <= 0.05:
        return 0.01
    if threshold <= 0:
        return 0.99
    priors = disp_map if disp_map is not None else OVERDISPERSION_PRIOR
    if stat_key in priors:
        disp_prior = priors[stat_key]
        emp_var = max(emp_sd ** 2, 0.0)
        prior_var = disp_prior * mu
        w_emp = min(max(n_games, 0), 20) / (min(max(n_games, 0), 20) + 12.0)
        var_blend = w_emp * emp_var + (1.0 - w_emp) * prior_var
        min_var = (1.15 if stat_key == 'FG3M' else 1.06) * mu
        var_final = max(var_blend, min_var)
        if var_final <= mu * 1.01:
            return float(np.clip(poisson.sf(threshold - 1, mu), 0.01, 0.99))
        r = (mu ** 2) / (var_final - mu)
        p = mu / var_final
        return float(np.clip(nbinom.sf(threshold - 1, r, p), 0.01, 0.99))

    floor_sd = math.sqrt(max(mu, 1.0) * (2.2 if stat_key == 'PTS' else 2.7))
    sd = max(0.65 * emp_sd + 0.35 * floor_sd, 2.5)
    return float(np.clip(norm.sf(threshold - 0.5, loc=mu, scale=sd), 0.01, 0.99))


def build_opponent_stat_factors(t_26: pd.DataFrame) -> dict:
    if t_26.empty:
        return {}
    opp = t_26[['GAME_ID', 'TEAM_ABBREVIATION', 'PTS', 'REB', 'AST', 'FG3M']].copy().rename(columns={
        'TEAM_ABBREVIATION': 'OPP_OFF_TEAM',
        'PTS': 'OPP_PTS_ALW', 'REB': 'OPP_REB_ALW',
        'AST': 'OPP_AST_ALW', 'FG3M': 'OPP_FG3M_ALW'
    })
    merged = pd.merge(t_26[['GAME_ID', 'GAME_DATE_STR', 'TEAM_ABBREVIATION']], opp, on='GAME_ID', how='inner')
    merged = merged[merged['TEAM_ABBREVIATION'] != merged['OPP_OFF_TEAM']].reset_index(drop=True)
    if merged.empty:
        return {}

    lg_pts = max(float(merged['OPP_PTS_ALW'].mean()), 100.0)
    lg_reb = max(float(merged['OPP_REB_ALW'].mean()), 35.0)
    lg_ast = max(float(merged['OPP_AST_ALW'].mean()), 20.0)
    lg_fg3m = max(float(merged['OPP_FG3M_ALW'].mean()), 10.0)

    factors = {}
    for t_abb, grp in merged.groupby('TEAM_ABBREVIATION'):
        if len(grp) < 5:
            continue
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        l15 = grp.head(15)

        def shrunk_mult(col: str, lg_avg: float, lo: float = 0.93, hi: float = 1.07) -> float:
            val = 0.60 * float(l15[col].mean()) + 0.40 * float(grp[col].mean())
            ratio = val / lg_avg
            return float(np.clip(1.0 + 0.50 * (ratio - 1.0), lo, hi))

        m_pts = shrunk_mult('OPP_PTS_ALW', lg_pts)
        m_reb = shrunk_mult('OPP_REB_ALW', lg_reb)
        m_ast = shrunk_mult('OPP_AST_ALW', lg_ast)
        m_fg3m = shrunk_mult('OPP_FG3M_ALW', lg_fg3m, lo=0.92, hi=1.08)
        m_pra = float(np.clip(0.65 * m_pts + 0.20 * m_reb + 0.15 * m_ast, 0.93, 1.07))
        factors[t_abb] = {'PTS': m_pts, 'REB': m_reb, 'AST': m_ast, 'FG3M': m_fg3m, 'PRA': m_pra}
    return factors


def load_active_rosters() -> dict[str, set[str]]:
    roster_path = config.PROCESSED_DATA_DIR / "active_rosters_2026.csv"
    active_rosters = {}
    if not roster_path.exists():
        return active_rosters
    try:
        r_df = pd.read_csv(roster_path)
        for _, rr in r_df.iterrows():
            ta = normalize_team(rr.get('TEAM_ABBREVIATION', ''))
            nn = normalize_name(rr.get('PLAYER_NAME', ''))
            if ta and nn:
                s = active_rosters.setdefault(ta, set())
                s.add(nn)
                sn = strip_name_suffix(nn)
                if sn:
                    s.add(sn)
    except Exception:
        pass
    return active_rosters


def build_player_engine_data(today_str: str, inj_df: pd.DataFrame) -> tuple[dict, dict, set, dict, dict, dict]:
    p_path = config.PROCESSED_DATA_DIR / "player_gamelogs_2026.csv"
    t_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not p_path.exists() or not t_path.exists():
        return {}, {}, set(), {}, {}, dict(OVERDISPERSION_PRIOR)

    p_df = pd.read_csv(p_path)
    t_df = pd.read_csv(t_path)
    if p_df.empty or t_df.empty:
        return {}, {}, set(), {}, {}, dict(OVERDISPERSION_PRIOR)

    active_rosters = load_active_rosters()

    p_df['GAME_ID'] = p_df['GAME_ID'].astype(str)
    p_df['GAME_DATE_STR'] = pd.to_datetime(p_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    p_df = p_df[p_df['GAME_DATE_STR'] < today_str].copy()
    p_df['TEAM_ABBREVIATION'] = p_df['TEAM_ABBREVIATION'].map(normalize_team)
    p_df['PRA'] = p_df['PTS'] + p_df['REB'] + p_df['AST']
    if 'FG3M' not in p_df.columns:
        p_df['FG3M'] = 0.0
    if 'FG3A' not in p_df.columns:
        p_df['FG3A'] = p_df['FG3M'] * 2.75
    p_df['NORM_NAME'] = p_df['PLAYER_NAME'].map(normalize_name)

    disp_map = fit_overdispersion_priors(p_df)

    tot_3a = float(p_df['FG3A'].sum())
    tot_3m = float(p_df['FG3M'].sum())
    lg_fg3_pct = float(np.clip(tot_3m / tot_3a, 0.30, 0.42)) if tot_3a > 100.0 else 0.36

    t_df['GAME_ID'] = t_df['GAME_ID'].astype(str)
    t_df['GAME_DATE_STR'] = pd.to_datetime(t_df['GAME_DATE']).dt.strftime('%Y-%m-%d')
    t_df['TEAM_ABBREVIATION'] = t_df['TEAM_ABBREVIATION'].map(normalize_team)
    t_26 = t_df[(t_df['SEASON'] == '2026-27') & (t_df['GAME_DATE_STR'] < today_str)].copy()

    opp_factors = build_opponent_stat_factors(t_26)

    team_last3 = {}
    for t_abb, grp in t_26.groupby('TEAM_ABBREVIATION'):
        gids = list(grp.sort_values('GAME_DATE_STR', ascending=False)['GAME_ID'].unique())
        team_last3[t_abb] = set(gids[:3])

    blocked_players = set()
    out_stars_by_team = {}
    ret_stars_by_team = {}
    q_mates_by_team = {}
    if not inj_df.empty:
        for _, r in inj_df.iterrows():
            st = str(r.get('STATUS', '')).upper()
            t_abb = normalize_team(r.get('TEAM_ABBREVIATION', ''))
            p_raw = str(r.get('PLAYER_NAME', ''))
            n_name = normalize_name(p_raw)
            n_strip = strip_name_suffix(n_name)
            if st in ['OUT', 'DOUBTFUL', 'QUESTIONABLE', 'BAKED IN']:
                blocked_players.add((n_name, t_abb))
                if n_strip:
                    blocked_players.add((n_strip, t_abb))
            if st in ['OUT', 'DOUBTFUL'] and float(r.get('POINT_IMPACT', 0.0) or 0.0) >= 1.5:
                out_stars_by_team.setdefault(t_abb, []).append(n_name)
            if st == 'RETURNING' and float(r.get('RETURN_BOOST', 0.0) or 0.0) >= 0.8:
                ret_stars_by_team.setdefault(t_abb, []).append(n_name)
            if st == 'QUESTIONABLE' and float(r.get('Q_RISK', 0.0) or 0.0) >= 1.8:
                q_mates_by_team.setdefault(t_abb, []).append(p_raw.split()[-1])

    player_gids_map = {}
    for (nn, t_abb), grp in p_df.groupby(['NORM_NAME', 'TEAM_ABBREVIATION']):
        gids = set(grp['GAME_ID'].unique())
        player_gids_map[(nn, t_abb)] = gids
        sn = strip_name_suffix(nn)
        if sn and (sn, t_abb) not in player_gids_map:
            player_gids_map[(sn, t_abb)] = gids

    profiles = {}
    profile_aliases = {}
    for (n_name, t_abb), grp in p_df.groupby(['NORM_NAME', 'TEAM_ABBREVIATION']):
        if t_abb in active_rosters:
            r_set = active_rosters[t_abb]
            if (n_name not in r_set) and (strip_name_suffix(n_name) not in r_set):
                continue
        if len(grp) < 5:
            continue
        grp = grp.sort_values('GAME_DATE_STR', ascending=False)
        l5, l10 = grp.head(5), grp.head(10)
        proj_min = float(0.60 * l5['MIN'].mean() + 0.40 * l10['MIN'].mean())
        if proj_min < 18.0:
            continue
        if len(set(grp['GAME_ID'].unique()) & team_last3.get(t_abb, set())) == 0:
            continue

        stat_mults = {k: 1.0 for k in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']}
        bump_tags = []
        ret_tags = []

        for mate in out_stars_by_team.get(t_abb, []):
            if mate == n_name or strip_name_suffix(mate) == strip_name_suffix(n_name):
                continue
            mate_gids = player_gids_map.get((mate, t_abb)) or player_gids_map.get((strip_name_suffix(mate), t_abb), set())
            wo = grp[~grp['GAME_ID'].isin(mate_gids)]
            wi = grp[grp['GAME_ID'].isin(mate_gids)]
            if len(wo) >= 2 and len(wi) >= 3:
                w = len(wo) / (len(wo) + 6.0)
                for sk in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']:
                    wi_m, wo_m = float(wi[sk].mean()), float(wo[sk].mean())
                    if wi_m > 0.5:
                        stat_mults[sk] *= min(max(1.0 + w * ((wo_m / wi_m) - 1.0), 0.88), 1.22)
                if stat_mults['PTS'] >= 1.05 or stat_mults['AST'] >= 1.07 or stat_mults['REB'] >= 1.07:
                    bump_tags.append(mate.split()[-1].title())

        for ret_star in ret_stars_by_team.get(t_abb, []):
            if ret_star == n_name or strip_name_suffix(ret_star) == strip_name_suffix(n_name):
                continue
            mate_gids = player_gids_map.get((ret_star, t_abb)) or player_gids_map.get((strip_name_suffix(ret_star), t_abb), set())
            wi = grp[grp['GAME_ID'].isin(mate_gids)]
            wo = grp[~grp['GAME_ID'].isin(mate_gids)]
            if len(wi) >= 3 and len(wo) >= 2:
                sh_l10 = len(l10[l10['GAME_ID'].isin(mate_gids)]) / max(len(l10), 1)
                sh_seas = len(wi) / max(len(grp), 1)
                already_priced = 0.60 * sh_l10 + 0.40 * sh_seas
                w = (len(wi) / (len(wi) + 6.0)) * max(0.0, 1.0 - already_priced)
                if w > 0.05:
                    moved = False
                    for sk in ['PTS', 'REB', 'AST', 'FG3M', 'PRA']:
                        wo_m, wi_m = float(wo[sk].mean()), float(wi[sk].mean())
                        if wo_m > 0.5:
                            ratio = 1.0 + w * ((wi_m / wo_m) - 1.0)
                            ratio_c = min(max(ratio, 0.86), 1.14)
                            stat_mults[sk] *= ratio_c
                            if abs(ratio_c - 1.0) >= 0.04:
                                moved = True
                    if moved:
                        ret_tags.append(ret_star.split()[-1].title())

        l10_min_sum = max(float(l10['MIN'].sum()), 1.0)
        seas_min_sum = max(float(grp['MIN'].sum()), 1.0)
        recent_min_mean = max(float(grp.head(15)['MIN'].mean()), 1.0)
        min_scale = min(max(proj_min / recent_min_mean, 0.80), 1.30)

        stats = {}
        for sk in ['PTS', 'REB', 'AST', 'PRA']:
            w_l10, w_s = RATE_BLEND_WEIGHTS[sk]
            rate_l10 = float(l10[sk].sum()) / l10_min_sum
            rate_seas = float(grp[sk].sum()) / seas_min_sum
            mu = proj_min * (w_l10 * rate_l10 + w_s * rate_seas)
            mu_adj = mu * min(max(stat_mults[sk], 0.82), 1.25)
            raw_sd = float(grp.head(15)[sk].std(ddof=1)) if len(grp) >= 4 else max(mu * 0.45, 1.5)
            stats[sk] = (mu_adj, raw_sd * min_scale, len(grp))

        w_3a_l10, w_3a_s = RATE_BLEND_WEIGHTS['FG3A']
        fg3a_l10_r = float(l10['FG3A'].sum()) / l10_min_sum
        fg3a_s_r = float(grp['FG3A'].sum()) / seas_min_sum
        proj_fg3a = proj_min * (w_3a_l10 * fg3a_l10_r + w_3a_s * fg3a_s_r)
        p_fg3m_sum = float(grp['FG3M'].sum())
        p_fg3a_sum = float(grp['FG3A'].sum())
        shrunk_3p_pct = (p_fg3m_sum + PRIOR_3PA_COUNT * lg_fg3_pct) / (p_fg3a_sum + PRIOR_3PA_COUNT)
        mu_3m = proj_fg3a * shrunk_3p_pct * min(max(stat_mults['FG3M'], 0.82), 1.25)
        raw_3m_sd = float(grp.head(15)['FG3M'].std(ddof=1)) if len(grp) >= 4 else math.sqrt(max(mu_3m, 0.2) * disp_map.get('FG3M', 1.32))
        stats['FG3M'] = (mu_3m, raw_3m_sd * min_scale, len(grp))

        key = (n_name, t_abb)
        profiles[key] = {
            'display_name': str(grp.iloc[0]['PLAYER_NAME']),
            'base_min': proj_min,
            'stats': stats,
            'bump_tags': list(dict.fromkeys(bump_tags)),
            'ret_tags': list(dict.fromkeys(ret_tags))
        }
        s_name = strip_name_suffix(n_name)
        if s_name and (s_name, t_abb) not in profile_aliases:
            profile_aliases[(s_name, t_abb)] = key

    return profiles, profile_aliases, blocked_players, opp_factors, q_mates_by_team, disp_map


def extract_prop_meta(m: dict, pair: tuple[str, str], profiles: dict, profile_aliases: dict) -> tuple[str, str, str, int] | None:
    title = str(m.get('title', '') or m.get('yes_sub_title', '') or '')
    yes_sub = str(m.get('yes_sub_title', '') or '')
    player_raw = ''
    if ':' in title:
        player_raw = title.split(':', 1)[0].strip()
    elif ':' in yes_sub:
        player_raw = yes_sub.split(':', 1)[0].strip()
    if not player_raw:
        return None
    n_name = normalize_name(player_raw)
    s_name = strip_name_suffix(n_name)

    matched_key = None
    for t_cand in pair:
        if (n_name, t_cand) in profiles:
            matched_key = (n_name, t_cand)
            break
        if (s_name, t_cand) in profile_aliases:
            matched_key = profile_aliases[(s_name, t_cand)]
            break
    if matched_key is None:
        return None

    fs = m.get('floor_strike')
    if fs is not None and fs != '':
        try:
            thr = math.floor(float(fs)) + 1
        except Exception:
            return None
    else:
        tm = re.search(r'(\d+)\+', title + ' ' + yes_sub)
        if not tm:
            return None
        thr = int(tm.group(1))
    return matched_key[0], matched_key[1], profiles[matched_key]['display_name'], thr


def fetch_polymarket_ladders(session: requests.Session, today_str: str) -> dict:
    book = {'spread': {}, 'total': {}}
    pending, token_ids = [], []
    try:
        r = session.get(POLY_API, params={'tag_slug': 'nba', 'active': 'true', 'closed': 'false', 'limit': 100}, timeout=8)
        if r.status_code != 200:
            return book
        for ev in r.json():
            slug = str(ev.get('slug', '')).lower()
            title = str(ev.get('title', ''))
            if today_str not in slug and today_str not in str(ev.get('startDate', '')) and today_str not in str(ev.get('endDate', '')):
                continue
            t_abbs = extract_teams_from_text(title)
            if len(t_abbs) != 2:
                continue
            key_p = tuple(sorted(t_abbs))
            for m in ev.get('markets', []):
                if m.get('closed') is True or m.get('acceptingOrders') is False:
                    continue
                q = str(m.get('question', '') or m.get('groupItemTitle', ''))
                q_l = q.lower()
                if any(ex in q_l for ex in POLY_SUBMARKET_EXCLUDES):
                    continue
                outcomes = parse_json_list_field(m.get('outcomes'))
                if len(outcomes) != 2:
                    continue
                ver = str(m.get('version', 'v1')).lower()
                tids = parse_json_list_field(m.get('positionIds') if ver == 'v2' else m.get('clobTokenIds'))
                if len(tids) != 2:
                    tids = parse_json_list_field(m.get('clobTokenIds')) or parse_json_list_field(m.get('positionIds'))
                if len(tids) != 2:
                    continue
                t_rate = POLY_TAKER_RATE if m.get('feesEnabled', True) is not False else 0.0
                s_type = str(m.get('sportsMarketType', '')).lower()
                o0_l, o1_l = str(outcomes[0]).lower(), str(outcomes[1]).lower()

                if s_type == 'totals' or 'o/u' in q_l or ('over' in o0_l and 'under' in o1_l):
                    sm = re.search(r'(\d{3}\.?\d*)', q)
                    st_val = float(sm.group(1)) if sm else (float(m['line']) if m.get('line') else np.nan)
                    if pd.notna(st_val) and st_val > 140.0:
                        oi = 0 if 'over' in o0_l else 1
                        ui = 1 - oi
                        token_ids.extend([str(tids[oi]), str(tids[ui])])
                        pending.append({'kind': 'total', 'key': key_p, 'strike': st_val, 'ta': str(tids[oi]), 'tb': str(tids[ui]), 'tr': t_rate})
                elif s_type == 'spreads' or 'spread' in q_l:
                    t0, t1 = match_team_name(outcomes[0]), match_team_name(outcomes[1])
                    if not t0 or not t1 or t0 == t1:
                        continue
                    h0 = h1 = np.nan
                    for pat, abb in SORTED_TEAM_PATTERNS:
                        for tm_m in pat.finditer(q_l):
                            nm = re.search(r'^\s*[:\(]?\s*([+-]\d+\.?\d*)', q_l[tm_m.end():tm_m.end() + 18])
                            if nm:
                                v = float(nm.group(1))
                                h0, h1 = (v, -v) if abb == t0 else (-v, v)
                                break
                        if pd.notna(h0):
                            break
                    if pd.notna(h0):
                        token_ids.extend([str(tids[0]), str(tids[1])])
                        pending.append({'kind': 'spread', 'key': key_p, 't0': t0, 'h0': h0, 't1': t1, 'h1': h1, 'ta': str(tids[0]), 'tb': str(tids[1]), 'tr': t_rate})

        quotes = {}
        uniq = list(dict.fromkeys(token_ids))
        for i in range(0, len(uniq), 80):
            r2 = session.post(POLY_CLOB_BOOKS_API, json=[{'token_id': t} for t in uniq[i:i + 80]], timeout=8)
            if r2.status_code != 200:
                continue
            for ob in r2.json() or []:
                tid = str(ob.get('asset_id', ''))
                asks = []
                for a in ob.get('asks', []) or []:
                    px = safe_px(a.get('price'))
                    sz = float(a.get('size', 0) or 0)
                    if pd.notna(px) and (px * sz) >= MIN_POLY_NOTIONAL:
                        asks.append(px)
                bids = []
                for b in ob.get('bids', []) or []:
                    px = safe_px(b.get('price'))
                    sz = float(b.get('size', 0) or 0)
                    if pd.notna(px) and (px * sz) >= MIN_POLY_NOTIONAL:
                        bids.append(px)
                quotes[tid] = (max(bids) if bids else np.nan, min(asks) if asks else np.nan)

        for pm in pending:
            ba, aa = quotes.get(pm['ta'], (np.nan, np.nan))
            bb, ab = quotes.get(pm['tb'], (np.nan, np.nan))
            if pd.isna(aa) and pd.notna(bb):
                aa = round(1.0 - bb, 4)
            if pd.isna(ab) and pd.notna(ba):
                ab = round(1.0 - ba, 4)
            if pm['kind'] == 'total':
                book['total'].setdefault(pm['key'], []).append({'strike': pm['strike'], 'oa': aa, 'ua': ab, 'tr': pm['tr']})
            else:
                book['spread'].setdefault(pm['key'], []).append({'t0': pm['t0'], 'h0': pm['h0'], 't1': pm['t1'], 'h1': pm['h1'], 'a0': aa, 'a1': ab, 'tr': pm['tr']})
    except Exception as e:
        print(f"Poly ladder notice: {e}")
    return book


def eval_total_middle(low_st: float, high_st: float, fair_tot: float, oa: float, ua: float, o_fee: float, u_fee: float, tot_sd: float) -> tuple[float, float, float] | None:
    if oa < 0.15 or ua < 0.15 or oa > 0.85 or ua > 0.85:
        return None
    cost = oa + o_fee + ua + u_fee
    if cost > 1.04:
        return None
    p_mid = float(norm.cdf((high_st - fair_tot) / tot_sd) - norm.cdf((low_st - fair_tot) / tot_sd))
    ev = p_mid - (cost - 1.0)
    if ev < 0.02:
        return None
    return cost, ev, p_mid


def scan_alt_ladders(session: requests.Session, date_code: str, today_str: str, pre_games: dict, tot_sd: float) -> tuple[list[dict], int, int]:
    signals = []
    k_tot_t, _ = fetch_kalshi_fees(session, 'KXNBATOTAL')
    k_sp_t, _ = fetch_kalshi_fees(session, 'KXNBASPREAD')
    k_tots = fetch_kalshi_markets(session, 'KXNBATOTAL', date_code, max_pages=10)
    k_sps = fetch_kalshi_markets(session, 'KXNBASPREAD', date_code, max_pages=10)
    pm = fetch_polymarket_ladders(session, today_str)

    k_tot_map, k_sp_map = {}, {}
    for m in k_tots:
        ev = str(m.get('event_ticker', '')).upper()
        parts = ev.split('-')
        if len(parts) < 2:
            continue
        seg = parts[1].replace(date_code, '')
        if len(seg) < 6:
            continue
        kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
        if kp not in pre_games:
            continue
        try:
            st = float(m.get('floor_strike'))
        except Exception:
            continue
        _, ya, _, na = get_bbo(m)
        k_tot_map.setdefault(kp, []).append({'strike': st, 'oa': ya, 'ua': na, 'tr': k_tot_t})

    for m in k_sps:
        ev, tk = str(m.get('event_ticker', '')).upper(), str(m.get('ticker', '')).upper()
        parts = ev.split('-')
        if len(parts) < 2:
            continue
        seg = parts[1].replace(date_code, '')
        if len(seg) < 6:
            continue
        t_pair = [normalize_team(seg[:3]), normalize_team(seg[3:6])]
        kp = tuple(sorted(t_pair))
        if kp not in pre_games:
            continue
        tm_m = re.match(r'^([A-Z]+)', tk.split('-')[-1])
        try:
            st = float(m.get('floor_strike'))
        except Exception:
            continue
        if not tm_m:
            continue
        tm = normalize_team(tm_m.group(1))
        opp = t_pair[1] if t_pair[0] == tm else t_pair[0]
        _, ya, _, na = get_bbo(m)
        k_sp_map.setdefault(kp, []).append({'t0': tm, 'h0': -st, 't1': opp, 'h1': st, 'a0': ya, 'a1': na, 'tr': k_sp_t})

    for kp, g in pre_games.items():
        fair_tot = g['FAIR_TOT']
        for km in k_tot_map.get(kp, []):
            for pm_m in pm['total'].get(kp, []):
                if pd.isna(km['oa']) or pd.isna(km['ua']) or pd.isna(pm_m['oa']) or pd.isna(pm_m['ua']):
                    continue
                k_ofee = km['tr'] * km['oa'] * (1 - km['oa'])
                k_ufee = km['tr'] * km['ua'] * (1 - km['ua'])
                p_ofee = pm_m['tr'] * pm_m['oa'] * (1 - pm_m['oa'])
                p_ufee = pm_m['tr'] * pm_m['ua'] * (1 - pm_m['ua'])
                if abs(km['strike'] - pm_m['strike']) < 0.01:
                    cost1 = km['oa'] + k_ofee + pm_m['ua'] + p_ufee
                    cost2 = pm_m['oa'] + p_ofee + km['ua'] + k_ufee
                    if cost1 < 0.995 or cost2 < 0.995:
                        best_c = min(cost1, cost2)
                        desc = f"K OVER {km['strike']:.1f}@{km['oa']*100:.0f}¢ + P UNDER@{pm_m['ua']*100:.0f}¢" if cost1 < cost2 else f"P OVER {pm_m['strike']:.1f}@{pm_m['oa']*100:.0f}¢ + K UNDER@{km['ua']*100:.0f}¢"
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_ARB', 'PICK_KEY': f"TOT_ARB_{km['strike']}", 'PICK_LABEL': desc, 'VENUE': 'K+P', 'ACTION': 'ARB', 'PRICE_C': round(best_c * 100, 1), 'EV_C': round((1.0 - best_c) * 100, 1), 'KELLY_U': 0.50, 'Q_MATE': 0, 'REAL_MONEY': 1, 'STAT_TYPE': 'ARB', 'THRESHOLD': km['strike'], 'TEAM': '', 'PLAYER': '', 'P_MODEL': 100.0, 'P_POST': 100.0, 'MARKET_MID': round(best_c * 100, 2), 'NOTES': f"Guaranteed +{(1-best_c)*100:.1f}¢"})
                    elif abs(km['oa'] - pm_m['oa']) >= 0.05 and min(km['oa'], pm_m['oa']) >= 0.25 and max(km['oa'], pm_m['oa']) <= 0.75:
                        lo_v, lo_px = ('Kalshi', km['oa']) if km['oa'] < pm_m['oa'] else ('Poly', pm_m['oa'])
                        hi_px = max(km['oa'], pm_m['oa'])
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_LAG', 'PICK_KEY': f"TOT_LAG_O{km['strike']}", 'PICK_LABEL': f"OVER {km['strike']:.1f} {lo_v}@{lo_px*100:.0f}¢ vs {hi_px*100:.0f}¢", 'VENUE': lo_v, 'ACTION': 'LAG', 'PRICE_C': round(lo_px * 100, 1), 'EV_C': round((hi_px - lo_px) * 100, 1), 'KELLY_U': 0.0, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'LAG_OVER', 'THRESHOLD': km['strike'], 'TEAM': '', 'PLAYER': '', 'P_MODEL': round(hi_px * 100, 1), 'P_POST': round(hi_px * 100, 1), 'MARKET_MID': round(lo_px * 100, 2), 'NOTES': f"Gap {(hi_px-lo_px)*100:.0f}¢"})
                elif 1.0 <= (pm_m['strike'] - km['strike']) <= 6.0:
                    m_res = eval_total_middle(km['strike'], pm_m['strike'], fair_tot, km['oa'], pm_m['ua'], k_ofee, p_ufee, tot_sd)
                    if m_res:
                        cost, ev, p_mid = m_res
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_MID', 'PICK_KEY': f"MID_{km['strike']}_{pm_m['strike']}", 'PICK_LABEL': f"K OVER {km['strike']:.1f}@{km['oa']*100:.0f}¢ + P UNDER {pm_m['strike']:.1f}@{pm_m['ua']*100:.0f}¢", 'VENUE': 'K+P', 'ACTION': 'MID', 'PRICE_C': round(cost * 100, 1), 'EV_C': round(ev * 100, 1), 'KELLY_U': 0.25, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'MID_TOT', 'THRESHOLD': km['strike'], 'TEAM': str(pm_m['strike']), 'PLAYER': '', 'P_MODEL': round(p_mid * 100, 1), 'P_POST': round(p_mid * 100, 1), 'MARKET_MID': round(cost * 100, 2), 'NOTES': f"P(mid) {p_mid*100:.1f}% • cost {cost*100:.1f}¢"})
                elif 1.0 <= (km['strike'] - pm_m['strike']) <= 6.0:
                    m_res = eval_total_middle(pm_m['strike'], km['strike'], fair_tot, pm_m['oa'], km['ua'], p_ofee, k_ufee, tot_sd)
                    if m_res:
                        cost, ev, p_mid = m_res
                        signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_MID', 'PICK_KEY': f"MID_{pm_m['strike']}_{km['strike']}", 'PICK_LABEL': f"P OVER {pm_m['strike']:.1f}@{pm_m['oa']*100:.0f}¢ + K UNDER {km['strike']:.1f}@{km['ua']*100:.0f}¢", 'VENUE': 'K+P', 'ACTION': 'MID', 'PRICE_C': round(cost * 100, 1), 'EV_C': round(ev * 100, 1), 'KELLY_U': 0.25, 'Q_MATE': 0, 'REAL_MONEY': 0, 'STAT_TYPE': 'MID_TOT', 'THRESHOLD': pm_m['strike'], 'TEAM': str(km['strike']), 'PLAYER': '', 'P_MODEL': round(p_mid * 100, 1), 'P_POST': round(p_mid * 100, 1), 'MARKET_MID': round(cost * 100, 2), 'NOTES': f"P(mid) {p_mid*100:.1f}% • cost {cost*100:.1f}¢"})

        for ks in k_sp_map.get(kp, []):
            for ps in pm['spread'].get(kp, []):
                if ks['t0'] == ps['t0'] and abs(ks['h0'] - ps['h0']) < 0.01:
                    if pd.notna(ks['a0']) and pd.notna(ps['a1']):
                        c1 = ks['a0'] + ks['tr'] * ks['a0'] * (1 - ks['a0']) + ps['a1'] + ps['tr'] * ps['a1'] * (1 - ps['a1'])
                        if c1 < 0.995:
                            signals.append({'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'], 'CATEGORY': 'ALT_ARB', 'PICK_KEY': f"SP_ARB_{ks['t0']}_{ks['h0']}", 'PICK_LABEL': f"K {ks['t0']} {ks['h0']:+.1f} + P {ps['t1']} {ps['h1']:+.1f}", 'VENUE': 'K+P', 'ACTION': 'ARB', 'PRICE_C': round(c1 * 100, 1), 'EV_C': round((1 - c1) * 100, 1), 'KELLY_U': 0.50, 'Q_MATE': 0, 'REAL_MONEY': 1, 'STAT_TYPE': 'ARB', 'THRESHOLD': ks['h0'], 'TEAM': ks['t0'], 'PLAYER': '', 'P_MODEL': 100.0, 'P_POST': 100.0, 'MARKET_MID': round(c1 * 100, 2), 'NOTES': f"Guaranteed +{(1-c1)*100:.1f}¢"})
    return signals, len(k_tots) + len(k_sps), sum(len(v) for v in pm['total'].values()) + sum(len(v) for v in pm['spread'].values())


def apply_props_portfolio_budget(rm_df: pd.DataFrame, pre_games: dict) -> tuple[pd.DataFrame, float, float]:
    if rm_df.empty:
        return rm_df, 0.0, 1.0

    df = rm_df.copy()
    game_risk_by_gid = {g['GAME_ID']: float(g.get('GAME_RISK_U', 0.0)) for g in pre_games.values()}
    game_prop_counts = df['GAME_ID'].astype(str).value_counts().to_dict()

    adj_units = []
    for _, r in df.iterrows():
        gid = str(r['GAME_ID'])
        u = float(r['KELLY_U'])
        factor = 1.0
        if game_risk_by_gid.get(gid, 0.0) > 0:
            factor *= CROSS_MKT_PROP_DISCOUNT
        if game_prop_counts.get(gid, 0) >= 2:
            factor *= SAME_GAME_PROP_DISCOUNT
        adj_units.append(round(u * factor, 2))

    df['RAW_KELLY_U'] = df['KELLY_U'].astype(float)
    df['KELLY_U'] = adj_units

    total_u = float(df['KELLY_U'].sum())
    prop_scale = 1.0
    if total_u > MAX_SLATE_PROPS_UNITS and total_u > 0:
        prop_scale = round(MAX_SLATE_PROPS_UNITS / total_u, 3)
        df['KELLY_U'] = [max(MIN_SCALED_PROP_UNIT, round(float(u) * prop_scale, 2)) for u in df['KELLY_U']]

    final_u = round(float(df['KELLY_U'].sum()), 2)
    df['PORTFOLIO_SCALE'] = prop_scale
    df['SLATE_PROPS_RISK_U'] = final_u
    return df, final_u, prop_scale


def write_alpha_report(today_str: str, now_ct: str, new_df: pd.DataFrame, rm_df: pd.DataFrame, diag: str):
    report_path = config.REPORTS_DIR / "alpha_scanner.md"
    props_risk_u = float(rm_df['KELLY_U'].sum()) if (not rm_df.empty and 'KELLY_U' in rm_df.columns) else 0.0
    md = [
        "# 🧪 Phase 3 Alpha Lab & Real-Money Props (v6.0)\n\n",
        f"**Updated:** {today_str} • {now_ct} | **Real-Money Props:** {len(rm_df)} (`{props_risk_u:.2f}u` / `{MAX_SLATE_PROPS_UNITS:.2f}u` cap) | **Paper Watch:** {len(new_df) - len(rm_df)}\n\n",
        f"*{diag}*\n\n",
        "---\n\n"
    ]
    if new_df.empty:
        md.append("> No liquid signals cleared tight spread + fee-adjusted EV thresholds yet.\n")
    else:
        md.append(f"### 🎯 Promoted Real-Money Props (≤{REAL_MONEY_MAX_PX_C:.0f}¢ • Slice-Gated • Max 2/Game)\n\n")
        if rm_df.empty:
            md.append("*No props cleared the +4.5¢ EV, ≤68¢, slice ROI & Q-Mate guards yet.*\n\n")
        else:
            md.append("| Matchup | Prop | Act / Price | EV | Stake | Note |\n| :--- | :--- | :---: | :---: | :---: | :--- |\n")
            for _, r in rm_df.iterrows():
                md.append(f"| **{r['MATCHUP']}** | {r['PICK_LABEL']} | `{r['ACTION']}` {r['PRICE_C']:.0f}¢ | `+{r['EV_C']:.1f}¢` | {r['KELLY_U']:.2f}u | {r['NOTES']} |\n")
            md.append("\n")

        for cat_lbl, cats in [
            ("🔄 Cross-Venue Alt-Ladder (Arb / True +EV Middle / Lag)", ['ALT_ARB', 'ALT_MID', 'ALT_LAG']),
            ("🏀 Full Props Paper Scan (Top 10)", ['PROP_PTS', 'PROP_REB', 'PROP_AST', 'PROP_FG3M', 'PROP_PRA']),
            ("⏱️ Period Totals Paper Watch (1H / 1Q Dedicated Ridge)", ['1H_TOT', '1Q_TOT']),
        ]:
            sub = new_df[new_df['CATEGORY'].isin(cats)].sort_values('EV_C', ascending=False).head(10 if 'Prop' in cat_lbl else 8)
            md.append(f"### {cat_lbl}\n\n")
            if sub.empty:
                md.append("*No liquid signals above threshold.*\n\n")
                continue
            md.append("| Matchup | Play | Act / Price | EV | Note |\n| :--- | :--- | :---: | :---: | :--- |\n")
            for _, r in sub.iterrows():
                md.append(f"| **{r['MATCHUP']}** | {r['PICK_LABEL']} | `{r['ACTION']}` {r['PRICE_C']:.0f}¢ | `+{r['EV_C']:.1f}¢` | {r['NOTES']} |\n")
            md.append("\n")

    report_path.write_text("".join(md), encoding="utf-8")


def save_empty_todays_props(props_out_path):
    pd.DataFrame(columns=[
        'GAME_DATE', 'GAME_ID', 'MATCHUP', 'CATEGORY', 'PICK_LABEL',
        'VENUE', 'ACTION', 'PRICE_C', 'EV_C', 'KELLY_U', 'TEAM', 'PLAYER', 'NOTES',
        'PORTFOLIO_SCALE', 'SLATE_PROPS_RISK_U'
    ]).to_csv(props_out_path, index=False)


def run_alpha_scanner():
    print("Starting v6.0 Props & Alpha Lab Scanner (Empirical Dispersion + Slice Gates + 1Q Auto-Promo)...")
    cal = load_calibration_params()
    tot_sd = cal['prod_total_sd']
    proj_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    log_path = config.PROCESSED_DATA_DIR / "alpha_paper_log.csv"
    props_out_path = config.PROCESSED_DATA_DIR / "todays_props.csv"

    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    now_ct = datetime.now(TIMEZONE_CT).strftime('%I:%M %p CT').lstrip('0')
    date_code = datetime.strptime(today_str, '%Y-%m-%d').strftime('%y%b%d').upper()

    if not proj_path.exists():
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), "Diagnostics: todays_projections.csv not found.")
        return
    proj_df = pd.read_csv(proj_path)
    if proj_df.empty or 'GAME_DATE' not in proj_df.columns:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), "Diagnostics: Off-day (0 games in todays_projections.csv).")
        return
    pre_df = proj_df[(proj_df['GAME_DATE'].astype(str) == today_str) & (proj_df['GAME_STATE'].astype(str) == 'pre')].copy()
    if pre_df.empty:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), f"Diagnostics: 0 pre-game rows for {today_str}.")
        return

    pre_games = {}
    for _, r in pre_df.iterrows():
        has_book_sp = pd.notna(r.get('BOOK_HOME_SPREAD')) and str(r.get('BOOK_SPREAD_STR', 'N/A')) not in ['N/A', 'nan', 'None']
        has_book_tot = pd.notna(r.get('BOOK_TOTAL'))
        if not (has_book_sp and has_book_tot):
            continue
        h_t, a_t = normalize_team(r['HOME_TEAM']), normalize_team(r['AWAY_TEAM'])
        b_sp = float(r['BOOK_HOME_SPREAD'])
        b_tot = float(r['BOOK_TOTAL'])
        m_sp = float(r['PROJ_SPREAD'])
        m_tot = float(r['PROJ_TOTAL'])
        m_1q = float(r['PROJ_1Q_TOT']) if pd.notna(r.get('PROJ_1Q_TOT')) else (0.258 * m_tot)
        m_1h = float(r['PROJ_1H_TOT']) if pd.notna(r.get('PROJ_1H_TOT')) else (0.508 * m_tot)
        is_su_flip = ((b_sp > 0 and m_sp < 0) or (b_sp < 0 and m_sp > 0))
        w_sp_use = cal['w_sp_su_flip'] if is_su_flip else cal['w_sp_same_su']
        fair_sp = b_sp + w_sp_use * (m_sp - b_sp)
        fair_tot = b_tot + cal['w_tot'] * (m_tot - b_tot)
        fair_1q = m_1q + (1.0 - cal['w_tot']) * (b_tot - m_tot) * 0.258
        fair_1h = m_1h + (1.0 - cal['w_tot']) * (b_tot - m_tot) * 0.508

        game_risk_u = (
            (float(r['SPREAD_KELLY_U']) if pd.notna(r.get('SPREAD_KELLY_U')) else 0.0) +
            (float(r['TOT_KELLY_U']) if pd.notna(r.get('TOT_KELLY_U')) else 0.0) +
            (float(r['ML_KELLY_U']) if pd.notna(r.get('ML_KELLY_U')) else 0.0)
        )
        pre_games[tuple(sorted([h_t, a_t]))] = {
            'GAME_ID': str(r['GAME_ID']), 'MATCHUP': str(r['MATCHUP']),
            'HOME': h_t, 'AWAY': a_t,
            'FAIR_SP': fair_sp, 'FAIR_TOT': fair_tot,
            'FAIR_1Q': fair_1q, 'FAIR_1H': fair_1h,
            'RAW_1Q': m_1q, 'RAW_1H': m_1h,
            'GAME_RISK_U': game_risk_u,
            'PACE_MULT': min(max(fair_tot / 225.0, 0.90), 1.12),
            'BLOWOUT': abs(b_sp) >= 14.0
        }

    if not pre_games:
        save_empty_todays_props(props_out_path)
        write_alpha_report(today_str, now_ct, pd.DataFrame(), pd.DataFrame(), f"Diagnostics ({date_code}): Waiting for pre-game Vegas spreads/totals.")
        return

    global_w, cat_bayes_w = fit_bayes_weights(log_path)
    blocked_rm_slices, q1_rm_active, q1_n = load_performance_gates(log_path)
    inj_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()
    profiles, profile_aliases, blocked_players, opp_factors, q_mates_by_team, disp_map = build_player_engine_data(today_str, inj_df)
    session = create_session()
    signals = []
    prop_mkts_seen = period_mkts_seen = 0

    def scan_prop_series(series_ticker: str, stat_key: str) -> tuple[list[dict], int]:
        out = []
        taker_r, maker_r = fetch_kalshi_fees(session, series_ticker)
        mkts = fetch_kalshi_markets(session, series_ticker, date_code, max_pages=14)
        cat_name = f"PROP_{stat_key}"
        w_use = cat_bayes_w.get(cat_name, global_w)
        allow_buy = (stat_key != 'FG3M')
        max_lim_sp = 0.03 if stat_key == 'REB' else 0.04

        for m in mkts:
            ev = str(m.get('event_ticker', '')).upper()
            parts = ev.split('-')
            if len(parts) < 2:
                continue
            seg = parts[1].replace(date_code, '')
            if len(seg) < 6:
                continue
            kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
            g = pre_games.get(kp)
            if not g:
                continue
            meta = extract_prop_meta(m, (g['AWAY'], g['HOME']), profiles, profile_aliases)
            if not meta:
                continue
            n_name, t_abb, disp_name, thr = meta
            if (n_name, t_abb) in blocked_players or (strip_name_suffix(n_name), t_abb) in blocked_players:
                continue
            prof = profiles[(n_name, t_abb)]
            mu_base, emp_sd, n_gms = prof['stats'][stat_key]
            b_mult = 0.94 if (g['BLOWOUT'] and ((t_abb == g['HOME'] and g['FAIR_SP'] > 0) or (t_abb == g['AWAY'] and g['FAIR_SP'] < 0))) else 1.0
            opp_team = g['AWAY'] if t_abb == g['HOME'] else g['HOME']
            opp_mult = opp_factors.get(opp_team, {}).get(stat_key, 1.0)
            mu_adj = mu_base * g['PACE_MULT'] * b_mult * opp_mult
            p_yes = discrete_prob_ge(stat_key, thr, mu_adj, emp_sd, n_games=n_gms, disp_map=disp_map)
            line_val = thr - 0.5
            lbl_over = f"{disp_name} OVER {line_val:.1f} {stat_key}"
            lbl_under = f"{disp_name} UNDER {line_val:.1f} {stat_key}"
            yb, ya, nb, na = get_bbo(m)
            res = eval_prop_side(
                p_yes, yb, ya, nb, na, taker_r, maker_r,
                lbl_over, lbl_under,
                bayes_w=w_use, min_ev_c=3.5, min_px=0.30, max_px=0.74,
                max_limit_spread=max_lim_sp, allow_buy=allow_buy, allow_limit=True
            )
            if res:
                aligned = (res['side_code'] == 'YES' and mu_adj > line_val) or (res['side_code'] == 'NO' and mu_adj < line_val)
                if not aligned:
                    continue
                q_mates = q_mates_by_team.get(t_abb, [])
                has_q_mate = 1 if (q_mates and res['side_code'] == 'NO') else 0
                slice_ok = (cat_name, res['action']) not in blocked_rm_slices
                note_parts = [f"proj {mu_adj:.1f} ({prof['base_min']:.0f}m)"]
                if prof['bump_tags']:
                    note_parts.append(f"Bump:{'/'.join(prof['bump_tags'])}")
                if prof['ret_tags']:
                    note_parts.append(f"Ret:{'/'.join(prof['ret_tags'])}")
                if abs(opp_mult - 1.0) >= 0.02:
                    note_parts.append(f"opp {(opp_mult-1)*100:+.0f}%")
                if has_q_mate:
                    note_parts.append(f"⏳Q:{'/'.join(q_mates)}")
                is_rm = int(
                    res['ev_c'] >= REAL_MONEY_MIN_EV_C and
                    res['px_c'] <= REAL_MONEY_MAX_PX_C and
                    has_q_mate == 0 and
                    slice_ok
                )
                out.append({
                    'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'],
                    'CATEGORY': cat_name, 'PICK_KEY': f"{series_ticker}_{n_name}_{thr}_{res['side_code']}",
                    'PICK_LABEL': res['label'], 'VENUE': 'Kalshi', 'ACTION': res['action'],
                    'PRICE_C': res['px_c'], 'EV_C': res['ev_c'], 'KELLY_U': res['kelly_u'],
                    'Q_MATE': has_q_mate, 'REAL_MONEY': is_rm,
                    'STAT_TYPE': f"{cat_name}_{res['side_code']}",
                    'THRESHOLD': float(thr), 'TEAM': t_abb, 'PLAYER': disp_name,
                    'P_MODEL': res['p_model'], 'P_POST': res['p_post'], 'MARKET_MID': res['mid_c'],
                    'NOTES': " • ".join(note_parts)
                })
        return out, len(mkts)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(scan_prop_series, st, sk) for st, sk in PROP_SERIES.items()]
        for f in as_completed(futs):
            try:
                res_list, cnt = f.result()
                signals.extend(res_list)
                prop_mkts_seen += cnt
            except Exception:
                pass

    for cat, series in PERIOD_WATCH_SERIES.items():
        pt_t, pt_m = fetch_kalshi_fees(session, series)
        is_1h = (cat == '1H_TOT')
        p_df_val = cal['h1_tot_df'] if is_1h else cal['q1_tot_df']
        p_sc_val = cal['h1_tot_scale'] if is_1h else cal['q1_tot_scale']
        p_mkts = fetch_kalshi_markets(session, series, date_code, max_pages=6)
        period_mkts_seen += len(p_mkts)
        for m in p_mkts:
            ev = str(m.get('event_ticker', '')).upper()
            parts = ev.split('-')
            if len(parts) < 2:
                continue
            seg = parts[1].replace(date_code, '')
            if len(seg) < 6:
                continue
            kp = tuple(sorted([normalize_team(seg[:3]), normalize_team(seg[3:6])]))
            g = pre_games.get(kp)
            if not g:
                continue
            try:
                st = float(m.get('floor_strike'))
            except Exception:
                continue
            fair_pt = g['FAIR_1H'] if is_1h else g['FAIR_1Q']
            raw_pt = g['RAW_1H'] if is_1h else g['RAW_1Q']
            p_over = float(np.clip(student_t.sf((st - fair_pt) / p_sc_val, df=p_df_val), 0.01, 0.99))
            yb, ya, nb, na = get_bbo(m)
            res = eval_prop_side(p_over, yb, ya, nb, na, pt_t, pt_m, f"{cat[:2]} OVER {st:.1f}", f"{cat[:2]} UNDER {st:.1f}", bayes_w=0.45, min_ev_c=3.5, min_px=0.25, max_px=0.78)
            if res:
                is_q1_rm = int(
                    (not is_1h) and q1_rm_active and
                    res['ev_c'] >= REAL_MONEY_MIN_EV_C and
                    res['px_c'] <= REAL_MONEY_MAX_PX_C
                )
                signals.append({
                    'GAME_DATE': today_str, 'GAME_ID': g['GAME_ID'], 'MATCHUP': g['MATCHUP'],
                    'CATEGORY': cat, 'PICK_KEY': f"{cat}_{st}_{res['side_code']}",
                    'PICK_LABEL': res['label'], 'VENUE': 'Kalshi', 'ACTION': res['action'],
                    'PRICE_C': res['px_c'], 'EV_C': res['ev_c'], 'KELLY_U': Q1_PROMO_UNIT if is_q1_rm else 0.0,
                    'Q_MATE': 0, 'REAL_MONEY': is_q1_rm, 'STAT_TYPE': f"{cat}_{res['side_code']}",
                    'THRESHOLD': st, 'TEAM': '', 'PLAYER': '',
                    'P_MODEL': res['p_model'], 'P_POST': res['p_post'], 'MARKET_MID': res['mid_c'],
                    'NOTES': f"proj {fair_pt:.1f} (mdl {raw_pt:.1f})"
                })

    alt_sigs, k_lad_cnt, p_lad_cnt = scan_alt_ladders(session, date_code, today_str, pre_games, tot_sd)
    signals.extend(alt_sigs)

    new_df = pd.DataFrame(signals)
    rm_df = pd.DataFrame()
    props_risk_u = 0.0
    props_scale = 1.0
    pre_gids = {g['GAME_ID'] for g in pre_games.values()}
    if not new_df.empty:
        new_df['SORT_SCORE'] = new_df['EV_C'] + np.where(new_df['ACTION'] == 'BUY', 1.5, 0.0)
        new_df = new_df.sort_values('SORT_SCORE', ascending=False).drop(columns=['SORT_SCORE'])
        new_df = new_df.drop_duplicates(subset=['GAME_ID', 'CATEGORY', 'PLAYER', 'TEAM']).reset_index(drop=True)

        prop_rm = new_df[new_df['CATEGORY'].astype(str).str.startswith('PROP_') & (new_df['REAL_MONEY'] == 1)].copy()
        if not prop_rm.empty:
            prop_rm = prop_rm.drop_duplicates(subset=['GAME_ID', 'PLAYER'])
            prop_rm = prop_rm.groupby('GAME_ID', sort=False, group_keys=False).head(MAX_PROPS_PER_GAME)

        q1_rm = new_df[(new_df['CATEGORY'].astype(str) == '1Q_TOT') & (new_df['REAL_MONEY'] == 1)].copy()
        rm_cands = pd.concat([prop_rm, q1_rm], ignore_index=True).head(8).reset_index(drop=True) if (not prop_rm.empty or not q1_rm.empty) else pd.DataFrame()

        if not rm_cands.empty:
            rm_df, props_risk_u, props_scale = apply_props_portfolio_budget(rm_cands, pre_games)
            rm_cols = [
                'GAME_DATE', 'GAME_ID', 'MATCHUP', 'CATEGORY', 'PICK_LABEL',
                'VENUE', 'ACTION', 'PRICE_C', 'EV_C', 'KELLY_U', 'TEAM', 'PLAYER', 'NOTES',
                'PORTFOLIO_SCALE', 'SLATE_PROPS_RISK_U'
            ]
            rm_df[rm_cols].to_csv(props_out_path, index=False)
        else:
            save_empty_todays_props(props_out_path)

        log_keep = new_df.groupby('CATEGORY', group_keys=False).head(8).reset_index(drop=True)
        if log_path.exists():
            old_log = pd.read_csv(log_path)
            is_today_pre_ungraded = (
                (old_log['GAME_DATE'].astype(str) == today_str) &
                (old_log['GAME_ID'].astype(str).isin(pre_gids)) &
                (old_log['RESULT'].isna() if 'RESULT' in old_log.columns else True)
            )
            kept_old = old_log[~is_today_pre_ungraded].copy()
            pd.concat([kept_old, log_keep], ignore_index=True).to_csv(log_path, index=False)
        else:
            log_keep.to_csv(log_path, index=False)
    else:
        save_empty_todays_props(props_out_path)

    w_summary = ", ".join(f"{k.replace('PROP_', '')}={v:.2f}" for k, v in sorted(cat_bayes_w.items()))
    disp_summary = ", ".join(f"{k}={v:.2f}" for k, v in sorted(disp_map.items()))
    blocked_summary = ",".join(f"{c.replace('PROP_', '')}:{a}" for c, a in sorted(blocked_rm_slices)) or "none"
    diag = (
        f"Diagnostics ({date_code}): Pre-games={len(pre_games)} | Profiles={len(profiles)} | "
        f"Kalshi (Props={prop_mkts_seen}, 1H/1Q Tot={period_mkts_seen}, Lad={k_lad_cnt}) | Poly Lad={p_lad_cnt} | "
        f"Disp ({disp_summary}) | w: global={global_w:.2f} ({w_summary}) | "
        f"SliceBlock=[{blocked_summary}] | 1Q_RM={'ON' if q1_rm_active else 'OFF'} (n={q1_n}/{Q1_MIN_GRADED_N}) | "
        f"Props Risk={props_risk_u:.2f}u (Scale={props_scale:.3f})"
    )
    write_alpha_report(today_str, now_ct, new_df, rm_df, diag)
    print(f"v6.0 Props & Alpha Lab: {len(rm_df)} Real-Money Props ({props_risk_u:.2f}u, scale={props_scale:.3f}) | {len(new_df)} total signals. {diag}")


if __name__ == "__main__":
    try:
        run_alpha_scanner()
    except Exception as e:
        today_s = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
        now_c = datetime.now(TIMEZONE_CT).strftime('%I:%M %p CT').lstrip('0')
        err_msg = f"Scanner error: {e} | {traceback.format_exc(limit=2).strip()}"
        print(f"Alpha Lab notice (core pipeline unaffected): {err_msg}")
        save_empty_todays_props(config.PROCESSED_DATA_DIR / "todays_props.csv")
        write_alpha_report(today_s, now_c, pd.DataFrame(), pd.DataFrame(), err_msg)
