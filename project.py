import json
import re
import pandas as pd
import numpy as np
import pickle
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import norm, t as student_t
import config

MIN_TOTAL_EDGE = 4.5
MIN_SPREAD_EDGE = 2.0
SU_FLIP_LINE_CUTOFF = 4.0
MIN_ML_EV = 4.0
MIN_ML_PROB = 55.0

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_SERIES_API = "https://api.elections.kalshi.com/trade-api/v2/series"
POLY_API = "https://gamma-api.polymarket.com/events"
POLY_CLOB_BOOKS_API = "https://clob.polymarket.com/books"

KALSHI_TAKER_BASE = 0.07
KALSHI_MAKER_BASE = 0.0175
POLY_TAKER_RATE = 0.05
POLY_MAKER_RATE = 0.0

KELLY_FRACTION = 0.15
MAX_BET_UNITS = 2.0
MIN_POLY_NOTIONAL = 2.0

# --- PORTFOLIO SLATE RISK BUDGETING & CORRELATION DISCOUNTING ---
MAX_SLATE_GAME_UNITS = 7.00
MAX_GAME_TOTAL_UNITS = 2.75
SAME_GAME_CORR_DISCOUNT = 0.85
MIN_PORTFOLIO_BET_UNITS = 0.25

PRIOR_WEIGHT = 30.0
PRIOR_EFF = 114.0
PRIOR_PACE = 99.5

PRIOR_Q1_PTS = 28.5
PRIOR_H1_PTS = 56.5
PRIOR_Q1_SHARE = 0.256
PRIOR_H1_SHARE = 0.506
PERIOD_SHRINK_K = 8.0

TIMEZONE_ET = ZoneInfo("America/New_York")
TIMEZONE_CT = ZoneInfo("America/Chicago")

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

SORTED_TEAM_PATTERNS = [
    (re.compile(r'\b' + re.escape(k) + r'\b'), v)
    for k, v in sorted(NAME_TO_ABB.items(), key=lambda kv: len(kv[0]), reverse=True)
]

POLY_SUBMARKET_EXCLUDES = ('1h', 'half', 'quarter', '1q', '2q', '3q', '4q', 'team total')


def load_calibration_params() -> dict:
    cal = {
        'sp_df': 18.0, 'sp_scale': 12.8,
        'p_ot': 0.058, 'ot_mean_add': 22.0,
        'reg_tot_df': 20.0, 'reg_tot_scale': 14.5, 'ot_tot_sd': 18.0,
        'w_sp': 0.40, 'w_sp_same_su': 0.45, 'w_sp_su_flip': 0.20,
        'w_tot': 0.45, 'w_ml': 0.40,
        'mult_spread_inj': 1.25, 'mult_total_inj': 0.55,
        'prod_spread_sd': 13.5, 'prod_total_sd': 16.2
    }
    stats_path = config.MODELS_DIR / "calibration_stats.json"
    if stats_path.exists():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in list(cal.keys()):
                if data.get(k) is not None:
                    cal[k] = float(data[k])
        except Exception:
            pass
    cal['sp_df'] = max(cal['sp_df'], 4.0)
    cal['sp_scale'] = max(cal['sp_scale'], 8.0)
    cal['reg_tot_df'] = max(cal['reg_tot_df'], 4.0)
    cal['reg_tot_scale'] = max(cal['reg_tot_scale'], 9.0)
    cal['ot_tot_sd'] = max(cal['ot_tot_sd'], 10.0)
    cal['p_ot'] = float(np.clip(cal['p_ot'], 0.01, 0.12))
    cal['w_sp'] = float(np.clip(cal['w_sp'], 0.05, 0.85))
    cal['w_sp_same_su'] = float(np.clip(cal['w_sp_same_su'], 0.05, 0.85))
    cal['w_sp_su_flip'] = float(np.clip(cal['w_sp_su_flip'], 0.05, 0.85))
    cal['w_tot'] = float(np.clip(cal['w_tot'], 0.05, 0.85))
    cal['w_ml'] = float(np.clip(cal['w_ml'], 0.05, 0.85))
    cal['mult_spread_inj'] = float(np.clip(cal['mult_spread_inj'], 0.80, 1.60))
    cal['mult_total_inj'] = float(np.clip(cal['mult_total_inj'], 0.30, 0.85))
    return cal


def prob_spread_cover(fair_margin: float, line: float, cal: dict) -> float:
    return float(np.clip(student_t.cdf((fair_margin - line) / cal['sp_scale'], df=cal['sp_df']), 0.01, 0.99))


def prob_total_over(fair_tot: float, strike: float, cal: dict) -> float:
    cdf_reg = float(student_t.cdf((strike - fair_tot) / cal['reg_tot_scale'], df=cal['reg_tot_df']))
    cdf_ot = float(norm.cdf((strike - (fair_tot + cal['ot_mean_add'])) / cal['ot_tot_sd']))
    p_under = (1.0 - cal['p_ot']) * cdf_reg + cal['p_ot'] * cdf_ot
    return float(np.clip(1.0 - p_under, 0.01, 0.99))


def normalize_team(abb: str) -> str:
    if not abb:
        return ''
    clean = str(abb).upper().strip()
    return TEAM_ABBR_MAP.get(clean, clean)


def match_team_name(text: str) -> str:
    t = str(text).lower().strip()
    for pat, v in SORTED_TEAM_PATTERNS:
        if pat.search(t):
            return v
    if len(t) <= 4:
        return normalize_team(t)
    return ''


def extract_teams_from_text(text: str) -> list[str]:
    t = str(text).lower().strip()
    hits = []
    for pat, abb in SORTED_TEAM_PATTERNS:
        for m in pat.finditer(t):
            hits.append((m.start(), abb))
    hits.sort(key=lambda x: x[0])
    return list(dict.fromkeys(abb for _, abb in hits))


def format_player_short_name(full_name: str) -> str:
    suffixes = {'JR', 'SR', 'II', 'III', 'IV', 'V'}
    parts = [p for p in str(full_name).split() if p.replace('.', '').upper() not in suffixes]
    if len(parts) > 1:
        return f"{parts[0][0]}. {parts[-1]}"
    return str(full_name)


def format_exch_action(ev_d: dict, q_lock: bool = False) -> str:
    act = ev_d['action']
    if act in ['BUY', 'LIMIT']:
        px = ev_d['ask_c'] if act == 'BUY' else ev_d['limit_c']
        if q_lock:
            return f"{act} {ev_d['side']} @ {px:.0f}¢ (+{ev_d['net_ev_c']:.1f}¢ • ⏳Q)"
        return f"{act} {ev_d['side']} @ {px:.0f}¢ (+{ev_d['net_ev_c']:.1f}¢ • {ev_d['kelly_u']:.1f}u)"
    return f"Ask {ev_d['ask_c']:.0f}¢ ({ev_d['side']})" if pd.notna(ev_d.get('ask_c')) else "—"


def rescale_exch_str_units(raw_s: str, factor: float) -> str:
    s = str(raw_s)
    if factor >= 0.999 or '•' not in s or 'u)' not in s:
        return s

    def _repl(m):
        u_new = max(MIN_PORTFOLIO_BET_UNITS, round(float(m.group(2)) * factor, 2))
        return f"{m.group(1)}{u_new:.1f}{m.group(3)}"

    return re.sub(r'(•\s+)([0-9.]+)(u\))', _repl, s)


def parse_valid_american_odds(val) -> float:
    if val is None or pd.isna(val):
        return np.nan
    try:
        s = str(val).strip().upper()
        if s in ['EVEN', 'EV', 'PK']:
            return 100.0
        num = float(s)
        if abs(num) >= 100.0:
            return num
    except Exception:
        pass
    return np.nan


def american_to_decimal_profit(odds: float) -> float:
    o = float(odds) if (pd.notna(odds) and abs(float(odds)) >= 100.0) else -110.0
    return (o / 100.0) if o > 0 else (100.0 / abs(o))


def calc_sportsbook_ev_and_kelly(win_prob: float, american_odds: float) -> tuple[float, float]:
    p = min(max(float(win_prob), 0.01), 0.99)
    b = american_to_decimal_profit(american_odds)
    ev_on_risk = p * (1.0 + b) - 1.0
    if ev_on_risk <= 0.0:
        return round(ev_on_risk * 100.0, 2), 0.0
    full_kelly = ev_on_risk / b
    units = min(MAX_BET_UNITS, round(KELLY_FRACTION * full_kelly * 100.0, 2))
    return round(ev_on_risk * 100.0, 2), units


def calc_binary_kelly_units(win_prob: float, all_in_cost: float) -> float:
    if pd.isna(all_in_cost) or all_in_cost <= 0.01 or all_in_cost >= 0.99:
        return 0.0
    p = min(max(float(win_prob), 0.01), 0.99)
    if p <= all_in_cost:
        return 0.0
    full_kelly = (p - all_in_cost) / (1.0 - all_in_cost)
    return min(MAX_BET_UNITS, round(KELLY_FRACTION * full_kelly * 100.0, 2))


def parse_book_spread(details: str, home_team: str, away_team: str) -> tuple[float, str]:
    if pd.isna(details) or not details or str(details).strip() in ['EVEN', 'PK', 'N/A', 'nan']:
        return 0.0, "PK"
    parts = str(details).strip().split()
    if len(parts) >= 2:
        fav_team = normalize_team(parts[0])
        try:
            spread_val = abs(float(parts[1]))
            if fav_team == home_team:
                return spread_val, f"{home_team} -{spread_val:.1f}"
            elif fav_team == away_team:
                return -spread_val, f"{away_team} -{spread_val:.1f}"
        except ValueError:
            pass
    return 0.0, str(details)


def american_to_implied_prob(ml_val: float) -> float:
    if pd.isna(ml_val) or ml_val == 0:
        return 50.0
    if ml_val < 0:
        return (abs(ml_val) / (abs(ml_val) + 100.0)) * 100.0
    return (100.0 / (ml_val + 100.0)) * 100.0


def format_tip_time(raw_date: str, game_state: str) -> tuple[str, int]:
    if game_state == 'in':
        return "🔴 LIVE", 2
    if game_state == 'post':
        return "🏁 FINAL", 3
    try:
        dt_utc = datetime.fromisoformat(raw_date.replace('Z', '+00:00'))
        dt_ct = dt_utc.astimezone(TIMEZONE_CT)
        return dt_ct.strftime("%I:%M %p").lstrip("0") + " CT", int(dt_ct.timestamp())
    except Exception:
        return "TBD", 1


def safe_px(val) -> float:
    try:
        if val is None or val == '':
            return np.nan
        f = float(val)
        return f if 0.0 <= f <= 1.0 else np.nan
    except Exception:
        return np.nan


def fetch_kalshi_series_fees(session: requests.Session, series_ticker: str) -> tuple[float, float]:
    taker_rate = KALSHI_TAKER_BASE
    maker_rate = KALSHI_MAKER_BASE
    try:
        r = session.get(f"{KALSHI_SERIES_API}/{series_ticker}", timeout=5)
        if r.status_code == 200:
            s_obj = r.json().get('series', {}) or {}
            fee_type = str(s_obj.get('fee_type', 'quadratic_with_maker_fees')).lower()
            mult = float(s_obj.get('fee_multiplier', 1.0) or 1.0)
            if fee_type == 'flat':
                return 0.0, 0.0
            taker_rate = KALSHI_TAKER_BASE * mult
            if 'combo_maker' in fee_type:
                maker_rate = 0.035 * mult
            elif 'maker' in fee_type:
                maker_rate = KALSHI_MAKER_BASE * mult
            else:
                maker_rate = 0.0
    except Exception:
        pass
    return taker_rate, maker_rate


def fetch_kalshi_series(session: requests.Session, series_ticker: str, date_code: str) -> list:
    matched, cursor = [], None
    for _ in range(6):
        params = {'status': 'open', 'series_ticker': series_ticker, 'mve_filter': 'exclude', 'limit': 200}
        if cursor:
            params['cursor'] = cursor
        try:
            r = session.get(KALSHI_API, params=params, timeout=6)
            if r.status_code != 200:
                break
            payload = r.json()
            markets = payload.get('markets', [])
            for m in markets:
                if date_code in str(m.get('event_ticker', '')).upper():
                    matched.append(m)
            cursor = payload.get('cursor')
            if not cursor or not markets:
                break
        except Exception:
            break
    return matched


def build_kalshi_book_map(today_str: str) -> dict:
    date_code = datetime.strptime(today_str, '%Y-%m-%d').strftime('%y%b%d').upper()
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    book = {'ml': {}, 'spread': {}, 'total': {}, 'fees': {}}
    for key, series in [('ml', 'KXNBAGAME'), ('spread', 'KXNBASPREAD'), ('total', 'KXNBATOTAL')]:
        book['fees'][key] = fetch_kalshi_series_fees(session, series)
        for m in fetch_kalshi_series(session, series, date_code):
            ev_t, tk = str(m.get('event_ticker', '')).upper(), str(m.get('ticker', '')).upper()
            parts = ev_t.split('-')
            if len(parts) < 2:
                continue
            code_seg = parts[1].replace(date_code, '')
            if len(code_seg) < 6:
                continue
            pair = (normalize_team(code_seg[:3]), normalize_team(code_seg[3:6]))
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
            try:
                strike_f = float(m.get('floor_strike')) if m.get('floor_strike') is not None else np.nan
            except Exception:
                strike_f = np.nan
            suffix = tk.split('-')[-1]
            if key == 'ml':
                book['ml'].setdefault(pair, {})[normalize_team(re.sub(r'[^A-Z]', '', suffix))] = (yb, ya, nb, na)
            elif key == 'spread':
                tm_m = re.match(r'^([A-Z]+)', suffix)
                if pd.notna(strike_f) and tm_m:
                    book['spread'].setdefault(pair, []).append({'team': normalize_team(tm_m.group(1)), 'strike': strike_f, 'yb': yb, 'ya': ya, 'nb': nb, 'na': na})
            elif key == 'total' and pd.notna(strike_f):
                book['total'].setdefault(pair, []).append({'strike': strike_f, 'yb': yb, 'ya': ya, 'nb': nb, 'na': na})
    print(f"Kalshi ({date_code}): {len(book['ml'])} ML | {len(book['spread'])} SP | {len(book['total'])} TOT")
    return book


def parse_json_list_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def fetch_polymarket_clob_books(session: requests.Session, token_ids: list[str]) -> dict:
    quotes = {}
    unique_ids = [str(t) for t in dict.fromkeys(token_ids) if t]
    for i in range(0, len(unique_ids), 80):
        chunk = unique_ids[i:i + 80]
        payload = [{'token_id': tid} for tid in chunk]
        try:
            r = session.post(POLY_CLOB_BOOKS_API, json=payload, timeout=8)
            if r.status_code != 200:
                continue
            books = r.json()
            if not isinstance(books, list):
                continue
            for ob in books:
                tid = str(ob.get('asset_id', ''))
                if not tid:
                    continue
                valid_bids = []
                for b in ob.get('bids', []) or []:
                    px = safe_px(b.get('price'))
                    sz = float(b.get('size', 0) or 0)
                    if pd.notna(px) and px > 0 and sz > 0 and (px * sz) >= MIN_POLY_NOTIONAL:
                        valid_bids.append(px)
                valid_asks = []
                for a in ob.get('asks', []) or []:
                    px = safe_px(a.get('price'))
                    sz = float(a.get('size', 0) or 0)
                    if pd.notna(px) and px > 0 and sz > 0 and (px * sz) >= MIN_POLY_NOTIONAL:
                        valid_asks.append(px)
                quotes[tid] = (max(valid_bids) if valid_bids else np.nan, min(valid_asks) if valid_asks else np.nan)
        except Exception:
            continue
    return quotes


def parse_polymarket_spread_market(q: str, group_title: str, outcomes: list, line_field) -> tuple[str, float, str, float] | None:
    if len(outcomes) != 2:
        return None
    o0, o1 = str(outcomes[0]), str(outcomes[1])
    t0, t1 = match_team_name(o0), match_team_name(o1)
    if not t0 or not t1 or t0 == t1:
        return None

    m0 = re.search(r'([+-]\d+\.?\d*)', o0)
    m1 = re.search(r'([+-]\d+\.?\d*)', o1)
    if m0 and m1:
        try:
            h0, h1 = float(m0.group(1)), float(m1.group(1))
            if abs(h0 + h1) < 0.05:
                return t0, h0, t1, h1
        except ValueError:
            pass

    for src in (group_title, q):
        src_l = str(src).lower()
        for pat, abb in SORTED_TEAM_PATTERNS:
            for tm_m in pat.finditer(src_l):
                tail = src_l[tm_m.end():tm_m.end() + 18]
                num_m = re.search(r'^\s*[:\(]?\s*([+-]\d+\.?\d*)', tail)
                if num_m:
                    try:
                        hcap = float(num_m.group(1))
                        if abb == t0:
                            return t0, hcap, t1, -hcap
                        if abb == t1:
                            return t0, -hcap, t1, hcap
                    except ValueError:
                        continue

    try:
        if line_field is not None:
            lf = float(line_field)
            if lf != 0.0:
                return t0, lf, t1, -lf
    except Exception:
        pass
    return None


def build_polymarket_book_map(today_str: str) -> dict:
    book = {'ml': {}, 'spread': {}, 'total': {}}
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    pending_markets = []
    token_ids = []

    try:
        r = session.get(POLY_API, params={'tag_slug': 'nba', 'active': 'true', 'closed': 'false', 'limit': 100}, timeout=8)
        if r.status_code != 200:
            return book
        events = r.json()
        for ev in events:
            slug = str(ev.get('slug', '')).lower()
            title = str(ev.get('title', ''))
            if today_str not in slug and today_str not in str(ev.get('startDate', '')) and today_str not in str(ev.get('endDate', '')):
                continue
            for m in ev.get('markets', []):
                if m.get('closed') is True or m.get('acceptingOrders') is False:
                    continue
                q = str(m.get('question', '') or m.get('groupItemTitle', ''))
                group_title = str(m.get('groupItemTitle', ''))
                q_l = q.lower()
                if any(ex in q_l for ex in POLY_SUBMARKET_EXCLUDES):
                    continue

                outcomes = parse_json_list_field(m.get('outcomes'))
                prices = parse_json_list_field(m.get('outcomePrices'))
                if len(outcomes) != 2 or len(prices) != 2:
                    continue
                p0, p1 = safe_px(prices[0]), safe_px(prices[1])
                if pd.isna(p0) or pd.isna(p1):
                    continue

                ver = str(m.get('version', 'v1')).lower()
                tids = parse_json_list_field(m.get('positionIds') if ver == 'v2' else m.get('clobTokenIds'))
                if len(tids) != 2:
                    tids = parse_json_list_field(m.get('clobTokenIds')) or parse_json_list_field(m.get('positionIds'))
                tid0 = str(tids[0]) if len(tids) == 2 else ''
                tid1 = str(tids[1]) if len(tids) == 2 else ''
                if tid0 and tid1:
                    token_ids.extend([tid0, tid1])

                fees_enabled = m.get('feesEnabled', True)
                taker_rate = POLY_TAKER_RATE if fees_enabled is not False else 0.0
                s_type = str(m.get('sportsMarketType', '')).lower()
                o0_l, o1_l = str(outcomes[0]).lower(), str(outcomes[1]).lower()

                if s_type == 'totals' or 'o/u' in q_l or ('over' in o0_l and 'under' in o1_l) or ('under' in o0_l and 'over' in o1_l):
                    st_m = re.search(r'(\d{3}\.?\d*)', q)
                    st_val = float(st_m.group(1)) if st_m else (float(m['line']) if m.get('line') else np.nan)
                    if pd.notna(st_val) and st_val > 140.0:
                        t_abbs = extract_teams_from_text(title)
                        if len(t_abbs) == 2:
                            key_p = tuple(sorted(t_abbs))
                            over_idx = 0 if 'over' in o0_l else 1
                            under_idx = 1 - over_idx
                            pending_markets.append({
                                'kind': 'total', 'key': key_p, 'strike': st_val,
                                'tid_a': tids[over_idx] if len(tids) == 2 else '',
                                'tid_b': tids[under_idx] if len(tids) == 2 else '',
                                'mid_a': p0 if over_idx == 0 else p1,
                                'mid_b': p1 if under_idx == 1 else p0,
                                'taker_rate': taker_rate
                            })
                elif s_type == 'spreads' or 'spread' in q_l:
                    parsed_sp = parse_polymarket_spread_market(q, group_title, outcomes, m.get('line'))
                    if parsed_sp:
                        ta, ha, tb, hb = parsed_sp
                        key_p = tuple(sorted([ta, tb]))
                        pending_markets.append({
                            'kind': 'spread', 'key': key_p,
                            'team_a': ta, 'hcap_a': ha, 'team_b': tb, 'hcap_b': hb,
                            'tid_a': tid0, 'tid_b': tid1,
                            'mid_a': p0, 'mid_b': p1,
                            'taker_rate': taker_rate
                        })
                elif (s_type == 'moneyline' or s_type == '') and 'more markets' not in q_l:
                    ta, tb = match_team_name(outcomes[0]), match_team_name(outcomes[1])
                    if ta and tb and ta != tb:
                        key_p = tuple(sorted([ta, tb]))
                        pending_markets.append({
                            'kind': 'ml', 'key': key_p,
                            'team_a': ta, 'team_b': tb,
                            'tid_a': tid0, 'tid_b': tid1,
                            'mid_a': p0, 'mid_b': p1,
                            'taker_rate': taker_rate
                        })

        clob_quotes = fetch_polymarket_clob_books(session, token_ids) if token_ids else {}

        for pm in pending_markets:
            bid_a, ask_a = clob_quotes.get(pm['tid_a'], (np.nan, np.nan))
            bid_b, ask_b = clob_quotes.get(pm['tid_b'], (np.nan, np.nan))

            if pd.isna(ask_a) and pd.notna(bid_b):
                ask_a = round(1.0 - bid_b, 4)
            if pd.isna(ask_b) and pd.notna(bid_a):
                ask_b = round(1.0 - bid_a, 4)
            if pd.isna(bid_a) and pd.notna(ask_b):
                bid_a = round(1.0 - ask_b, 4)
            if pd.isna(bid_b) and pd.notna(ask_a):
                bid_b = round(1.0 - ask_a, 4)

            if pm['kind'] == 'total':
                book['total'].setdefault(pm['key'], []).append({
                    'strike': pm['strike'],
                    'ob': bid_a, 'oa': ask_a, 'ub': bid_b, 'ua': ask_b,
                    'p_over': pm['mid_a'], 'p_under': pm['mid_b'],
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                })
            elif pm['kind'] == 'spread':
                book['spread'].setdefault(pm['key'], []).append({
                    'team_a': pm['team_a'], 'hcap_a': pm['hcap_a'],
                    'team_b': pm['team_b'], 'hcap_b': pm['hcap_b'],
                    'ab': bid_a, 'aa': ask_a, 'bb': bid_b, 'ba': ask_b,
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                })
            elif pm['kind'] == 'ml':
                book['ml'][pm['key']] = {
                    'team_a': pm['team_a'], 'team_b': pm['team_b'],
                    'ab': bid_a, 'aa': ask_a, 'bb': bid_b, 'ba': ask_b,
                    'mids': {pm['team_a']: pm['mid_a'], pm['team_b']: pm['mid_b']},
                    'taker_rate': pm['taker_rate'], 'has_clob': pd.notna(ask_a) and pd.notna(ask_b)
                }

        print(f"Polymarket ({today_str}): {len(book['ml'])} ML | {len(book['spread'])} SP | {len(book['total'])} TOT (CLOB books: {len(clob_quotes)})")
    except Exception as e:
        print(f"Polymarket sync notice: {e}")
    return book


def eval_binary_book(
    model_p_yes: float,
    yb: float, ya: float, nb: float, na: float,
    label_yes: str, label_no: str,
    taker_rate: float, maker_rate: float,
    min_post_p: float = 0.0,
    use_bayes: bool = False,
    bayes_w: float = 0.45
) -> dict:
    best = {
        'action': 'PASS', 'side': '', 'ask_c': np.nan, 'bid_c': np.nan,
        'fee_c': np.nan, 'net_ev_c': -99.0, 'ev_pct': -99.0,
        'limit_c': np.nan, 'kelly_u': 0.0
    }
    for side_lbl, p_raw, bid, ask in [(label_yes, model_p_yes, yb, ya), (label_no, 1.0 - model_p_yes, nb, na)]:
        if pd.isna(ask) or ask < 0.18 or ask > 0.85:
            continue
        has_real_bid = pd.notna(bid) and bid >= 0.15
        bid_eff = bid if has_real_bid else 0.01
        spread = max(0.0, ask - bid_eff)
        mid = (ask + bid_eff) / 2.0 if has_real_bid else ask
        p = (bayes_w * p_raw + (1.0 - bayes_w) * mid) if use_bayes else p_raw
        if p < min_post_p:
            continue

        taker_fee = taker_rate * ask * (1.0 - ask)
        taker_cost = ask + taker_fee
        taker_ev = p - taker_cost

        limit_px = np.nan
        maker_fee = 0.0
        maker_ev = -99.0
        if has_real_bid and spread <= 0.12:
            limit_px = round(bid_eff + 0.01, 2) if spread >= 0.02 else round(bid_eff, 2)
            if spread >= 0.02:
                limit_px = min(limit_px, round(ask - 0.01, 2))
            maker_fee = maker_rate * limit_px * (1.0 - limit_px)
            maker_ev = p - limit_px - maker_fee

        if has_real_bid and taker_ev >= 0.035 and spread <= 0.03:
            action, ev_use, fee_use, cost_use = 'BUY', taker_ev, taker_fee, taker_cost
        elif pd.notna(limit_px) and maker_ev >= 0.030:
            action, ev_use, fee_use, cost_use = 'LIMIT', maker_ev, maker_fee, limit_px + maker_fee
        else:
            action = 'PASS'
            if pd.notna(limit_px) and maker_ev > taker_ev:
                ev_use, fee_use, cost_use = maker_ev, maker_fee, limit_px + maker_fee
            else:
                ev_use, fee_use, cost_use = taker_ev, taker_fee, taker_cost

        if ev_use > (best['net_ev_c'] / 100.0):
            ev_pct = (ev_use / cost_use * 100.0) if cost_use > 0 else 0.0
            kelly_u = calc_binary_kelly_units(p, cost_use) if action in ['BUY', 'LIMIT'] else 0.0
            best = {
                'action': action, 'side': side_lbl,
                'ask_c': round(ask * 100, 1),
                'bid_c': round(bid_eff * 100, 1) if has_real_bid else np.nan,
                'fee_c': round(fee_use * 100, 2),
                'net_ev_c': round(ev_use * 100, 1),
                'ev_pct': round(ev_pct, 1),
                'limit_c': round(limit_px * 100, 1) if pd.notna(limit_px) else np.nan,
                'kelly_u': kelly_u
            }
    return best


def fetch_pickcenter_odds(session: requests.Session, event_id: str) -> dict:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    res = {}
    try:
        r = session.get(url, timeout=5)
        if r.status_code == 200:
            pc = r.json().get('pickcenter', [])
            if pc:
                p = pc[0]
                h_obj, a_obj = p.get('homeTeamOdds') or {}, p.get('awayTeamOdds') or {}
                ml_obj, sp_obj, tot_obj = p.get('moneyline') or {}, p.get('pointSpread') or {}, p.get('total') or {}
                res['home_ml'] = parse_valid_american_odds(h_obj.get('moneyLine') or (ml_obj.get('home') or {}).get('close', {}).get('odds'))
                res['away_ml'] = parse_valid_american_odds(a_obj.get('moneyLine') or (ml_obj.get('away') or {}).get('close', {}).get('odds'))
                res['home_sp_odds'] = parse_valid_american_odds((sp_obj.get('home') or {}).get('close', {}).get('odds') or h_obj.get('spreadOdds'))
                res['away_sp_odds'] = parse_valid_american_odds((sp_obj.get('away') or {}).get('close', {}).get('odds') or a_obj.get('spreadOdds'))
                res['over_odds'] = parse_valid_american_odds((tot_obj.get('over') or {}).get('close', {}).get('odds') or p.get('overOdds'))
                res['under_odds'] = parse_valid_american_odds((tot_obj.get('under') or {}).get('close', {}).get('odds') or p.get('underOdds'))
    except Exception:
        pass
    return res


def get_todays_games(today_str: str) -> pd.DataFrame:
    games = []
    clean_date = today_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    try:
        r = session.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
            needs_pc = []
            for ev in events:
                comps = ev.get('competitions', [])
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get('competitors', [])
                home_c = next((c for c in competitors if c.get('homeAway') == 'home'), None)
                away_c = next((c for c in competitors if c.get('homeAway') == 'away'), None)
                if not home_c or not away_c:
                    continue
                home = normalize_team(home_c.get('team', {}).get('abbreviation'))
                away = normalize_team(away_c.get('team', {}).get('abbreviation'))
                game_state = ev.get('status', {}).get('type', {}).get('state', 'pre')
                tip_str, sort_ts = format_tip_time(ev.get('date', ''), game_state)
                odds_list = comp.get('odds', [])
                book_total, book_spread_str, book_home_spread = np.nan, "N/A", 0.0
                home_ml = away_ml = home_sp_odds = away_sp_odds = over_odds = under_odds = np.nan
                if odds_list:
                    po = odds_list[0]
                    raw_ou = po.get('overUnder')
                    if raw_ou is not None:
                        try:
                            book_total = float(raw_ou)
                        except ValueError:
                            pass
                    book_home_spread, book_spread_str = parse_book_spread(po.get('details', 'N/A'), home, away)
                    ho, ao = po.get('homeTeamOdds') or {}, po.get('awayTeamOdds') or {}
                    home_ml, away_ml = parse_valid_american_odds(ho.get('moneyLine')), parse_valid_american_odds(ao.get('moneyLine'))
                    home_sp_odds, away_sp_odds = parse_valid_american_odds(ho.get('spreadOdds')), parse_valid_american_odds(ao.get('spreadOdds'))
                    over_odds, under_odds = parse_valid_american_odds(po.get('overOdds')), parse_valid_american_odds(po.get('underOdds'))
                if home and away:
                    games.append({
                        'GAME_DATE': today_str, 'GAME_ID': str(ev.get('id')), 'HOME_TEAM': home, 'AWAY_TEAM': away,
                        'TIP_TIME': tip_str, 'GAME_STATE': game_state, 'SORT_TS': sort_ts,
                        'BOOK_TOTAL': book_total, 'BOOK_SPREAD_STR': book_spread_str, 'BOOK_HOME_SPREAD': book_home_spread,
                        'BOOK_HOME_ML': home_ml, 'BOOK_AWAY_ML': away_ml,
                        'HOME_SP_ODDS': home_sp_odds, 'AWAY_SP_ODDS': away_sp_odds, 'OVER_ODDS': over_odds, 'UNDER_ODDS': under_odds
                    })
                    if game_state == 'pre' and (pd.isna(home_ml) or pd.isna(away_ml)):
                        needs_pc.append(len(games) - 1)
            if needs_pc:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(fetch_pickcenter_odds, session, games[idx]['GAME_ID']): idx for idx in needs_pc}
                    for fut in as_completed(futs):
                        idx, pc = futs[fut], fut.result()
                        for kp, kg in [('home_ml', 'BOOK_HOME_ML'), ('away_ml', 'BOOK_AWAY_ML'), ('home_sp_odds', 'HOME_SP_ODDS'), ('away_sp_odds', 'AWAY_SP_ODDS'), ('over_odds', 'OVER_ODDS'), ('under_odds', 'UNDER_ODDS')]:
                            if pd.isna(games[idx][kg]) and pd.notna(pc.get(kp)):
                                games[idx][kg] = pc[kp]
            for g in games:
                for kj in ['HOME_SP_ODDS', 'AWAY_SP_ODDS', 'OVER_ODDS', 'UNDER_ODDS']:
                    if pd.isna(g[kj]):
                        g[kj] = -110.0
            if games:
                return pd.DataFrame(games)
    except Exception as e:
        print(f"Notice: ESPN schedule fetch: {e}")
    return pd.DataFrame(games)


def add_within_season_league_baselines(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(['SEASON', 'GAME_DATE'], as_index=False)
        .agg(
            ortg_sum=('ORtg', 'sum'), ortg_cnt=('ORtg', 'count'),
            pace_sum=('PACE', 'sum'), pace_cnt=('PACE', 'count'),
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
    return pd.merge(df, daily[['SEASON', 'GAME_DATE', 'LEAGUE_EFF', 'LEAGUE_PACE']], on=['SEASON', 'GAME_DATE'], how='left')


def shrunk_period_rec(sample: pd.DataFrame, last_10: pd.DataFrame, last_5: pd.DataFrame, col: str, prior: float) -> float:
    valid = sample[col].dropna()
    cnt = float(len(valid))
    if cnt == 0:
        return prior
    s_m = float(valid.mean())
    l10_v = last_10[col].dropna()
    l5_v = last_5[col].dropna()
    l10_m = float(l10_v.mean()) if len(l10_v) > 0 else s_m
    l5_m = float(l5_v.mean()) if len(l5_v) > 0 else l10_m
    raw_blend = 0.35 * s_m + 0.40 * l10_m + 0.25 * l5_m
    return round((cnt * raw_blend + PERIOD_SHRINK_K * prior) / (cnt + PERIOD_SHRINK_K), 4)


def prepare_sos_team_ratings(history_df: pd.DataFrame, today_str: str) -> tuple[dict, float, float]:
    today = pd.to_datetime(today_str)
    df = history_df.copy()
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df[df['GAME_DATE'] < today].sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    period_path = config.PROCESSED_DATA_DIR / "period_scores.csv"
    if period_path.exists():
        per_df = pd.read_csv(period_path)
        per_df['GAME_ID'] = per_df['GAME_ID'].astype(str)
        per_cols = ['GAME_ID', 'HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H']
        per_df = per_df[[c for c in per_cols if c in per_df.columns]].drop_duplicates(subset=['GAME_ID'])
        df = pd.merge(df, per_df, on='GAME_ID', how='left')
    else:
        for c in ['HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H']:
            df[c] = np.nan

    is_home = df['HOME_GAME'] == 1
    df['TEAM_Q1'] = np.where(is_home, df['HOME_Q1'], df['AWAY_Q1'])
    df['OPP_Q1'] = np.where(is_home, df['AWAY_Q1'], df['HOME_Q1'])
    df['TEAM_1H'] = np.where(is_home, df['HOME_1H'], df['AWAY_1H'])
    df['OPP_1H'] = np.where(is_home, df['AWAY_1H'], df['HOME_1H'])
    df = df.drop(columns=['HOME_Q1', 'AWAY_Q1', 'HOME_1H', 'AWAY_1H'])

    comb_pts = (df['PTS'] + df['OPP_PTS']).replace(0, np.nan)
    df['Q1_SHARE_RAW'] = ((df['TEAM_Q1'] + df['OPP_Q1']) / comb_pts).clip(0.18, 0.34)
    df['H1_SHARE_RAW'] = ((df['TEAM_1H'] + df['OPP_1H']) / comb_pts).clip(0.40, 0.62)

    curr_26 = df[df['SEASON'] == '2026-27']
    base_slice = curr_26 if not curr_26.empty else df
    league_eff = (PRIOR_WEIGHT * PRIOR_EFF + base_slice['ORtg'].sum()) / (PRIOR_WEIGHT + base_slice['ORtg'].count())
    league_pace = (PRIOR_WEIGHT * PRIOR_PACE + base_slice['PACE'].sum()) / (PRIOR_WEIGHT + base_slice['PACE'].count())

    df = add_within_season_league_baselines(df)

    df['ORtg_CLEAN'] = df['ORtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['DRtg_CLEAN'] = df['DRtg'].clip(df['LEAGUE_EFF'] - 24.0, df['LEAGUE_EFF'] + 24.0)
    df['PACE_CLEAN'] = df['PACE'].clip(df['LEAGUE_PACE'] - 13.0, df['LEAGUE_PACE'] + 13.0)

    df['FG3A_RATE'] = df['FG3A'] / df['FGA'].replace(0, np.nan)
    df['FT_RATE'] = df['FTA'] / df['FGA'].replace(0, np.nan)
    df['TOV_RATE'] = df['TOV'] / df['POSS'].replace(0, np.nan)

    opp_reb = df[['GAME_ID', 'TEAM_ID', 'DREB']].copy().rename(columns={'TEAM_ID': 'OPP_ID_REB', 'DREB': 'OPP_DREB'})
    df = pd.merge(df, opp_reb, on='GAME_ID', how='inner')
    df = df[df['TEAM_ID'] != df['OPP_ID_REB']].drop(columns=['OPP_ID_REB']).reset_index(drop=True)
    df['OREB_PCT'] = df['OREB'] / (df['OREB'] + df['OPP_DREB']).replace(0, np.nan)

    df = df.sort_values(by=['SEASON', 'TEAM_ID', 'GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    for raw_col, out_col in [('ORtg_CLEAN', 'ORtg_10G'), ('DRtg_CLEAN', 'DRtg_10G')]:
        s_avg = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.expanding(min_periods=1).mean().shift(1))
        r_10 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(10, min_periods=1).mean().shift(1))
        r_5 = df.groupby(['SEASON', 'TEAM_ID'])[raw_col].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        df[out_col] = 0.25 * s_avg + 0.45 * r_10 + 0.30 * r_5

    opp_trail = df[['GAME_ID', 'TEAM_ID', 'ORtg_10G', 'DRtg_10G']].copy().rename(columns={
        'TEAM_ID': 'OPP_ID_CHECK', 'ORtg_10G': 'OPP_ORtg_TRAIL', 'DRtg_10G': 'OPP_DRtg_TRAIL'
    })
    merged = pd.merge(df, opp_trail, on='GAME_ID', how='inner')
    df = merged[merged['TEAM_ID'] != merged['OPP_ID_CHECK']].drop(columns=['OPP_ID_CHECK']).reset_index(drop=True)

    df['ADJ_ORtg'] = df['ORtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_DRtg_TRAIL'].fillna(df['LEAGUE_EFF']))
    df['ADJ_DRtg'] = df['DRtg_CLEAN'] + (df['LEAGUE_EFF'] - df['OPP_ORtg_TRAIL'].fillna(df['LEAGUE_EFF']))

    team_ratings = {}
    for team_abb, grp in df.groupby('TEAM_ABBREVIATION'):
        grp = grp.sort_values('GAME_DATE', ascending=False)
        curr_grp = grp[grp['SEASON'] == '2026-27']
        sample = curr_grp if len(curr_grp) >= 5 else grp.head(35)
        last_10, last_5 = sample.head(10), sample.head(5)
        days_rest = min(max((today - grp.iloc[0]['GAME_DATE']).days - 1, 0), 7)
        days_ago = (today - grp['GAME_DATE']).dt.days
        games_7d = float(((days_ago >= 1) & (days_ago <= 7)).sum())

        team_ratings[team_abb] = {
            'ADJ_ORtg_REC': 0.25 * sample['ADJ_ORtg'].mean() + 0.45 * last_10['ADJ_ORtg'].mean() + 0.30 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_REC': 0.25 * sample['ADJ_DRtg'].mean() + 0.45 * last_10['ADJ_DRtg'].mean() + 0.30 * last_5['ADJ_DRtg'].mean(),
            'eFG_pct_REC': 0.25 * sample['eFG_pct'].mean() + 0.45 * last_10['eFG_pct'].mean() + 0.30 * last_5['eFG_pct'].mean(),
            'PACE_REC': 0.25 * sample['PACE_CLEAN'].mean() + 0.45 * last_10['PACE_CLEAN'].mean() + 0.30 * last_5['PACE_CLEAN'].mean(),
            'IS_B2B': 1 if days_rest == 0 else 0, 'DAYS_REST': days_rest, 'GAMES_7D': games_7d,
            'ADJ_ORtg_TOT': 0.50 * last_10['ADJ_ORtg'].mean() + 0.50 * last_5['ADJ_ORtg'].mean(),
            'ADJ_DRtg_TOT': 0.50 * last_10['ADJ_DRtg'].mean() + 0.50 * last_5['ADJ_DRtg'].mean(),
            'PACE_TOT': 0.50 * last_10['PACE_CLEAN'].mean() + 0.50 * last_5['PACE_CLEAN'].mean(),
            'FG3A_RATE_REC': last_10['FG3A_RATE'].mean(),
            'FT_RATE_REC': last_10['FT_RATE'].mean(),
            'TOV_RATE_REC': last_10['TOV_RATE'].mean(),
            'OREB_PCT_REC': last_10['OREB_PCT'].mean(),
            'Q1_FOR_REC': shrunk_period_rec(sample, last_10, last_5, 'TEAM_Q1', PRIOR_Q1_PTS),
            'Q1_ALW_REC': shrunk_period_rec(sample, last_10, last_5, 'OPP_Q1', PRIOR_Q1_PTS),
            'Q1_SHARE_REC': shrunk_period_rec(sample, last_10, last_5, 'Q1_SHARE_RAW', PRIOR_Q1_SHARE),
            'H1_FOR_REC': shrunk_period_rec(sample, last_10, last_5, 'TEAM_1H', PRIOR_H1_PTS),
            'H1_ALW_REC': shrunk_period_rec(sample, last_10, last_5, 'OPP_1H', PRIOR_H1_PTS),
            'H1_SHARE_REC': shrunk_period_rec(sample, last_10, last_5, 'H1_SHARE_RAW', PRIOR_H1_SHARE),
        }
    return team_ratings, league_eff, league_pace


def calculate_injury_impact(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty:
        return 0.0, ""
    team_inj = injuries_df[injuries_df['TEAM_ABBREVIATION'] == team_abb].copy()
    if team_inj.empty:
        return 0.0, ""
    team_inj = team_inj.sort_values(by='POINT_IMPACT', ascending=False).reset_index(drop=True)
    weights = [1.00, 0.85, 0.70, 0.50]
    total_deduction, display_notes, fresh_idx = 0.0, [], 0
    for _, row in team_inj.iterrows():
        impact = float(row['POINT_IMPACT'])
        if impact > 0.0:
            total_deduction += impact * (weights[fresh_idx] if fresh_idx < len(weights) else 0.30)
            fresh_idx += 1
            if impact >= 0.8:
                display_notes.append(f"{format_player_short_name(row['PLAYER_NAME'])} (-{impact:.1f})")
    return min(round(total_deduction, 1), 8.5), ", ".join(display_notes)


def calculate_questionable_risk(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty or 'Q_RISK' not in injuries_df.columns:
        return 0.0, ""
    q_df = injuries_df[
        (injuries_df['TEAM_ABBREVIATION'] == team_abb) &
        (injuries_df['STATUS'] == 'QUESTIONABLE') &
        (injuries_df['Q_RISK'].fillna(0.0) >= 1.5)
    ].sort_values(by='Q_RISK', ascending=False)
    if q_df.empty:
        return 0.0, ""
    max_q = float(q_df.iloc[0]['Q_RISK'])
    notes = [f"{format_player_short_name(r['PLAYER_NAME'])} (Q ~{float(r['Q_RISK']):.1f})" for _, r in q_df.iterrows()]
    return round(max_q, 1), ", ".join(notes)


def calculate_returning_boost(team_abb: str, injuries_df: pd.DataFrame) -> tuple[float, str]:
    if injuries_df.empty or 'RETURN_BOOST' not in injuries_df.columns:
        return 0.0, ""
    ret_df = injuries_df[
        (injuries_df['TEAM_ABBREVIATION'] == team_abb) &
        (injuries_df['STATUS'] == 'RETURNING') &
        (injuries_df['RETURN_BOOST'].fillna(0.0) > 0.0)
    ].sort_values(by='RETURN_BOOST', ascending=False).reset_index(drop=True)
    if ret_df.empty:
        return 0.0, ""
    weights = [1.00, 0.70, 0.50]
    total_boost, display_notes = 0.0, []
    for idx, row in ret_df.iterrows():
        b = float(row['RETURN_BOOST'])
        total_boost += b * (weights[idx] if idx < len(weights) else 0.30)
        display_notes.append(f"🚀{format_player_short_name(row['PLAYER_NAME'])} (+{b:.1f})")
    return min(round(total_boost, 1), 5.0), ", ".join(display_notes)


def apply_portfolio_risk_budgeting(game_rows: list[dict]) -> tuple[list[dict], float, float]:
    """
    Applies Stage 1 within-game correlation discounting (0.85x) & single-game cap (2.75u),
    and Stage 2 slate-level portfolio capital budget scaling (7.00u max game-market risk).
    Also rescales displayed exchange action unit tags so UI strings match budgeted units.
    """
    pre_games = [r for r in game_rows if r.get('GAME_STATE') == 'pre' and not r.get('Q_LOCK', 0)]
    if not pre_games:
        for r in game_rows:
            r['PORTFOLIO_SCALE'] = 1.0
            r['SLATE_RISK_U'] = 0.0
        return game_rows, 0.0, 1.0

    # Stage 1: Within-Game Correlation Discounting & Combined Game Cap
    game_factors = {}
    for r in pre_games:
        gid = str(r.get('GAME_ID', ''))
        sp_u = float(r.get('SPREAD_KELLY_U', 0.0) or 0.0)
        tot_u = float(r.get('TOT_KELLY_U', 0.0) or 0.0)
        ml_u = float(r.get('ML_KELLY_U', 0.0) or 0.0)

        g_factor = 1.0
        is_bivariate = (sp_u > 0 and tot_u > 0)
        if is_bivariate:
            sp_u = round(sp_u * SAME_GAME_CORR_DISCOUNT, 2)
            tot_u = round(tot_u * SAME_GAME_CORR_DISCOUNT, 2)
            g_factor *= SAME_GAME_CORR_DISCOUNT

        game_tot_u = sp_u + tot_u + ml_u
        if game_tot_u > MAX_GAME_TOTAL_UNITS:
            cap_scale = MAX_GAME_TOTAL_UNITS / game_tot_u
            sp_u = round(sp_u * cap_scale, 2)
            tot_u = round(tot_u * cap_scale, 2)
            ml_u = round(ml_u * cap_scale, 2)
            g_factor *= cap_scale

        r['SPREAD_KELLY_U'] = sp_u
        r['TOT_KELLY_U'] = tot_u
        r['ML_KELLY_U'] = ml_u
        r['SAME_GAME_CORR'] = int(is_bivariate)
        game_factors[gid] = g_factor

    # Stage 2: Slate-Level Capital Budget
    unconstrained_sum = sum(
        float(r.get('SPREAD_KELLY_U', 0.0) or 0.0) +
        float(r.get('TOT_KELLY_U', 0.0) or 0.0) +
        float(r.get('ML_KELLY_U', 0.0) or 0.0)
        for r in pre_games
    )

    slate_scale = 1.0
    if unconstrained_sum > MAX_SLATE_GAME_UNITS:
        slate_scale = round(MAX_SLATE_GAME_UNITS / unconstrained_sum, 3)
        for r in pre_games:
            for k_field in ('SPREAD_KELLY_U', 'TOT_KELLY_U', 'ML_KELLY_U'):
                val = float(r.get(k_field, 0.0) or 0.0)
                if val > 0:
                    r[k_field] = max(MIN_PORTFOLIO_BET_UNITS, round(val * slate_scale, 2))

    # Rescale exchange action unit strings to reflect combined within-game + slate factor
    for r in pre_games:
        comb_factor = game_factors.get(str(r.get('GAME_ID', '')), 1.0) * slate_scale
        if comb_factor < 0.999:
            for s_col in ('KALSHI_SP_STR', 'KALSHI_TOT_STR', 'KALSHI_ML_STR', 'POLY_SP_STR', 'POLY_TOT_STR', 'POLY_ML_STR'):
                if s_col in r:
                    r[s_col] = rescale_exch_str_units(r[s_col], comb_factor)

    final_slate_risk = round(sum(
        float(r.get('SPREAD_KELLY_U', 0.0) or 0.0) +
        float(r.get('TOT_KELLY_U', 0.0) or 0.0) +
        float(r.get('ML_KELLY_U', 0.0) or 0.0)
        for r in pre_games
    ), 2)

    for r in game_rows:
        r['PORTFOLIO_SCALE'] = slate_scale
        r['SLATE_RISK_U'] = final_slate_risk

    return game_rows, final_slate_risk, slate_scale


def generate_projections():
    print("Starting v6.0 Projections Engine (Student-t + OT Mixture + Dedicated 1Q/1H + Slate Risk Budgeting)...")
    cal = load_calibration_params()
    print(
        f"Loaded Calibration -> w_sp={cal['w_sp']:.2f} (SameSU={cal['w_sp_same_su']:.2f}/Flip={cal['w_sp_su_flip']:.2f}), "
        f"w_tot={cal['w_tot']:.2f}, w_ml={cal['w_ml']:.2f} | "
        f"Inj Mult: SP={cal['mult_spread_inj']:.2f}, TOT={cal['mult_total_inj']:.2f} | "
        f"SP t(df={cal['sp_df']:.1f}, s={cal['sp_scale']:.2f}) | OT={cal['p_ot']*100:.1f}% (+{cal['ot_mean_add']:.1f})"
    )

    today_str = datetime.now(TIMEZONE_ET).strftime('%Y-%m-%d')
    out_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    todays_games = get_todays_games(today_str)
    if todays_games.empty:
        pd.DataFrame(columns=['GAME_DATE', 'MATCHUP']).to_csv(out_path, index=False)
        print(f"No NBA games scheduled for {today_str}; cleared {out_path}.")
        return

    kalshi_book = build_kalshi_book_map(today_str)
    poly_book = build_polymarket_book_map(today_str)

    data_path = config.PROCESSED_DATA_DIR / "nba_base_gamelogs.csv"
    if not data_path.exists():
        return
    team_ratings, league_eff, league_pace = prepare_sos_team_ratings(pd.read_csv(data_path), today_str)

    inj_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df = pd.read_csv(inj_path) if inj_path.exists() else pd.DataFrame()

    locked_rows = {}
    if out_path.exists():
        try:
            old_df = pd.read_csv(out_path)
            if not old_df.empty and str(old_df.iloc[0]['GAME_DATE']) == today_str:
                for _, r in old_df.iterrows():
                    locked_rows[r['MATCHUP']] = r.to_dict()
        except Exception:
            pass

    with open(config.MODELS_DIR / 'model_spread.pkl', 'rb') as f:
        model_spread = pickle.load(f)
    with open(config.MODELS_DIR / 'model_total.pkl', 'rb') as f:
        model_total = pickle.load(f)
    prob_path = config.MODELS_DIR / 'model_win_prob.pkl'
    prob_calibrator = pickle.load(open(prob_path, 'rb')) if prob_path.exists() else None

    q1_path = config.MODELS_DIR / 'model_1q_total.pkl'
    h1_path = config.MODELS_DIR / 'model_1h_total.pkl'
    model_1q_tot = pickle.load(open(q1_path, 'rb')) if q1_path.exists() else None
    model_1h_tot = pickle.load(open(h1_path, 'rb')) if h1_path.exists() else None

    spread_cols = [
        'HOME_ADJ_ORtg_REC', 'HOME_ADJ_DRtg_REC', 'HOME_eFG_pct_REC', 'HOME_PACE_REC',
        'HOME_IS_B2B', 'HOME_DAYS_REST', 'HOME_GAMES_7D',
        'AWAY_ADJ_ORtg_REC', 'AWAY_ADJ_DRtg_REC', 'AWAY_eFG_pct_REC', 'AWAY_PACE_REC',
        'AWAY_IS_B2B', 'AWAY_DAYS_REST', 'AWAY_GAMES_7D',
        'NET_ADJ_EDGE', 'EFG_DIFF', 'REST_DIFF', 'B2B_DIFF', 'FATIGUE_DIFF', 'SPREAD_INTERACTION_RAW'
    ]
    total_cols = [
        'HOME_ADJ_ORtg_TOT', 'HOME_ADJ_DRtg_TOT', 'HOME_PACE_TOT',
        'AWAY_ADJ_ORtg_TOT', 'AWAY_ADJ_DRtg_TOT', 'AWAY_PACE_TOT',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'COMB_GAMES_7D', 'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]
    q1_cols = [
        'HOME_Q1_FOR_REC', 'HOME_Q1_ALW_REC', 'AWAY_Q1_FOR_REC', 'AWAY_Q1_ALW_REC',
        'Q1_MATCHUP_PROJ', 'COMB_Q1_SHARE', 'TOT_Q1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]
    h1_cols = [
        'HOME_H1_FOR_REC', 'HOME_H1_ALW_REC', 'AWAY_H1_FOR_REC', 'AWAY_H1_ALW_REC',
        'H1_MATCHUP_PROJ', 'COMB_H1_SHARE', 'TOT_H1_PACE_IMPLIED',
        'TOT_EFF_PACE_PROJ', 'EXP_PACE_TOT',
        'COMB_FG3A_RATE', 'COMB_FT_RATE', 'COMB_TOV_RATE', 'COMB_OREB_PCT',
        'HOME_IS_B2B', 'AWAY_IS_B2B', 'MIN_REST',
        'PACE_MISMATCH', 'HOME_REST_ADV', 'AWAY_REST_ADV'
    ]

    k_ml_taker, k_ml_maker = kalshi_book['fees'].get('ml', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_sp_taker, k_sp_maker = kalshi_book['fees'].get('spread', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))
    k_tot_taker, k_tot_maker = kalshi_book['fees'].get('total', (KALSHI_TAKER_BASE, KALSHI_MAKER_BASE))

    final_rows, pre_game_batch = [], []
    for _, game in todays_games.iterrows():
        home_abb, away_abb = game['HOME_TEAM'], game['AWAY_TEAM']
        matchup_str = f"{away_abb} @ {home_abb}"
        if game['GAME_STATE'] in ['in', 'post']:
            if matchup_str in locked_rows:
                frozen = locked_rows[matchup_str].copy()
                frozen['TIP_TIME'], frozen['GAME_STATE'], frozen['SORT_TS'] = game['TIP_TIME'], game['GAME_STATE'], game['SORT_TS']
                final_rows.append(frozen)
            continue
        h, a = team_ratings.get(home_abb), team_ratings.get(away_abb)
        if not h or not a:
            continue

        b_tot, b_spd_str, b_spd_val = game['BOOK_TOTAL'], game['BOOK_SPREAD_STR'], game['BOOK_HOME_SPREAD']
        h_ml, a_ml = game.get('BOOK_HOME_ML', np.nan), game.get('BOOK_AWAY_ML', np.nan)
        h_sp_o, a_sp_o = game.get('HOME_SP_ODDS', -110.0), game.get('AWAY_SP_ODDS', -110.0)
        ov_o, un_o = game.get('OVER_ODDS', -110.0), game.get('UNDER_ODDS', -110.0)
        if matchup_str in locked_rows:
            prev = locked_rows[matchup_str]
            if pd.isna(b_tot) and pd.notna(prev.get('BOOK_TOTAL')):
                b_tot, b_spd_str, b_spd_val = prev['BOOK_TOTAL'], prev.get('BOOK_SPREAD_STR', 'N/A'), prev.get('BOOK_HOME_SPREAD', 0.0)
                h_sp_o, a_sp_o = prev.get('HOME_SP_ODDS', -110.0), prev.get('AWAY_SP_ODDS', -110.0)
                ov_o, un_o = prev.get('OVER_ODDS', -110.0), prev.get('UNDER_ODDS', -110.0)
            if pd.isna(h_ml) and pd.notna(prev.get('BOOK_HOME_ML')):
                h_ml, a_ml = prev.get('BOOK_HOME_ML', np.nan), prev.get('BOOK_AWAY_ML', np.nan)

        exp_pace_sp = (h['PACE_REC'] * a['PACE_REC']) / league_pace
        h_eff_sp = league_eff + (h['ADJ_ORtg_REC'] - league_eff) + (a['ADJ_DRtg_REC'] - league_eff)
        a_eff_sp = league_eff + (a['ADJ_ORtg_REC'] - league_eff) + (h['ADJ_DRtg_REC'] - league_eff)
        h_raw = (exp_pace_sp / 100.0) * h_eff_sp
        a_raw = (exp_pace_sp / 100.0) * a_eff_sp

        exp_pace_tot = (h['PACE_TOT'] * a['PACE_TOT']) / league_pace
        h_eff_tot = league_eff + (h['ADJ_ORtg_TOT'] - league_eff) + (a['ADJ_DRtg_TOT'] - league_eff)
        a_eff_tot = league_eff + (a['ADJ_ORtg_TOT'] - league_eff) + (h['ADJ_DRtg_TOT'] - league_eff)
        tot_eff_pace_proj = round((exp_pace_tot / 100.0) * (h_eff_tot + a_eff_tot), 1)

        q1_matchup_proj = 0.5 * (h['Q1_FOR_REC'] + a['Q1_ALW_REC']) + 0.5 * (a['Q1_FOR_REC'] + h['Q1_ALW_REC'])
        h1_matchup_proj = 0.5 * (h['H1_FOR_REC'] + a['H1_ALW_REC']) + 0.5 * (a['H1_FOR_REC'] + h['H1_ALW_REC'])
        comb_q1_share = 0.5 * (h['Q1_SHARE_REC'] + a['Q1_SHARE_REC'])
        comb_h1_share = 0.5 * (h['H1_SHARE_REC'] + a['H1_SHARE_REC'])

        m = {
            'GAME_DATE': today_str, 'GAME_ID': game['GAME_ID'], 'MATCHUP': matchup_str,
            'TIP_TIME': game['TIP_TIME'], 'GAME_STATE': game['GAME_STATE'], 'SORT_TS': game['SORT_TS'],
            'HOME_TEAM': home_abb, 'AWAY_TEAM': away_abb,
            'BOOK_TOTAL': b_tot, 'BOOK_SPREAD_STR': b_spd_str, 'BOOK_HOME_SPREAD': b_spd_val,
            'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml,
            'HOME_SP_ODDS': h_sp_o, 'AWAY_SP_ODDS': a_sp_o, 'OVER_ODDS': ov_o, 'UNDER_ODDS': un_o,
            'NET_ADJ_EDGE': (h['ADJ_ORtg_REC'] - h['ADJ_DRtg_REC']) - (a['ADJ_ORtg_REC'] - a['ADJ_DRtg_REC']),
            'EFG_DIFF': h['eFG_pct_REC'] - a['eFG_pct_REC'], 'REST_DIFF': h['DAYS_REST'] - a['DAYS_REST'],
            'B2B_DIFF': h['IS_B2B'] - a['IS_B2B'], 'FATIGUE_DIFF': h['GAMES_7D'] - a['GAMES_7D'],
            'SPREAD_INTERACTION_RAW': h_raw - a_raw, 'EXP_PACE_TOT': exp_pace_tot,
            'TOT_EFF_PACE_PROJ': tot_eff_pace_proj,
            'COMB_FG3A_RATE': h['FG3A_RATE_REC'] + a['FG3A_RATE_REC'],
            'COMB_FT_RATE': h['FT_RATE_REC'] + a['FT_RATE_REC'],
            'COMB_TOV_RATE': h['TOV_RATE_REC'] + a['TOV_RATE_REC'],
            'COMB_OREB_PCT': h['OREB_PCT_REC'] + a['OREB_PCT_REC'],
            'MIN_REST': min(h['DAYS_REST'], a['DAYS_REST']),
            'COMB_GAMES_7D': h['GAMES_7D'] + a['GAMES_7D'],
            'PACE_MISMATCH': abs(h['PACE_TOT'] - a['PACE_TOT']),
            'HOME_REST_ADV': float(h['IS_B2B'] == 0 and a['IS_B2B'] == 1),
            'AWAY_REST_ADV': float(h['IS_B2B'] == 1 and a['IS_B2B'] == 0),
            'Q1_MATCHUP_PROJ': q1_matchup_proj,
            'H1_MATCHUP_PROJ': h1_matchup_proj,
            'COMB_Q1_SHARE': comb_q1_share,
            'COMB_H1_SHARE': comb_h1_share,
            'TOT_Q1_PACE_IMPLIED': tot_eff_pace_proj * comb_q1_share,
            'TOT_H1_PACE_IMPLIED': tot_eff_pace_proj * comb_h1_share,
        }
        for k, v in h.items():
            m[f"HOME_{k}"] = v
        for k, v in a.items():
            m[f"AWAY_{k}"] = v
        pre_game_batch.append(m)

    if pre_game_batch:
        pred_df = pd.DataFrame(pre_game_batch)
        raw_spreads = model_spread.predict(pred_df[spread_cols])
        raw_totals = model_total.predict(pred_df[total_cols])
        raw_1q_tots = model_1q_tot.predict(pred_df[q1_cols]) if model_1q_tot is not None else (0.258 * raw_totals)
        raw_1h_tots = model_1h_tot.predict(pred_df[h1_cols]) if model_1h_tot is not None else (0.508 * raw_totals)

        scored_pre_games = []
        for i, row in pred_df.iterrows():
            home_abb, away_abb = row['HOME_TEAM'], row['AWAY_TEAM']
            home_ded, home_notes = calculate_injury_impact(home_abb, injuries_df)
            away_ded, away_notes = calculate_injury_impact(away_abb, injuries_df)
            home_ret, home_ret_notes = calculate_returning_boost(home_abb, injuries_df)
            away_ret, away_ret_notes = calculate_returning_boost(away_abb, injuries_df)
            home_q_risk, home_q_notes = calculate_questionable_risk(home_abb, injuries_df)
            away_q_risk, away_q_notes = calculate_questionable_risk(away_abb, injuries_df)

            home_net_inj = home_ded - home_ret
            away_net_inj = away_ded - away_ret
            inj_sp_effect = away_net_inj - home_net_inj
            inj_tot_effect = (home_ret + away_ret) - (home_ded + away_ded)

            adj_spread = raw_spreads[i] + cal['mult_spread_inj'] * inj_sp_effect
            b_sp = row['BOOK_HOME_SPREAD']
            has_book_sp = pd.notna(b_sp) and str(row['BOOK_SPREAD_STR']) not in ['N/A', 'nan', 'None']
            if has_book_sp:
                raw_edge = adj_spread - float(b_sp)
                final_spread = float(b_sp) + np.sign(raw_edge) * (9.0 + 0.35 * (abs(raw_edge) - 9.0)) if abs(raw_edge) > 9.0 else adj_spread
            else:
                final_spread = adj_spread

            inj_tot_adj = cal['mult_total_inj'] * inj_tot_effect
            proj_tot = raw_totals[i] + inj_tot_adj
            sym_home, sym_away = round((proj_tot + final_spread) / 2.0, 1), round((proj_tot - final_spread) / 2.0, 1)
            final_sp, final_tot = round(sym_home - sym_away, 1), round(sym_home + sym_away, 1)
            final_1q_tot = round(float(raw_1q_tots[i]) + 0.258 * inj_tot_adj, 1)
            final_1h_tot = round(float(raw_1h_tots[i]) + 0.508 * inj_tot_adj, 1)

            b_tot = row['BOOK_TOTAL']
            has_book_tot = pd.notna(b_tot)
            tot_edge = round(final_tot - float(b_tot), 1) if has_book_tot else np.nan
            sp_edge = round(final_sp - float(b_sp), 1) if has_book_sp else np.nan

            if has_book_sp:
                b_sp_f = float(b_sp)
                is_su_flip_any = (b_sp_f > 0 and final_sp < 0) or (b_sp_f < 0 and final_sp > 0)
                is_same_su = (b_sp_f > 0 and final_sp > 0) or (b_sp_f < 0 and final_sp < 0)
                w_sp_use = cal['w_sp_su_flip'] if is_su_flip_any else (cal['w_sp_same_su'] if is_same_su else cal['w_sp'])
                fair_sp = b_sp_f + w_sp_use * (final_sp - b_sp_f)
            else:
                fair_sp = final_sp * cal['w_sp']
            fair_tot = (float(b_tot) + cal['w_tot'] * (final_tot - float(b_tot))) if has_book_tot else final_tot

            is_su_flip_big = False
            if pd.notna(sp_edge) and abs(sp_edge) >= MIN_SPREAD_EDGE and has_book_sp:
                b_sp_f = float(b_sp)
                if abs(b_sp_f) >= SU_FLIP_LINE_CUTOFF:
                    if (b_sp_f > 0 and final_sp < 0) or (b_sp_f < 0 and final_sp > 0):
                        is_su_flip_big = True

            max_q_risk = max(home_q_risk, away_q_risk)
            max_abs_edge = max(
                (abs(sp_edge) if (pd.notna(sp_edge) and not is_su_flip_big) else 0.0),
                (abs(tot_edge) if pd.notna(tot_edge) else 0.0)
            )
            q_lock = bool(max_q_risk >= 2.5 and (max_q_risk >= 3.5 or (max_abs_edge > 0 and max_q_risk >= 0.60 * max_abs_edge)))

            spread_kelly_u = 0.0
            spread_sb_ev = np.nan
            if pd.notna(sp_edge) and abs(sp_edge) >= MIN_SPREAD_EDGE and not is_su_flip_big:
                p_home_cov = prob_spread_cover(fair_sp, float(b_sp), cal)
                if sp_edge >= MIN_SPREAD_EDGE:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(p_home_cov, row['HOME_SP_ODDS'])
                else:
                    spread_sb_ev, spread_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_home_cov, row['AWAY_SP_ODDS'])

            tot_kelly_u = 0.0
            tot_sb_ev = np.nan
            if pd.notna(tot_edge) and abs(tot_edge) >= MIN_TOTAL_EDGE:
                p_over_bk = prob_total_over(fair_tot, float(b_tot), cal)
                if tot_edge >= MIN_TOTAL_EDGE:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(p_over_bk, row['OVER_ODDS'])
                else:
                    tot_sb_ev, tot_kelly_u = calc_sportsbook_ev_and_kelly(1.0 - p_over_bk, row['UNDER_ODDS'])

            raw_tot_proj = float(row['TOT_EFF_PACE_PROJ']) + inj_tot_adj
            if has_book_tot and pd.notna(tot_edge):
                raw_tot_e = raw_tot_proj - float(b_tot)
                if (tot_edge >= MIN_TOTAL_EDGE and raw_tot_e >= 0.0) or (tot_edge <= -MIN_TOTAL_EDGE and raw_tot_e <= 0.0):
                    pace_confirm = "CONFIRMED"
                else:
                    pace_confirm = "MILD"
            else:
                pace_confirm = "N/A"

            if prob_calibrator is not None:
                h_prob = round(float(prob_calibrator.predict_proba(pd.DataFrame({'ML_SPREAD': [final_sp]}))[0][1]) * 100.0, 1)
            else:
                h_prob = round(prob_spread_cover(final_sp, 0.0, cal) * 100, 1)
            a_prob = round(100.0 - h_prob, 1)

            h_ml, a_ml = row.get('BOOK_HOME_ML'), row.get('BOOK_AWAY_ML')
            ml_kelly_u = 0.0
            ml_sb_ev_pct = np.nan
            if pd.notna(h_ml) and pd.notna(a_ml) and h_ml != 0:
                h_imp, a_imp = american_to_implied_prob(h_ml), american_to_implied_prob(a_ml)
                imp_sum = h_imp + a_imp
                h_post = cal['w_ml'] * h_prob + (1.0 - cal['w_ml']) * ((h_imp / imp_sum) * 100.0)
                a_post = cal['w_ml'] * a_prob + (1.0 - cal['w_ml']) * ((a_imp / imp_sum) * 100.0)
                h_ev, a_ev = h_post - h_imp, a_post - a_imp
                ml_str = f"{away_abb} {a_ml:+.0f} / {home_abb} {h_ml:+.0f}"
                if h_ev >= MIN_ML_EV and h_post >= MIN_ML_PROB:
                    ml_pick, ml_edge = f"{home_abb} ({h_ml:+.0f})", round(h_ev, 1)
                    ml_sb_ev_pct, ml_kelly_u = calc_sportsbook_ev_and_kelly(h_post / 100.0, h_ml)
                elif a_ev >= MIN_ML_EV and a_post >= MIN_ML_PROB:
                    ml_pick, ml_edge = f"{away_abb} ({a_ml:+.0f})", round(a_ev, 1)
                    ml_sb_ev_pct, ml_kelly_u = calc_sportsbook_ev_and_kelly(a_post / 100.0, a_ml)
                else:
                    ml_pick, ml_edge = "Pass", round(max(h_ev, a_ev), 1)
            else:
                ml_str, ml_pick, ml_edge = "N/A", "N/A", np.nan

            fav_team = home_abb if (has_book_sp and float(b_sp) > 0) else (away_abb if (has_book_sp and float(b_sp) < 0) else None)

            # --- KALSHI LIVE SYNC ---
            pair = (away_abb, home_abb)
            k_sp_str = k_tot_str = k_ml_str = "—"
            k_sp_act = k_tot_act = k_ml_act = "PASS"
            k_sp_ev = k_tot_ev = k_ml_ev = np.nan
            k_sp_ev_pct = k_tot_ev_pct = k_ml_ev_pct = -99.0
            k_matched = 0

            sp_mkts = kalshi_book['spread'].get(pair, [])
            if sp_mkts:
                fav_mkts = [x for x in sp_mkts if x['team'] == fav_team] if fav_team else sp_mkts
                if not fav_mkts:
                    fav_mkts = sp_mkts
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_m = min(fav_mkts, key=lambda x: abs(x['strike'] - target_s))
                tm, st = best_m['team'], best_m['strike']
                if tm == home_abb:
                    p_yes = prob_spread_cover(fair_sp, st, cal)
                    lbl_y, lbl_n = f"{home_abb} -{st:.1f}", f"{away_abb} +{st:.1f}"
                else:
                    p_yes = prob_spread_cover(-fair_sp, st, cal)
                    lbl_y, lbl_n = f"{away_abb} -{st:.1f}", f"{home_abb} +{st:.1f}"
                ev_r = eval_binary_book(p_yes, best_m['yb'], best_m['ya'], best_m['nb'], best_m['na'], lbl_y, lbl_n, k_sp_taker, k_sp_maker)
                k_matched += 1
                k_sp_act, k_sp_ev, k_sp_ev_pct = ev_r['action'], ev_r['net_ev_c'], ev_r['ev_pct']
                k_sp_str = format_exch_action(ev_r, q_lock)

            tot_mkts = kalshi_book['total'].get(pair, [])
            if tot_mkts:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                best_t = min(tot_mkts, key=lambda x: abs(x['strike'] - target_t))
                st = best_t['strike']
                p_over = prob_total_over(fair_tot, st, cal)
                ev_t = eval_binary_book(p_over, best_t['yb'], best_t['ya'], best_t['nb'], best_t['na'], f"O{st:.1f}", f"U{st:.1f}", k_tot_taker, k_tot_maker)
                k_matched += 1
                k_tot_act, k_tot_ev, k_tot_ev_pct = ev_t['action'], ev_t['net_ev_c'], ev_t['ev_pct']
                k_tot_str = format_exch_action(ev_t, q_lock)

            ml_mkt = kalshi_book['ml'].get(pair, {})
            if home_abb in ml_mkt:
                yb, ya, nb, na = ml_mkt[home_abb]
                ev_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, k_ml_taker, k_ml_maker, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True, bayes_w=cal['w_ml'])
                k_matched += 1
                k_ml_act, k_ml_ev, k_ml_ev_pct = ev_ml['action'], ev_ml['net_ev_c'], ev_ml['ev_pct']
                if ev_ml['action'] in ['BUY', 'LIMIT']:
                    k_ml_str = format_exch_action(ev_ml, q_lock)
                else:
                    h_ac = round(ya * 100) if pd.notna(ya) else 0
                    a_ac = round(na * 100) if pd.notna(na) else 0
                    k_ml_str = f"{away_abb} {a_ac}¢ / {home_abb} {h_ac}¢"

            # --- POLYMARKET CLOB LIVE SYNC ---
            p_key = tuple(sorted([away_abb, home_abb]))
            pm_ml_str = pm_sp_str = pm_tot_str = "—"
            pm_ml_act = pm_sp_act = pm_tot_act = "PASS"
            pm_ml_ev = pm_sp_ev = pm_tot_ev = np.nan
            pm_ml_ev_pct = pm_sp_ev_pct = pm_tot_ev_pct = -99.0

            pm_ml = poly_book['ml'].get(p_key)
            if pm_ml:
                if pm_ml['team_a'] == home_abb:
                    yb, ya, nb, na = pm_ml['ab'], pm_ml['aa'], pm_ml['bb'], pm_ml['ba']
                else:
                    yb, ya, nb, na = pm_ml['bb'], pm_ml['ba'], pm_ml['ab'], pm_ml['aa']
                if pm_ml['has_clob']:
                    ev_pm_ml = eval_binary_book(h_prob / 100.0, yb, ya, nb, na, home_abb, away_abb, pm_ml['taker_rate'], POLY_MAKER_RATE, min_post_p=MIN_ML_PROB / 100.0, use_bayes=True, bayes_w=cal['w_ml'])
                    pm_ml_act, pm_ml_ev, pm_ml_ev_pct = ev_pm_ml['action'], ev_pm_ml['net_ev_c'], ev_pm_ml['ev_pct']
                    if ev_pm_ml['action'] in ['BUY', 'LIMIT']:
                        pm_ml_str = format_exch_action(ev_pm_ml, q_lock)
                    else:
                        h_ac = round(ya * 100) if pd.notna(ya) else round(pm_ml['mids'].get(home_abb, 0) * 100)
                        a_ac = round(na * 100) if pd.notna(na) else round(pm_ml['mids'].get(away_abb, 0) * 100)
                        pm_ml_str = f"{away_abb} {a_ac}¢ / {home_abb} {h_ac}¢"
                else:
                    mids = pm_ml['mids']
                    if away_abb in mids and home_abb in mids:
                        pm_ml_str = f"{away_abb} {round(mids[away_abb]*100)}¢ / {home_abb} {round(mids[home_abb]*100)}¢"

            pm_sps = [x for x in poly_book['spread'].get(p_key, []) if x['has_clob']]
            if pm_sps:
                if fav_team:
                    fav_pm_sps = [
                        x for x in pm_sps
                        if (x['team_a'] == fav_team and x['hcap_a'] < 0) or (x['team_b'] == fav_team and x['hcap_b'] < 0)
                    ]
                    if fav_pm_sps:
                        pm_sps = fav_pm_sps
                target_s = abs(float(b_sp)) if has_book_sp and b_sp != 0 else 4.5
                best_ps = min(pm_sps, key=lambda x: abs(abs(x['hcap_a']) - target_s))
                ta, ha = best_ps['team_a'], best_ps['hcap_a']
                tb, hb = best_ps['team_b'], best_ps['hcap_b']
                p_cov_a = prob_spread_cover(fair_sp if ta == home_abb else -fair_sp, -ha, cal)
                lbl_a = f"{ta} {ha:+.1f}"
                lbl_b = f"{tb} {hb:+.1f}"
                ev_pm_sp = eval_binary_book(p_cov_a, best_ps['ab'], best_ps['aa'], best_ps['bb'], best_ps['ba'], lbl_a, lbl_b, best_ps['taker_rate'], POLY_MAKER_RATE)
                pm_sp_act, pm_sp_ev, pm_sp_ev_pct = ev_pm_sp['action'], ev_pm_sp['net_ev_c'], ev_pm_sp['ev_pct']
                pm_sp_str = format_exch_action(ev_pm_sp, q_lock)

            pm_tots = poly_book['total'].get(p_key, [])
            if pm_tots:
                target_t = float(b_tot) if has_book_tot else float(final_tot)
                bt_pm = min(pm_tots, key=lambda x: abs(x['strike'] - target_t))
                st = bt_pm['strike']
                if bt_pm['has_clob']:
                    p_over_pm = prob_total_over(fair_tot, st, cal)
                    ev_pm_tot = eval_binary_book(p_over_pm, bt_pm['ob'], bt_pm['oa'], bt_pm['ub'], bt_pm['ua'], f"O{st:.1f}", f"U{st:.1f}", bt_pm['taker_rate'], POLY_MAKER_RATE)
                    pm_tot_act, pm_tot_ev, pm_tot_ev_pct = ev_pm_tot['action'], ev_pm_tot['net_ev_c'], ev_pm_tot['ev_pct']
                    if ev_pm_tot['action'] in ['BUY', 'LIMIT']:
                        pm_tot_str = format_exch_action(ev_pm_tot, q_lock)
                    else:
                        pm_tot_str = f"O/U {st:.1f}: {round(bt_pm['oa']*100)}¢/{round(bt_pm['ua']*100)}¢"
                else:
                    pm_tot_str = f"O/U {st:.1f}: {round(bt_pm['p_over']*100)}¢/{round(bt_pm['p_under']*100)}¢"

            # --- BEST VENUE ROUTING ---
            side_candidates = []
            if pd.notna(spread_sb_ev) and spread_sb_ev > 0 and not is_su_flip_big:
                side_candidates.append(('Book Spread', spread_sb_ev))
            if pd.notna(ml_sb_ev_pct) and ml_sb_ev_pct > 0:
                side_candidates.append(('Book ML', ml_sb_ev_pct))
            if k_sp_act in ['BUY', 'LIMIT'] and k_sp_ev_pct > 0 and not is_su_flip_big:
                side_candidates.append((f'Kalshi SP ({k_sp_act})', k_sp_ev_pct))
            if k_ml_act in ['BUY', 'LIMIT'] and k_ml_ev_pct > 0:
                side_candidates.append((f'Kalshi ML ({k_ml_act})', k_ml_ev_pct))
            if pm_sp_act in ['BUY', 'LIMIT'] and pm_sp_ev_pct > 0 and not is_su_flip_big:
                side_candidates.append((f'Poly SP ({pm_sp_act})', pm_sp_ev_pct))
            if pm_ml_act in ['BUY', 'LIMIT'] and pm_ml_ev_pct > 0:
                side_candidates.append((f'Poly ML ({pm_ml_act})', pm_ml_ev_pct))
            best_side_play = max(side_candidates, key=lambda x: x[1])[0] if side_candidates else "PASS"

            tot_candidates = []
            if pd.notna(tot_sb_ev) and tot_sb_ev > 0:
                tot_candidates.append(('Book Total', tot_sb_ev))
            if k_tot_act in ['BUY', 'LIMIT'] and k_tot_ev_pct > 0:
                tot_candidates.append((f'Kalshi TOT ({k_tot_act})', k_tot_ev_pct))
            if pm_tot_act in ['BUY', 'LIMIT'] and pm_tot_ev_pct > 0:
                tot_candidates.append((f'Poly TOT ({pm_tot_act})', pm_tot_ev_pct))
            best_tot_play = max(tot_candidates, key=lambda x: x[1])[0] if tot_candidates else "PASS"

            if q_lock:
                spread_kelly_u = 0.0
                tot_kelly_u = 0.0
                ml_kelly_u = 0.0

            summary_parts = []
            away_comb = [x for x in [away_notes, away_ret_notes] if x]
            home_comb = [x for x in [home_notes, home_ret_notes] if x]
            if away_comb:
                summary_parts.append(f"{away_abb}: {', '.join(away_comb)}")
            if home_comb:
                summary_parts.append(f"{home_abb}: {', '.join(home_comb)}")
            q_parts = []
            if away_q_notes:
                q_parts.append(f"{away_abb}: {away_q_notes}")
            if home_q_notes:
                q_parts.append(f"{home_abb}: {home_q_notes}")

            scored_pre_games.append({
                'GAME_DATE': row['GAME_DATE'], 'GAME_ID': row['GAME_ID'], 'MATCHUP': row['MATCHUP'],
                'TIP_TIME': row['TIP_TIME'], 'GAME_STATE': row['GAME_STATE'], 'SORT_TS': row['SORT_TS'],
                'HOME_TEAM': home_abb, 'AWAY_TEAM': away_abb,
                'HOME_IS_B2B': int(row['HOME_IS_B2B']), 'AWAY_IS_B2B': int(row['AWAY_IS_B2B']),
                'PROJ_AWAY_PTS': sym_away, 'PROJ_HOME_PTS': sym_home,
                'PROJ_TOTAL': final_tot, 'PROJ_1Q_TOT': final_1q_tot, 'PROJ_1H_TOT': final_1h_tot,
                'TOT_EFF_PACE_PROJ': round(raw_tot_proj, 1), 'PACE_CONFIRM': pace_confirm,
                'BOOK_TOTAL': b_tot, 'TOTAL_EDGE': tot_edge,
                'PROJ_SPREAD': final_sp, 'BOOK_SPREAD_STR': row['BOOK_SPREAD_STR'], 'SPREAD_EDGE': sp_edge,
                'BOOK_HOME_SPREAD': b_sp, 'AWAY_WIN_PROB': a_prob, 'HOME_WIN_PROB': h_prob,
                'BOOK_HOME_ML': h_ml, 'BOOK_AWAY_ML': a_ml, 'BOOK_ML_STR': ml_str,
                'ML_VALUE_PICK': ml_pick, 'ML_EDGE': ml_edge,
                'HOME_SP_ODDS': row['HOME_SP_ODDS'], 'AWAY_SP_ODDS': row['AWAY_SP_ODDS'],
                'OVER_ODDS': row['OVER_ODDS'], 'UNDER_ODDS': row['UNDER_ODDS'],
                'DOG_FILTERED': int(is_su_flip_big),
                'SPREAD_KELLY_U': spread_kelly_u, 'TOT_KELLY_U': tot_kelly_u, 'ML_KELLY_U': ml_kelly_u,
                'RAW_SPREAD_KELLY_U': spread_kelly_u, 'RAW_TOT_KELLY_U': tot_kelly_u, 'RAW_ML_KELLY_U': ml_kelly_u,
                'SAME_GAME_CORR': 0,
                'BEST_SIDE_PLAY': best_side_play, 'BEST_TOT_PLAY': best_tot_play,
                'HOME_INJ_NET': round(home_net_inj, 2),
                'AWAY_INJ_NET': round(away_net_inj, 2),
                'INJ_SPREAD_ADJ': round(inj_sp_effect, 2),
                'INJ_TOTAL_ADJ': round(inj_tot_effect, 2),
                'Q_RISK_PTS': max_q_risk, 'Q_LOCK': int(q_lock),
                'Q_NOTES': " ; ".join(q_parts) if q_parts else "",
                'KALSHI_SP_STR': k_sp_str, 'KALSHI_SP_ACT': k_sp_act, 'KALSHI_SP_EV': k_sp_ev,
                'KALSHI_TOT_STR': k_tot_str, 'KALSHI_TOT_ACT': k_tot_act, 'KALSHI_TOT_EV': k_tot_ev,
                'KALSHI_ML_STR': k_ml_str, 'KALSHI_ML_ACT': k_ml_act, 'KALSHI_ML_EV': k_ml_ev,
                'KALSHI_MATCHED': k_matched,
                'POLY_ML_STR': pm_ml_str, 'POLY_ML_ACT': pm_ml_act, 'POLY_ML_EV': pm_ml_ev,
                'POLY_SP_STR': pm_sp_str, 'POLY_SP_ACT': pm_sp_act, 'POLY_SP_EV': pm_sp_ev,
                'POLY_TOT_STR': pm_tot_str, 'POLY_TOT_ACT': pm_tot_act, 'POLY_TOT_EV': pm_tot_ev,
                'INJURY_NOTES': " ; ".join(summary_parts) if summary_parts else "No Fresh Lineup Impacts"
            })

        scored_pre_games, slate_risk_u, slate_scale_f = apply_portfolio_risk_budgeting(scored_pre_games)
        print(f"Portfolio Slate Budget: Total Risk={slate_risk_u:.2f}u (Scale={slate_scale_f:.3f} | Cap={MAX_SLATE_GAME_UNITS:.1f}u)")
        final_rows.extend(scored_pre_games)

    if not final_rows:
        return
    output = pd.DataFrame(final_rows)
    output.to_csv(out_path, index=False)
    print(
        f"Saved {len(output)} games (Kalshi: {int((output['KALSHI_MATCHED']>0).sum())} | "
        f"Poly ML: {int((output['POLY_ML_STR']!='—').sum())} | SU-Flip 4+ Skipped: {int(output['DOG_FILTERED'].sum())} | Q-Locks: {int(output['Q_LOCK'].sum())})."
    )


if __name__ == "__main__":
    generate_projections()
