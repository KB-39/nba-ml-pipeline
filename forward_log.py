import re
import pandas as pd
import numpy as np
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")
V25_START_DATE = "2026-11-30"
V40_START_DATE = "2026-12-23"

MIN_SPREAD_EDGE = 2.0
SU_FLIP_LINE_CUTOFF = 4.0
MIN_TOTAL_EDGE = 4.5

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


def calc_bet_payout(won: bool, american_odds: float) -> float:
    odds = float(american_odds) if pd.notna(american_odds) and abs(float(american_odds)) >= 100 else -110.0
    if won:
        return (odds / 100.0) if odds > 0 else 1.00
    else:
        return -1.00 if odds > 0 else -(abs(odds) / 100.0)


def fetch_espn_final_scores(date_str: str) -> dict:
    clean_date = date_str.replace('-', '')
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={clean_date}"
    scores = {}

    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            events = r.json().get('events', [])
            for ev in events:
                status_type = ev.get('status', {}).get('type', {})
                status_desc = str(status_type.get('description', '')).lower()
                if status_desc.startswith('final'):
                    comps = ev.get('competitions', [])
                    if not comps:
                        continue
                    comp = comps[0]
                    competitors = comp.get('competitors', [])
                    home_raw = next((c for c in competitors if c.get('homeAway') == 'home'), None)
                    away_raw = next((c for c in competitors if c.get('homeAway') == 'away'), None)
                    if not home_raw or not away_raw:
                        continue

                    home_abb = normalize_team(home_raw.get('team', {}).get('abbreviation'))
                    away_abb = normalize_team(away_raw.get('team', {}).get('abbreviation'))

                    try:
                        home_pts = float(home_raw.get('score', 0))
                        away_pts = float(away_raw.get('score', 0))
                        matchup_key = f"{away_abb} @ {home_abb}"
                        scores[matchup_key] = {
                            'HOME_PTS': home_pts,
                            'AWAY_PTS': away_pts,
                            'TOTAL': home_pts + away_pts,
                            'MARGIN': home_pts - away_pts
                        }
                    except ValueError:
                        continue
    except Exception as e:
        print(f"Notice fetching actual scores for {date_str}: {e}")

    return scores


def grade_matchup(row: pd.Series, actual: dict) -> dict:
    home_pts = actual['HOME_PTS']
    away_pts = actual['AWAY_PTS']
    act_total = actual['TOTAL']
    act_margin = actual['MARGIN']

    matchup_str = str(row.get('MATCHUP', ''))
    if ' @ ' in matchup_str:
        a_team, h_team = [p.strip() for p in matchup_str.split(' @ ')[:2]]
    else:
        a_team = str(row.get('AWAY_TEAM', ''))
        h_team = str(row.get('HOME_TEAM', ''))

    proj_spread = float(row['PROJ_SPREAD'])
    model_picked_home = proj_spread > 0
    home_won = act_margin > 0
    book_home_spread = float(row.get('BOOK_HOME_SPREAD', 0.0)) if pd.notna(row.get('BOOK_HOME_SPREAD')) else 0.0
    picked_dog = (model_picked_home and book_home_spread < 0) or (not model_picked_home and book_home_spread > 0)

    if act_margin == 0:
        su_result = 'PUSH'
    elif model_picked_home == home_won:
        su_result = 'WIN'
    else:
        su_result = 'LOSS'

    ml_val_res = 'N/A'
    ml_units = np.nan
    ml_pick_str = str(row.get('ML_VALUE_PICK', 'Pass'))
    if ml_pick_str not in ['Pass', 'N/A', 'nan'] and h_team and a_team:
        if h_team in ml_pick_str:
            ml_won = home_won
            odds = row.get('BOOK_HOME_ML')
        else:
            ml_won = not home_won
            odds = row.get('BOOK_AWAY_ML')

        if pd.notna(odds) and abs(float(odds)) >= 100:
            ml_val_res = 'WIN' if ml_won else 'LOSS'
            ml_units = round(calc_bet_payout(ml_won, odds), 3)

    ats_result = 'N/A'
    spread_tier = 'PASS'
    ats_units = np.nan
    spread_clv = np.nan
    if pd.notna(row.get('BOOK_HOME_SPREAD')) and pd.notna(row.get('SPREAD_EDGE')):
        sp_edge = float(row['SPREAD_EDGE'])
        abs_edge = abs(sp_edge)
        cover_margin = act_margin - book_home_spread

        is_su_flip_big = (
            (abs_edge >= MIN_SPREAD_EDGE) and
            (abs(book_home_spread) >= SU_FLIP_LINE_CUTOFF) and
            ((book_home_spread > 0 and proj_spread < 0) or (book_home_spread < 0 and proj_spread > 0))
        )

        if is_su_flip_big:
            spread_tier = 'SU_FLIP_SKIP'
            ats_result = 'PASS'
        else:
            if abs_edge >= 4.5:
                spread_tier = 'HIGH_CONVICTION'
            elif abs_edge >= MIN_SPREAD_EDGE:
                spread_tier = 'MODERATE'
            else:
                spread_tier = 'PASS'

            if sp_edge >= MIN_SPREAD_EDGE:
                odds = row.get('HOME_SP_ODDS', -110.0)
                if cover_margin > 0:
                    ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
                elif cover_margin < 0:
                    ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
                else:
                    ats_result, ats_units = 'PUSH', 0.0
                if pd.notna(row.get('OPEN_SPREAD')) and pd.notna(row.get('CLOSE_SPREAD')):
                    spread_clv = round(float(row['CLOSE_SPREAD']) - float(row['OPEN_SPREAD']), 2)
            elif sp_edge <= -MIN_SPREAD_EDGE:
                odds = row.get('AWAY_SP_ODDS', -110.0)
                if cover_margin < 0:
                    ats_result, ats_units = 'WIN', round(calc_bet_payout(True, odds), 3)
                elif cover_margin > 0:
                    ats_result, ats_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
                else:
                    ats_result, ats_units = 'PUSH', 0.0
                if pd.notna(row.get('OPEN_SPREAD')) and pd.notna(row.get('CLOSE_SPREAD')):
                    spread_clv = round(float(row['OPEN_SPREAD']) - float(row['CLOSE_SPREAD']), 2)
            else:
                ats_result = 'PASS'

    ou_result = 'N/A'
    total_direction = 'PASS'
    ou_units = np.nan
    total_clv = np.nan
    if pd.notna(row.get('BOOK_TOTAL')) and pd.notna(row.get('TOTAL_EDGE')):
        book_tot = float(row['BOOK_TOTAL'])
        tot_edge = float(row['TOTAL_EDGE'])

        if tot_edge >= MIN_TOTAL_EDGE:
            total_direction = 'OVER'
            odds = row.get('OVER_ODDS', -110.0)
            if act_total > book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total < book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
            if pd.notna(row.get('OPEN_TOTAL')) and pd.notna(row.get('CLOSE_TOTAL')):
                total_clv = round(float(row['CLOSE_TOTAL']) - float(row['OPEN_TOTAL']), 2)
        elif tot_edge <= -MIN_TOTAL_EDGE:
            total_direction = 'UNDER'
            odds = row.get('UNDER_ODDS', -110.0)
            if act_total < book_tot:
                ou_result, ou_units = 'WIN', round(calc_bet_payout(True, odds), 3)
            elif act_total > book_tot:
                ou_result, ou_units = 'LOSS', round(calc_bet_payout(False, odds), 3)
            else:
                ou_result, ou_units = 'PUSH', 0.0
            if pd.notna(row.get('OPEN_TOTAL')) and pd.notna(row.get('CLOSE_TOTAL')):
                total_clv = round(float(row['OPEN_TOTAL']) - float(row['CLOSE_TOTAL']), 2)
        else:
            ou_result = 'PASS'

    game_date_str = str(row.get('GAME_DATE', ''))
    if game_date_str >= V40_START_DATE:
        version_tag = 'v4.0'
    elif game_date_str >= '2026-12-19':
        version_tag = 'v3.5'
    elif game_date_str >= V25_START_DATE:
        version_tag = 'v2.5'
    else:
        version_tag = 'v1.0_legacy'

    return {
        'ACTUAL_AWAY_PTS': away_pts,
        'ACTUAL_HOME_PTS': home_pts,
        'ACTUAL_TOTAL': act_total,
        'ACTUAL_SPREAD': act_margin,
        'TOTAL_MAE': abs(row['PROJ_TOTAL'] - act_total),
        'SPREAD_MAE': abs(row['PROJ_SPREAD'] - act_margin),
        'SU_RESULT': su_result,
        'PICKED_DOG': 1 if picked_dog else 0,
        'ATS_RESULT': ats_result,
        'SPREAD_TIER': spread_tier,
        'ATS_UNITS': ats_units,
        'SPREAD_CLV': spread_clv,
        'OU_RESULT': ou_result,
        'TOTAL_DIRECTION': total_direction,
        'OU_UNITS': ou_units,
        'TOTAL_CLV': total_clv,
        'ML_VALUE_RESULT': ml_val_res,
        'ML_UNITS': ml_units,
        'ENGINE_VERSION': version_tag
    }


def summarize_bucket(df_sub: pd.DataFrame, res_col: str, units_col: str, mae_col: str) -> tuple[str, str, str, str, str]:
    if df_sub.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    valid = df_sub[df_sub[res_col].isin(['WIN', 'LOSS', 'PUSH'])].copy()
    w = int((valid[res_col] == 'WIN').sum())
    l = int((valid[res_col] == 'LOSS').sum())
    p = int((valid[res_col] == 'PUSH').sum())
    tot = w + l
    if tot == 0 and p == 0:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    default_u = np.where(valid[res_col] == 'WIN', 1.00, np.where(valid[res_col] == 'LOSS', -1.10, 0.00))
    units = float(valid[units_col].fillna(pd.Series(default_u, index=valid.index)).sum()) if units_col in valid.columns else float(default_u.sum())
    risked = tot * 1.10
    roi = (units / risked * 100.0) if risked > 0 else 0.0
    mae = float(valid[mae_col].mean()) if mae_col in valid.columns and not valid[mae_col].isna().all() else np.nan
    mae_str = f"{mae:.2f}" if pd.notna(mae) else "—"
    return f"{w}W–{l}L ({p}P)", f"{(w / tot * 100.0) if tot > 0 else 0.0:.1f}%", f"{'+' if units >= 0 else ''}{units:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%", mae_str


def summarize_counterfactual_spreads(df_sub: pd.DataFrame) -> tuple[str, str, str, str, str]:
    if df_sub.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    valid = df_sub[df_sub['SPREAD_EDGE'].abs() >= MIN_SPREAD_EDGE].copy()
    valid = valid[valid['ACTUAL_SPREAD'].notna() & valid['BOOK_HOME_SPREAD'].notna()].copy()
    if valid.empty:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    cm = valid['ACTUAL_SPREAD'] - valid['BOOK_HOME_SPREAD']
    pick_home = valid['SPREAD_EDGE'] >= MIN_SPREAD_EDGE
    won = np.where(pick_home, cm > 0, cm < 0)
    lost = np.where(pick_home, cm < 0, cm > 0)
    w = int(won.sum())
    l = int(lost.sum())
    p = int((cm == 0).sum())
    tot = w + l
    if tot == 0 and p == 0:
        return "0W–0L (0P)", "0.0%", "+0.00u", "0.0%", "—"
    u = float(w * 1.00 - l * 1.10)
    roi = (u / (tot * 1.10) * 100.0) if tot > 0 else 0.0
    mae = float(valid['SPREAD_MAE'].mean()) if 'SPREAD_MAE' in valid.columns else np.nan
    mae_str = f"{mae:.2f}" if pd.notna(mae) else "—"
    return f"{w}W–{l}L ({p}P)", f"{(w / tot * 100.0) if tot > 0 else 0.0:.1f}%", f"{'+' if u >= 0 else ''}{u:.2f}u", f"{'+' if roi >= 0 else ''}{roi:.1f}%", mae_str


def write_edge_audit_report(hist_df: pd.DataFrame):
    audit_path = config.REPORTS_DIR / "edge_audit.md"
    graded = hist_df[hist_df['ACTUAL_TOTAL'].notna()].copy() if ('ACTUAL_TOTAL' in hist_df.columns and not hist_df.empty) else pd.DataFrame()
    if graded.empty:
        return

    graded['ABS_SP_EDGE'] = graded['SPREAD_EDGE'].abs() if 'SPREAD_EDGE' in graded.columns else np.nan
    graded['ABS_TOT_EDGE'] = graded['TOTAL_EDGE'].abs() if 'TOTAL_EDGE' in graded.columns else np.nan
    graded['SIDE_ROLE'] = np.where(
        ((graded['PROJ_SPREAD'] > 0) & (graded['BOOK_HOME_SPREAD'] > 0)) | ((graded['PROJ_SPREAD'] < 0) & (graded['BOOK_HOME_SPREAD'] < 0)),
        'FAV',
        np.where(((graded['PROJ_SPREAD'] > 0) & (graded['BOOK_HOME_SPREAD'] < 0)) | ((graded['PROJ_SPREAD'] < 0) & (graded['BOOK_HOME_SPREAD'] > 0)), 'DOG', 'PK')
    )
    graded['IS_SU_FLIP_4'] = (
        (graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) &
        (graded['BOOK_HOME_SPREAD'].abs() >= SU_FLIP_LINE_CUTOFF) &
        (((graded['BOOK_HOME_SPREAD'] > 0) & (graded['PROJ_SPREAD'] < 0)) | ((graded['BOOK_HOME_SPREAD'] < 0) & (graded['PROJ_SPREAD'] > 0)))
    )
    v25_df = graded[graded['GAME_DATE'].astype(str) >= V25_START_DATE].copy()

    lines = [
        "# 🔬 Edge-Bucket & CLV Quantitative Audit\n\n",
        f"**Total Audited Games:** {len(graded)} | **Since Nov 30 (v2.5+):** {len(v25_df)}\n\n",
        "### 1. Clean Strategy vs. Filtered Watchlist (Counterfactual All-History)\n\n",
        "| Strategy Segment | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ]
    clean_sp = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (~graded['IS_SU_FLIP_4'])]
    su_flip_4 = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['IS_SU_FLIP_4'])]
    same_su = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['SIDE_ROLE'] == 'FAV')]
    small_flip = graded[(graded['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE) & (graded['SIDE_ROLE'] == 'DOG') & (~graded['IS_SU_FLIP_4'])]

    for lbl, sub in [
        ("v4.0 Clean Spreads (Same-SU OR <4.0 Line)", clean_sp),
        ("Same SU Winner (incl. Cover Dogs)", same_su),
        ("Small Line (<4.0) SU-Flip", small_flip),
        ("Filtered Watchlist (SU-Flip on 4.0+ Line)", su_flip_4),
    ]:
        rec, pct, u, roi, mae = summarize_counterfactual_spreads(sub)
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    tot_45 = v25_df[v25_df['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE]
    tot_small = v25_df[v25_df['ABS_TOT_EDGE'].between(2.5, 4.499)]
    for lbl, sub in [
        ("Strict Totals (4.5+, Nov 30+)", tot_45),
        ("Filtered Totals Watch (2.5–4.4, Nov 30+)", tot_small),
    ]:
        rec, pct, u, roi, mae = summarize_bucket(sub, 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 2. Live Ledger Spreads ATS by Edge Magnitude\n\n",
        "| Edge Bucket | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    sp_buckets = [
        ("2.0 – 3.9 pts", (2.0, 3.999)),
        ("4.0 – 5.9 pts", (4.0, 5.999)),
        ("6.0 – 7.9 pts", (6.0, 7.999)),
        ("8.0+ pts", (8.0, 999.0)),
        ("Sweet Spot (2.0 – 5.9)", (2.0, 5.999)),
        ("All Actionable (Live Ledger)", (2.0, 999.0)),
    ]
    for lbl, (lo, hi) in sp_buckets:
        sub = graded[graded['ABS_SP_EDGE'].between(lo, hi)]
        rec, pct, u, roi, mae = summarize_bucket(sub, 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 3. Totals O/U by Edge Magnitude (Since Nov 30 / v2.5+)\n\n",
        "| Edge Bucket | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    tot_buckets = [
        ("2.5 – 4.4 pts", (2.5, 4.499)),
        ("4.5 – 6.9 pts", (4.5, 6.999)),
        ("7.0+ pts", (7.0, 999.0)),
        ("All Actionable (Live Ledger)", (2.5, 999.0)),
    ]
    for lbl, (lo, hi) in tot_buckets:
        sub = v25_df[v25_df['ABS_TOT_EDGE'].between(lo, hi)]
        rec, pct, u, roi, mae = summarize_bucket(sub, 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
        lines.append(f"| {lbl} | {rec} | {pct} | {u} | {roi} | {mae} |\n")

    lines.extend([
        "\n### 4. Lineup Impact & Injury Adjustment Audit\n\n",
        "| Lineup Status | Spreads Record | Win % | Net Units | Totals Record | Win % | Net Units |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    has_sp_col = 'INJ_SPREAD_ADJ' in graded.columns
    if has_sp_col:
        inj_sp_games = graded[graded['INJ_SPREAD_ADJ'].fillna(0.0).abs() >= 1.0]
        no_inj_sp = graded[graded['INJ_SPREAD_ADJ'].fillna(0.0).abs() < 1.0]
    else:
        inj_mask = graded['INJURY_NOTES'].astype(str).str.contains(r'\(-[0-9.]+\)', regex=True)
        inj_sp_games = graded[inj_mask]
        no_inj_sp = graded[~inj_mask]

    r1_sp, p1_sp, u1_sp, _, _ = summarize_bucket(inj_sp_games[inj_sp_games['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE], 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
    r1_t, p1_t, u1_t, _, _ = summarize_bucket(inj_sp_games[(inj_sp_games['GAME_DATE'].astype(str) >= V25_START_DATE) & (inj_sp_games['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE)], 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
    lines.append(f"| Heavy Lineup Impact (|Adj| >= 1.0) | {r1_sp} | {p1_sp} | {u1_sp} | {r1_t} | {p1_t} | {u1_t} |\n")

    r0_sp, p0_sp, u0_sp, _, _ = summarize_bucket(no_inj_sp[no_inj_sp['ABS_SP_EDGE'] >= MIN_SPREAD_EDGE], 'ATS_RESULT', 'ATS_UNITS', 'SPREAD_MAE')
    r0_t, p0_t, u0_t, _, _ = summarize_bucket(no_inj_sp[(no_inj_sp['GAME_DATE'].astype(str) >= V25_START_DATE) & (no_inj_sp['ABS_TOT_EDGE'] >= MIN_TOTAL_EDGE)], 'OU_RESULT', 'OU_UNITS', 'TOTAL_MAE')
    lines.append(f"| Baseline Strength (|Adj| < 1.0) | {r0_sp} | {p0_sp} | {u0_sp} | {r0_t} | {p0_t} | {u0_t} |\n")

    lines.extend([
        "\n### 5. Moneyline Value & Closing Line Value (CLV)\n\n",
        "| Segment | Record | Win % | Net Units | ROI | Avg MAE |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
    ])
    ml_rec, ml_pct, ml_u, ml_roi, ml_mae = summarize_bucket(graded, 'ML_VALUE_RESULT', 'ML_UNITS', 'SPREAD_MAE')
    lines.append(f"| ML Value Picks | {ml_rec} | {ml_pct} | {ml_u} | {ml_roi} | {ml_mae} |\n\n")

    sp_clv = graded['SPREAD_CLV'].dropna() if 'SPREAD_CLV' in graded.columns else pd.Series(dtype=float)
    tot_clv = graded['TOTAL_CLV'].dropna() if 'TOTAL_CLV' in graded.columns else pd.Series(dtype=float)
    if not sp_clv.empty or not tot_clv.empty:
        if not sp_clv.empty:
            lines.append(f"- **Spread CLV ({len(sp_clv)} games):** Avg `{sp_clv.mean():+.2f} pts` | Beat Close Rate `{(sp_clv > 0).mean() * 100:.1f}%`\n")
        if not tot_clv.empty:
            lines.append(f"- **Total CLV ({len(tot_clv)} games):** Avg `{tot_clv.mean():+.2f} pts` | Beat Close Rate `{(tot_clv > 0).mean() * 100:.1f}%`\n")
    else:
        lines.append("- *CLV tracking initialized; accumulates automatically across multi-run slates.*\n")

    with open(audit_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def update_historical_log():
    print("Updating & Live-Grading Historical Log...")
    todays_path = config.PROCESSED_DATA_DIR / "todays_projections.csv"
    hist_path = config.PROCESSED_DATA_DIR / "historical_projections.csv"

    if not todays_path.exists():
        return

    todays_df = pd.read_csv(todays_path)

    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
    else:
        hist_df = pd.DataFrame()

    for col in todays_df.columns:
        if col not in hist_df.columns:
            hist_df[col] = np.nan
        if not pd.api.types.is_numeric_dtype(todays_df[col]):
            hist_df[col] = hist_df[col].astype(object)

    for clv_col in ['OPEN_SPREAD', 'CLOSE_SPREAD', 'OPEN_TOTAL', 'CLOSE_TOTAL', 'SPREAD_CLV', 'TOTAL_CLV']:
        if clv_col not in hist_df.columns:
            hist_df[clv_col] = np.nan

    for inj_col in ['HOME_INJ_NET', 'AWAY_INJ_NET', 'INJ_SPREAD_ADJ', 'INJ_TOTAL_ADJ']:
        if inj_col not in hist_df.columns:
            hist_df[inj_col] = np.nan

    if not hist_df.empty and 'MATCHUP' in hist_df.columns:
        hist_df['KEY'] = hist_df['GAME_DATE'].astype(str) + "_" + hist_df['MATCHUP']

        new_rows = []
        for _, row in todays_df.iterrows():
            key = str(row['GAME_DATE']) + "_" + str(row['MATCHUP'])
            match_idx = hist_df.index[hist_df['KEY'] == key].tolist()
            has_sp = pd.notna(row.get('BOOK_HOME_SPREAD')) and str(row.get('BOOK_SPREAD_STR', 'N/A')) not in ['N/A', 'nan', 'None']
            has_tot = pd.notna(row.get('BOOK_TOTAL'))

            if not match_idx:
                r_dict = row.to_dict()
                r_dict['OPEN_SPREAD'] = float(row['BOOK_HOME_SPREAD']) if has_sp else np.nan
                r_dict['CLOSE_SPREAD'] = float(row['BOOK_HOME_SPREAD']) if has_sp else np.nan
                r_dict['OPEN_TOTAL'] = float(row['BOOK_TOTAL']) if has_tot else np.nan
                r_dict['CLOSE_TOTAL'] = float(row['BOOK_TOTAL']) if has_tot else np.nan
                new_rows.append(r_dict)
            else:
                idx = match_idx[0]
                is_ungraded = pd.isna(hist_df.at[idx, 'ACTUAL_TOTAL'])
                is_pre_game = str(row.get('GAME_STATE', 'pre')) == 'pre'
                if is_ungraded and is_pre_game:
                    for col in todays_df.columns:
                        hist_df.at[idx, col] = row[col]
                    if has_sp:
                        if pd.isna(hist_df.at[idx, 'OPEN_SPREAD']):
                            hist_df.at[idx, 'OPEN_SPREAD'] = float(row['BOOK_HOME_SPREAD'])
                        hist_df.at[idx, 'CLOSE_SPREAD'] = float(row['BOOK_HOME_SPREAD'])
                    if has_tot:
                        if pd.isna(hist_df.at[idx, 'OPEN_TOTAL']):
                            hist_df.at[idx, 'OPEN_TOTAL'] = float(row['BOOK_TOTAL'])
                        hist_df.at[idx, 'CLOSE_TOTAL'] = float(row['BOOK_TOTAL'])

        hist_df = hist_df.drop(columns=['KEY'])
        if new_rows:
            hist_df = pd.concat([hist_df, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        hist_df = todays_df.copy()
        valid_sp = hist_df['BOOK_SPREAD_STR'].astype(str).isin(['N/A', 'nan', 'None'])
        hist_df['OPEN_SPREAD'] = np.where(~valid_sp, hist_df['BOOK_HOME_SPREAD'], np.nan)
        hist_df['CLOSE_SPREAD'] = hist_df['OPEN_SPREAD']
        hist_df['OPEN_TOTAL'] = hist_df['BOOK_TOTAL']
        hist_df['CLOSE_TOTAL'] = hist_df['BOOK_TOTAL']

    for col in ['SU_RESULT', 'ATS_RESULT', 'OU_RESULT', 'SPREAD_TIER', 'TOTAL_DIRECTION', 'ML_VALUE_RESULT', 'ENGINE_VERSION']:
        if col not in hist_df.columns:
            hist_df[col] = None
        hist_df[col] = hist_df[col].astype(object)

    for col in ['ACTUAL_AWAY_PTS', 'ACTUAL_HOME_PTS', 'ACTUAL_TOTAL', 'ACTUAL_SPREAD',
                'TOTAL_MAE', 'SPREAD_MAE', 'PICKED_DOG', 'ATS_UNITS', 'OU_UNITS', 'ML_UNITS',
                'SPREAD_CLV', 'TOTAL_CLV']:
        if col not in hist_df.columns:
            hist_df[col] = np.nan

    ungraded = hist_df[hist_df['ACTUAL_TOTAL'].isna()]
    if not ungraded.empty:
        unique_dates = ungraded['GAME_DATE'].unique()
        for d in unique_dates:
            scores_dict = fetch_espn_final_scores(str(d))
            if not scores_dict:
                continue
            for idx in hist_df[hist_df['GAME_DATE'] == d].index:
                matchup = hist_df.at[idx, 'MATCHUP']
                if matchup in scores_dict:
                    grades = grade_matchup(hist_df.loc[idx], scores_dict[matchup])
                    for k, v in grades.items():
                        hist_df.at[idx, k] = v

    hist_df.to_csv(hist_path, index=False)
    write_edge_audit_report(hist_df)
    print("Historical telemetry log synced, graded, and edge_audit.md updated.")


if __name__ == "__main__":
    update_historical_log()
