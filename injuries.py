import requests
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
import config

TIMEZONE_ET = ZoneInfo("America/New_York")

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

# Expanded Empirical Point-Spread Impact Over Replacement (~100+ Stars & 2026-27 Starters)
HIGH_IMPACT_PLAYERS = {
    # Tier 1: MVP & Superstars (4.5 - 6.5 pts)
    'Nikola Jokic': 6.5, 'Giannis Antetokounmpo': 6.5, 'Luka Doncic': 6.0,
    'Shai Gilgeous-Alexander': 6.0, 'Jayson Tatum': 5.5, 'Joel Embiid': 5.5,
    'Stephen Curry': 5.0, 'Anthony Davis': 5.0, 'Victor Wembanyama': 5.0,
    'LeBron James': 4.5, 'Kevin Durant': 4.5, 'Devin Booker': 4.5,
    'Anthony Edwards': 4.5, 'Jalen Brunson': 4.5, 'Donovan Mitchell': 4.5,
    'Kawhi Leonard': 4.5,
    
    # Tier 2: All-Stars & Primary Offensive Engines (3.5 - 4.0 pts)
    'Tyrese Haliburton': 4.0, 'Ja Morant': 4.0, 'Trae Young': 4.0,
    'De\'Aaron Fox': 4.0, 'Kyrie Irving': 4.0, 'Cade Cunningham': 4.0,
    'Scottie Barnes': 4.0, 'Paolo Banchero': 4.0, 'Jaylen Brown': 4.0,
    'Domantas Sabonis': 4.0, 'Zion Williamson': 4.0, 'James Harden': 4.0,
    'Tyrese Maxey': 4.0, 'Pascal Siakam': 3.5, 'Bam Adebayo': 3.5,
    'Jimmy Butler': 3.5, 'LaMelo Ball': 3.5, 'Chet Holmgren': 3.5,
    'Karl-Anthony Towns': 3.5, 'Alperen Sengun': 3.5, 'Lauri Markkanen': 3.5,
    'Jaren Jackson Jr.': 3.5, 'Jamal Murray': 3.5, 'Damian Lillard': 3.5,
    'Cooper Flagg': 3.5, 'Paul George': 3.5, 'Cameron Boozer': 3.0,
    
    # Tier 3: High-Impact Starters & Secondary Creators (2.0 - 3.0 pts)
    'Darius Garland': 3.0, 'Brandon Ingram': 3.0, 'Jalen Williams': 3.0,
    'Franz Wagner': 3.0, 'Kristaps Porzingis': 3.0, 'Desmond Bane': 3.0,
    'Anfernee Simons': 3.0, 'DeMar DeRozan': 3.0, 'Zach LaVine': 3.0,
    'Dejounte Murray': 3.0, 'Julius Randle': 3.0, 'Michael Porter Jr.': 2.8,
    'Aaron Gordon': 2.5, 'Evan Mobley': 2.5, 'Jarrett Allen': 2.5,
    'Immanuel Quickley': 2.5, 'Tyler Herro': 2.5, 'CJ McCollum': 2.5,
    'OG Anunoby': 2.5, 'Mikal Bridges': 2.5, 'Derrick White': 2.5,
    'Jrue Holiday': 2.5, 'Jalen Green': 2.5, 'Fred VanVleet': 2.5,
    'Jerami Grant': 2.5, 'Coby White': 2.5, 'Nikola Vucevic': 2.5,
    'Kyle Kuzma': 2.5, 'Cam Thomas': 2.5, 'Austin Reaves': 2.5,
    'Bradley Beal': 2.5, 'Jalen Duren': 2.5, 'Brandon Miller': 2.5,
    'Jalen Suggs': 2.5, 'Shaedon Sharpe': 2.5, 'Josh Giddey': 2.5,
    'Dylan Harper': 2.5, 'Stephon Castle': 2.5, 'Devin Vassell': 2.5,
    'Jalen Johnson': 2.8, 'Dyson Daniels': 2.2, 'Trey Murphy III': 2.5,
    'VJ Edgecombe': 2.2, 'Ace Bailey': 2.2, 'Bennedict Mathurin': 2.2,
    'Zach Edey': 2.2, 'Andrew Nembhard': 2.2, 'Rudy Gobert': 2.5,
    'Naz Reid': 2.2, 'Donte DiVincenzo': 2.0, 'Norman Powell': 2.2,
    'Ivica Zubac': 2.2, 'RJ Barrett': 2.5, 'Jakob Poeltl': 2.0,
    'P.J. Washington': 2.0, 'Dereck Lively II': 2.2, 'Jordan Poole': 2.0,
    'Alex Sarr': 2.0, 'Amen Thompson': 2.2, 'Tari Eason': 2.0,
    'Jabari Smith Jr.': 2.0, 'Josh Hart': 2.2, 'Mitchell Robinson': 2.0,
    'Cason Wallace': 2.0, 'Alex Caruso': 2.0, 'Luguentz Dort': 2.0,
    'Peyton Watson': 2.0, 'Santi Aldama': 2.0, 'Nickeil Alexander-Walker': 2.0,
    'Kelly Oubre Jr.': 2.0, 'Klay Thompson': 1.8, 'Miles Bridges': 2.2,
    'Mark Williams': 2.0, 'Malcolm Brogdon': 1.8, 'Dennis Schroder': 1.8,
    'Ty Jerome': 1.8, 'Marcus Smart': 1.8, 'Kingston Flemings': 1.8
}

# Chronic / Season-Ending keywords that prove a player's absence is already baked in
CHRONIC_KEYWORDS = [
    'stepping away', 'not with team', 'out for season', 'season-ending',
    'acl', 'achilles', 'surgery', 'indefinitely', 'repair'
]

def load_recent_active_players(today_dt: datetime) -> dict:
    """Loads the last played date for every player who logged real NBA minutes."""
    players_path = config.PROCESSED_DATA_DIR / "player_last_played.csv"
    active_map = {}
    if players_path.exists():
        df = pd.read_csv(players_path)
        for _, r in df.iterrows():
            try:
                last_dt = datetime.strptime(str(r['LAST_PLAYED']), '%Y-%m-%d')
                days_since = (today_dt.replace(tzinfo=None) - last_dt).days
                active_map[(str(r['PLAYER_NAME']), str(r['TEAM_ABBREVIATION']))] = days_since
            except Exception:
                continue
    return active_map

def parse_and_append(item: dict, team_abb: str, records: list, active_map: dict):
    athlete = item.get('athlete', {}) if isinstance(item.get('athlete'), dict) else {}
    name = (
        athlete.get('displayName') or 
        athlete.get('fullName') or 
        item.get('name') or 
        item.get('athlete_name') or 
        ''
    )
    if not name or name == 'Unknown':
        return
        
    status_raw = str(item.get('status', '') or item.get('injuryStatus', '') or athlete.get('status', '')).lower()
    desc = str(item.get('shortComment', '') or item.get('longComment', '') or item.get('details', '')).lower()
    
    # STRICT STATUS CHECK: Prevents Questionable/Probable players from false-positives
    is_out = any(w in status_raw for w in ['out', 'injured reserve', 'ir', 'susp'])
    is_doubtful = 'doubtful' in status_raw
    
    if not (is_out or is_doubtful):
        return
        
    base_impact = HIGH_IMPACT_PLAYERS.get(name, 1.2)
    
    # GHOST PLAYER CHECK 1: Chronic/Season-Ending Keyword Filter (e.g., Porzingis stepping away, ACL surgery)
    is_chronic_keyword = any(kw in desc for kw in CHRONIC_KEYWORDS)
    
    # GHOST PLAYER CHECK 2: Has the player actually stepped on the court in the last 14 days?
    # If active_map has real season logs, any player with >14 days absence (or 0 games played) is ALREADY baked in!
    if active_map:
        days_since_played = active_map.get((name, team_abb), 999)
        is_ghost = is_chronic_keyword or (days_since_played > 14)
    else:
        is_ghost = is_chronic_keyword
        
    if is_ghost:
        final_impact = 0.0
        tag = "BAKED IN"
    else:
        # Fresh injury: 100% if Out, 70% if Doubtful
        final_impact = round(base_impact * (0.70 if is_doubtful else 1.0), 1)
        tag = "DOUBTFUL" if is_doubtful else "OUT"
        
    records.append({
        'TEAM_ABBREVIATION': team_abb,
        'PLAYER_NAME': name,
        'STATUS': tag,
        'POINT_IMPACT': final_impact,
        'DESCRIPTION': desc[:80]
    })

def fetch_live_injuries():
    print("Fetching active NBA injury reports (With Ghost Player Filter)...")
    today_dt = datetime.now(TIMEZONE_ET)
    active_map = load_recent_active_players(today_dt)
    
    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']
             
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'})
    
    records = []
    for t in teams:
        norm_t = normalize_team(t)
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries?team={t}"
        try:
            r = session.get(url, timeout=3)
            if r.status_code == 200:
                data = r.json()
                injuries = data.get('injuries', [])
                if isinstance(injuries, list):
                    for item in injuries:
                        parse_and_append(item, norm_t, records, active_map)
        except Exception:
            continue
            
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'DESCRIPTION'])
        
    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    active_deductions = len(df[df['POINT_IMPACT'] > 0])
    ghosts = len(df[df['POINT_IMPACT'] == 0])
    print(f"Tracked {active_deductions} fresh injuries | Filtered {ghosts} chronic/ghost players (0.0 pt penalty).")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
