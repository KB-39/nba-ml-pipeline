import requests
import pandas as pd
import config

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

# Expanded Empirical Point-Spread Impact Over Replacement (~90+ Stars & Starters)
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
    'Cooper Flagg': 3.5, 'Paul George': 3.5,
    
    # Tier 3: High-Impact Starters & Secondary Creators (2.2 - 3.0 pts)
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
    'Jalen Johnson': 2.8, 'Dyson Daniels': 2.2, 'Trey Murphy III': 2.5,
    'Bennedict Mathurin': 2.2, 'Zach Edey': 2.2, 'Andrew Nembhard': 2.2,
    'Rudy Gobert': 2.5, 'Naz Reid': 2.2, 'Donte DiVincenzo': 2.0,
    'Norman Powell': 2.2, 'Ivica Zubac': 2.2, 'RJ Barrett': 2.5,
    'Jakob Poeltl': 2.0, 'P.J. Washington': 2.0, 'Dereck Lively II': 2.2,
    'Jordan Poole': 2.0, 'Alex Sarr': 2.0, 'Amen Thompson': 2.2,
    'Tari Eason': 2.0, 'Jabari Smith Jr.': 2.0, 'Josh Hart': 2.2,
    'Mitchell Robinson': 2.0, 'Cason Wallace': 2.0, 'Alex Caruso': 2.0,
    'Luguentz Dort': 2.0, 'Klay Thompson': 1.8, 'Miles Bridges': 2.2,
    'Mark Williams': 2.0, 'Malcolm Brogdon': 1.8, 'Dennis Schroder': 1.8,
    'Ty Jerome': 1.8, 'Marcus Smart': 1.8
}

def parse_and_append(item: dict, team_abb: str, records: list):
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
    
    is_sidelined = any(w in status_raw for w in ['out', 'doubtful', 'injured reserve', 'ir', 'susp']) or \
                   any(w in desc for w in ['ruled out', 'is out', 'will not play', 'doubtful', 'surgery'])
                   
    if is_sidelined:
        point_impact = HIGH_IMPACT_PLAYERS.get(name, 1.2)
        records.append({
            'TEAM_ABBREVIATION': team_abb,
            'PLAYER_NAME': name,
            'STATUS': 'DOUBTFUL' if 'doubtful' in status_raw else 'OUT',
            'POINT_IMPACT': point_impact,
            'DESCRIPTION': desc[:80]
        })

def fetch_live_injuries():
    print("Fetching active NBA injury reports...")
    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']
             
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })
    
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
                        parse_and_append(item, norm_t, records)
        except Exception:
            continue
            
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'DESCRIPTION'])
        
    df = df.drop_duplicates(subset=['TEAM_ABBREVIATION', 'PLAYER_NAME']).reset_index(drop=True)
    print(f"Successfully tracked {len(df)} sidelined players across the NBA.")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
