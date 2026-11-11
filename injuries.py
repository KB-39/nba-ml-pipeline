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

# Empirical point-spread value over replacement for key players
HIGH_IMPACT_PLAYERS = {
    # Superstars (5.0 - 6.5 points)
    'Nikola Jokic': 6.5, 'Giannis Antetokounmpo': 6.5, 'Luka Doncic': 6.0,
    'Shai Gilgeous-Alexander': 6.0, 'Jayson Tatum': 5.5, 'Joel Embiid': 5.5,
    'Stephen Curry': 5.0, 'Anthony Davis': 5.0, 'LeBron James': 4.5,
    'Kevin Durant': 4.5, 'Victor Wembanyama': 5.0, 'Devin Booker': 4.5,
    'Anthony Edwards': 4.5, 'Jalen Brunson': 4.5, 'Donovan Mitchell': 4.5,
    'Tyrese Haliburton': 4.0, 'Ja Morant': 4.0, 'Trae Young': 4.0,
    'De\'Aaron Fox': 4.0, 'Kawhi Leonard': 4.5,
    
    # High-Usage Starters & Secondary Stars (2.5 - 4.0 points)
    'Scottie Barnes': 4.0, 'Immanuel Quickley': 2.5, 'Pascal Siakam': 3.5,
    'Darius Garland': 3.0, 'Evan Mobley': 2.5, 'Bam Adebayo': 3.5,
    'Jimmy Butler': 3.5, 'Tyler Herro': 2.5, 'LaMelo Ball': 3.5,
    'Brandon Ingram': 3.0, 'Zion Williamson': 4.0, 'CJ McCollum': 2.5,
    'Chet Holmgren': 3.5, 'Jalen Williams': 3.0, 'Paolo Banchero': 4.0,
    'Franz Wagner': 3.0, 'Karl-Anthony Towns': 3.5, 'OG Anunoby': 2.5,
    'Mikal Bridges': 2.5, 'Derrick White': 2.5, 'Jaylen Brown': 4.0,
    'Kristaps Porzingis': 3.0, 'Jrue Holiday': 2.5, 'Alperen Sengun': 3.5,
    'Jalen Green': 2.5, 'Fred VanVleet': 2.5, 'Lauri Markkanen': 3.5,
    'Desmond Bane': 3.0, 'Jaren Jackson Jr.': 3.5, 'Anfernee Simons': 3.0,
    'Jerami Grant': 2.5, 'DeMar DeRozan': 3.0, 'Domantas Sabonis': 4.0,
    'Zach LaVine': 3.0, 'Coby White': 2.5, 'Nikola Vucevic': 2.5,
    'Kyle Kuzma': 2.5, 'Jordan Poole': 2.0, 'Cam Thomas': 2.5
}

def parse_single_injury(item: dict, team_abb: str) -> dict:
    athlete = item.get('athlete', {})
    name = athlete.get('displayName', 'Unknown')
    status = item.get('status', 'Unknown')
    desc = item.get('shortComment', '') or item.get('longComment', '')
    
    # Check if ruled OUT or DOUBTFUL
    if status.lower() in ['out', 'doubtful', 'injured reserve']:
        point_impact = HIGH_IMPACT_PLAYERS.get(name, 1.2)
        return {
            'TEAM_ABBREVIATION': team_abb,
            'PLAYER_NAME': name,
            'STATUS': status.upper(),
            'POINT_IMPACT': point_impact,
            'DESCRIPTION': desc
        }
    return None

def fetch_live_injuries():
    print("Fetching active NBA injury reports...")
    # Explicitly query all team feeds so ESPN never returns an empty payload
    teams = ['ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GS',
             'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NO', 'NY',
             'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SA', 'SAC', 'TOR', 'UTAH', 'WSH']
    
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    params = [('team', t) for t in teams]
    
    try:
        r = requests.get(url, params=params, timeout=10)
        data = r.json()
    except Exception as e:
        print(f"Error fetching injuries: {e}")
        return pd.DataFrame()

    records = []
    
    # Handle both nested and flat responses
    injuries_root = data.get('injuries', [])
    for entry in injuries_root:
        # If grouped by team:
        if 'injuries' in entry:
            raw_team = entry.get('team', {}).get('abbreviation', '')
            team_abb = normalize_team(raw_team)
            for item in entry.get('injuries', []):
                parsed = parse_single_injury(item, team_abb)
                if parsed:
                    records.append(parsed)
        # If flat list of injuries:
        else:
            raw_team = entry.get('team', {}).get('abbreviation', '') or entry.get('athlete', {}).get('team', {}).get('abbreviation', '')
            team_abb = normalize_team(raw_team)
            parsed = parse_single_injury(entry, team_abb)
            if parsed:
                records.append(parsed)

    df = pd.DataFrame(records)
    if df.empty:
        print("Notice: No matching Out/Doubtful injuries found.")
        return pd.DataFrame(columns=['TEAM_ABBREVIATION', 'PLAYER_NAME', 'STATUS', 'POINT_IMPACT', 'DESCRIPTION'])
        
    print(f"Successfully tracked {len(df)} sidelined players.")
    return df

def main():
    injuries_df = fetch_live_injuries()
    out_path = config.PROCESSED_DATA_DIR / "todays_injuries.csv"
    injuries_df.to_csv(out_path, index=False)
    print(f"Injury dataset saved to {out_path}")

if __name__ == "__main__":
    main()
