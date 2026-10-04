"""Mappings and lookup tables for AFL data."""

# Venue to city mappings
venue_cities = {
    "M.C.G.": "Melbourne",
    "Docklands": "Melbourne",
    "Princes Park": "Melbourne",
    "Kardinia Park": "Geelong",
    "Gabba": "Brisbane",
    "Carrara": "Gold Coast",
    "Adelaide Oval": "Adelaide",
    "Football Park": "Adelaide",
    "S.C.G.": "Sydney",
    "Sydney Showground": "Sydney",
    "Stadium Australia": "Sydney",
    "Manuka Oval": "Canberra",
    "York Park": "Launceston",
    "Bellerive Oval": "Hobart",
    "Marrara Oval": "Darwin",
    "Cazaly's Stadium": "Cairns",
    "Traeger Park": "Alice Springs",
    "Eureka Stadium": "Ballarat",
    "Perth Stadium": "Perth",
    "Subiaco": "Perth",
    "Norwood Oval": "Adelaide",
    "Wellington": "Wellington",
    "Jiangwan Stadium": "Shanghai",
    "Summit Sports Park": "NZ (assumed)",
    "Barossa Oval": "Barossa",
    "Blacktown": "Sydney",
    "Riverway Stadium": "Townsville",
    # Modern venue name aliases (2026 fixture)
    "MCG": "Melbourne",
    "Marvel Stadium": "Melbourne",
    "SCG": "Sydney",
    "ENGIE Stadium": "Sydney",
    "GMHBA Stadium": "Geelong",
    "Optus Stadium": "Perth",
    "People First Stadium": "Gold Coast",
    "UTAS Stadium": "Launceston",
    "TIO Stadium": "Darwin",
    "TIO Traeger Park": "Alice Springs",
    "Corroboree Group Oval Manuka": "Canberra",
    "Barossa Park": "Barossa",
    "Ninja Stadium": "Hobart",
    "Hands Oval": "Bunbury",
}

# Team to city mappings
team_cities = {
    "Adelaide": "Adelaide",
    "Port Adelaide": "Adelaide",
    "Brisbane": "Brisbane",
    "Brisbane Lions": "Brisbane",
    "Carlton": "Melbourne",
    "Collingwood": "Melbourne",
    "Essendon": "Melbourne",
    "Fremantle": "Perth",
    "Geelong": "Geelong",
    "Gold Coast": "Gold Coast",
    "GWS": "Sydney",
    "Greater Western Sydney": "Sydney",
    "Hawthorn": "Melbourne",
    "Kangaroos": "Melbourne",
    "Melbourne": "Melbourne",
    "North Melbourne": "Melbourne",
    "Richmond": "Melbourne",
    "St Kilda": "Melbourne",
    "Sydney": "Sydney",
    "West Coast": "Perth",
    "Western Bulldogs": "Melbourne",
}

# Round type mappings
non_numeric_map = {
    'Opening Round': '0',
    'WF': '25',
    'Wildcard Final': '25',
    'Wild Card Final': '25',
    'EF': '26',
    'Elimination Final': '26',
    'QF': '27',
    'Qualifying Final': '27',
    'SF': '28',
    'Semi Final': '28',
    'PF': '29',
    'Preliminary Final': '29',
    'GF': '30',
    'Grand Final': '30'
}

# Calculate travel requirements
needs_travel = {}
for team, team_city in team_cities.items():
    needs_travel[team] = {}
    for venue, venue_city in venue_cities.items():
        needs_travel[team][venue] = (team_city != venue_city)