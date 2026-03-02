"""Print the RoundName of the next upcoming round from the 2026 fixture."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

fixture_path = Path(__file__).parent.parent / 'data' / 'raw' / '2026_fixture_adjusted.json'
with open(fixture_path) as f:
    matches = json.load(f)

now = datetime.now(timezone.utc)

# Find earliest match date per round
rounds = {}
for m in matches:
    rn = m['RoundName']
    dt = datetime.fromisoformat(m['DateUtc'].replace('Z', '+00:00'))
    if rn not in rounds or dt < rounds[rn]:
        rounds[rn] = dt

upcoming = [(rn, dt) for rn, dt in rounds.items() if dt > now]
upcoming.sort(key=lambda x: x[1])

if not upcoming:
    print("No upcoming rounds found", file=sys.stderr)
    sys.exit(1)

print(upcoming[0][0])
