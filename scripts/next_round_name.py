"""Print the RoundName of the next upcoming round from the active fixture."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fixture_paths import resolve_fixture_path

fixture_path = resolve_fixture_path()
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
