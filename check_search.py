"""Check the REAL product search on your computer (no API key needed).

Usage:
  python check_search.py "שברולט מליבו" "צופר"
  python check_search.py "סוזוקי סןויפט" "רפידות בלם"
  python check_search.py "Toyota Corolla 2016" "brake pads" US
"""
import sys
import time

from src.tools import search_parts_online

car = sys.argv[1] if len(sys.argv) > 1 else "שברולט מליבו"
part = sys.argv[2] if len(sys.argv) > 2 else "צופר"
market = sys.argv[3] if len(sys.argv) > 3 else "IL"
make, _, model = car.partition(" ")
start = time.time()
r = search_parts_online(part, make, model or make, None, market)
if "error" in r:
    print("ERROR:", r["error"])
    sys.exit(1)
print(f"Searched: {r['part_searched']} for {r['car_searched']}  ({time.time() - start:.1f} s)")
print("Queries:", r["queries"])
print(f"\nPRODUCT PAGES ({len(r['results'])}):")
for i, x in enumerate(r["results"], 1):
    print(f"{i}. [{x['match']}] {x['price'] or ''} {x['title']}\n   {x['url']}")
print(f"\nOTHER SITES ({len(r['other_sites'])}):")
for x in r["other_sites"]:
    print(f"-  {x['title']}\n   {x['url']}")
