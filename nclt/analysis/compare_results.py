"""Compares every GSFeatLoc run in one short table, scored like the report.

Usage: python nclt/analysis/compare_results.py [results folder] [--level K]
Uses shared_results/ if it exists (the team's shared runs), otherwise results/gsfeatloc/.
Level K: 0 = 1 m, 1 = 3 m / 15 deg (main, default), 2 = 10 m, 3 = 2 m, 4 = 5 m.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from final_table import LEVELS, MAIN_LEVEL, SEASONS, score  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?")
parser.add_argument("--level", type=int, default=MAIN_LEVEL)
args = parser.parse_args()
root = Path(args.root) if args.root else (Path("shared_results") if Path("shared_results").is_dir() else Path("results/gsfeatloc"))

runs = sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob(f"*_level{args.level}.json")))
if not runs:
    sys.exit(f"No results at level {args.level} in {root}/ yet.")

print(f"Results from {root}/, starting guess {LEVELS[args.level]} off.\n")
row = "{:<50}{:<8}{:>9}{:>16}{:>15}"
print(row.format("Run", "Season", "Success", "Typical error", "Do nothing"))
for run in runs:
    for session, season in SEASONS.items():
        path = run / f"{session}_level{args.level}.json"
        if not path.is_file():
            continue
        s = score(json.loads(path.read_text()))
        print(row.format(run.name, season, f"{s['success']:.0f}%", f"{s['median_m']:.2f} m", f"{s['do_nothing']:.0f}%"))
    print()

print("Success:       a pose is returned AND it is within 0.5 m and 5° of the truth. Higher is better.")
print("Typical error: median distance from the true position, over the photos that succeeded.")
print("Do nothing:    starting guesses that were already within 0.5 m and 5° (the bar to beat).")
print("\nFull table for one run:  python nclt/analysis/show_results.py " + str(root / "RUN_NAME"))
