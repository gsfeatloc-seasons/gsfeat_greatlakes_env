"""Prints one GSFeatLoc run as a table: every session x starting-guess level, scored like the report.

Usage: python nclt/analysis/show_results.py [results folder]
Success = a pose is returned AND it is within 0.5 m and 5 deg (fine: 0.25 m and 2 deg). "Do nothing" = starting
guesses already within 0.5 m / 5 deg. Median error is over successful photos. [lo-hi] = 95% moment bootstrap.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from final_table import LEVELS, SEASONS, SWEEP_ORDER, score  # noqa: E402

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gsfeatloc/stretch_A_bapc_2012-08-04_superpoint-lg_r2")
print(f"{folder}\n")
row = "{:<8}{:<9}{:>8}{:>11}{:>16}{:>8}{:>10}{:>9}{:>9}"
print(row.format("Season", "Start", "Photos", "Do nothing", "Success", "Fine", "Median m", "Median °", "s/photo"))
for session, season in SEASONS.items():
    for level in SWEEP_ORDER:
        path = folder / f"{session}_level{level}.json"
        if not path.is_file():
            continue
        s = score(json.loads(path.read_text()))
        lo, hi = s["success_ci"]
        print(row.format(season, LEVELS[level], s["photos"], f"{s['do_nothing']:.0f}%",
                         f"{s['success']:.0f}% [{lo:.0f}-{hi:.0f}]", f"{s['fine']:.0f}%",
                         f"{s['median_m']:.2f}", f"{s['median_deg']:.1f}", f"{s['seconds']:.2f}"))
print("\nSuccess = pose returned AND within 0.5 m and 5°. Fine = within 0.25 m and 2°. Medians are over successes.")
