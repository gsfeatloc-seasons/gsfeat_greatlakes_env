"""Table of the follow-up experiments (nclt/jobs/7_experiments.sbatch), scored like the report.

Usage: python nclt/analysis/compare_experiments.py [results folder] [--stretch A_bapc] [--level 1] [--round 2]
       Paper setup (original map, 1 round):  python nclt/analysis/compare_experiments.py --stretch A B C --round 1
For each stretch and run: success (pose within 0.5 m and 5 deg), 95 % interval, wrong answers (a pose was returned
but it is off), and do nothing, for summer / fall / winter. Runs are read from <folder>/*_x_<config>_r<round>.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from final_table import LEVELS, MAIN_LEVEL, SEASONS, score  # noqa: E402

# Order = the story: reproduce the final setup, then change one thing at a time.
CONFIGS = [
    ("legacy-render-single", "1 photo at a time, rerun (check: matches report)"),
    ("sphere-render-single", "same noise, drawn per robot instead of per photo"),
    ("sphere-render-rig", "  + 5 cameras solved together"),
    ("planar-render-single", "realistic guess: x, y, heading only"),
    ("planar-render-nearest-single", "  splat rendered at nearest map pose"),
    ("planar-real-single", "  BASELINE: nearest real map photo"),
    ("planar-render-rig", "  + 5 cameras solved together"),
    ("planar-real-rig", "  baseline + 5 cameras together"),
]

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default="results/gsfeatloc")
parser.add_argument("--stretch", nargs="+", default=["A_bapc", "B_bapc", "C_bapc"])
parser.add_argument("--level", type=int, default=MAIN_LEVEL)
parser.add_argument("--round", type=int, default=2)
args = parser.parse_args()
root = Path(args.root)

print(f"Starting guess {LEVELS[args.level]} (planar: horizontal + heading only), {args.round} rounds. "
      "Cells: success % [95 % interval] / wrong answers %, summer | fall | winter.\n")
row = "{:<52}" + "{:>26}" * 3
for stretch in args.stretch:
    runs = {c: sorted(root.glob(f"stretch_{stretch}_2012-08-04_*_x_{c}_r{args.round}")) for c, _ in CONFIGS}
    if not any(runs.values()):
        continue
    print(f"Stretch {stretch}")
    print(row.format("Run", *SEASONS.values()))
    for config, label in CONFIGS:
        if not runs[config]:
            continue
        cells, nothing = [], []
        for session in SEASONS:
            path = runs[config][0] / f"{session}_level{args.level}.json"
            if not path.is_file():
                cells.append("-")
                continue
            s = score(json.loads(path.read_text()))
            lo, hi = s["success_ci"]
            cells.append(f"{s['success']:.0f}% [{lo:.0f}-{hi:.0f}] / {s['fail_wrong']:.0f}%")
            nothing.append(f"{s['do_nothing']:.0f}")
        print(row.format(label, *cells) + f"   do nothing {'/'.join(nothing)}%")
    print()
print("Compare rows with the same kind of starting guess: legacy/sphere rows with each other, planar rows with each other.")
