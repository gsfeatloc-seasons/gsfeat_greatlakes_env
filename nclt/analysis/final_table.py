"""Final tables (PLAN.md W1): peak table, ablation, one factor at a time, failure breakdown.

Usage: python nclt/analysis/final_table.py                        (peak = <S>_bapc + SuperPoint+LightGlue)
       python nclt/analysis/final_table.py --peak bap            (any variant suffix, e.g. to test on older runs)
Writes results/report/peak.md, peak.csv, ablation.md, factors.md, failures.md, and prints them.
Runs that don't exist yet are skipped. Everything is computed from the per-photo files <session>_level<k>.json.

Success rule (PLAN.md, fixed 2026-11-28):
  success = GSFeatLoc returned a pose (>= 12 PnP inliers, i.e. not "failed") AND error < 0.5 m and < 5 deg.
  A failed photo is a failure; it is never scored at its starting guess.
  "fine" = the same with 0.25 m / 2 deg (close to NCLT's ~0.12 m ground-truth noise; read with care).
  "do nothing" = share of starting guesses that are already within 0.5 m / 5 deg (reference line).
  Thresholds = fine / medium bins of the long-term localization benchmark (Sattler et al., CVPR 2018).
[lo-hi] = 95% interval from a bootstrap over moments (the 5 cameras of one timestamp are resampled together).
Failure breakdown (share of all photos):
  (a) too few matches   : valid matches < 30
  (b) PnP fails         : valid >= 30 but inliers < 12
  (c) wrong answer      : a pose was returned but it is >= 0.5 m or >= 5 deg off
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/gsfeatloc")
SPLATS = Path("results/splat")
OUT = Path("results/report")
STRETCHES = ["A", "B", "C"]
SEASONS = {"2012-08-04": "summer", "2012-11-04": "fall", "2012-02-12": "winter"}
# Level index -> starting-guess size (95% within). Matches LEVELS in nclt/localize/localize.py (seed = index).
LEVELS = {0: "1m/5°", 1: "3m/15°", 2: "10m/30°", 3: "2m/10°", 4: "5m/20°"}
SWEEP_ORDER = [0, 3, 1, 4, 2]  # by size
MAIN_LEVEL = 1                  # 3 m / 15 deg
STRESS_LEVEL = 2                # 10 m / 30 deg
MIN_VALID = 30
TRANS_OK, ROT_OK = 0.5, 5.0
TRANS_FINE, ROT_FINE = 0.25, 2.0
N_BOOT = 2000
CONTENT = {"A": "next to buildings", "B": "mostly buildings, some trees", "C": "buildings + many trees"}

# Ablation ladder: each row adds one change to the row above it.
LADDER = [
    ("vanilla: NCLT poses, SuperPoint+SuperGlue", "stretch_{S}_2012-08-04"),
    ("+ clean poses (anchored BA, map photos only)", "stretch_{S}_bapc_2012-08-04"),
    ("+ SuperPoint+LightGlue", "stretch_{S}_bapc_2012-08-04_superpoint-lg"),
    ("+ 2 render-match rounds (final setup)", "stretch_{S}_bapc_2012-08-04_superpoint-lg_r2"),
]
# Tried on top of the final setup, didn't help (shown below the ladder).
TRIED_ON_TOP = [
    ("final setup", "stretch_{S}_bapc_2012-08-04_superpoint-lg_r2"),
    ("+ season-aware matching (drop tree/grass matches)", "stretch_{S}_bapc_2012-08-04_superpoint-lg_smask_r2"),
]
# Each change alone, starting from vanilla.
ALONE = [
    ("vanilla", "stretch_{S}_2012-08-04"),
    ("only clean poses", "stretch_{S}_bapc_2012-08-04"),
    ("only LightGlue", "stretch_{S}_2012-08-04_superpoint-lg"),
    ("only 2 rounds", "stretch_{S}_2012-08-04_r2"),
]
# One factor at a time (some were tested on older maps; the title says which).
FACTORS = {
    "Map quality (SuperPoint+SuperGlue)": [
        ("original NCLT poses", "stretch_{S}_2012-08-04"),
        ("free BA (leaky)", "stretch_{S}_ba_2012-08-04"),
        ("anchored BA (leaky)", "stretch_{S}_bap_2012-08-04"),
        ("anchored BA, map photos only", "stretch_{S}_bapc_2012-08-04"),
    ],
    "Matcher (original map)": [
        ("SuperPoint+SuperGlue", "stretch_{S}_2012-08-04"),
        ("SuperPoint+LightGlue", "stretch_{S}_2012-08-04_superpoint-lg"),
        ("ALIKED+LightGlue", "stretch_{S}_2012-08-04_aliked-lg"),
        ("LoFTR (full size)", "stretch_{S}_2012-08-04_loftr"),
        ("LoFTR (640 px)", "stretch_{S}_2012-08-04_loftr-640"),
    ],
    "Matcher (clean map)": [
        ("SuperPoint+SuperGlue", "stretch_{S}_bapc_2012-08-04"),
        ("SuperPoint+LightGlue", "stretch_{S}_bapc_2012-08-04_superpoint-lg"),
    ],
    "Appearance code (anchored BA, leaky map)": [
        ("zero (default)", "stretch_{S}_bap_2012-08-04"),
        ("mean", "stretch_{S}_bap_2012-08-04_app-mean"),
        ("fit to query", "stretch_{S}_bap_2012-08-04_app-fit"),
    ],
    "Render-match rounds (clean map + LightGlue)": [
        ("1 round", "stretch_{S}_bapc_2012-08-04_superpoint-lg"),
        ("2 rounds", "stretch_{S}_bapc_2012-08-04_superpoint-lg_r2"),
    ],
    "Season-aware matching (clean map + LightGlue)": [
        ("off, 1 round", "stretch_{S}_bapc_2012-08-04_superpoint-lg"),
        ("on, 1 round", "stretch_{S}_bapc_2012-08-04_superpoint-lg_smask_r1"),
        ("off, 2 rounds", "stretch_{S}_bapc_2012-08-04_superpoint-lg_r2"),
        ("on, 2 rounds", "stretch_{S}_bapc_2012-08-04_superpoint-lg_smask_r2"),
    ],
    "Render-match rounds (original map)": [
        ("1 round", "stretch_{S}_2012-08-04_r1"),
        ("2 rounds", "stretch_{S}_2012-08-04_r2"),
        ("3 rounds", "stretch_{S}_2012-08-04_r3"),
    ],
    "Number of summer passes in the map (B only, original poses)": [
        ("4 passes", "stretch_{S}_2012-08-04"),
        ("1 pass (B1)", "stretch_{S}1_2012-08-04"),
    ],
}


def load(run, session, level):
    path = ROOT / run / f"{session}_level{level}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def splat_metrics(run):
    base = run.split("_2012-08-04")[0] + "_2012-08-04"
    files = sorted((SPLATS / base).glob("results-*.json"))
    return json.loads(files[-1].read_text())["metrics"] if files else None


def score(records, level=None, seed=0):
    """All metrics for one run x session x level, from the per-photo records."""
    n = len(records)
    ok = np.array([not r["failed"] for r in records])
    t = np.array([r["translation_error"] for r in records])
    a = np.array([r["rotation_error"] for r in records])
    valid = np.array([r["valid"] for r in records])
    succ = ok & (t < TRANS_OK) & (a < ROT_OK)
    fine = ok & (t < TRANS_FINE) & (a < ROT_FINE)
    start = np.array([(r["init_translation_error"] < TRANS_OK) and (r["init_rotation_error"] < ROT_OK) for r in records])

    # Bootstrap over moments: photos of one timestamp (all cameras) move together.
    moments = np.unique([r["name"].split("_cam")[0] for r in records], return_inverse=True)[1]
    m = moments.max() + 1
    per_m = lambda x: np.bincount(moments, weights=x.astype(float), minlength=m)
    counts, s_m, f_m = per_m(np.ones(n)), per_m(succ), per_m(fine)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, m, size=(N_BOOT, m))
    tot = counts[draw].sum(1)
    ci = lambda x: tuple(np.percentile(100 * x[draw].sum(1) / tot, [2.5, 97.5]))

    few = valid < MIN_VALID
    return {
        "photos": n,
        "success": 100 * succ.mean(), "success_ci": ci(s_m),
        "fine": 100 * fine.mean(), "fine_ci": ci(f_m),
        "do_nothing": 100 * start.mean(),
        "returned_pose": 100 * ok.mean(),
        "median_m": float(np.median(t[succ])) if succ.any() else float("nan"),
        "median_deg": float(np.median(a[succ])) if succ.any() else float("nan"),
        "fail_few_matches": 100 * (~ok & few).mean(),
        "fail_pnp": 100 * (~ok & ~few).mean(),
        "fail_wrong": 100 * (ok & ~succ).mean(),
        "seconds": float(np.mean([r["seconds"] for r in records])),
    }


def cell(s, key="success"):
    lo, hi = s[f"{key}_ci"]
    return f"{s[key]:.0f}% [{lo:.0f}-{hi:.0f}]"


def peak(variant):
    rows, md = [], []
    md.append(f"## Peak table: `<S>_{variant}`\n")
    md.append("Success = returned a pose AND within 0.5 m / 5°. 'Do nothing' = starting guesses already within 0.5 m / 5°. "
              "Median error is over successful photos. [lo-hi] = 95% moment bootstrap.\n")
    md.append("| Stretch | Season | Start (95%) | Photos | Do nothing | Success | Fine (<0.25m+2°) | Returned a pose | Median m | Median ° | s/photo |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    run = f"stretch_{{S}}_{variant}"
    for S in STRETCHES:
        name = run.format(S=S)
        if not (ROOT / name).is_dir():
            md.append(f"| {S} | (not run yet: {name}) |||||||||| ")
            continue
        for level in [MAIN_LEVEL] + [l for l in SWEEP_ORDER if l != MAIN_LEVEL]:
            for session, season in SEASONS.items():
                rec = load(name, session, level)
                if rec is None:
                    continue
                s = score(rec)
                md.append(f"| {S} | {season} | {LEVELS[level]} | {s['photos']} | {s['do_nothing']:.0f}% | {cell(s)} | "
                          f"{cell(s, 'fine')} | {s['returned_pose']:.0f}% | {s['median_m']:.2f} | {s['median_deg']:.2f} | "
                          f"{s['seconds']:.2f} |")
                rows.append({"stretch": S, "season": season, "start": LEVELS[level],
                             **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if not k.endswith("_ci")},
                             "success_lo": round(s["success_ci"][0], 2), "success_hi": round(s["success_ci"][1], 2)})
    md.append("\n### Splat quality (held-out summer map photos)\n")
    md.append("Note: for `_bapc` maps the held-out photos keep their raw NCLT poses (~12 cm off the corrected map), "
              "so PSNR is lower than for `_bap` and is not evidence of map quality.\n")
    md.append("| Stretch | Content | PSNR | SSIM | LPIPS |")
    md.append("|---|---|---|---|---|")
    for S in STRETCHES:
        m = splat_metrics(run.format(S=S))
        if m:
            md.append(f"| {S} | {CONTENT[S]} | {m['psnr']:.2f} | {m['ssim']:.3f} | {m['lpips']:.3f} |")
    return "\n".join(md), rows


def season_cells(name, level):
    cells = []
    for session in SEASONS:
        rec = load(name, session, level)
        cells.append(f"{cell(score(rec))} / {score(rec)['median_m']:.2f} m" if rec else "")
    return cells


def table(title, variants, level, note=""):
    md = [f"### {title}\n"]
    if note:
        md.append(note + "\n")
    md.append("| Setting | Stretch | Summer | Fall | Winter |")
    md.append("|---|---|---|---|---|")
    any_row = False
    for S in STRETCHES:
        for label, pattern in variants:
            name = pattern.format(S=S)
            if not (ROOT / name).is_dir() or load(name, "2012-08-04", level) is None:
                continue
            any_row = True
            md.append(f"| {label} | {S} | " + " | ".join(season_cells(name, level)) + " |")
    md.append("")
    return md if any_row else []


def do_nothing_row(level):
    """The 'do nothing' rate is the same for every run at a level (same seeds); take it from vanilla."""
    cells = []
    for session in SEASONS:
        rates = [score(r)["do_nothing"] for S in STRETCHES
                 if (r := load(f"stretch_{S}_2012-08-04", session, level)) is not None]
        cells.append(f"{np.mean(rates):.0f}%" if rates else "")
    return cells


def ablation():
    md = []
    for level in (MAIN_LEVEL, 0):
        md.append(f"## Ablation, starting guess {LEVELS[level]}{' (main)' if level == MAIN_LEVEL else ''}\n")
        md.append("Success % [95% CI] / median error of successful photos. Rows not run yet are left out. "
                  f"Do nothing (start already within 0.5 m / 5°): summer / fall / winter = {' / '.join(do_nothing_row(level))}.\n")
        md += table("Ladder (each row adds one change)", LADDER, level)
        md += table("Each change alone, from vanilla", ALONE, level)
        md += table("Tried on top of the final setup", TRIED_ON_TOP, level)
    return "\n".join(md)


def factors():
    md = [f"## One factor at a time, starting guess {LEVELS[MAIN_LEVEL]} (main)\n",
          "Success % [95% CI] / median error of successful photos. Rows not run yet are left out.\n"]
    for title, variants in FACTORS.items():
        md += table(title, variants, MAIN_LEVEL)
    md.append(f"## Same, starting guess {LEVELS[0]}\n")
    for title, variants in FACTORS.items():
        md += table(title, variants, 0)
    return "\n".join(md)


def failures(variant):
    md = ["## Why photos fail\n",
          "Share of all photos. (a) too few matches: < 30 valid matches. (b) PnP fails: >= 30 matches but < 12 inliers. "
          "(c) wrong answer: a pose was returned but it is >= 0.5 m or >= 5° off.\n"]
    for label, pattern in [("vanilla", "stretch_{S}_2012-08-04"), ("final", f"stretch_{{S}}_{variant}")]:
        for level in (MAIN_LEVEL, 0):
            md.append(f"### {label} (`{pattern}`), start {LEVELS[level]}\n")
            md.append("| Stretch | Season | Success | (a) too few matches | (b) PnP fails | (c) wrong answer |")
            md.append("|---|---|---|---|---|---|")
            for S in STRETCHES:
                for session, season in SEASONS.items():
                    rec = load(pattern.format(S=S), session, level)
                    if rec is None:
                        continue
                    s = score(rec)
                    md.append(f"| {S} | {season} | {s['success']:.0f}% | {s['fail_few_matches']:.0f}% | "
                              f"{s['fail_pnp']:.0f}% | {s['fail_wrong']:.0f}% |")
            md.append("")
    return "\n".join(md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peak", default="bapc_2012-08-04_superpoint-lg_r2",
                        help="run name after 'stretch_<S>_', e.g. bapc_2012-08-04_superpoint-lg or bap_2012-08-04")
    args = parser.parse_args()
    variant = args.peak if "2012" in args.peak else f"{args.peak}_2012-08-04"

    OUT.mkdir(parents=True, exist_ok=True)
    peak_md, rows = peak(variant)
    (OUT / "peak.md").write_text(peak_md + "\n")
    if rows:
        with open(OUT / "peak.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    parts = {"ablation.md": ablation(), "factors.md": factors(), "failures.md": failures(variant)}
    for fname, text in parts.items():
        (OUT / fname).write_text(text + "\n")
    print(peak_md + "\n\n" + "\n\n".join(parts.values()))
    print(f"\nWritten to {OUT}/peak.md, peak.csv, " + ", ".join(parts))


if __name__ == "__main__":
    main()
