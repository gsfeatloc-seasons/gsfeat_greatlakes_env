"""S3 analysis: how scene content (buildings vs nature) and season affect GSFeatLoc, per photo.

Joins the segmentation (nclt/analysis/segment_queries.py) with per-photo localization results and reports:
  1. per stretch x season: average content, success %, error
  2. success % by how much of the view is nature / buildings (thirds of all photos), per season;
     2b. the same within each stretch (thirds of that stretch's photos)
  3. logistic regression: success ~ building + nature + sky + season (+ nature x season), with
     confidence intervals from a cluster bootstrap (the 5 cameras of one moment are resampled together).
     Model A pools all photos. Model B adds stretch and camera as fixed effects, so content effects come only from
     differences WITHIN a stretch and camera (PLAN.md W6). 3c fits model B's content terms per stretch.
  4. error of the photos that succeeded vs nature share (Spearman), per season
  5. success % per camera (each camera looks a fixed way, so content differs by camera)

Success (PLAN.md): GSFeatLoc returned a pose AND it is within 0.5 m / 5 deg. Content fractions are shares of the
usable image; building, nature and sky are compared against the rest (mostly road).

Content of a location: fall and winter photos are scored by the content of the nearest SUMMER query photo
from the same camera (within MATCH_RADIUS_M), so snow and bare trees don't change what a place "is".
Each photo's own (same-day) content is also kept, as own_*.

Usage: python nclt/analysis/scene_content.py                      (final setup, main 3 m / 15 deg start)
       python nclt/analysis/scene_content.py --run bapc_2012-08-04_superpoint-lg_r2 --level 0
Writes results/report/scene_content.md, scene_content.csv and s3_*.png.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

SEG = Path("results/segmentation")
ROOT = Path("results/gsfeatloc")
OUT = Path("results/report")
STRETCHES = ["A", "B", "C"]
SEASONS = {"2012-08-04": "summer", "2012-11-04": "fall", "2012-02-12": "winter"}
LEVELS = ["1 m / 5°", "3 m / 15°", "10 m / 30°", "2 m / 10°", "5 m / 20°"]
MATCH_RADIUS_M = 10.0
BOOTSTRAP = 500
# Categorical slots 1-3 of the dataviz default palette (validated order), one per season, plus a marker each.
SEASON_STYLE = {"summer": ("#257de0", "o"), "fall": ("#f47230", "s"), "winter": ("#00b894", "^")}
TEXT, GRID = "#333333", "#d9d9d9"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def load_records(run, level):
    records = []
    for S in STRETCHES:
        seg_path, run_dir = SEG / f"stretch_{S}.json", ROOT / f"stretch_{S}_{run}"
        if not seg_path.is_file() or not run_dir.is_dir():
            print(f"skip stretch {S}: missing {seg_path if not seg_path.is_file() else run_dir}")
            continue
        seg = json.loads(seg_path.read_text())
        queries = Path(f"data/nclt/stretch_{S}/queries")
        poses = {s: json.loads((queries / s / "poses.json").read_text())["poses"] for s in SEASONS}
        # Summer photos by camera, for the location-content lookup.
        summer = {}
        for name, T in poses["2012-08-04"].items():
            summer.setdefault(name.rsplit("cam", 1)[1], []).append((name, np.array(T)[:3, 3]))
        for session, season in SEASONS.items():
            results_path = run_dir / f"{session}_level{level}.json"
            if not results_path.is_file():
                continue
            for r in json.loads(results_path.read_text()):
                name = r["name"]
                camera = name.rsplit("cam", 1)[1]
                position = np.array(poses[session][name])[:3, 3]
                ref, dist = min(((n, np.linalg.norm(p - position)) for n, p in summer[camera]), key=lambda x: x[1])
                own, loc = seg[session][name], seg["2012-08-04"][ref]
                rec = {"stretch": S, "season": season, "camera": int(camera.split(".")[0]), "name": name,
                       "moment": f"{S}_{session}_{name.split('_')[0]}",
                       "returned": int(not r["failed"]), "error_m": r["translation_error"], "error_deg": r["rotation_error"],
                       "success": int((not r["failed"]) and r["translation_error"] < 0.5 and r["rotation_error"] < 5),
                       "summer_match_m": float(dist), "inliers": r["inliers"]}
                for g in ("building", "vegetation", "terrain", "sky", "road"):
                    rec[f"own_{g}"] = own[g]
                    rec[g] = loc[g] if dist <= MATCH_RADIUS_M else own[g]
                rec["nature"] = rec["vegetation"] + rec["terrain"]
                rec["own_nature"] = rec["own_vegetation"] + rec["own_terrain"]
                records.append(rec)
    return records


def logistic(X, y, iters=50):
    """Logistic regression by Newton's method, small ridge for stability."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(H, X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def design(records, fixed_effects=False):
    """Fractions in units of 10 percentage points, seasons as indicators (summer = baseline).
    fixed_effects: add stretch and camera indicators (baseline: the first stretch / camera present)."""
    names = ["intercept", "building", "nature", "sky", "fall", "winter", "nature x fall", "nature x winter"]
    stretches = sorted({r["stretch"] for r in records})[1:] if fixed_effects else []
    cameras = sorted({r["camera"] for r in records})[1:] if fixed_effects else []
    names += [f"stretch {S}" for S in stretches] + [f"camera {c}" for c in cameras]
    rows = []
    for r in records:
        fall, winter = r["season"] == "fall", r["season"] == "winter"
        b, n, s = 10 * r["building"], 10 * r["nature"], 10 * r["sky"]
        rows.append([1, b, n, s, fall, winter, n * fall, n * winter]
                    + [r["stretch"] == S for S in stretches] + [r["camera"] == c for c in cameras])
    return names, np.array(rows, float), np.array([r["success"] for r in records], float)


def regression(records, rng, fixed_effects=False):
    names, X, y = design(records, fixed_effects)
    w = logistic(X, y)
    moments = sorted({r["moment"] for r in records})
    index = {m: [] for m in moments}
    for i, r in enumerate(records):
        index[r["moment"]].append(i)
    boots = []
    for _ in range(BOOTSTRAP):
        pick = np.concatenate([index[m] for m in rng.choice(moments, len(moments))])
        boots.append(logistic(X[pick], y[pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return names, w, lo, hi


def fmt_pct(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% [{lo:.0f}-{hi:.0f}] (n={n})" if n else "-"


def thirds(values):
    return np.quantile(values, [1 / 3, 2 / 3])


def binned(records, key, edges):
    labels = [f"low (<{100 * edges[0]:.0f}%)", f"mid ({100 * edges[0]:.0f}-{100 * edges[1]:.0f}%)", f"high (>{100 * edges[1]:.0f}%)"]
    table = {}
    for season in SEASONS.values():
        sub = [r for r in records if r["season"] == season]
        for b, label in enumerate(labels):
            sel = [r for r in sub if np.searchsorted(edges, r[key]) == b]
            table[(season, label)] = (sum(r["success"] for r in sel), len(sel))
    return labels, table


def plot_binned(path, title, labels, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    x = np.arange(len(labels))
    ends = []
    for i, season in enumerate(SEASONS.values()):
        color, marker = SEASON_STYLE[season]
        k_n = [table[(season, lab)] for lab in labels]
        pct = np.array([100 * k / n if n else np.nan for k, n in k_n])
        ci = np.array([wilson(k, n) for k, n in k_n])
        xs = x + (i - 1) * 0.06
        ax.errorbar(xs, pct, yerr=[pct - ci[:, 0], ci[:, 1] - pct], color=color, marker=marker, markersize=8,
                    linewidth=2, capsize=3, label=season, markeredgecolor="white", markeredgewidth=1)
        ends.append([pct[-1], season, xs[-1]])
    # Direct labels at the right end, pushed apart so they never overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
    for y, season, x_end in ends:
        ax.text(len(labels) - 1 + 0.14, y, season, va="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.3, len(labels) - 0.45)
    ax.set_ylabel("Success: within 0.5 m / 5° (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="bapc_2012-08-04_superpoint-lg_r2", help="final setup (PLAN.md); run name after 'stretch_<S>_'")
    parser.add_argument("--level", type=int, default=1, help="starting-guess level: 0 = 1 m, 1 = 3 m (main), 2 = 10 m, 3 = 2 m, 4 = 5 m")
    args = parser.parse_args()

    records = load_records(args.run, args.level)
    if not records:
        raise SystemExit("No records: run nclt/analysis/segment_queries.py and the localization first.")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    md = [f"# S3 scene content vs GSFeatLoc (run `<S>_{args.run}`, start {LEVELS[args.level]})\n",
          f"{len(records)} query photos. Content = share of the usable image (robot masked out), SegFormer-B2 (Cityscapes). "
          f"'nature' = vegetation + terrain. Fall/winter photos use the content of the nearest summer photo from the same "
          f"camera (median {np.median([r['summer_match_m'] for r in records if r['season'] != 'summer']):.1f} m away). "
          f"Success = returned a pose AND within 0.5 m / 5°. Success % has a 95% Wilson interval.\n"]

    md += ["## 1. Per stretch and season\n",
           "| Stretch | Season | Building | Nature | Sky | Road | Success | Median error (successes) | Returned a pose |",
           "|---|---|---|---|---|---|---|---|---|"]
    for S in STRETCHES:
        for season in SEASONS.values():
            sub = [r for r in records if r["stretch"] == S and r["season"] == season]
            if not sub:
                continue
            ok = [r for r in sub if r["success"]]
            close = np.mean([r["returned"] for r in sub])
            md.append(f"| {S} | {season} | {np.mean([r['building'] for r in sub]):.0%} | {np.mean([r['nature'] for r in sub]):.0%} | "
                      f"{np.mean([r['sky'] for r in sub]):.0%} | {np.mean([r['road'] for r in sub]):.0%} | "
                      f"{fmt_pct(len(ok), len(sub))} | {np.median([r['error_m'] for r in ok]) if ok else float('nan'):.2f} m | {close:.0%} |")
    md.append("")

    for key, word in (("nature", "nature (vegetation + terrain)"), ("building", "buildings")):
        edges = thirds([r[key] for r in records])
        labels, table = binned(records, key, edges)
        md += [f"## 2. Success % by share of {word} in view (thirds of all photos)\n",
               "| Season | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for season in SEASONS.values():
            md.append(f"| {season} | " + " | ".join(fmt_pct(*table[(season, lab)]) for lab in labels) + " |")
        png = OUT / f"s3_success_vs_{key}.png"
        plot_binned(png, f"Localized photos vs share of {word} in view", labels, table)
        md += ["", f"![]({png.name})", ""]

    md += ["## 2b. Success % by share of nature, within each stretch (thirds of that stretch's photos)\n",
           "Same place, so differences here are not 'a different stretch'.\n",
           "| Stretch | Season | low nature | mid | high nature |", "|---|---|---|---|---|"]
    for S in STRETCHES:
        sub = [r for r in records if r["stretch"] == S]
        if not sub:
            continue
        edges = thirds([r["nature"] for r in sub])
        labels, table = binned(sub, "nature", edges)
        for season in SEASONS.values():
            md.append(f"| {S} ({100 * edges[0]:.0f} / {100 * edges[1]:.0f}% cut) | {season} | "
                      + " | ".join(fmt_pct(*table[(season, lab)]) for lab in labels) + " |")
    md.append("")

    md += ["## 3. Logistic regression: chance a photo localizes\n",
           "Odds ratio per +10 percentage points of content, compared with the rest of the view (mostly road); season "
           f"terms vs summer. 95% CI from a bootstrap over moments ({BOOTSTRAP} resamples; the 5 cameras of one moment "
           "move together). CI not crossing 1 = clear effect.\n"]
    fits = {}
    for fe, title in ((False, "Model A: all photos pooled"), (True, "Model B: + stretch and camera fixed effects (within-stretch, within-camera)")):
        names, w, lo, hi = regression(records, rng, fixed_effects=fe)
        fits[fe] = dict(zip(names, zip(w, lo, hi)))
        md += [f"### {title}\n", "| Term | Odds ratio | 95% CI |", "|---|---|---|"]
        for i, n in enumerate(names[1:], start=1):
            md.append(f"| {n} | {np.exp(w[i]):.2f} | {np.exp(lo[i]):.2f} - {np.exp(hi[i]):.2f} |")
        md.append("")
    md += ["### 3c. Model B per stretch (camera fixed effects, content terms only)\n",
           "| Stretch | building | nature | nature x fall | nature x winter |", "|---|---|---|---|---|"]
    for S in STRETCHES:
        sub = [r for r in records if r["stretch"] == S]
        if not sub:
            continue
        names, w, lo, hi = regression(sub, rng, fixed_effects=True)
        cell = lambda t: f"{np.exp(w[names.index(t)]):.2f} [{np.exp(lo[names.index(t)]):.2f}-{np.exp(hi[names.index(t)]):.2f}]"
        md.append(f"| {S} | " + " | ".join(cell(t) for t in ("building", "nature", "nature x fall", "nature x winter")) + " |")
    md.append("")

    md += ["## 4. Error of photos that succeeded vs nature share (Spearman)\n", "| Season | rho | p | n |", "|---|---|---|---|"]
    for season in SEASONS.values():
        ok = [r for r in records if r["season"] == season and r["success"]]
        if len(ok) > 10:
            rho, p = spearmanr([r["nature"] for r in ok], [r["error_m"] for r in ok])
            md.append(f"| {season} | {rho:.2f} | {p:.3g} | {len(ok)} |")
    md.append("")

    md += ["## 5. Success % per camera\n", "| Stretch | Camera | Building | Nature | Summer | Fall | Winter |", "|---|---|---|---|---|---|---|"]
    for S in STRETCHES:
        for cam in sorted({r["camera"] for r in records if r["stretch"] == S}):
            sub = [r for r in records if r["stretch"] == S and r["camera"] == cam]
            cells = []
            for season in SEASONS.values():
                s = [r for r in sub if r["season"] == season]
                cells.append(f"{100 * np.mean([r['success'] for r in s]):.0f}%" if s else "-")
            md.append(f"| {S} | {cam} | {np.mean([r['building'] for r in sub]):.0%} | {np.mean([r['nature'] for r in sub]):.0%} | " + " | ".join(cells) + " |")

    (OUT / "scene_content.md").write_text("\n".join(md) + "\n")
    with open(OUT / "scene_content.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("\n".join(md))
    print(f"\nWritten to {OUT}/scene_content.md, scene_content.csv, s3_*.png")


if __name__ == "__main__":
    main()
