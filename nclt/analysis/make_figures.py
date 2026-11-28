"""Final figures for the report (PLAN.md W7). Same success rule and runs as nclt/analysis/final_table.py.

Usage: python nclt/analysis/make_figures.py
Writes results/report/figures/ (and a copy in writeup/figures/ for the draft):
  fig1_ladder.png       success per improvement step (the ablation ladder), start 3 m / 15°
  fig2_start_error.png  success vs size of the starting-guess error, vanilla vs final setup, with "do nothing"
  fig3_failures.png     why photos fail (success / wrong answer / PnP fails / too few matches), vanilla vs final
  fig4_error_curve.png  cumulative % of photos within each position error, final setup
  fig5_trees.png        success vs share of trees/grass in view, within each stretch (needs scene_content.csv)
  fig6_examples.png     4 match pictures: render (right) vs real photo (left), green = accepted matches
Numbers behind every chart are in the tables in results/report/ (ablation.md, failures.md, scene_content.md).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from final_table import LEVELS, MAIN_LEVEL, SEASONS, STRETCHES, load, score  # noqa: E402

OUT = Path("results/report/figures")
WRITEUP = Path("writeup/figures")
CONTENT = {"A": "A: next to buildings", "B": "B: mostly buildings", "C": "C: buildings + many trees"}
VANILLA = "stretch_{S}_2012-08-04"
FINAL = "stretch_{S}_bapc_2012-08-04_superpoint-lg_r2"
LADDER = [
    ("vanilla", VANILLA),
    ("+ clean\nposes", "stretch_{S}_bapc_2012-08-04"),
    ("+ LightGlue", "stretch_{S}_bapc_2012-08-04_superpoint-lg"),
    ("+ 2 rounds\n(final)", FINAL),
]
SWEEP = [0, 3, 1, 4, 2]  # level indices ordered by size: 1, 2, 3, 5, 10 m
SWEEP_M = [1, 2, 3, 5, 10]

# Validated categorical slots 1-3 (seasons, all-pairs) and 1-4 (failure stack, adjacent); dataviz default palette.
SEASON_COLOR = {"summer": "#257de0", "fall": "#f47230", "winter": "#00b894"}
OUTCOME_COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#d9d9d9", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10, "axes.titleweight": "bold"})


def style(ax, ygrid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def do_nothing(level):
    """Share of starting guesses already within 0.5 m / 5° (same seeds for every run), averaged over stretches and seasons."""
    rates = [score(r)["do_nothing"] for S in STRETCHES for s in SEASONS
             if (r := load(VANILLA.format(S=S), s, level)) is not None]
    return float(np.mean(rates))


def season_legend(fig, extra=()):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", linewidth=2, markersize=7, label=s) for s, c in SEASON_COLOR.items()]
    fig.legend(handles=handles + list(extra), loc="upper right", ncol=len(handles) + len(extra), frameon=False,
               bbox_to_anchor=(0.99, 1.0))


def fig1_ladder():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    base = do_nothing(MAIN_LEVEL)
    width = 0.26
    for ax, S in zip(axes, STRETCHES):
        for i, (label, pattern) in enumerate(LADDER):
            for j, (session, season) in enumerate(SEASONS.items()):
                rec = load(pattern.format(S=S), session, MAIN_LEVEL)
                if rec is None:
                    continue
                s = score(rec)
                x = i + (j - 1) * width
                ax.bar(x, s["success"], width, color=SEASON_COLOR[season], edgecolor="white", linewidth=1.5)
                lo, hi = s["success_ci"]
                ax.plot([x, x], [lo, hi], color=TEXT2, linewidth=0.8)
                if i == len(LADDER) - 1:
                    ax.text(x, hi + 2, f"{s['success']:.0f}", ha="center", va="bottom", color=TEXT, fontsize=8)
        ax.axhline(base, color=NEUTRAL, linestyle="--", linewidth=1)
        ax.set_xticks(range(len(LADDER)), [l for l, _ in LADDER])
        ax.set_title(CONTENT[S], loc="left")
        style(ax)
    from matplotlib.lines import Line2D
    axes[0].set_ylabel("Success (%): pose within 0.5 m and 5°")
    axes[0].set_ylim(0, 100)
    season_legend(fig, (Line2D([], [], color=NEUTRAL, linestyle="--", linewidth=1,
                               label="do nothing"),))
    fig.suptitle("Each improvement, one at a time (start 3 m / 15°)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig1_ladder.png", dpi=200)
    plt.close(fig)


def fig2_start_error():
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    nothing = [do_nothing(l) for l in SWEEP]
    for ax, S in zip(axes, STRETCHES):
        for session, season in SEASONS.items():
            for pattern, ls, mfc, lw in ((FINAL, "-", None, 2), (VANILLA, "--", "white", 1.3)):
                ys = []
                for l in SWEEP:
                    rec = load(pattern.format(S=S), session, l)
                    ys.append(score(rec)["success"] if rec else np.nan)
                c = SEASON_COLOR[season]
                ax.plot(SWEEP_M, ys, ls, color=c, linewidth=lw, marker="o", markersize=6 if lw == 2 else 5,
                        markerfacecolor=mfc or c, markeredgecolor=c if mfc else "white", markeredgewidth=1.2)
        ax.plot(SWEEP_M, nothing, ":", color=NEUTRAL, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_xticks(SWEEP_M, [f"{m} m\n{LEVELS[l].split('/')[1]}" for m, l in zip(SWEEP_M, SWEEP)])
        ax.minorticks_off()
        ax.set_title(CONTENT[S], loc="left")
        ax.set_xlabel("Starting-guess error (95 % of guesses within)")
        style(ax)
    axes[0].set_ylabel("Success (%): pose within 0.5 m and 5°")
    axes[0].set_ylim(0, 100)
    extra = (Line2D([], [], color=TEXT2, linewidth=2, label="final setup"),
             Line2D([], [], color=TEXT2, linewidth=1.3, linestyle="--", label="vanilla"),
             Line2D([], [], color=NEUTRAL, linewidth=1.5, linestyle=":", label="do nothing"))
    season_legend(fig, extra)
    fig.suptitle("How far off the starting guess can be", x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig2_start_error.png", dpi=200)
    plt.close(fig)


def fig3_failures():
    keys = ["success", "fail_wrong", "fail_pnp", "fail_few_matches"]
    names = ["success", "wrong answer (pose > 0.5 m or 5° off)", "matches, but PnP finds no pose", "too few matches (< 30)"]
    rows = [(S, season, session) for S in STRETCHES for session, season in SEASONS.items()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (title, pattern) in zip(axes, (("Vanilla", VANILLA), ("Final setup", FINAL))):
        for y, (S, season, session) in enumerate(rows):
            rec = load(pattern.format(S=S), session, MAIN_LEVEL)
            if rec is None:
                continue
            s = score(rec)
            left = 0
            for k, key in enumerate(keys):
                v = s[key]
                ax.barh(y, v, left=left, color=OUTCOME_COLOR[k], edgecolor="white", linewidth=1.5, height=0.75)
                if v >= 9:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if k == 0 else TEXT)
                left += v
        ax.set_xlim(0, 100)
        ax.set_title(f"{title} (start 3 m / 15°)", loc="left")
        ax.set_xlabel("Share of photos (%)")
        style(ax, ygrid=False)
        ax.invert_yaxis() if ax is axes[0] else None
    axes[0].set_yticks(range(len(rows)), [f"{S}  {season}" for S, season, _ in rows])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(OUTCOME_COLOR, names)], loc="upper right", ncol=4,
               frameon=False, bbox_to_anchor=(0.99, 1.0), fontsize=8)
    fig.suptitle("Why photos fail", x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig3_failures.png", dpi=200)
    plt.close(fig)


def fig4_error_curve():
    xs = np.linspace(0, 1.5, 301)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, S in zip(axes, STRETCHES):
        for session, season in SEASONS.items():
            rec = load(FINAL.format(S=S), session, MAIN_LEVEL)
            err = np.array([r["translation_error"] if not r["failed"] else np.inf for r in rec])
            ax.plot(xs, [100 * np.mean(err <= x) for x in xs], color=SEASON_COLOR[season], linewidth=2)
        for x, label in ((0.12, "pose noise\n0.12 m"), (0.5, "0.5 m")):
            ax.axvline(x, color=NEUTRAL, linestyle="--", linewidth=1)
            ax.text(x + 0.02, 96, label, color=TEXT2, fontsize=7.5, va="top")
        ax.set_xlim(0, 1.5)
        ax.set_title(CONTENT[S], loc="left")
        ax.set_xlabel("Position error (m)")
        style(ax)
    axes[0].set_ylabel("Photos with a pose this close (%)")
    axes[0].set_ylim(0, 100)
    season_legend(fig)
    fig.suptitle("Position error of the final setup (start 3 m / 15°; failed photos never count)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig4_error_curve.png", dpi=200)
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def fig5_trees():
    path = Path("results/report/scene_content.csv")
    if not path.is_file():
        print("skip fig5: run nclt/analysis/scene_content.py first")
        return
    rows = list(csv.DictReader(path.open()))
    labels = ["fewest", "middle", "most"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, S in zip(axes, STRETCHES):
        sub = [r for r in rows if r["stretch"] == S]
        nature = np.array([float(r["nature"]) for r in sub])
        edges = np.quantile(nature, [1 / 3, 2 / 3])
        for j, season in enumerate(SEASON_COLOR):
            pts, cis = [], []
            for b in range(3):
                sel = [r for r, n in zip(sub, nature) if np.searchsorted(edges, n) == b and r["season"] == season]
                k = sum(int(r["success"]) for r in sel)
                pts.append(100 * k / len(sel))
                cis.append(wilson(k, len(sel)))
            x = np.arange(3) + (j - 1) * 0.06
            cis = np.array(cis)
            ax.errorbar(x, pts, yerr=[np.array(pts) - cis[:, 0], cis[:, 1] - np.array(pts)], color=SEASON_COLOR[season],
                        marker="o", markersize=7, linewidth=2, capsize=2, elinewidth=0.8,
                        markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(range(3), [f"{l}\n({lo})" for l, lo in zip(labels, (f"< {100 * edges[0]:.0f} %",
                                                                         f"{100 * edges[0]:.0f}–{100 * edges[1]:.0f} %",
                                                                         f"> {100 * edges[1]:.0f} %"))])
        ax.set_xlim(-0.3, 2.3)
        ax.set_title(CONTENT[S], loc="left")
        ax.set_xlabel("Trees + grass in view (thirds of this stretch's photos)")
        style(ax)
    axes[0].set_ylabel("Success (%): pose within 0.5 m and 5°")
    axes[0].set_ylim(0, 100)
    season_legend(fig)
    fig.suptitle("Success vs trees in view, within each stretch (start 3 m / 15°)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig5_trees.png", dpi=200)
    plt.close(fig)


EXAMPLES = [
    ("stretch_A_bapc_2012-08-04_superpoint-lg_r2", "2012-02-12_1329069462555022_cam1",
     "A, winter: success, 0.15 m off"),
    ("stretch_C_bapc_2012-08-04_superpoint-lg_r2", "2012-08-04_1344083909642631_cam2",
     "C, summer, 49 % trees: success, 0.27 m off"),
    ("stretch_C_bapc_2012-08-04_superpoint-lg_r2", "2012-08-04_1344083807431382_cam1",
     "C, summer, 42 % trees: wrong answer (3.1 m off)"),
    ("stretch_C_bapc_2012-08-04_superpoint-lg_r1", "2012-02-12_1329071341136830_cam4",
     "C, winter, 46 % trees: only 6 matches, no pose"),
]


def fig6_examples():
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.6))
    for ax, (run, stem, caption) in zip(axes.flat, EXAMPLES):
        img = plt.imread(Path("results/gsfeatloc") / run / "vis" / f"{stem}.jpg")
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(caption, loc="left", fontsize=9.5)
    fig.suptitle("Each pair: real query photo (left), splat rendered at GSFeatLoc's current guess (right). "
                 "Green lines: matches PnP accepted.",
                 x=0.01, ha="left", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "fig6_examples.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1_ladder, fig2_start_error, fig3_failures, fig4_error_curve, fig5_trees, fig6_examples):
        f()
        print("done", f.__name__)
    # A copy next to the write-up, so writeup/draft.md shows the charts on GitHub (results/ is not in git).
    import shutil
    WRITEUP.mkdir(parents=True, exist_ok=True)
    for png in OUT.glob("fig*.png"):
        shutil.copy2(png, WRITEUP / png.name)
    print(f"Figures in {OUT}/ and {WRITEUP}/")


if __name__ == "__main__":
    main()
