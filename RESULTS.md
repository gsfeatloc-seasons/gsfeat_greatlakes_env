# Project overview and results

*For teammates and newcomers. Last updated 2026-11-28.* All runs are finished; ✅ = final.
Where files are and how to run things: [README.md](README.md). Full tables: `results/report/`.

## In one minute

- **GSFeatLoc** finds where a photo was taken using a 3D map made of Gaussian splats: it renders the map from a rough
  guess, matches features between the render and the photo, and solves for the camera pose. Its paper only tested
  small object scenes.
- **We test it on a real robot driving outdoors** (the NCLT dataset, U-M North Campus). The map is built from summer
  photos and queried with summer, fall and winter photos, on three parts of the route:
  **A** next to buildings, **B** mostly buildings, **C** lots of trees.
- **What we do:** start from vanilla GSFeatLoc, add one improvement at a time, measure how much each helps, and list
  what still limits it. GSFeatLoc's core is never changed; we only change the map, the matcher, and which matches are kept.
- **Main findings:** the map matters most. NCLT's camera poses are about 12 cm off; fixing them more than doubles
  success. A second render-match round then adds up to 11 points. Winter and tree-heavy views remain the hardest.

## How we score (read before quoting a number)

- **Success** = GSFeatLoc returns a pose **and** it is within **0.5 m and 5°** of the true pose. A failed photo is a failure.
- **Main starting guess: 3 m / 15° off** (about GPS-level error). We also test 1, 2 and 5 m, and 10 m as a stress test.
- **Why this strict:** at a 1 m starting guess, 65 % of guesses are *already* within 0.5 m / 5°, so "doing nothing"
  would look good. At 3 m only about 12 % are, so every success is earned. Each table shows this "do nothing" rate.
- The 0.5 m / 5° threshold is the standard one for outdoor cross-season localization (Sattler et al., CVPR 2018).
- **Older numbers** (earlier notes, the 76 % / 93 % figures) used "worked" = found *a* pose, right or wrong, at 1 m.
  They are higher. Don't mix them with the numbers here.

## The main result: one improvement at a time

Start 3 m / 15°. Success %, **summer / fall / winter**. Doing nothing: 13 / 12 / 12 %.

| Step (each row adds one thing) | A (buildings) | B (mostly buildings) | C (lots of trees) | Status |
|---|---|---|---|---|
| Vanilla GSFeatLoc (NCLT poses, SuperPoint+SuperGlue) | 34 / 19 / 15 | 9 / 2 / 0 | 18 / 5 / 6 | ✅ |
| + clean map poses | 72 / 60 / 50 | 48 / 40 / 33 | 41 / 24 / 15 | ✅ |
| + LightGlue matcher | 72 / 62 / 45 | 47 / 43 / 30 | 45 / 26 / 14 | ✅ |
| + 2 render-match rounds (**final setup**) | **80 / 71 / 56** | **58 / 50 / 34** | **54 / 32 / 17** | ✅ |
| *tried on top:* drop tree/grass matches | 81 / 72 / 52 | 57 / 51 / 32 | 47 / 26 / 16 | ✅ no gain |

Typical error of the photos that succeed: about 0.2–0.3 m.

## Everything we tested

| Idea | Why we tried it | What happened | Status |
|---|---|---|---|
| **Clean map poses** (anchored bundle adjustment) | Two independent checks say NCLT's camera poses are ~12 cm off, which blurs the map | **Biggest gain of the project** (table above). Bundle adjustment matches points between map photos and nudges the cameras until they agree, while keeping each within ~10 cm of NCLT's pose | ✅ |
| ↳ without the anchor ("free" BA) | Simpler | Bends the route away from NCLT's frame; errors stay ~0.33 m. Dropped | ✅ |
| ↳ first version used test photos by mistake | – | Fixed (map photos only, `_bapc`). The mistake changed summer by ≤ 3 points | ✅ |
| ↳ VGGT (neural network that predicts poses) | Could replace NCLT's poses | 3x worse than NCLT's own poses. Dropped | ✅ |
| **Better matchers** | Matching render to photo is the core step | LightGlue helps on the original map (A summer 34 → 42 %) but adds nothing on the clean map. ALIKED and LoFTR are worse. RoMa (tested on 20 photos): about 20x slower and often confidently wrong. Dropped | ✅ |
| **More render-match rounds** | GSFeatLoc's own future-work idea: re-render at the answer and match again | Little help on the original map (+0–5), but on the clean map it adds 3–11 points on every stretch at 3 m (A: 17 at 10 m). Part of the final setup | ✅ |
| **Appearance (brightness) correction** | Renders look darker or brighter than the photos | No gain. The matcher ignores overall brightness | ✅ |
| **Season-aware matching** | Trees and grass change with the seasons; buildings and roads don't. Drop matches on vegetation | No gain on A and B, worse on C (54 → 47 % summer): the tree matches that survive are mostly good ones, and removing them leaves too few. Dropped | ✅ |
| **How far off the starting guess can be** | A robot's rough guess varies | Success falls smoothly as the guess gets worse, with no sudden cliff. Final setup, summer, at 1 / 2 / 3 / 5 / 10 m: A 93 / 90 / 80 / 71 / 54 %, B 80 / 69 / 58 / 52 / 31 %, C 69 / 62 / 54 / 50 / 35 %. Vanilla A: 61 / 52 / 34 / 27 / 16 % | ✅ |
| **Trees vs buildings in view** | Our own idea: does scene content matter? | **Trees hurt, even within the same stretch and camera:** every +10 % of trees/grass in view cuts the odds of success by about a third, and more in winter. Clearest in C, where the share of trees varies most: from the least to the most tree-heavy third of photos, success drops 71 → 41 % (summer), 46 → 17 % (fall), 27 → 7 % (winter). A and B have too few trees (≤ 11 % of the view) to show it on their own. Buildings are no better than road and ground; what matters is vegetation | ✅ |
| **Number of drives in the map** (B) | B's 4 drives didn't line up | Before cleaning poses, 1 drive beat 4. After cleaning, 4 beat 1 | ✅ |

## Why photos still fail

- **Vanilla:** mostly *too few matches*. The blurry map doesn't look enough like the photo.
- **Clean map (A, B):** mostly *near misses*: a pose about 0.9 m off. That is what the second round fixes.
- **C in winter:** still mostly *too few matches*: snow and bare trees.
- Breakdown per stretch and season: `results/report/failures.md`.

## Limitations (we state these openly)

- NCLT's own "true" poses are ~12 cm off, so errors below ~0.15 m can't be measured reliably.
- One day per season, so results are "on these days", not seasons in general.
- Three stretches, so tree-heavy also means "a different place".
- Summer test photos come from the same drive as the map, so summer is optimistic. Fall and winter are the real test.
- Stretch A's map uses 1 drive, B and C use 4.
- GSFeatLoc needs a starting guess and solves in one shot (or a few rounds).

## Where to find things

| What | Where |
|---|---|
| Charts for the report | `results/report/figures/` (fig1 ladder, fig2 starting error, fig3 why photos fail, fig4 error curves, fig5 trees, fig6 example pictures) |
| Tables for the report | `results/report/`: `ablation.md` (table above, in full), `peak.md`, `factors.md`, `failures.md`, `scene_content.md` |
| Paper-style draft | `writeup/draft.md` |
| One folder per run (per-photo results, match pictures in `vis/`) | `results/gsfeatloc/<run>/`. How to read run names: [README.md](README.md) |
| Detailed plan and log of every run | `PLAN.md` (shared folder only) |
