# GSFeatLoc on a Real Robot Across Seasons: What Limits Gaussian-Splat Visual Localization Outdoors?

*Draft, 2026-11-28. All runs are finished; every number below comes from `results/report/` (tables) and
`results/report/figures/` (charts), made by `nclt/analysis/final_table.py`, `nclt/analysis/scene_content.py` and `nclt/analysis/make_figures.py`.*

---

## Abstract

GSFeatLoc (Lee & Bretl, 2025) localizes a camera against a 3D Gaussian Splatting (3DGS) map by rendering the map at a
starting guess, matching the render to the query photo, lifting the matches to 3D with the rendered depth, and solving
PnP. It was evaluated only on object-centric scenes with clean, dataset-provided poses. We test it on real long-term
outdoor robot data (NCLT): a map built from summer photos, queried with summer, fall and winter photos on three stretches
of a campus route with different amounts of vegetation. We keep GSFeatLoc's core unchanged and measure what each
improvement adds. A photo counts as a success only if GSFeatLoc returns a pose within 0.5 m and 5° of ground truth. From a
GPS-level starting guess (3 m / 15°), vanilla GSFeatLoc succeeds on 20 / 9 / 7 % of summer / fall / winter queries
(averaged over the three stretches). The largest gain comes from the map: NCLT's camera poses are about 12 cm off, and
fixing them with anchored bundle adjustment on map photos only raises success to 54 / 41 / 33 %. A second
render-and-match round, the paper's own future-work idea, then adds up to 11 points (64 / 51 / 36 %), but only once the
map is clean. A better matcher helps only on the original map. Season remains the main limit, and within a stretch, views
with more vegetation localize less often, more so in winter.

---

## 1. Introduction

Visual localization against a prior map is a basic need for mobile robots. Radiance-field maps (NeRF, 3DGS) are
attractive for it because they can render a realistic image and a depth map from any pose. GSFeatLoc replaces slow
photometric inversion with a single feature-matching step: render at the starting guess, match with SuperPoint +
SuperGlue, lift the rendered keypoints to 3D with the rendered depth, and solve PnP + RANSAC. On Synthetic NeRF and
Mip-NeRF360 it exceeds 90 % accuracy at about 0.1 s per image.

Two things were left open. All evaluated scenes are object-centric captures with clean poses, and the paper notes that
accuracy depends on reconstruction quality. It also names real-world robotics as future work. A robot's map is built
from its own, imperfect sensor poses, in large outdoor scenes that change with the seasons.

We study GSFeatLoc on NCLT (Carlevaris-Bianco et al., 2016) and ask two questions:

1. **What does each improvement add?** Starting from vanilla GSFeatLoc, we add one change at a time: clean map poses, a
   better matcher, a second render-and-match round. We also report what we tried that did not help.
2. **What still limits it?** Size of the starting-guess error, season, and scene content (how much of the view is
   vegetation), plus the limits of GSFeatLoc itself and of the dataset.

**Contributions.**
(i) The first evaluation of GSFeatLoc on real long-term outdoor robot data, with a strict, leak-free protocol.
(ii) An ablation showing that map pose quality, not the matcher, is the main limit: NCLT's poses are ~12 cm off, and
anchored bundle adjustment on map photos only more than doubles success.
(iii) Evidence that GSFeatLoc's own future-work idea (repeated render-and-match rounds) helps only once the map is clean.
(iv) A per-photo study of scene content: within a stretch and camera, more vegetation in view lowers success, more so in
winter.

---

## 2. Background

**GSFeatLoc** (Lee & Bretl, 2025). Given a query image, a starting pose T₀ and a 3DGS scene: (1) render RGB and depth at
T₀; (2) match query and render (SuperPoint + SuperGlue by default); (3) lift each matched render pixel to 3D with its
rendered depth and T₀; (4) PnP inside RANSAC. One shot by default; if too few correspondences remain, it returns T₀.
Starting poses are sampled around ground truth so that 95 % of errors fall within Δp, Δθ.

**Related work.** Photometric inversion of NeRF / 3DGS (iNeRF; iComMa, which adds a matching loss); pose estimation
from a 3DGS model without a starting guess (6DGS); other 3DGS localization pipelines (GSplatLoc, GSLoc); feature-based
localization against structure-from-motion maps; long-term localization under appearance change, for which Sattler et al. (2018) define the
standard outdoor accuracy thresholds we adopt (0.25 m / 2°, 0.5 m / 5°, 5 m / 10°). Matchers: SuperPoint, SuperGlue,
LightGlue, LoFTR, ALIKED, RoMa. 3DGS training with gsplat via NerfBaselines; bundle adjustment with COLMAP / pycolmap;
segmentation with SegFormer trained on Cityscapes.

---

## 3. Data

**NCLT.** A Segway robot with a Ladybug3 camera (5 side cameras used) and a 3D lidar, driven over the University of
Michigan North Campus many times in 2012–2013, with ground-truth poses from lidar SLAM fused with RTK GPS.

**Sessions.** The map is built from **summer** 2012-08-04. Queries come from the same summer session (photos held out of
the map), from **fall** 2012-11-04 and from **winter** 2012-02-12 (snow, bare trees).

**Stretches.** Three parts of the route, chosen for their content. Shares of the view (SegFormer, summer queries):

| Stretch | Description | Buildings | Vegetation + terrain | Summer passes in the map |
|---|---|---|---|---|
| A | next to buildings | 23 % | 8 % | 1 |
| B | mostly buildings, some trees | 19 % | 8 % | 4 |
| C | buildings and many trees | 9 % | 28 % | 4 |

**Queries.** Every 8th frame, all 5 cameras, 780 × 1170 px. The robot's own body is masked out.

| Stretch | Map photos | Summer queries | Fall queries | Winter queries |
|---|---|---|---|---|
| A | 1315 | 190 | 205 | 170 |
| B | 2695 | 385 | 325 | 395 |
| C | 2030 | 290 | 320 | 370 |

---

## 4. Method

### 4.1 Localization (GSFeatLoc, core unchanged)

We run GSFeatLoc's steps as published, with the changes an outdoor, metric scene needs:

- **Depth scale.** gsplat normalizes the world before training; rendered depth is converted back to metres.
- **Match filtering before PnP.** Matches on the robot mask, on low-opacity render pixels (accumulation < 0.5, mostly
  sky), or at rendered depth outside 2–80 m are dropped.
- **RANSAC.** 1000 iterations, 5 px threshold, at least 12 inliers to return a pose.
- **Matcher.** SuperPoint + SuperGlue (the paper's default) for vanilla; SuperPoint + LightGlue in the final setup.
- **Rounds.** With 2 rounds, GSFeatLoc renders again at its first answer and repeats match + PnP. A photo whose first
  round fails is a failure; a second round that fails keeps the first answer.

### 4.2 Map building

**Splat.** gsplat (through NerfBaselines), 30k steps, default settings, per-photo appearance codes and pose optimization.

**Clean poses: anchored bundle adjustment.** NCLT's camera poses come from its robot trajectory and fixed camera
extrinsics. Two independent checks say they are off by a median of ~12 cm per camera: gsplat's learned pose corrections
(12–16 cm) and our bundle adjustment (12 / 12 / 13 cm on A / B / C). We refine them:

1. Pair map photos whose cameras are within 8 m and 50° (up to 25 pairs per photo), including pairs across passes, and
   match with SuperPoint + LightGlue (A / B / C: 14.6k / 34.8k / 23.9k pairs).
2. Triangulate with poses fixed, then bundle-adjust poses and points (intrinsics fixed), 3 rounds. Each camera position
   is softly tied to its NCLT position (σ = 10 cm), with a Cauchy loss. Without the tie ("free" BA), the solution bends
   slowly away from NCLT's frame over tens of metres (Section 6.2).
3. Map the result back to the NCLT frame with one similarity transform.

**Leak-free rule.** Only map photos are used to build or clean the map: query photos never enter matching,
triangulation or bundle adjustment. Held-out summer photos keep their raw NCLT poses.

---

## 5. Evaluation protocol

- **Starting guess.** Ground truth plus a random rotation and translation, sized so that 95 % fall within 1 m / 5°,
  2 m / 10°, **3 m / 15° (main level, about GPS error)**, 5 m / 20° or 10 m / 30° (a stress test). Fixed seed per level, so
  every run sees the same starting guesses.
- **Success.** GSFeatLoc returns a pose **and** that pose is within **0.5 m and 5°** of ground truth (the medium threshold
  of Sattler et al., 2018). A photo where GSFeatLoc fails counts as a failure. It is *not* scored at its starting guess,
  unlike in the paper: at our 1 m level, 64 % of starting guesses are already within 0.5 m / 5°, so "doing nothing" would
  score 64 %. At 3 m only 12 % are, so successes there are earned. Every chart shows this "do nothing" rate.
- **Also reported.** Success within 0.25 m / 2° ("fine"); median error of successful photos; error curves; seconds per
  photo; a failure breakdown: (a) too few matches (< 30 valid), (b) matches but PnP finds no pose, (c) wrong answer.
- **Uncertainty.** 95 % intervals from a bootstrap over moments: the 5 cameras of one timestamp are resampled together.
- **Ground truth.** NCLT poses of the query photos. They carry the same ~12 cm error as the map poses.
- **Scene content.** SegFormer-B2 (Cityscapes) labels every query photo. We report shares of buildings, nature
  (vegetation + terrain) and sky in the usable image. Fall and winter photos use the content of the nearest summer query
  photo from the same camera (median 1.7 m away), so snow and bare trees don't change what the place "is".
- **No tuning on the queries.** All method choices were fixed before the final runs. Earlier exploratory choices
  (matcher, BA σ, appearance mode) used these same queries; they were few and coarse (Section 7).

---

## 6. Results

### 6.1 What each improvement adds

![Ablation ladder](figures/fig1_ladder.png)

*Figure 1. Success (within 0.5 m and 5°) from a 3 m / 15° starting guess, adding one change at a time. Dashed line:
starting guesses already within 0.5 m / 5° ("do nothing"). Bars show 95 % moment-bootstrap intervals.*

| Step (each row adds one change) | A summer / fall / winter | B | C | Mean of A–C |
|---|---|---|---|---|
| Vanilla (NCLT poses, SuperPoint + SuperGlue) | 34 / 19 / 15 | 9 / 2 / 0 | 18 / 5 / 6 | 20 / 9 / 7 |
| + clean poses (anchored BA, map photos only) | 72 / 60 / 50 | 48 / 40 / 33 | 41 / 24 / 15 | 54 / 41 / 33 |
| + SuperPoint + LightGlue | 72 / 62 / 45 | 47 / 43 / 30 | 45 / 26 / 14 | 55 / 44 / 30 |
| + 2 render-and-match rounds (**final setup**) | **80 / 71 / 56** | **58 / 50 / 34** | **54 / 32 / 17** | **64 / 51 / 36** |

Success %, start 3 m / 15°. Do nothing: 13 / 12 / 12 %. Full table with intervals: `results/report/ablation.md`.

- **Clean poses are by far the largest gain**: success at least doubles on every stretch and season, and B goes from
  almost nothing (9 / 2 / 0 %) to 48 / 40 / 33 %.
- **LightGlue adds nothing on the clean map** (changes of −5 to +4 points, inside the intervals).
- **A second round adds 3–11 points on every stretch**, the most in summer and on A.
- For the photos that succeed, the median error is 0.18–0.29 m and 1.4–2.0°. The final setup takes about 0.25 s per
  photo (two renders); one round takes about 0.14 s.

### 6.2 Map quality: why the poses matter

| Map (SuperPoint + SuperGlue, start 3 m) | A | B |
|---|---|---|
| Original NCLT poses | 34 / 19 / 15 % (0.30 m) | 9 / 2 / 0 % (0.28 m) |
| Free bundle adjustment | 53 / 44 / 35 % (0.30 m) | 34 / 28 / 15 % (0.27 m) |
| Anchored BA, including summer queries (leaky) | 67 / 61 / 48 % (0.19 m) | 49 / 43 / 29 % (0.22 m) |
| Anchored BA, map photos only (**used**) | 72 / 60 / 50 % (0.21 m) | 48 / 40 / 33 % (0.23 m) |

Summer / fall / winter success; median error of summer successes in brackets.

- **The poses are off, not the method.** gsplat's learned pose corrections (median 12–16 cm) and anchored BA's pose
  changes (12 / 12 / 13 cm) agree on the size of NCLT's camera-pose error.
- **Anchoring matters.** Free BA bends the route slowly away from NCLT's frame (0.29 m of its 0.32 m median camera move
  is smooth over ~20 m), which caps precision at ~0.3 m. Anchored BA keeps the bend at 0.08–0.09 m.
- **The leak did not matter.** Our first anchored BA also refined the summer query photos. Removing them changes success by −3 to +5
  points, within the intervals.
- **Misaligned passes hurt; aligned passes help.** On B's original poses, a map from 1 pass beats 4 passes
  (32 / 18 / 10 % vs 9 / 2 / 0 %). After bundle adjustment, the 4-pass map reaches 48 / 40 / 33 %. (We did not
  bundle-adjust a 1-pass map.)
- **Not only pass alignment.** A's map has a single pass, yet clean poses still double its success.

### 6.3 The matcher matters only on a bad map

| Matcher (start 3 m) | A, original map | A, clean map | B, original | B, clean | C, original | C, clean |
|---|---|---|---|---|---|---|
| SuperPoint + SuperGlue (paper) | 34 / 19 / 15 | 72 / 60 / 50 | 9 / 2 / 0 | 48 / 40 / 33 | 18 / 5 / 6 | 41 / 24 / 15 |
| SuperPoint + LightGlue | 42 / 23 / 17 | 72 / 62 / 45 | 17 / 7 / 3 | 47 / 43 / 30 | 26 / 10 / 6 | 45 / 26 / 14 |
| ALIKED + LightGlue | 24 / 8 / 5 | – | – | – | – | – |
| LoFTR (640 px) | 29 / 11 / 9 | – | – | – | – | – |
| LoFTR (full size) | 23 / 4 / 6 | – | – | – | – | – |

On the original map, LightGlue adds about 8 points in summer and 4–5 in fall. On the clean map, the two SuperPoint matchers are equal within
the intervals. LoFTR (detector-free) and ALIKED are worse than SuperPoint on these render-to-photo pairs.

### 6.4 Rounds help only once the map is clean

| Start 3 m | A | B | C |
|---|---|---|---|
| Original map, 1 → 3 rounds | 34 → 39 / 19 → 23 / 15 → 15 | 9 → 10 / 2 → 2 / 0 → 0 | 18 → 24 / 5 → 6 / 6 → 4 |
| Clean map + LightGlue, 1 → 2 rounds | 72 → 80 / 62 → 71 / 45 → 56 | 47 → 58 / 43 → 50 / 30 → 34 | 45 → 54 / 26 → 32 / 14 → 17 |

On the original map, most photos fail by having too few matches (Section 6.6), so there is nothing to refine. On the
clean map, many first-round failures are near-misses (median ~0.9 m off, mostly closer than their start), which a second
render fixes. Rounds help more the farther off the start: on A summer, +1 point at 1 m, +8 at 3 m, +17 at 10 m.

### 6.5 How far off the starting guess can be

![Starting-guess sweep](figures/fig2_start_error.png)

*Figure 2. Success vs starting-guess error, vanilla (dashed) vs final setup (solid). Dotted: do nothing.*

| Final setup, summer | 1 m / 5° | 2 m / 10° | 3 m / 15° | 5 m / 20° | 10 m / 30° |
|---|---|---|---|---|---|
| A | 93 % | 90 % | 80 % | 71 % | 54 % |
| B | 80 % | 69 % | 58 % | 52 % | 31 % |
| C | 69 % | 62 % | 54 % | 50 % | 35 % |
| Do nothing | 64 % | 23 % | 12 % | 6 % | 3 % |

Success falls smoothly as the starting guess gets worse, with no sudden cliff. Winter follows the same shape lower
(A 72 → 24 %, C 22 → 10 %). **At a 1 m start, vanilla GSFeatLoc is worse than doing nothing** (A summer 61 % vs 64 %; B 14 %,
C 35 %): with the original map, it moves many already-good guesses farther away. The final setup stays far above "do
nothing" at every level.

### 6.6 Why photos fail, and how precise the successes are

![Failure breakdown](figures/fig3_failures.png)

*Figure 3. Outcome of every photo at a 3 m / 15° start.*

- **Vanilla** fails mostly by **too few matches** (34–98 % of photos): the blurry original splat doesn't look enough like
  the photo.
- **The final setup** on A and B fails mostly by **wrong answers** (12–31 %): a pose is returned but is more than 0.5 m or
  5° off. (In B winter, too few matches is as common: 32 %.) **C in fall and winter** still fails mostly by too few matches (46 % and 65 %): snow and bare trees.
- **"Matches but PnP finds no pose" is always rare** (≤ 4 %), so rendered depth and PnP are not the bottleneck.

![Error curves](figures/fig4_error_curve.png)

*Figure 4. Share of photos with a pose at least this close, final setup, start 3 m. Failed photos never count.*

Within 0.25 m / 2°, the final setup reaches 41 / 33 / 16 % on A, 24 / 19 / 9 % on B and 24 / 12 / 5 % on C. This
threshold is only about twice NCLT's own pose error (~0.12 m), so part of the remaining error is in the ground truth.

### 6.7 Season and scene content

**Season** is the strongest factor after the map: in the final setup, winter success is 24–37 points below summer on
every stretch. In a logistic model of success, winter's odds ratio vs summer is 0.34 (95 % CI 0.25–0.45).

**Scene content.** Pooled over stretches, photos with more vegetation in view localize less often. Because stretch C has
both the most trees and the blurriest splat, we test this *within* stretches: a logistic regression of success on the
shares of buildings, nature and sky (per +10 points of the view, compared with the rest, mostly road), season, and
nature × season, with stretch and camera as fixed effects, and moment-bootstrap intervals.

| Term (final setup, start 3 m) | Odds ratio | 95 % CI |
|---|---|---|
| nature (+10 points) | 0.67 | 0.54 – 0.80 |
| nature × fall | 0.86 | 0.72 – 1.03 |
| nature × winter | 0.83 | 0.69 – 0.98 |
| buildings (+10 points) | 0.72 | 0.60 – 0.84 |
| winter (vs summer) | 0.34 | 0.25 – 0.45 |

![Trees within each stretch](figures/fig5_trees.png)

*Figure 5. Success by share of trees + grass in view, in thirds of each stretch's own photos.*

- **Vegetation hurts within a stretch and camera**: each +10 points of vegetation in view cuts the odds of success by
  about a third (odds ratio 0.67), and the effect is stronger in winter (interaction 0.83).
- **It is clearest on C**, where the share of vegetation varies the most: from the least to the most vegetated third of
  photos, success drops 71 → 41 % (summer), 46 → 17 % (fall) and 27 → 7 % (winter). Per-stretch odds ratio for C:
  0.67 (0.50–0.88). On A and B, vegetation never exceeds ~11 % of the view, and their per-stretch estimates point the same
  way but are uncertain (A 0.66, 0.37–1.23; B 0.58, 0.33–1.05).
- **Buildings do not help more than road and ground** (odds ratio 0.72 vs the rest of the view). In raw tables, photos
  with more buildings localize more often, but only because they have less vegetation.

![Examples](figures/fig6_examples.png)

*Figure 6. Example matches: a winter success on A, a tree-heavy success and a wrong answer on C in summer, and a C winter
photo with only 6 matches.*

### 6.8 Tried, and why we didn't continue

| Idea | Why we tried it | Result | Why we stopped |
|---|---|---|---|
| **Free bundle adjustment** | Simplest pose cleanup | Raised success but capped precision at ~0.3 m | Bends the route away from NCLT's frame; anchored BA fixes it |
| **VGGT camera poses** | A learned model could replace NCLT's poses | Best setting 0.42 m / 1.7° median error on 50 photos of A | ~3× worse than NCLT's own poses |
| **Appearance codes** (mean, or fitted to each query) | Renders use a zero appearance code; ~3 dB of PSNR gap is brightness | No gain: A 67 / 61 / 48 % (zero) vs 65 / 57 / 51 (mean), 68 / 61 / 46 (fit); B 49 / 43 / 29 vs 47 / 42 / 29 (fit) | SuperPoint is robust to global brightness |
| **LoFTR, ALIKED + LightGlue** | Detector-free / newer features | Worse than SuperPoint on the original A map (Section 6.3) | Not competitive |
| **RoMa** (dense matcher) | Known to be robust to appearance change | 20-photo test on C winter: ~2.9 s per photo (~20× slower); returns a pose for every photo, many 10–44 m off | Too slow for GSFeatLoc's ~0.1 s goal, and confidently wrong answers can't be filtered without tuning on the queries. (The test also used different starting guesses than the full runs, so its success count isn't a fair comparison.) |
| **Season-aware matching** (drop matches on vegetation / terrain, keep all if < 30 would remain) | Vegetation changes with the seasons | With 2 rounds: A 81 / 72 / 52 % vs 80 / 71 / 56; B 57 / 51 / 32 vs 58 / 50 / 34; C 47 / 26 / 16 vs 54 / 32 / 17 | No gain on A and B, worse on C: the vegetation matches that survive RANSAC are mostly good, and C's failures have too few matches to begin with |
| **3 rounds** (original map) | More refinement | Same as 2 rounds | Nothing left to refine on the original map |

---

## 7. Limitations

- **Ground truth carries the map's error.** Query poses come from the same NCLT pipeline whose camera poses are ~12 cm
  off, so errors below ~0.15 m can't be measured reliably, and part of the reported error is ground-truth error.
- **One day per season.** Fall and winter are one session each; results hold "on these sessions", not for seasons in
  general.
- **Three stretches.** Scene content is partly tied to place. The within-stretch analysis controls for this, but the
  vegetation effect is clearly measurable only on C.
- **Summer queries come from the map's own drive** (frames between map photos), so summer results are optimistic. Fall
  and winter are the real test.
- **Map passes differ.** A's map uses 1 summer pass, B and C use 4.
- **PSNR is not used as evidence.** For the clean maps, held-out photos keep their raw NCLT poses (~12 cm off the
  corrected map), so test-split PSNR drops (A 18.6 → 18.1) even though localization improves.
- **Exploratory choices used the test queries.** The matcher, BA σ and appearance mode were chosen during exploration on
  these same queries; the choices were few and coarse.
- **Synthetic starting guesses** around ground truth, as in the paper; a real system would start from odometry or place
  recognition, whose errors are not Gaussian.
- **Segmentation domain.** SegFormer was trained on Cityscapes (car height, European cities, no snow), so fall and winter
  photos are labelled by the summer content of the same place.
- **GSFeatLoc itself** needs a starting guess, relies on rendered depth, can't use the sky, and with one round returns
  near-misses that a second render fixes.
- **gsplat defaults.** The splat was not tuned per stretch; a better outdoor splat (sky model, exposure handling) could
  shift absolute numbers.

---

## 8. Conclusion

On real long-term outdoor robot data (NCLT), with a summer map and a GPS-level starting guess (3 m / 15°), vanilla
GSFeatLoc localizes 20 / 9 / 7 % of summer / fall / winter queries within 0.5 m / 5° (averaged over three stretches).
Cleaning the map poses with anchored bundle adjustment on map photos only raises this to 54 / 41 / 33 %, the largest
single gain. A second render-and-match round adds up to 11 more points (64 / 51 / 36 %), but only once the map is clean;
a better matcher helps only on the original map. Seasonal change remains the main limit, and within a stretch, views with
more vegetation localize less often, more so in winter.

---

## References

- J. Lee and T. Bretl. GSFeatLoc: Visual Localization Using Feature Correspondence on 3D Gaussian Splatting. arXiv:2504.20379, 2025.
- N. Carlevaris-Bianco, A. K. Ushani, R. M. Eustice. University of Michigan North Campus long-term vision and lidar
  dataset. International Journal of Robotics Research, 35(9), 2016.
- T. Sattler et al. Benchmarking 6DOF Outdoor Visual Localization in Changing Conditions. CVPR, 2018.
- B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis. 3D Gaussian Splatting for Real-Time Radiance Field Rendering.
  ACM Transactions on Graphics (SIGGRAPH), 42(4), 2023.
- V. Ye, R. Li, J. Kerr, et al. gsplat: An Open-Source Library for Gaussian Splatting. Journal of Machine Learning
  Research, 26, 2025. arXiv:2409.06765.
- J. Kulhanek and T. Sattler. NerfBaselines: Consistent and Reproducible Evaluation of Novel View Synthesis Methods.
  NeurIPS, 2025. arXiv:2406.17345.
- D. DeTone, T. Malisiewicz, A. Rabinovich. SuperPoint: Self-Supervised Interest Point Detection and Description.
  CVPR Workshops, 2018.
- P.-E. Sarlin, D. DeTone, T. Malisiewicz, A. Rabinovich. SuperGlue: Learning Feature Matching with Graph Neural
  Networks. CVPR, 2020.
- P. Lindenberger, P.-E. Sarlin, M. Pollefeys. LightGlue: Local Feature Matching at Light Speed. ICCV, 2023.
- J. Sun, Z. Shen, Y. Wang, H. Bao, X. Zhou. LoFTR: Detector-Free Local Feature Matching with Transformers. CVPR, 2021.
- X. Zhao, X. Wu, W. Chen, P. C. Y. Chen, Q. Xu, Z. Li. ALIKED: A Lighter Keypoint and Descriptor Extraction Network
  via Deformable Transformation. IEEE Transactions on Instrumentation and Measurement, 72, 2023.
- J. Edstedt, Q. Sun, G. Bökman, M. Wadenbäck, M. Felsberg. RoMa: Robust Dense Feature Matching. CVPR, 2024.
- J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, D. Novotny. VGGT: Visual Geometry Grounded Transformer.
  CVPR, 2025.
- J. L. Schönberger and J.-M. Frahm. Structure-from-Motion Revisited. CVPR, 2016.
- E. Xie et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS, 2021.
- M. Cordts et al. The Cityscapes Dataset for Semantic Urban Scene Understanding. CVPR, 2016.
- L. Yen-Chen et al. iNeRF: Inverting Neural Radiance Fields for Pose Estimation. IROS, 2021.
- Y. Sun et al. iComMa: Inverting 3D Gaussian Splatting for Camera Pose Estimation via Comparing and Matching.
  arXiv:2312.09031, 2023.
- M. Bortolon, T. Tsesmelis, S. James, F. Poiesi, A. Del Bue. 6DGS: 6D Pose Estimation from a Single Image and a 3D
  Gaussian Splatting Model. ECCV, 2024.
- GSplatLoc: Grounding Keypoint Descriptors into 3D Gaussian Splatting for Improved Visual Localization.
  arXiv:2409.16502, 2024.
- GSLoc: Visual Localization with 3D Gaussian Splatting. arXiv:2410.06165, 2024.
