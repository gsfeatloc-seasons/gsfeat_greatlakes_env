# GSFeatLoc on NCLT: localizing a robot across seasons with a Gaussian splat

[GSFeatLoc](https://arxiv.org/abs/2504.20379) finds where a photo was taken by rendering a 3D Gaussian splat from a
rough guess, matching features between the render and the photo, and solving for the camera pose. Its paper only tested
small object-centric scenes. **We test it on a real robot driving outdoors** ([NCLT](https://robots.engin.umich.edu/nclt/),
U-M North Campus): a splat built from **summer** photos, queried with **summer, fall and winter** photos.

Our two questions:
1. **How good can it get?** We build the cleanest splat we can, without changing GSFeatLoc itself.
2. **What does each improvement add, and what still limits it?** Map quality, matcher, render-match rounds,
   season-aware matching, size of the starting error, season, and scene content (buildings vs trees).

**New here, or writing the report? Start with [RESULTS.md](RESULTS.md)** (what we test, how we score, results so far). Tables and charts are in `results/report/`.

---

## Where everything is

The team keeps one shared copy of the environment, data and splats (read-only for teammates). Its path is in the
team's setup notes; after setup it is saved in `local.env` as `GSFEAT_SHARED`.

| What | Where |
|---|---|
| **Results summary for the report** | [RESULTS.md](RESULTS.md) |
| **Final tables and charts** | `results/report/` (see its README); the charts are also in `writeup/figures/` |
| Report draft (paper-style) | `writeup/draft.md` |
| Localization results, one folder per run | `results/gsfeatloc/<run>/` (`summary.json`, per-photo `<session>_level<k>.json`, match pictures in `vis/`). Level = starting error: 0 = 1 m, 1 = 3 m (main), 2 = 10 m, 3 = 2 m, 4 = 5 m |
| Trained splats + their quality (PSNR) | `results/splat/<run>/` (`results-30000.json`) |
| Bundle-adjustment stats (how far cameras moved) | `results/ba/stretch_<S>_maponly/ba_stats_*.json` |
| Scene content of every query photo | `results/segmentation/stretch_<S>.json`, example overlays in `examples/` |
| Map photos, masks, camera poses | `data/nclt/stretch_<S>/dataset/2012-08-04/` |
| Query photos + true poses | `data/nclt/stretch_<S>/queries/<session>/` |
| All code | `nclt/`, by step: `data_prep/`, `mapping/`, `localize/`, `analysis/`; Slurm jobs in `nclt/jobs/` (table below) |

**Stretches** (parts of the route): **A** next to buildings (map from 1 drive), **B** mostly buildings with some trees
(4 drives), **C** buildings and many trees (4 drives).
**Sessions:** `2012-08-04` summer (map + held-out summer queries), `2012-11-04` fall, `2012-02-12` winter (snow).

### Reading a run name

`results/gsfeatloc/stretch_B_bapc_2012-08-04_superpoint-lg_r2` = stretch **B**, map **bapc**, matcher **SuperPoint+LightGlue**,
**2 rounds**: the **final setup**. Tags marked *(tried)* belong to approaches we dropped; their code is in `old/`
(see [old/README.md](old/README.md)), and their results stay in `results/gsfeatloc/` for the report's comparison tables.

| Part | Meaning |
|---|---|
| *(no tag)* | Map built on NCLT's own camera poses: the original baseline |
| `_ba` | *(tried)* Poses fixed by free bundle adjustment. Sharper, but bends the route |
| `_bap` | *(tried)* Anchored bundle adjustment that also used the summer test photos ("leaky"), kept only for comparison |
| `_bapc` | Anchored bundle adjustment on **map photos only**. **The clean map we report** |
| `B1` | *(tried)* Stretch B built from 1 drive instead of 4 (to test whether drives line up) |
| `_superpoint-lg` | Matcher SuperPoint+LightGlue (final setup). No tag = SuperPoint+SuperGlue (the paper's default, vanilla) |
| `_aliked-lg`, `_loftr`, `_loftr-640` | *(tried)* Other matchers |
| `_r1`, `_r2`, `_r3` | 1, 2 or 3 render-match rounds per photo (final setup: 2) |
| `_smask` | *(tried)* Season-aware matching: matches on trees/grass are dropped |
| `_app-mean`, `_app-fit` | *(tried)* Splat appearance (brightness) setting. No tag = default |

---

## How it works (and why)

| Step | What it does | Why | Code |
|---|---|---|---|
| 1. Prepare data | Picks a stretch of route, downloads NCLT photos + lidar, undistorts photos, masks the robot, writes camera poses | GSFeatLoc needs a splat with metric poses | `nclt/data_prep/`, jobs `1_`–`4_`, `run_all.sh`, `run_stretches.sh` |
| 2. Clean the poses | Matches nearby map photos and runs bundle adjustment, softly anchored to NCLT's poses, on map photos only (`bash nclt/run_ba.sh A` → stretch `A_bapc`) | NCLT's camera poses are ~12 cm off, which blurs the splat and misaligns drives. This was the biggest win | `nclt/mapping/` (`ba_match.py`, `ba_refine.py`), `run_ba.sh`, jobs `ba_*` |
| 3. Train the splat | gsplat through NerfBaselines, 30k steps | The map GSFeatLoc renders from | job `5_train_splat.sbatch` (`nclt/mapping/export_ply.py` exports a splat for a viewer) |
| 4. Localize | GSFeatLoc on every query photo, from 5 sizes of starting error (1, 2, 3, 5, 10 m); final setup = LightGlue + 2 rounds | The experiment | `nclt/localize/` (`localize.py`, `matchers.py`), job `6_localize.sbatch`, `run_localize.sh` |
| 5. Analyse | Tables, charts, scene-content segmentation and statistics | Turns runs into report numbers | `nclt/analysis/` (`final_table.py`, `make_figures.py`, `segment_queries.py`, `scene_content.py`), job `s3_segment.sbatch` |

Quick looks: `nclt/analysis/compare_results.py` (all runs, one table) and `show_results.py` (one run in full).
Shared settings stay in `nclt/`: `config.sh`, `stretch_*.json` (stretch definitions), `robot_masks.json`.
Approaches we tried and dropped (VGGT poses, other matchers, appearance codes, season-aware matching, ...) are in
[`old/`](old/README.md), each with why we stopped.

---

## Get set up (teammates, once)

```bash
cd <your scratch folder>
git clone https://github.com/gsfeatloc-seasons/gsfeat_greatlakes_env.git   # first time only
cd gsfeat_greatlakes_env
git pull
bash setup_shared.sh <shared folder> <Slurm account>   # links the shared environment, data and splats (nothing is copied)
source activate.sh          # in every new terminal
```

`setup_shared.sh` saves the shared folder and your Slurm account in `local.env` (never committed). `activate.sh` loads it,
so every `sbatch` uses that account. Later, `bash setup_shared.sh` with no arguments picks up new splats.

Then:

```bash
python nclt/analysis/compare_results.py                                   # every run, one table (start 3 m; --level 0 for 1 m)
python nclt/analysis/show_results.py shared_results/stretch_A_bapc_2012-08-04_superpoint-lg_r2   # final setup, in full
python nclt/analysis/final_table.py                                       # rebuild the report tables
```

**Pictures without a terminal:** <https://greatlakes.arc-ts.umich.edu> → **Files** → **Go To...** → paste the shared
folder path, then open `results/report/` or `results/gsfeatloc/<run>/vis/`. In match pictures the left is the
real photo, the right is the splat render, green lines are accepted matches. No lines = the photo failed.

## Run things yourself

Anything with a GPU goes through Slurm. Your own runs land in your own `results/`.

```bash
STRETCH=A sbatch nclt/jobs/6_localize.sbatch                                   # vanilla, on a shared splat
STRETCH=A_bapc MATCHER=superpoint-lg ROUNDS=2 sbatch nclt/jobs/6_localize.sbatch # final setup
squeue -u $USER                                                       # check jobs (don't use watch)
```

Logs are in `logs/`; a finished localization log ends with `PIPELINE COMPLETE`.

## Good to know

- Shared storage allocations have a limit on the number of **files** (about 1 million). Don't `pip install` into this
  folder or copy datasets; jobs that need extra packages install them into node-local `/tmp`.
  Check usage with `scratch-quota <allocation>`.
- The raw camera files (`data/nclt/stretch_<S>/images`) were moved to another allocation to save space. They are only
  needed to rebuild a dataset from scratch, never for results.
- Rebuilding everything from scratch (rarely needed): `sbatch setup_greatlakes.sbatch`, then `bash nclt/run_all.sh`.
