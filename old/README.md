# Tried, and why we didn't continue

Approaches we tested and dropped. Nothing here is part of the final version, but it is kept so every number in the
report's "tried" section can be traced and rerun. The final setup is: clean map (`<S>_bapc`, anchored bundle adjustment
on map photos only) + SuperPoint + LightGlue + 2 render-and-match rounds. See [RESULTS.md](../RESULTS.md) and
`writeup/draft.md` (Section 6.8).

Code paths are relative to this `old/` folder; `../nclt/...` means the final code.
Numbers are success % (pose returned AND within 0.5 m and 5°) for summer / fall / winter at a 3 m / 15° starting guess,
unless noted. Result folders stay in `results/gsfeatloc/` (not in git), because the report's comparison tables read them.

| Approach | Why we tried it | What happened | Why we stopped | Code | Results |
|---|---|---|---|---|---|
| **Free bundle adjustment** (no tie to NCLT positions) | Simplest way to clean the poses | A 53 / 44 / 35 % vs 72 / 60 / 50 anchored; error stuck at ~0.3 m | Bends the route slowly away from NCLT's frame (0.29 m of its 0.32 m median camera move) | `../nclt/run_ba.sh` with `PRIOR_SIGMA=0` | `stretch_{A,B}_ba_*` |
| **Leaky anchored BA** (summer test photos included) | First version, before we noticed | A 67 / 61 / 48 %, B 49 / 43 / 29 % vs 72 / 60 / 50, 48 / 40 / 33 leak-free | A test-set leak; fixed. Difference was within the error bars | `../nclt/run_ba.sh` with `MAP_ONLY=0`; configs `nclt/stretch_*_bap.json` | `stretch_{A,B}_bap_*` |
| **1-drive map** (B1) | Check whether B's 4 drives line up | On raw poses, 1 drive beat 4 (32 / 18 / 10 % vs 9 / 2 / 0) | Answered the question: the drives didn't line up. Bundle adjustment fixes it, so 4 drives are used | `nclt/stretch_B1.json` | `stretch_B1_*` |
| **VGGT camera poses** | A learned model could replace NCLT's poses | Best setting: 0.42 m / 1.7° median error (50 photos of A) | ~3× worse than NCLT's own poses (~0.12 m) | `nclt/vggt_test.py`, `nclt/jobs/vggt_test.sbatch` | `results/old/vggt_test/` |
| **Appearance codes** (mean code, or fitted to each query) | Renders use a zero appearance code; ~3 dB of PSNR gap is brightness | A 65 / 57 / 51 (mean), 68 / 61 / 46 (fit) vs 67 / 61 / 48 (zero), leaky map | No gain: SuperPoint ignores global brightness | `nclt/localize_all_options.py --appearance` | `*_app-mean`, `*_app-fit` |
| **LoFTR, ALIKED + LightGlue** | Detector-free / newer features | Original A map: LoFTR 23 / 4 / 6 (29 / 11 / 9 at 640 px), ALIKED 24 / 8 / 5 vs SuperGlue 34 / 19 / 15 | Worse than SuperPoint on render-to-photo pairs | `nclt/matchers_tried.py` | `*_loftr`, `*_loftr-640`, `*_aliked-lg` |
| **RoMa** (dense matcher) | Known to be robust to appearance change | 20-photo test (C winter): ~2.9 s per photo (~20× slower), a pose for every photo, many 10–44 m off | Too slow, and confidently wrong answers can't be filtered without tuning on the queries. Note: this test used different starting guesses than the full runs (a `--max_photos` bug, since fixed), so its success count is not a fair comparison | `nclt/matchers_tried.py` (`roma`; the job pip-installs `romatch` into node-local /tmp) | `results/old/test_w4_roma/` |
| **Season-aware matching** (drop matches on vegetation / terrain; keep all if < 30 would remain) | Vegetation changes with the seasons | With 2 rounds: A 81 / 72 / 52, B 57 / 51 / 32, C 47 / 26 / 16 vs 80 / 71 / 56, 58 / 50 / 34, 54 / 32 / 17 | No gain on A and B, worse on C: the vegetation matches that survive RANSAC are mostly good ones | `nclt/localize_all_options.py --season_mask`, masks from `nclt/segment_queries_with_masks.py --masks_only` | `*_smask_r1`, `*_smask_r2`; masks in `results/segmentation/masks/`; tests in `results/old/test_w5_smask*` |
| **3 rounds** (original map) | More refinement | Same as 2 rounds | Nothing left to refine on the original map | `../nclt/localize.py --rounds 3` | `stretch_*_2012-08-04_r3` |
| **Other splat methods** (e.g. WildGaussians) | Appearance-robust splats | Never run | Not needed once the poses were fixed | `nclt/jobs/install_method.sbatch` | – |

## Other files here

- `nclt/compare_results_old_metric.py`, `nclt/show_results_old_metric.py`: the result viewers before the final scoring
  rule (they report "worked" = found any pose, which counts wrong answers).
- `nclt/jobs/6_localize_all_options.sbatch`: the localize job with every tried option (`APPEARANCE`, `SEASON_MASK`,
  `MATCHER=roma|loftr|...`). Run it from the project folder like the final job.
- `nclt/jobs/archive_raw.sbatch`: one-off job that moved the raw photos to another allocation to save file quota.
- `backups/` (not in git): earlier copies of edited files, kept locally.

## Rerunning a tried option

```bash
source activate.sh
STRETCH=A_bapc MATCHER=superpoint-lg SEASON_MASK=1 ROUNDS=2 sbatch old/nclt/jobs/6_localize_all_options.sbatch
python nclt/analysis/show_results.py results/gsfeatloc/stretch_A_bapc_2012-08-04_superpoint-lg_smask_r2
```
