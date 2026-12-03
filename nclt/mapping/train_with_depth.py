"""Runs `nerfbaselines train` with gsplat's depth loss fed from lidar depth targets (build_depth_targets.py).

gsplat's trainer already has a depth loss (--set depth_loss=True, weight --set depth_lambda): it renders depth and
compares inverse depth with targets at given pixels. NerfBaselines 1.2.9 feeds it by projecting the COLMAP points
linked to each photo, which can't work here: its loader has a typo ("images_points3D_indides") that crashes it, the
clean maps' images.bin links no points, and the merged lidar cloud was built on NCLT's raw poses. So this replaces
just that step, in memory: each photo's targets come from <DEPTH_TARGETS>/<photo>.npz. The shared environment is not
changed, and everything else (starting points, losses, schedule) is the normal training.

Usage: same arguments as `nerfbaselines train`, with DEPTH_TARGETS set; nclt/jobs/5_train_splat.sbatch does this.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import nerfbaselines.methods.gsplat as nb_gsplat
from nerfbaselines.cli import main

# Absolute, because `nerfbaselines train` changes into the output folder before training.
TARGETS = Path(os.environ["DEPTH_TARGETS"]).resolve()
_original_getitem = nb_gsplat.gs_Dataset.__getitem__
_cache = {}


def _targets(name):
    if name not in _cache:
        path = TARGETS / f"{Path(name).stem}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"No depth targets for {name} ({path}). Run build_depth_targets.py first.")
        with np.load(path) as z:
            _cache[name] = (z["uv"].astype(np.float32), z["depth"].astype(np.float32))
    return _cache[name]


def getitem_with_lidar(self, idx):
    load_depths, self.load_depths = self.load_depths, False
    try:
        data = _original_getitem(self, idx)
    finally:
        self.load_depths = load_depths
    if load_depths:
        assert self.patch_size is None, "depth targets don't support patch_size crops"
        uv, depth_m = _targets(self.dataset["image_paths"][idx])
        # The splat is trained in a normalized world (a similarity transform): depth in metres x its scale.
        scale = float(np.linalg.norm(self.parser.transform[0, :3]))
        data["points"] = torch.from_numpy(uv)
        data["depths"] = torch.from_numpy(depth_m * scale)
    return data


if __name__ == "__main__":
    assert TARGETS.is_dir(), f"DEPTH_TARGETS={TARGETS} is not a folder"
    nb_gsplat.gs_Dataset.__getitem__ = getitem_with_lidar
    print(f"Depth loss targets from {TARGETS}", flush=True)
    sys.argv[0] = "nerfbaselines"
    main()
