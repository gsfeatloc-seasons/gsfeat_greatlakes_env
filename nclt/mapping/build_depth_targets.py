"""Lidar depth targets for training a splat with gsplat's depth loss (nclt/mapping/train_with_depth.py).

For every map photo (train_list.txt, never test photos) it takes the lidar scan from the same moment, moves it into
that camera with the fixed body-to-camera transform only, and keeps the points the camera can see: one per pixel,
the nearest, minus points hidden behind nearer ones (the lidar sits below the cameras and sees around edges
differently). No world pose is involved, so the targets fit the photo whatever pose the map gives it (raw NCLT or
bundle-adjusted), and NCLT's trajectory error never enters them.

Writes <output>/<photo name without .png>.npz with
    uv     (M, 2) float32  pixel position (same pinhole camera as the dataset: focal 400, centre w/2, h/2)
    depth  (M,)   float32  metres along the camera's z axis

Usage (from the repo root, environment active):
    python nclt/mapping/build_depth_targets.py --dataset data/nclt/stretch_A_bapc/dataset/2012-08-04 \
        --lidar_dir lidar/stretch_A/velodyne/2012-08-04 --output lidar/depth_targets/stretch_A_bapc
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "data_prep"))
from build_dataset import load_scan, project, t_body_cam  # noqa: E402

# Same rules as nclt/analysis/depth_check.py.
OCCLUSION_WINDOW_PX = 9
OCCLUSION_RATIO, OCCLUSION_MARGIN_M = 1.05, 0.3
MAX_SCAN_GAP_S = 0.05
MIN_POINTS = 50


def visible_points(points_cam, width, height):
    """(uv, depth) of the lidar points a camera sees: the nearest point per pixel, minus hidden ones."""
    u, v, depth, inside = project(points_cam, np.eye(4), width, height)
    u, v, depth = u[inside], v[inside], depth[inside].astype(np.float32)
    col, row = u.astype(int), v.astype(int)
    nearest_per_pixel = np.full((height, width), np.inf, np.float32)
    np.minimum.at(nearest_per_pixel, (row, col), depth)
    around = cv2.erode(np.where(np.isfinite(nearest_per_pixel), nearest_per_pixel, 1e6).astype(np.float32),
                       np.ones((OCCLUSION_WINDOW_PX, OCCLUSION_WINDOW_PX), np.uint8))
    keep = (depth == nearest_per_pixel[row, col]) & (depth <= around[row, col] * OCCLUSION_RATIO + OCCLUSION_MARGIN_M)
    # Ties at one pixel: keep the first.
    _, first = np.unique(row[keep] * width + col[keep], return_index=True)
    idx = np.flatnonzero(keep)[first]
    return np.c_[u[idx], v[idx]].astype(np.float32), depth[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="the map's dataset folder (train_list.txt, images/)")
    parser.add_argument("--lidar_dir", required=True, help="folder of the session's synced scans")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dataset, out = Path(args.dataset), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted((dataset / "train_list.txt").read_text().split())
    height, width = cv2.imread(str(dataset / "images" / names[0])).shape[:2]
    scans = {int(p.stem): p for p in Path(args.lidar_dir).glob("*.bin")}
    if not scans:
        sys.exit(f"No lidar scans in {args.lidar_dir}")
    scan_times = np.array(sorted(scans))
    cam_body = {c: np.linalg.inv(t_body_cam(c)) for c in {int(n.rsplit("cam", 1)[1].split(".")[0]) for n in names}}
    print(f"{len(names)} map photos ({width} x {height}) | {len(scans)} scans -> {out}", flush=True)

    counts, missing, sparse = {}, [], []
    for name in names:
        t, camera = int(name.split("_cam")[0]), int(name.rsplit("cam", 1)[1].split(".")[0])
        nearest = scan_times[np.argmin(np.abs(scan_times - t))]
        if abs(nearest - t) > MAX_SCAN_GAP_S * 1e6:
            missing.append(name)
            continue
        body = load_scan(scans[nearest])
        points_cam = (cam_body[camera] @ np.c_[body, np.ones(len(body))].T).T[:, :3]
        uv, depth = visible_points(points_cam, width, height)
        if len(depth) < MIN_POINTS:
            sparse.append(name)
        np.savez(out / f"{Path(name).stem}.npz", uv=uv, depth=depth)
        counts[name] = int(len(depth))

    values = np.array(list(counts.values()))
    stats = {"photos": len(names), "written": len(counts), "no_scan": missing, "under_min_points": sparse,
             "points_per_photo": {"min": int(values.min()), "median": float(np.median(values)), "max": int(values.max())}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("no_scan", "under_min_points")}, indent=2))
    if missing or sparse:
        # Every training photo needs targets: gsplat's depth loss averages over the photo's points, so none = NaN.
        sys.exit(f"{len(missing)} photos without a scan, {len(sparse)} with < {MIN_POINTS} points (see stats.json)")
    print("DEPTH TARGETS COMPLETE")


if __name__ == "__main__":
    main()
