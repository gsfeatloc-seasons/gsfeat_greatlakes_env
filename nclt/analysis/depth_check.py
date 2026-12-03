"""How far off is a splat's rendered depth? Compares it with the lidar, from the poses GSFeatLoc renders at.

GSFeatLoc lifts every matched render pixel to 3D with the rendered depth, so depth error becomes 3D point error
before PnP. This measures that error on the summer query photos (the only session with lidar), from two poses:
- the photo's true pose ("gt"): how good the depth is on the drive path
- the starting guess GSFeatLoc gets at one start level (default 3 m / 15 deg, the same guesses as localize.py):
  what the depth looks like where GSFeatLoc actually renders

Lidar reference: the photo's own synced scan, moved into the camera with the fixed body-to-camera transform only,
so NCLT's trajectory error never enters it. Points the camera can't see (the lidar sits above the cameras) are
dropped with a local z-buffer. Seen from the true pose, the reference carries NCLT's ~12 cm camera pose error.

Reported, per view (median over lidar pixels, then over photos):
- abs / relative depth error, and signed error (positive = render too far), by lidar distance
- "empty": lidar sees a surface but the render's opacity is < 0.5 (GSFeatLoc drops matches there)
- the same errors at the render pixels the matcher actually matched and localize.py keeps

Usage (from the repo root, environment active):
    STRETCH_DIR=data/nclt/stretch_A_bapc python nclt/analysis/depth_check.py \
        --checkpoint results/splat/stretch_A_bapc_2012-08-04/checkpoint-30000 --output results/depth_check/stretch_A_bapc
Writes <output>/summary.json, per-photo records in <output>/photos.json, and a few pictures in <output>/vis/.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from nerfbaselines import camera_model_to_int, load_checkpoint, new_cameras

from gsfeatloc.pose_estimator import get_2d_feature_points

sys.path.insert(0, str(Path(__file__).parents[1] / "localize"))
sys.path.insert(0, str(Path(__file__).parents[1] / "data_prep"))
from build_dataset import MAX_RANGE_M, MIN_RANGE_M, ROOT, load_scan, project, t_body_cam  # noqa: E402
from localize import (LEVELS, MAX_DEPTH_M, MIN_ACCUMULATION, MIN_DEPTH_M, checkpoint_depth_scale,  # noqa: E402
                      perturb, robot_masks)
from matchers import MATCHERS  # noqa: E402

SESSION = "2012-08-04"
# A lidar point counts as hidden if something in its neighbourhood is this much nearer (camera and lidar see
# around edges differently).
OCCLUSION_WINDOW_PX = 9
OCCLUSION_RATIO, OCCLUSION_MARGIN_M = 1.05, 0.3
MAX_SCAN_GAP_S = 0.05
# Matched render pixels look for a lidar point this many pixels away at most.
MATCH_RADIUS_PX = 2
DISTANCE_BINS = [(2, 5), (5, 10), (10, 20), (20, 40)]
VIS_COUNT = 4


def lidar_depth(points_world, world_cam, width, height):
    """Sparse depth image (metres along the camera z axis, 0 = no lidar) of a world point cloud seen from world_cam."""
    u, v, depth, inside = project(points_world, world_cam, width, height)
    u, v, depth = u[inside].astype(int), v[inside].astype(int), depth[inside]
    image = np.full((height, width), np.inf, np.float32)
    np.minimum.at(image, (v, u), depth.astype(np.float32))
    nearest = cv2.erode(np.where(np.isfinite(image), image, 1e6).astype(np.float32),
                        np.ones((OCCLUSION_WINDOW_PX, OCCLUSION_WINDOW_PX), np.uint8))
    visible = np.isfinite(image) & (image <= nearest * OCCLUSION_RATIO + OCCLUSION_MARGIN_M)
    return np.where(visible, image, 0)


def errors(rendered, lidar):
    """Median errors of rendered vs lidar depth (both 1-D, metres)."""
    if len(lidar) == 0:
        return None
    diff = rendered - lidar
    out = {
        "points": int(len(lidar)),
        "abs_m": float(np.median(np.abs(diff))),
        "rel": float(np.median(np.abs(diff) / lidar)),
        "signed_m": float(np.median(diff)),
        "within_10cm_pct": float(100 * np.mean(np.abs(diff) < 0.1)),
        "within_5pct_pct": float(100 * np.mean(np.abs(diff) < 0.05 * lidar)),
    }
    for a, b in DISTANCE_BINS:
        sel = (lidar >= a) & (lidar < b)
        out[f"abs_m_{a}-{b}m"] = float(np.median(np.abs(diff[sel]))) if sel.any() else None
    return out


def render(model, world_cam, K, width, height, depth_scale):
    camera = new_cameras(
        poses=world_cam,
        intrinsics=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32),
        image_sizes=np.array([width, height], dtype=np.int32),
        camera_models=np.array(camera_model_to_int("pinhole"), dtype=np.int32),
    )
    outputs = model.render(camera=camera, options={"outputs": "depth,accumulation",
                                                   "output_type_dtypes": {"color": "uint8", "depth": "float32"}})
    return outputs["color"], np.squeeze(outputs["depth"]) * depth_scale, np.squeeze(outputs["accumulation"])


def check_view(model, query, world_cam, points_world, K, width, height, depth_scale, mask, match):
    color, depth, accumulation = render(model, world_cam, K, width, height, depth_scale)
    lidar = lidar_depth(points_world, world_cam, width, height)
    has = (lidar > 0) & mask
    opaque = accumulation > MIN_ACCUMULATION
    record = {
        "lidar_pixels": int(has.sum()),
        "empty_pct": float(100 * np.mean(~opaque[has])) if has.any() else None,
        "all": errors(depth[has & opaque], lidar[has & opaque]),
    }

    # The same filters localize.py applies before lifting matches to 3D.
    kp_query, kp_render, matches = match(query, color)
    if len(matches):
        pts_q, pts, _, _ = get_2d_feature_points(matches, kp_query, kp_render)
    else:
        pts_q = pts = np.zeros((0, 2))
    row, col = pts[:, 1].astype(int), pts[:, 0].astype(int)
    d = depth[row, col]
    keep = np.isfinite(d) & (d > MIN_DEPTH_M) & (d < MAX_DEPTH_M) & opaque[row, col] & mask[pts_q[:, 1].astype(int), pts_q[:, 0].astype(int)]
    # Nearest lidar depth around each kept match: the smallest depth in a small window, so a foreground edge wins.
    window = 2 * MATCH_RADIUS_PX + 1
    near = cv2.erode(np.where(lidar > 0, lidar, 1e6).astype(np.float32), np.ones((window, window), np.uint8))
    ref = near[row, col]
    with_lidar = keep & (ref < 1e5)
    record.update(matches=len(matches), kept_matches=int(keep.sum()), kept_with_lidar=int(with_lidar.sum()),
                  at_matches=errors(d[with_lidar], ref[with_lidar]))
    return record, (color, depth, lidar, accumulation)


def save_vis(path, query, render_rgb, depth, lidar):
    """Query | render | render depth | lidar points coloured by abs error (green < 10 cm, red >= 1 m)."""
    def colour_depth(d):
        return cv2.applyColorMap(np.clip(255 * (1 - d / MAX_RANGE_M), 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    overlay = render_rgb[..., ::-1].copy()
    v, u = np.nonzero(lidar)
    err = np.clip((np.abs(depth[v, u] - lidar[v, u]) - 0.1) / 0.9, 0, 1)
    for x, y, e in zip(u, v, err):
        cv2.circle(overlay, (int(x), int(y)), 2, (0, int(255 * (1 - e)), int(255 * e)), -1)
    canvas = np.hstack([query[..., ::-1], render_rgb[..., ::-1], colour_depth(depth), overlay])
    cv2.imwrite(str(path), cv2.resize(canvas, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])


def median(values):
    return float(np.median(values)) if values else None


def pooled(records, view):
    """Median over photos of each per-photo median, for one view."""
    rows = [r[view] for r in records if r.get(view)]
    out = {"photos": len(rows),
           "empty_pct": median([r["empty_pct"] for r in rows if r["empty_pct"] is not None]),
           "median_matches": float(np.median([r["matches"] for r in rows])),
           "median_kept_matches": float(np.median([r["kept_matches"] for r in rows]))}
    for part in ("all", "at_matches"):
        parts = [r[part] for r in rows if r[part]]
        keys = [k for k in parts[0] if k != "points"] if parts else []
        out[part] = {k: median([p[k] for p in parts if p[k] is not None]) for k in keys}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", default="python")
    parser.add_argument("--level", type=int, default=1, help="start level for the off-path view (index into LEVELS; 1 = 3 m)")
    parser.add_argument("--matcher", default="superpoint-lg", choices=sorted(MATCHERS))
    parser.add_argument("--max_photos", type=int, help="for quick tests")
    parser.add_argument("--lidar_dir", help="folder of the session's synced scans (default <STRETCH_DIR>/velodyne/2012-08-04)")
    args = parser.parse_args()

    out = Path(args.output)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    depth_scale = checkpoint_depth_scale(args.checkpoint)
    meta = json.loads((ROOT / "queries" / SESSION / "poses.json").read_text())
    width, height, focal = meta["width"], meta["height"], meta["focal"]
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
    masks = robot_masks(width, height)
    full_mask = np.ones((height, width), bool)   # cameras that never see the robot have no mask
    names = sorted(meta["poses"])
    lidar_dir = Path(args.lidar_dir) if args.lidar_dir else ROOT / "velodyne" / SESSION
    scans = {int(p.stem): p for p in lidar_dir.glob("*.bin")}
    if not scans:
        sys.exit(f"No lidar scans in {lidar_dir}. Pull them with nclt/jobs/3_pull_velodyne.sbatch (see its VELODYNE_ROOT).")
    scan_times = np.array(sorted(scans))
    subset = set(names[int(i * len(names) / args.max_photos)] for i in range(args.max_photos)) if args.max_photos else set(names)
    vis_at = {names[int(len(names) * (i + 0.5) / VIS_COUNT)] for i in range(VIS_COUNT)}
    trans_95, rot_95 = LEVELS[args.level]
    rng = np.random.default_rng(args.level)
    print(f"Depth scale {depth_scale:.3f} | {len(names)} photos | {len(scans)} scans | off-path view: start {trans_95:g} m / {rot_95:g} deg")

    records, no_scan = [], 0
    with load_checkpoint(args.checkpoint, backend=args.backend) as (model, _):
        for name in names:
            world_gt = np.array(meta["poses"][name], dtype=np.float64)
            # Draw every starting guess in order, as localize.py does, so photo i gets the same guess.
            world_init = perturb(world_gt, trans_95, rot_95, rng)
            if name not in subset:
                continue
            t, camera = int(name.split("_cam")[0]), int(name.rsplit("cam", 1)[1].split(".")[0])
            nearest = scan_times[np.argmin(np.abs(scan_times - t))] if len(scan_times) else None
            if nearest is None or abs(nearest - t) > MAX_SCAN_GAP_S * 1e6:
                no_scan += 1
                continue
            # Scan (body frame) -> camera at its true pose with the fixed extrinsic only -> world via that same pose.
            body = load_scan(scans[nearest])
            world_body = world_gt @ np.linalg.inv(t_body_cam(camera))
            points_world = (world_body @ np.c_[body, np.ones(len(body))].T).T[:, :3]
            query = cv2.cvtColor(cv2.imread(str(ROOT / "queries" / SESSION / "images" / name)), cv2.COLOR_BGR2RGB)
            record = {"name": name, "camera": camera}
            for view, world_cam in (("gt", world_gt), ("start", world_init)):
                record[view], vis = check_view(model, query, world_cam, points_world, K, width, height, depth_scale,
                                               masks.get(camera, full_mask), MATCHERS[args.matcher])
                if name in vis_at:
                    save_vis(out / "vis" / f"{name[:-4]}_{view}.jpg", query, vis[0], vis[1], vis[2])
            records.append(record)
            a = record["gt"]["all"]
            print(f"{name}: gt abs {a['abs_m'] if a else float('nan'):.3f} m | empty {record['gt']['empty_pct'] or 0:.0f}%", flush=True)

    summary = {"checkpoint": args.checkpoint, "start_level": f"{trans_95:g} m / {rot_95:g} deg", "matcher": args.matcher,
               "photos_without_scan": no_scan, "gt": pooled(records, "gt"), "start": pooled(records, "start")}
    for camera in sorted({r["camera"] for r in records}):
        summary[f"gt_cam{camera}"] = pooled([r for r in records if r["camera"] == camera], "gt")["all"]
    (out / "photos.json").write_text(json.dumps(records))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("DEPTH CHECK COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
