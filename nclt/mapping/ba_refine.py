"""Bundle adjustment, stage 2 of 2 (COLMAP environment, CPU): refines NCLT's camera poses.

1. Starts from NCLT's poses (the dataset's sparse/0) and the matches from ba_match.py.
2. Checks matches geometrically, triangulates 3D points with the poses held fixed, then runs bundle
   adjustment (poses and points move, the camera's intrinsics stay fixed). Repeats ROUNDS times.
3. Moves the result back into NCLT's frame with one similarity transform, so it can be scored there.
4. Writes a new dataset: same photos, masks and laser points, with refined poses in images.bin.

With --map_only (S1, leak-free), only map photos (train_list.txt) are triangulated and adjusted. Test photos
are taken out of the problem and keep their NCLT pose in the output (nerfbaselines still needs them for its PSNR split).

Usage (COLMAP env): .mamba/colmap/bin/python nclt/mapping/ba_refine.py --dataset data/nclt/stretch_A/dataset/2012-08-04 \
                        --matches results/ba/stretch_A --output data/nclt/stretch_A_ba/dataset/2012-08-04
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import uniform_filter1d

ROUNDS = 3


def write_images_bin(path, names_to_w2c, name_to_ids):
    """Plain COLMAP images.bin with no 2D points, which every reader (including gsplat's) understands."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(names_to_w2c)))
        for name, T in names_to_w2c.items():
            image_id, camera_id = name_to_ids[name]
            q = pycolmap.Rotation3d(T[:3, :3]).quat  # x, y, z, w
            f.write(struct.pack("<idddddddi", image_id, q[3], q[0], q[1], q[2], *T[:3, 3], camera_id))
            f.write(name.encode() + b"\0")
            f.write(struct.pack("<Q", 0))


def w2c_matrix(image):
    T = np.eye(4)
    T[:3, :4] = image.cam_from_world().matrix() if callable(image.cam_from_world) else image.cam_from_world.matrix()
    return T


def similarity(src, dst):
    """Umeyama: dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--matches", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prior_sigma", type=float, default=0.0,
                        help="metres. Above 0, each camera is softly pulled toward its NCLT position, so bundle adjustment "
                             "fixes photo-to-photo errors without bending the whole drive. 0 = free bundle adjustment")
    parser.add_argument("--map_only", action="store_true", help="refine only photos in train_list.txt")
    args = parser.parse_args()

    dataset, work, out = Path(args.dataset), Path(args.matches), Path(args.output)
    rec = pycolmap.Reconstruction(str(dataset / "sparse" / "0"))
    original = {im.name: w2c_matrix(im) for im in rec.images.values()}
    name_to_ids = {im.name: (im.image_id, im.camera_id) for im in rec.images.values()}
    for pid in list(rec.point3D_ids()):
        rec.delete_point3D(pid)
    if args.map_only:
        train = set((dataset / "train_list.txt").read_text().split())
        use = {n for n in name_to_ids if n in train}
    else:
        use = set(name_to_ids)

    # COLMAP database with the same cameras and photos (same ids), plus keypoints and matches.
    # Separate working files per mode, so a free and an anchored run of the same stretch can't clash.
    tag = "" if args.prior_sigma <= 0 else f"_prior{args.prior_sigma:g}"
    tag += "_maponly" if args.map_only else ""
    db_path = work / f"database{tag}.db"
    db_path.unlink(missing_ok=True)
    db = pycolmap.Database(str(db_path))
    for camera in rec.cameras.values():
        db.write_camera(camera, use_camera_id=True)
    for rig in rec.rigs.values():
        db.write_rig(rig, use_rig_id=True)
    for frame in rec.frames.values():
        db.write_frame(frame, use_frame_id=True)
    for image in rec.images.values():
        db.write_image(image, use_image_id=True)
    keypoints = np.load(work / "keypoints.npz")
    for name, (image_id, _) in name_to_ids.items():
        # Photos left out of bundle adjustment get no keypoints, so they can't take part.
        kp = keypoints[name] + 0.5 if name in use else np.zeros((0, 2), np.float32)  # COLMAP puts pixel centres at 0.5
        db.write_keypoints(image_id, kp)
    matches = np.load(work / "matches.npz")
    pairs = []
    for key in matches.files:
        a, b = key.split("|")
        if a in use and b in use:
            db.write_matches(name_to_ids[a][0], name_to_ids[b][0], matches[key])
            pairs.append(f"{a} {b}\n")
    db.close()
    pairs_path = work / f"pairs{tag}.txt"
    pairs_path.write_text("".join(pairs))
    print(f"{len(use)} of {len(name_to_ids)} photos in bundle adjustment, {len(pairs)} pairs", flush=True)

    # Take the other photos out of the reconstruction: they are never triangulated, adjusted or aligned.
    for im in list(rec.images.values()):
        if im.name not in use:
            rec.deregister_frame(im.frame_id)

    pycolmap.verify_matches(str(db_path), str(pairs_path))

    stats = {}
    ba_options = pycolmap.BundleAdjustmentOptions()
    ba_options.refine_focal_length = False
    ba_options.refine_principal_point = False
    ba_options.refine_extra_params = False
    ba_options.solver_options.max_num_iterations = 300
    ba_options.print_summary = True
    if args.prior_sigma > 0:
        # A few badly triangulated points shouldn't drag the cameras around.
        ba_options.loss_function_type = pycolmap.LossFunctionType.CAUCHY
        ba_options.loss_function_scale = 1.0
        priors = {
            im.image_id: pycolmap.PosePrior(
                np.linalg.inv(original[im.name])[:3, 3], np.eye(3) * args.prior_sigma**2,
                pycolmap.PosePriorCoordinateSystem.CARTESIAN)
            for im in rec.images.values() if im.name in use
        }

    def adjust(rec):
        if args.prior_sigma <= 0:
            pycolmap.bundle_adjustment(rec, ba_options)
            return
        config = pycolmap.BundleAdjustmentConfig()
        for image_id in rec.reg_image_ids():
            config.add_image(image_id)
        for camera_id in rec.cameras:
            config.set_constant_cam_intrinsics(camera_id)
        prior_options = pycolmap.PosePriorBundleAdjustmentOptions()
        pycolmap.create_pose_prior_bundle_adjuster(ba_options, prior_options, config, priors, rec).solve()

    def median_error(rec):
        return float(np.median([p.error for p in rec.points3D.values()])) if rec.num_points3D() else float("nan")

    for r in range(ROUNDS):
        rec = pycolmap.triangulate_points(rec, str(db_path), str(dataset / "images"), str(work / f"tri{tag}_{r}"), clear_points=True)
        # compute_mean_reprojection_error() reads stored per-point errors, so refresh them first.
        rec.update_point_3d_errors()
        before, before_median = rec.compute_mean_reprojection_error(), median_error(rec)
        adjust(rec)
        rec.update_point_3d_errors()
        # The mean can be blown up by a few runaway points under the Cauchy loss (it once read ~1e148 px);
        # the median per-point error is the number to trust.
        stats[f"round_{r + 1}"] = {
            "points3D": rec.num_points3D(),
            "reprojection_px_median_before": before_median,
            "reprojection_px_median_after": median_error(rec),
            "reprojection_px_before": before,
            "reprojection_px_after": rec.compute_mean_reprojection_error(),
        }
        print(f"Round {r + 1}: {json.dumps(stats[f'round_{r + 1}'])}", flush=True)

    # Back into NCLT's frame. Bundle adjustment can slide or scale the whole scene a little.
    reg = set(rec.reg_image_ids())
    refined = {im.name: w2c_matrix(im) for im in rec.images.values() if im.image_id in reg}
    assert set(refined) <= use, "a photo outside the bundle adjustment set was refined"
    names = sorted(refined)
    c_ref = np.stack([np.linalg.inv(refined[n])[:3, 3] for n in names])
    c_org = np.stack([np.linalg.inv(original[n])[:3, 3] for n in names])
    s, R, t = similarity(c_ref, c_org)
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = s * R, t
    aligned = {}
    for n in names:
        c2w = S @ np.linalg.inv(refined[n])
        c2w[:3, :3] /= s
        aligned[n] = np.linalg.inv(c2w)

    shift = np.linalg.norm(np.stack([np.linalg.inv(aligned[n])[:3, 3] for n in names]) - c_org, axis=1)
    rot = [np.degrees(np.arccos(np.clip((np.trace(aligned[n][:3, :3] @ original[n][:3, :3].T) - 1) / 2, -1, 1))) for n in names]
    smooth = uniform_filter1d(np.stack([np.linalg.inv(aligned[n])[:3, 3] for n in names]) - c_org, size=125, axis=0, mode="nearest")
    stats["prior_sigma_m"] = args.prior_sigma
    # Names sort by time, so a ~125-photo window (~20 m of driving) separates slow bending from photo-to-photo fixes.
    stats["pose_change_slow_m_median"] = float(np.median(np.linalg.norm(smooth, axis=1)))
    stats["photos_refined"] = len(names)
    stats["photos_total"] = len(original)
    stats["similarity_scale"] = float(s)
    stats["pose_change_m"] = {"median": float(np.median(shift)), "p90": float(np.percentile(shift, 90)), "max": float(shift.max())}
    stats["pose_change_deg"] = {"median": float(np.median(rot)), "p90": float(np.percentile(rot, 90)), "max": float(np.max(rot))}
    print(json.dumps(stats, indent=1), flush=True)

    # New dataset: refined poses, everything else linked from the original.
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for item in ("images", "sampling_masks"):
        link = out / item
        if not link.exists():
            link.symlink_to((dataset / item).resolve())
    for item in ("train_list.txt", "test_list.txt"):
        shutil.copy(dataset / item, out / item)
    for item in ("cameras.bin", "points3D.bin"):
        shutil.copy(dataset / "sparse" / "0" / item, out / "sparse" / "0" / item)
    # Photos that bundle adjustment couldn't place keep their NCLT pose.
    final = {n: aligned.get(n, original[n]) for n in sorted(original)}
    write_images_bin(out / "sparse" / "0" / "images.bin", final, name_to_ids)
    (work / f"ba_stats{tag}.json").write_text(json.dumps(stats, indent=2))
    print("BUNDLE ADJUSTMENT COMPLETE")


if __name__ == "__main__":
    main()
