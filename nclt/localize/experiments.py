"""Three follow-up experiments on top of the final setup, without changing localize.py (whose results are reported).

Each run is one combination of three switches. They run on the clean map (<S>_bapc) with SuperPoint + LightGlue:

  --perturb   how the starting guess is drawn
      legacy    exactly localize.py: each photo's camera moves in a random 3D direction and turns about a random
                axis (same seeds, so 'legacy render single' reproduces the final setup: a regression check)
      sphere    the same kind of noise, drawn once per moment for the robot body (all 5 cameras move together)
      planar    what a ground robot actually gets wrong: x, y and heading. Height, roll and pitch get only small
                noise (5 cm, 1 deg), since a robot knows its height and which way is down (IMU)
  --reference what the query photo is matched against
      render    GSFeatLoc: the splat rendered at the current guess (off the driven path)
      real      baseline: the real map photo nearest the current guess; 3D points from the splat's depth rendered
                at that map photo's own pose (on the driven path, where the splat is sharpest)
      render-nearest  the splat rendered at that same nearest map pose: separates "real pixels" from "on-path pose"
  --cameras   how many of the robot's cameras solve together
      single    each photo on its own (as in the report)
      rig       the 5 photos of one moment together: one robot pose, solved from all their matches with the
                known camera mounting (a generalized PnP), then each camera's pose follows from it

Scoring and output files are the same as localize.py (<session>_level<k>.json per photo), so compare_results.py,
show_results.py and final_table.py's score() read them. With --rounds 2, folders end in _r1 and _r2 as before.
Usage: see nclt/jobs/7_experiments.sbatch.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

LEVELS = [(1.0, 5.0), (3.0, 15.0), (10.0, 30.0), (2.0, 10.0), (5.0, 20.0)]  # same as localize.py
MIN_DEPTH_M, MAX_DEPTH_M = 2.0, 80.0
MIN_ACCUMULATION = 0.5
MIN_VALID = 6
MIN_INLIERS = 12
REPROJ_PX = 5.0
RANSAC_ITERS = 1000
PLANAR_Z_SIGMA_M = 0.05
PLANAR_TILT_SIGMA_DEG = 1.0
NEAREST_MAX_ANGLE_DEG = 45.0
NEAREST_M_PER_DEG = 0.1          # 10 deg of viewing direction counts like 1 m of position
VERTICAL = np.array([0.0, 0.0, 1.0])  # NCLT's world z axis is vertical (checked at start-up, see check_vertical)


# ---------------------------------------------------------------- poses

def center(T):
    return T[:3, 3]


def optical_axis(T):
    return T[:3, 2]


def pose_error(T_gt, T_est):
    """(degrees, metres), as GSFeatLoc's get_world_frame_difference."""
    R = T_gt[:3, :3] @ T_est[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))
    return float(angle), float(np.linalg.norm(T_gt[:3, 3] - T_est[:3, 3]))


def perturb_legacy(T, trans_95, rot_95, rng):
    """Exactly localize.perturb (same order of random draws)."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_rotvec(axis * np.radians(abs(rng.normal(0, rot_95 / 1.96)))).as_matrix()
    delta[:3, 3] = direction * abs(rng.normal(0, trans_95 / 1.96))
    return T @ delta


def perturb_planar(T, trans_95, rot_95, rng):
    """Moves T in the horizontal plane and turns it about the vertical axis through its own centre.
    95 % of the horizontal moves are within trans_95 and 95 % of the heading changes within rot_95.
    Height, roll and pitch get small noise only."""
    sigma = trans_95 / np.sqrt(5.991)            # 2D Gaussian: 95 % of radii within trans_95
    shift = np.array([rng.normal(0, sigma), rng.normal(0, sigma), rng.normal(0, PLANAR_Z_SIGMA_M)])
    heading = Rotation.from_rotvec(VERTICAL * np.radians(rng.normal(0, rot_95 / 1.96)))
    tilt_axis = np.array([rng.normal(), rng.normal(), 0.0])
    tilt_axis /= np.linalg.norm(tilt_axis)
    tilt = Rotation.from_rotvec(tilt_axis * np.radians(rng.normal(0, PLANAR_TILT_SIGMA_DEG)))
    out = np.eye(4)
    out[:3, :3] = (heading * tilt).as_matrix() @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + shift
    return out


def check_vertical(poses):
    """Side-looking cameras on a ground robot look roughly level, so their optical axes are nearly perpendicular to
    the world's vertical axis. Stops if the world z axis doesn't behave like 'up', because planar noise would be wrong."""
    tilt = np.degrees(np.arcsin(np.abs([optical_axis(T) @ VERTICAL for T in poses])))
    if np.median(tilt) > 25:
        sys.exit(f"World z doesn't look vertical (median camera tilt {np.median(tilt):.0f} deg). Fix VERTICAL first.")
    return float(np.median(tilt))


# ---------------------------------------------------------------- map photos

def read_images_bin(path):
    """COLMAP images.bin -> {name: camera-to-world 4x4}."""
    poses = {}
    with open(path, "rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.read(24 * n2d)
            w2c = np.eye(4)
            w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            w2c[:3, 3] = [tx, ty, tz]
            poses[name.decode()] = np.linalg.inv(w2c)
    return poses


class MapPhotos:
    """The map's training photos (never test photos) and their corrected poses."""

    def __init__(self, dataset):
        self.dataset = Path(dataset)
        train = set((self.dataset / "train_list.txt").read_text().split())
        poses = read_images_bin(self.dataset / "sparse" / "0" / "images.bin")
        self.names = sorted(n for n in poses if n in train)
        self.poses = np.stack([poses[n] for n in self.names])
        self.centers = self.poses[:, :3, 3]
        self.axes = self.poses[:, :3, 2]

    def nearest(self, T):
        angle = np.degrees(np.arccos(np.clip(self.axes @ optical_axis(T), -1, 1)))
        score = np.linalg.norm(self.centers - center(T), axis=1) + NEAREST_M_PER_DEG * angle
        score[angle > NEAREST_MAX_ANGLE_DEG] += 1e6     # only if nothing looks the same way
        i = int(np.argmin(score))
        return self.names[i], self.poses[i]

    def image(self, name):
        return cv2.cvtColor(cv2.imread(str(self.dataset / "images" / name)), cv2.COLOR_BGR2RGB)


def camera_of(name):
    return int(name.rsplit("cam", 1)[1].split(".")[0])


# ---------------------------------------------------------------- 2D-3D correspondences

def lift(pts, depth_m, K, T):
    """Pixels + metric depth seen from camera-to-world pose T -> world points (as GSFeatLoc's compute_3d_points)."""
    uv1 = np.c_[pts, np.ones(len(pts))]
    p_cam = (np.linalg.inv(K) @ uv1.T).T * depth_m[:, None]
    return (T @ np.c_[p_cam, np.ones(len(p_cam))].T).T[:, :3]


class Correspondences:
    """Matches one query photo against a reference view and lifts them to 3D."""

    def __init__(self, model, K, width, height, depth_scale, match, query_masks, map_photos):
        self.model, self.K, self.size, self.depth_scale = model, K, (width, height), depth_scale
        self.match, self.query_masks, self.map = match, query_masks, map_photos

    def render(self, T):
        from nerfbaselines import camera_model_to_int, new_cameras
        K, (w, h) = self.K, self.size
        camera = new_cameras(
            poses=T,
            intrinsics=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32),
            image_sizes=np.array([w, h], dtype=np.int32),
            camera_models=np.array(camera_model_to_int("pinhole"), dtype=np.int32),
        )
        out = self.model.render(camera=camera, options={"outputs": "depth,accumulation",
                                                         "output_type_dtypes": {"color": "uint8", "depth": "float32"}})
        accumulation = out.get("accumulation")
        return out["color"], out["depth"] * self.depth_scale, None if accumulation is None else np.squeeze(accumulation)

    def __call__(self, query, camera, T_guess, reference):
        if reference == "render":
            ref_name, T_ref = None, T_guess
        else:
            ref_name, T_ref = self.map.nearest(T_guess)
        color, depth, accumulation = self.render(T_ref)
        ref_image = self.map.image(ref_name) if reference == "real" else color
        kq, kr, matches = self.match(query, ref_image)
        stats = {"matches": len(matches), "valid": 0, "ref": ref_name}
        if len(matches) == 0:
            return np.zeros((0, 3)), np.zeros((0, 2)), stats, (ref_image, np.zeros((0, 2)), np.zeros((0, 2)))
        # Pixel positions truncated to integers, as GSFeatLoc's get_2d_feature_points does.
        pq = np.array([[int(kq[m.queryIdx].pt[0]), int(kq[m.queryIdx].pt[1])] for m in matches], np.float64)
        pr = np.array([[int(kr[m.trainIdx].pt[0]), int(kr[m.trainIdx].pt[1])] for m in matches], np.float64)
        row, col = pr[:, 1].astype(int), pr[:, 0].astype(int)
        d = depth[row, col]
        keep = np.isfinite(d) & (d > MIN_DEPTH_M) & (d < MAX_DEPTH_M)
        if accumulation is not None:
            keep &= accumulation[row, col] > MIN_ACCUMULATION
        mask = self.query_masks.get(camera)
        if mask is not None:
            keep &= mask[pq[:, 1].astype(int), pq[:, 0].astype(int)]
        if reference == "real":                       # the map photo shows the robot too
            ref_mask = self.query_masks.get(camera_of(ref_name))
            if ref_mask is not None:
                keep &= ref_mask[row, col]
        stats["valid"] = int(keep.sum())
        return lift(pr[keep], d[keep], self.K, T_ref), pq[keep], stats, (ref_image, pq[keep], pr[keep])


# ---------------------------------------------------------------- pose solvers

def solve_single(X, x, K):
    """One camera: PnP + RANSAC exactly as GSFeatLoc. Returns (camera-to-world or None, inliers)."""
    if len(X) < MIN_VALID:
        return None, 0
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(X.astype(np.float64), x.astype(np.float64), K.astype(np.float64), None,
                                                 flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=REPROJ_PX,
                                                 iterationsCount=RANSAC_ITERS)
    n = 0 if inliers is None else len(inliers)
    if not ok or n < MIN_INLIERS:
        return None, n
    w2c = np.eye(4)
    w2c[:3, :3] = Rotation.from_rotvec(rvec.ravel()).as_matrix()
    w2c[:3, 3] = tvec.ravel()
    return np.linalg.inv(w2c), n


def project(T_body, T_body_cam, K, X):
    """Pixels of world points X in the camera mounted at T_body_cam on a robot at T_body. Also returns depth."""
    w2c = np.linalg.inv(T_body @ T_body_cam)
    p = (w2c[:3, :3] @ X.T).T + w2c[:3, 3]
    z = p[:, 2]
    uv = (K @ p.T).T
    return uv[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None], z


def count_inliers(T_body, rig, K, obs):
    """Matches, over all cameras, that land within REPROJ_PX of their pixel and in front of the camera."""
    total = 0
    for c, (X, x) in obs.items():
        if len(X):
            uv, z = project(T_body, rig[c], K, X)
            total += int(((z > 0.1) & (np.linalg.norm(uv - x, axis=1) < REPROJ_PX)).sum())
    return total


def refine_rig(T_body, rig, K, obs, scale_px, only_inliers):
    """Least-squares refinement of the robot pose over the matches of all cameras (robust loss)."""
    cams, Xs, xs = [], [], []
    for c, (X, x) in obs.items():
        if not len(X):
            continue
        if only_inliers:
            uv, z = project(T_body, rig[c], K, X)
            good = (z > 0.1) & (np.linalg.norm(uv - x, axis=1) < REPROJ_PX)
            X, x = X[good], x[good]
        if len(X):
            cams.append(c), Xs.append(X), xs.append(x)
    if sum(len(X) for X in Xs) < 6:
        return T_body

    def apply(params):
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(params[:3]).as_matrix()
        delta[:3, 3] = params[3:]
        return T_body @ delta

    def residuals(params):
        T = apply(params)
        return np.concatenate([(project(T, rig[c], K, X)[0] - x).ravel() for c, X, x in zip(cams, Xs, xs)])

    result = least_squares(residuals, np.zeros(6), loss="cauchy", f_scale=scale_px, max_nfev=200)
    return apply(result.x)


def solve_rig(obs, rig, K, T_guess):
    """Generalized PnP for a camera rig.
    obs: {camera: (world points, pixels)}; rig: {camera: body-to-camera mounting}; T_guess: robot pose guess.
    Candidate robot poses come from RANSAC PnP in each camera that has enough matches, plus the guess itself.
    Each candidate is scored by its inliers over ALL cameras; the best is refined on all cameras' inliers.
    Returns (robot pose or None, total inliers)."""
    candidates = [refine_rig(T_guess, rig, K, obs, scale_px=20.0, only_inliers=False)]
    for c, (X, x) in obs.items():
        T_cam, _ = solve_single(X, x, K) if len(X) >= MIN_VALID else (None, 0)
        if T_cam is None and len(X) >= MIN_VALID:   # too few inliers alone; still a candidate for the rig
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X.astype(np.float64), x.astype(np.float64), K.astype(np.float64),
                                                     None, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=REPROJ_PX,
                                                     iterationsCount=RANSAC_ITERS)
            if ok:
                w2c = np.eye(4)
                w2c[:3, :3] = Rotation.from_rotvec(rvec.ravel()).as_matrix()
                w2c[:3, 3] = tvec.ravel()
                T_cam = np.linalg.inv(w2c)
        if T_cam is not None:
            candidates.append(T_cam @ np.linalg.inv(rig[c]))
    best = max(candidates, key=lambda T: count_inliers(T, rig, K, obs))
    for _ in range(3):
        best = refine_rig(best, rig, K, obs, scale_px=2.0, only_inliers=True)
    n = count_inliers(best, rig, K, obs)
    return (best if n >= MIN_INLIERS else None), n


def body_frame(cam_poses):
    """A robot body frame for one moment: orientation of camera 1, origin at the centre of the cameras.
    Returns (world-from-body, {camera: body-from-camera}). The mounting is fixed calibration, the same at every moment."""
    T_body = np.eye(4)
    T_body[:3, :3] = cam_poses[min(cam_poses)][:3, :3]
    T_body[:3, 3] = np.mean([center(T) for T in cam_poses.values()], axis=0)
    return T_body, {c: np.linalg.inv(T_body) @ T for c, T in cam_poses.items()}


# ---------------------------------------------------------------- runs

def moments(names):
    """Query photo names grouped by timestamp, in time order: [(timestamp, [names])]."""
    groups = {}
    for name in names:
        groups.setdefault(name.split("_cam")[0], []).append(name)
    return [(t, sorted(groups[t])) for t in sorted(groups)]


def starting_guesses(perturb, names, poses, level):
    """{photo name: starting guess}. Legacy draws per photo in name order (as localize.py); the others draw once per
    moment for the robot body, so the 5 cameras of a moment share one error, as on a real robot."""
    trans_95, rot_95 = LEVELS[level]
    if perturb == "legacy":
        rng = np.random.default_rng(level)
        return {n: perturb_legacy(poses[n], trans_95, rot_95, rng) for n in names}
    rng = np.random.default_rng(1000 + level if perturb == "planar" else 2000 + level)
    draw = perturb_planar if perturb == "planar" else perturb_legacy
    guesses = {}
    for _, group in moments(names):
        T_body, rig = body_frame({camera_of(n): poses[n] for n in group})
        T_body_guess = draw(T_body, trans_95, rot_95, rng)
        for n in group:
            guesses[n] = T_body_guess @ rig[camera_of(n)]
    return guesses


def run_session(session, meta, root, correspond, config, rounds, level, max_photos, vis_dirs):
    perturb, reference, cameras = config
    width, height, focal = meta["width"], meta["height"], meta["focal"]
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
    poses = {n: np.array(T, dtype=np.float64) for n, T in meta["poses"].items()}
    names = sorted(poses)
    guesses = starting_guesses(perturb, names, poses, level)
    groups = moments(names)
    if max_photos:   # evenly spaced moments; guesses are drawn for all of them first, so they match a full run
        keep = max(1, max_photos // 5)   # 5 photos per moment, for single and rig alike
        groups = [groups[int(i * len(groups) / keep)] for i in range(min(keep, len(groups)))]
    load = lambda n: cv2.cvtColor(cv2.imread(str(root / session / "images" / n)), cv2.COLOR_BGR2RGB)
    records = [[] for _ in range(rounds)]
    vis_left = 3

    for _, group in groups:
        units = [group] if cameras == "rig" else [[n] for n in group]
        for unit in units:
            start = time.time()
            images = {n: load(n) for n in unit}
            current = {n: guesses[n] for n in unit}
            first_failed = True
            for k in range(rounds):
                obs, stats, vis = {}, {}, {}
                for n in unit:
                    X, x, stats[n], vis[n] = correspond(images[n], camera_of(n), current[n], reference)
                    obs[camera_of(n)] = (X, x)
                if cameras == "rig":
                    T_body_gt, rig = body_frame({camera_of(n): poses[n] for n in unit})
                    T_body_guess = current[unit[0]] @ np.linalg.inv(rig[camera_of(unit[0])])
                    T_body, inliers = solve_rig(obs, rig, K, T_body_guess)
                    solved = None if T_body is None else {n: T_body @ rig[camera_of(n)] for n in unit}
                    inliers = {n: inliers for n in unit}
                else:
                    n = unit[0]
                    T, count = solve_single(*obs[camera_of(n)], K)
                    solved, inliers = (None if T is None else {n: T}), {n: count}
                failed = solved is None
                if k == 0:
                    first_failed = failed
                if not failed:
                    current = solved
                for n in unit:
                    rot, trs = pose_error(poses[n], current[n])
                    rot0, trs0 = pose_error(poses[n], guesses[n])
                    records[k].append({
                        "name": n, "failed": first_failed, "round_failed": failed,
                        "matches": stats[n]["matches"], "valid": stats[n]["valid"], "inliers": inliers[n],
                        "ref": stats[n]["ref"], "rotation_error": rot, "translation_error": trs,
                        "init_rotation_error": rot0, "init_translation_error": trs0,
                        "seconds": (time.time() - start) / len(unit),   # per photo, also in rig mode
                    })
                if vis_left > 0 and vis_dirs and k == rounds - 1:
                    from localize import save_vis
                    for n in unit:
                        save_vis(vis_dirs[k] / f"{session}_{n[:-4]}.jpg", images[n], *vis[n])
                    vis_left -= 1
                if first_failed:      # nothing to refine from: later rounds repeat this result
                    for later in records[k + 1:]:
                        later.extend(dict(r) for r in records[k][-len(unit):])
                    break
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--map_dataset", required=True, help="the clean map's dataset folder (train_list.txt, sparse/0)")
    parser.add_argument("--sessions", nargs="+", required=True)
    parser.add_argument("--output_prefix", required=True, help="each config writes <prefix>_<perturb>-<reference>-<cameras>")
    parser.add_argument("--configs", nargs="+", required=True, help="perturb:reference:cameras, e.g. planar:real:rig")
    parser.add_argument("--levels", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--matcher", default="superpoint-lg")
    parser.add_argument("--backend", default="python")
    parser.add_argument("--max_photos", type=int)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent))
    from localize import checkpoint_depth_scale, robot_masks, summarize
    from matchers import MATCHERS
    from nerfbaselines import load_checkpoint

    configs = [tuple(c.split(":")) for c in args.configs]
    for p, r, c in configs:
        assert p in ("legacy", "sphere", "planar") and r in ("render", "real", "render-nearest") and c in ("single", "rig"), (p, r, c)
        assert not (p == "legacy" and c == "rig"), "legacy draws per photo; use sphere for the rig"
    root = Path(os.environ.get("STRETCH_DIR", "data/nclt/stretch_A")) / "queries"
    map_photos = MapPhotos(args.map_dataset)
    depth_scale = checkpoint_depth_scale(args.checkpoint)
    print(f"Map photos: {len(map_photos.names)}   depth scale {depth_scale:.3f}   configs {args.configs}", flush=True)

    with load_checkpoint(args.checkpoint, backend=args.backend) as (model, _):
        for p, r, c in configs:
            tag = f"{p}-{r}-{c}"
            outs = [Path(f"{args.output_prefix}_{tag}_r{k}") for k in range(1, args.rounds + 1)]
            for out in outs:
                (out / "vis").mkdir(parents=True, exist_ok=True)
            summaries = [{} for _ in outs]
            for session in args.sessions:
                meta = json.loads((root / session / "poses.json").read_text())
                tilt = check_vertical([np.array(T) for T in meta["poses"].values()])
                correspond = Correspondences(model, None, meta["width"], meta["height"], depth_scale,
                                             MATCHERS[args.matcher], robot_masks(meta["width"], meta["height"]), map_photos)
                f = meta["focal"]
                correspond.K = np.array([[f, 0, meta["width"] / 2], [0, f, meta["height"] / 2], [0, 0, 1]], dtype=np.float64)
                for level in args.levels:
                    records = run_session(session, meta, root, correspond, (p, r, c), args.rounds, level,
                                          args.max_photos, [out / "vis" for out in outs] if level == 1 else None)
                    trans_95, rot_95 = LEVELS[level]
                    key = f"{session} start {trans_95:g}m {rot_95:g}deg"
                    for k, out in enumerate(outs):
                        (out / f"{session}_level{level}.json").write_text(json.dumps(records[k]))
                        summaries[k][key] = summarize(records[k])
                        print("RESULT", tag, f"round {k + 1}", key, f"(camera tilt {tilt:.0f} deg)",
                              json.dumps(summaries[k][key]), flush=True)
            for k, out in enumerate(outs):
                path = out / "summary.json"
                merged = json.loads(path.read_text()) if path.is_file() else {}
                merged.update(summaries[k])
                path.write_text(json.dumps(merged, indent=2))
    print("EXPERIMENTS COMPLETE")


if __name__ == "__main__":
    main()
