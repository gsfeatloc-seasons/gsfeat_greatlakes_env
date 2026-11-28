"""Bundle adjustment, stage 1 of 2 (main environment, GPU): finds and matches features between nearby photos.

Pairs come from the NCLT poses: photos whose cameras are within MAX_DIST_M of each other and look in a
similar direction (within MAX_ANGLE_DEG), up to MAX_PAIRS per photo. Different drives over the same street
get paired too, which is what lets bundle adjustment line the drives up.
Features: SuperPoint + LightGlue (the best matcher in T2). Keypoints on the robot mask are dropped.

With --map_only, only map photos (train_list.txt) are used, so test photos never touch the map (S1, leak-free).
Usage: python nclt/mapping/ba_match.py --dataset data/nclt/stretch_A/dataset/2012-08-04 --output results/ba/stretch_A_maponly --map_only
Writes pairs.txt, keypoints.npz (name -> N x 2, pixel centres at 0) and matches.npz ("a|b" -> M x 2).
"""
import argparse
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation



def read_images_bin(path):
    """COLMAP images.bin -> {name: 4x4 world-to-camera}."""
    poses = {}
    with open(path, "rb") as f:
        (count,) = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npts, 1)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = [tx, ty, tz]
            poses[name.decode()] = T
    return poses

MAX_DIST_M = 8.0
MAX_ANGLE_DEG = 50.0
MAX_PAIRS = 25
MAX_KEYPOINTS = 4096


def make_pairs(poses):
    names = sorted(poses)
    c2w = np.stack([np.linalg.inv(poses[n]) for n in names])
    centers, axes = c2w[:, :3, 3], c2w[:, :3, 2]
    pairs = set()
    for i in range(len(names)):
        dist = np.linalg.norm(centers - centers[i], axis=1)
        angle = np.degrees(np.arccos(np.clip(axes @ axes[i], -1, 1)))
        ok = np.where((dist < MAX_DIST_M) & (angle < MAX_ANGLE_DEG))[0]
        ok = ok[ok != i]
        for j in ok[np.argsort(dist[ok])][:MAX_PAIRS]:
            pairs.add(tuple(sorted((names[i], names[j]))))
    return sorted(pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--map_only", action="store_true", help="use only photos in train_list.txt (no test photos)")
    args = parser.parse_args()

    from lightglue import LightGlue, SuperPoint

    dataset, out = Path(args.dataset), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    poses = read_images_bin(dataset / "sparse" / "0" / "images.bin")
    if args.map_only:
        train = set((dataset / "train_list.txt").read_text().split())
        print(f"Map photos only: keeping {len(train & set(poses))} of {len(poses)}", flush=True)
        poses = {n: T for n, T in poses.items() if n in train}
    pairs = make_pairs(poses)
    (out / "pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in pairs))
    print(f"{len(poses)} photos, {len(pairs)} pairs", flush=True)

    extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().cuda()
    matcher = LightGlue(features="superpoint").eval().cuda()

    start = time.time()
    feats, keypoints = {}, {}
    with torch.no_grad():
        for name in sorted(poses):
            image = cv2.cvtColor(cv2.imread(str(dataset / "images" / name)), cv2.COLOR_BGR2RGB)
            f = extractor.extract(torch.from_numpy(image).permute(2, 0, 1).float().cuda() / 255.0)
            mask_path = dataset / "sampling_masks" / name
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                k = f["keypoints"][0].round().long().cpu().numpy()
                keep = torch.from_numpy(mask[k[:, 1].clip(0, mask.shape[0] - 1), k[:, 0].clip(0, mask.shape[1] - 1)]).cuda()
                f = {key: (v[:, keep] if key in ("keypoints", "keypoint_scores", "descriptors") else v) for key, v in f.items()}
            feats[name] = f
            keypoints[name] = f["keypoints"][0].cpu().numpy().astype(np.float32)
        print(f"Features done in {time.time() - start:.0f} s", flush=True)

        matches = {}
        for i, (a, b) in enumerate(pairs):
            m = matcher({"image0": feats[a], "image1": feats[b]})["matches"][0].cpu().numpy().astype(np.uint32)
            matches[f"{a}|{b}"] = m
            if i % 5000 == 0:
                print(f"  matched {i}/{len(pairs)} pairs, {time.time() - start:.0f} s", flush=True)

    np.savez(out / "keypoints.npz", **keypoints)
    np.savez(out / "matches.npz", **matches)
    print(f"Median matches per pair: {np.median([len(m) for m in matches.values()]):.0f}")
    print("MATCHING COMPLETE")


if __name__ == "__main__":
    main()
