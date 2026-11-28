"""T3b step 1: how close are VGGT's camera poses to NCLT's, on a short piece of one stretch?

Runs VGGT (no bundle adjustment) on training photos, aligns its cameras to NCLT's with one
similarity transform (VGGT has no metric scale), and reports how far apart the two are.
For reference, the splats' learned pose corrections suggest NCLT's camera poses are off by ~0.15 m.

Two picks of ~50 photos:
  multi    10 time steps x all 5 cameras, every 2nd frame (the cameras don't overlap; time links them)
  single   50 consecutive frames from one camera

Usage: python nclt/vggt_test.py --dataset data/nclt/stretch_A/dataset/2012-08-04 --output results/vggt_test/stretch_A
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

WEIGHTS_REPO = "facebook/VGGT-1B"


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


def umeyama(src, dst):
    """Similarity (s, R, t) minimising |dst - (s R src + t)|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def align(gt_c2w, vg_c2w):
    """Similarity from VGGT's frame to NCLT's. Rotation from the camera directions, since a straight
    drive leaves positions alone unable to fix the roll about the road. Then scale and shift from positions."""
    M = sum(g[:3, :3] @ v[:3, :3].T for g, v in zip(gt_c2w, vg_c2w))
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    src = (R @ vg_c2w[:, :3, 3].T).T
    dst = gt_c2w[:, :3, 3]
    xs, xd = src - src.mean(0), dst - dst.mean(0)
    s = (xs * xd).sum() / (xs * xs).sum()
    return s, R, dst.mean(0) - s * src.mean(0)


def run_vggt(model, paths, dtype, mode):
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    # "pad" keeps the whole portrait photo but shrinks it to 345 px wide. "crop" keeps 518 px wide
    # and cuts off the top and bottom (mostly sky and road).
    images = load_and_preprocess_images([str(p) for p in paths], mode=mode).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        preds = model(images)
    extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    w2c = np.tile(np.eye(4), (len(paths), 1, 1))
    w2c[:, :3, :4] = extri[0].float().cpu().numpy()
    return w2c, intri[0].float().cpu().numpy(), images.shape[-1], torch.cuda.max_memory_allocated() / 2**30


def compare(gt_w2c, vggt_w2c):
    gt_c2w = np.linalg.inv(gt_w2c)
    vg_c2w = np.linalg.inv(vggt_w2c)
    s, R, t = align(gt_c2w, vg_c2w)
    centers = (s * (R @ vg_c2w[:, :3, 3].T)).T + t
    pos_err = np.linalg.norm(centers - gt_c2w[:, :3, 3], axis=1)
    rot_err = []
    for g, v in zip(gt_c2w, vg_c2w):
        d = g[:3, :3].T @ (R @ v[:3, :3])
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))
    span = np.linalg.norm(gt_c2w[:, :3, 3].max(0) - gt_c2w[:, :3, 3].min(0))
    return {
        "photos": len(gt_w2c),
        "span_m": float(span),
        "position_error_m": {"median": float(np.median(pos_err)), "p90": float(np.percentile(pos_err, 90)), "max": float(pos_err.max())},
        "rotation_error_deg": {"median": float(np.median(rot_err)), "p90": float(np.percentile(rot_err, 90)), "max": float(np.max(rot_err))},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--single_camera", type=int, default=1)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    from vggt.models.vggt import VGGT

    dataset = Path(args.dataset)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    poses = read_images_bin(dataset / "sparse" / "0" / "images.bin")
    train = set((dataset / "train_list.txt").read_text().split())
    names = sorted(n for n in poses if n in train)
    times = sorted({n.split("_")[0] for n in names})
    middle = len(times) // 2

    picks = {}
    steps = args.count // 5
    multi_times = times[middle - steps : middle + steps : 2]
    picks["multi"] = [n for t in multi_times for n in names if n.startswith(t + "_")]
    cam = f"_cam{args.single_camera}.png"
    single = [n for n in names if n.endswith(cam)]
    m = len(single) // 2
    picks["single"] = single[m - args.count // 2 : m + args.count // 2]

    major = torch.cuda.get_device_capability()[0]
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"GPU {torch.cuda.get_device_name()} | dtype {dtype}", flush=True)
    model = VGGT()
    model.load_state_dict(torch.load(hf_hub_download(WEIGHTS_REPO, "model.pt"), map_location="cpu"))
    model = model.to("cuda").eval()

    report = {}
    for mode in ("pad", "crop"):
        for label, chosen in picks.items():
            w2c, intri, size, mem = run_vggt(model, [dataset / "images" / n for n in chosen], dtype, mode)
            r = compare(np.stack([poses[n] for n in chosen]), w2c)
            # NCLT focal is 400 px on 780 x 1170 photos. VGGT works on 518 px: the long side when padding, the width when cropping.
            r["focal_px_vggt"] = float(np.median(intri[:, 0, 0]))
            r["focal_px_expected"] = 400.0 * 518 / (1170 if mode == "pad" else 780)
            r["gpu_memory_gb"] = mem
            report[f"{label}_{mode}"] = r
            print(f"{label}_{mode}", json.dumps(r), flush=True)
            np.savez(out / f"{label}_{mode}.npz", names=np.array(chosen), vggt_w2c=w2c, intrinsics=intri)

    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("VGGT TEST COMPLETE")


if __name__ == "__main__":
    main()
