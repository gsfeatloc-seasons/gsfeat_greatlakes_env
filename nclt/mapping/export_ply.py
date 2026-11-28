"""Exports a trained splat to a standard 3DGS .ply file that splat viewers can open.

Usage: export_ply.py CHECKPOINT_DIR OUTPUT.ply

The scene is moved back to meters, centered on its middle, and turned so that up is +z.
NCLT's own frame points z down, which shows the scene upside down in most viewers.
"""
import sys

import numpy as np
from nerfbaselines import load_checkpoint
from scipy.spatial.transform import Rotation

C0 = 0.28209479177387814
# Rotates NCLT's north-east-down frame to x north, y west, z up.
FLIP = np.diag([1.0, -1.0, -1.0])


def main(checkpoint, output):
    with load_checkpoint(checkpoint, backend="python") as (model, _):
        splats = model.export_gaussian_splats()

    means = splats["means"].astype(np.float64)
    scales = splats["scales"].astype(np.float64)
    quats_wxyz = splats["quaternions"].astype(np.float64)
    opacities = splats["opacities"].astype(np.float64).reshape(-1)
    sh = splats["spherical_harmonics"].astype(np.float64)
    rgb_dc = sh[:, :, 0] if sh.ndim == 3 else sh

    # Undo the training normalization: x_world = A @ x + t, where A = s * R.
    transform = splats.get("transform")
    A, t = (np.eye(3), np.zeros(3)) if transform is None else (transform[:3, :3], transform[:3, 3])
    s = np.cbrt(np.linalg.det(A))
    R = FLIP @ (A / s)
    means = (FLIP @ (means @ A.T + t).T).T
    means -= np.median(means, axis=0)
    scales = scales * s

    rotations = Rotation.from_matrix(R) * Rotation.from_quat(quats_wxyz[:, [1, 2, 3, 0]])
    quats_xyzw = rotations.as_quat()
    quats_wxyz = quats_xyzw[:, [3, 0, 1, 2]]

    opacities = np.clip(opacities, 1e-6, 1 - 1e-6)
    columns = {
        "x": means[:, 0], "y": means[:, 1], "z": means[:, 2],
        "nx": np.zeros(len(means)), "ny": np.zeros(len(means)), "nz": np.zeros(len(means)),
        "f_dc_0": rgb_dc[:, 0], "f_dc_1": rgb_dc[:, 1], "f_dc_2": rgb_dc[:, 2],
        "opacity": np.log(opacities / (1 - opacities)),
        "scale_0": np.log(scales[:, 0]), "scale_1": np.log(scales[:, 1]), "scale_2": np.log(scales[:, 2]),
        "rot_0": quats_wxyz[:, 0], "rot_1": quats_wxyz[:, 1], "rot_2": quats_wxyz[:, 2], "rot_3": quats_wxyz[:, 3],
    }
    data = np.stack(list(columns.values()), axis=1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\n" f"element vertex {len(data)}\n"
    header += "".join(f"property float {name}\n" for name in columns) + "end_header\n"
    with open(output, "wb") as handle:
        handle.write(header.encode())
        handle.write(data.tobytes())

    extent = np.percentile(means, [2, 98], axis=0)
    print(f"Wrote {len(data)} Gaussians to {output}")
    print(f"Scene size (2nd to 98th percentile), meters: {np.round(extent[1] - extent[0], 1)}")
    print(f"Color range check, should be about 0 to 1: {np.round((rgb_dc * C0 + 0.5).min(), 2)} to {np.round((rgb_dc * C0 + 0.5).max(), 2)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
