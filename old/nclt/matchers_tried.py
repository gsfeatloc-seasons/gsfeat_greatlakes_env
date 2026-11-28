"""Feature matchers to compare in GSFeatLoc. Every matcher takes two RGB uint8 images
(query, render) and returns (query keypoints, render keypoints, matches) as OpenCV objects,
the same format GSFeatLoc's own SuperPoint + SuperGlue matcher returns.

  spsg              SuperPoint + SuperGlue, GSFeatLoc's default (the baseline)
  loftr             LoFTR, outdoor weights (dense, detector-free), from kornia, at full size
  loftr-640         LoFTR on images shrunk to 640 px on the long side, close to its training size
  superpoint-lg     SuperPoint + LightGlue
  aliked-lg         ALIKED + LightGlue
  roma              RoMa (dense, DINOv2 features), outdoor weights, library defaults, 5000 sampled matches.
                    Needs the romatch package (the Slurm job pip-installs it into node-local /tmp).
"""
import contextlib
import io

import cv2
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_KEYPOINTS = 2048
_cache = {}


def _to_cv(kpts0, kpts1):
    kp0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts0]
    kp1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts1]
    return kp0, kp1, [cv2.DMatch(i, i, 0) for i in range(len(kp0))]


def spsg(query, render):
    from gsfeatloc.feature_matcher import do_feature_matching_SPSG
    with contextlib.redirect_stdout(io.StringIO()):  # it prints a line per call
        return do_feature_matching_SPSG(query, render, do_visualize=False)


def loftr(query, render, long_side=None):
    if long_side:
        scale = long_side / max(query.shape[:2])
        size = (round(query.shape[1] * scale), round(query.shape[0] * scale))
        small = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in (query, render)]
        k0, k1, m = loftr(*small)
        # Back to full-size pixel coordinates.
        k0 = [cv2.KeyPoint(k.pt[0] / scale, k.pt[1] / scale, 1) for k in k0]
        k1 = [cv2.KeyPoint(k.pt[0] / scale, k.pt[1] / scale, 1) for k in k1]
        return k0, k1, m
    if "loftr" not in _cache:
        from kornia.feature import LoFTR
        _cache["loftr"] = LoFTR(pretrained="outdoor").to(DEVICE).eval()
    # LoFTR needs sides divisible by 8. Cropping the bottom/right edge keeps pixel coordinates unchanged.
    h, w = (query.shape[0] // 8) * 8, (query.shape[1] // 8) * 8

    def gray(image):
        g = cv2.cvtColor(image[:h, :w], cv2.COLOR_RGB2GRAY)
        return torch.from_numpy(g)[None, None].float().to(DEVICE) / 255.0

    with torch.no_grad():
        out = _cache["loftr"]({"image0": gray(query), "image1": gray(render)})
    return _to_cv(out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy())


def _lightglue(features):
    if features not in _cache:
        from lightglue import ALIKED, LightGlue, SuperPoint
        extractor = {"superpoint": SuperPoint, "aliked": ALIKED}[features]
        _cache[features] = (
            extractor(max_num_keypoints=MAX_KEYPOINTS).eval().to(DEVICE),
            LightGlue(features=features).eval().to(DEVICE),
        )
    extractor, matcher = _cache[features]

    def match(query, render):
        def tensor(image):
            return torch.from_numpy(image).permute(2, 0, 1).float().to(DEVICE) / 255.0

        with torch.no_grad():
            f0 = extractor.extract(tensor(query))
            f1 = extractor.extract(tensor(render))
            out = matcher({"image0": f0, "image1": f1})
        pairs = out["matches"][0].cpu().numpy()
        k0 = f0["keypoints"][0].cpu().numpy()[pairs[:, 0]]
        k1 = f1["keypoints"][0].cpu().numpy()[pairs[:, 1]]
        return _to_cv(k0, k1)

    return match


ROMA_MATCHES = 5000


def roma(query, render):
    if "roma" not in _cache:
        from romatch import roma_outdoor
        torch.manual_seed(0)  # RoMa samples its matches at random
        # use_custom_corr=False: the fused CUDA kernel is an optional extra package; the result is the same.
        _cache["roma"] = roma_outdoor(device=DEVICE, use_custom_corr=False)
    from PIL import Image
    model = _cache["roma"]
    h, w = query.shape[:2]
    with torch.no_grad():
        warp, certainty = model.match(Image.fromarray(query), Image.fromarray(render), device=DEVICE)
        matches, _ = model.sample(warp, certainty, num=ROMA_MATCHES)
        k0, k1 = model.to_pixel_coordinates(matches, h, w, h, w)
    # Pixel coordinates can land exactly on the far edge; keep them inside the image.
    clip = lambda k: np.clip(k.cpu().numpy(), 0, [w - 1, h - 1])
    return _to_cv(clip(k0), clip(k1))


MATCHERS = {
    "spsg": spsg,
    "loftr": loftr,
    "loftr-640": lambda query, render: loftr(query, render, long_side=640),
    "superpoint-lg": _lightglue("superpoint"),
    "aliked-lg": _lightglue("aliked"),
    "roma": roma,
}
