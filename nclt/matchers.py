"""Feature matchers for GSFeatLoc. Every matcher takes two RGB uint8 images (query, render) and returns
(query keypoints, render keypoints, matches) as OpenCV objects, the same format GSFeatLoc's own matcher returns.

  spsg              SuperPoint + SuperGlue, GSFeatLoc's default (vanilla)
  superpoint-lg     SuperPoint + LightGlue (final setup)

Matchers we tried and dropped (LoFTR, ALIKED + LightGlue, RoMa) are in old/nclt/matchers_tried.py; see old/README.md.
"""
import contextlib
import io

import cv2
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


def superpoint_lightglue(query, render):
    if "superpoint" not in _cache:
        from lightglue import LightGlue, SuperPoint
        _cache["superpoint"] = (
            SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().to(DEVICE),
            LightGlue(features="superpoint").eval().to(DEVICE),
        )
    extractor, matcher = _cache["superpoint"]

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


MATCHERS = {
    "spsg": spsg,
    "superpoint-lg": superpoint_lightglue,
}
