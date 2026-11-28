"""S3 scene content: what share of each query photo is buildings, vegetation, sky, road, ...

Runs a pretrained semantic segmentation model (SegFormer-B2 trained on Cityscapes street scenes) on every
query photo of a stretch, all sessions, and records the fraction of each class. Pixels on the robot itself
(nclt/robot_masks.json) are left out, so fractions are of the usable image.

Usage: python nclt/analysis/segment_queries.py --stretches A B C
Writes results/segmentation/stretch_<S>.json:
    {session: {photo name: {"building": f, "vegetation": f, ..., "raw": {cityscapes class: f}}}}
and 3 example overlays per session in results/segmentation/examples/ for checking by eye.
With --masks_only it instead writes results/segmentation/masks/stretch_<S>_<session>.npz: for each photo, a bit mask
of the pixels that change with the seasons (vegetation + terrain), used by localize.py --season_mask (PLAN.md W5).
Needs `transformers` (the Slurm job installs it into node-local /tmp, so it adds no files to the shared storage).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
SESSIONS = ["2012-08-04", "2012-11-04", "2012-02-12"]
# Cityscapes classes grouped into the factors we study.
GROUPS = {
    "building": ["building", "wall"],
    "vegetation": ["vegetation"],
    "terrain": ["terrain"],
    "sky": ["sky"],
    "road": ["road", "sidewalk"],
    "vehicle": ["car", "truck", "bus", "train", "motorcycle", "bicycle"],
    "person": ["person", "rider"],
    "thin": ["fence", "pole", "traffic light", "traffic sign"],
}
EXAMPLES_PER_SESSION = 3
# One colour per Cityscapes class id, for the example overlays.
PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153],
    [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]], np.uint8)


def robot_masks(width, height):
    polygons = json.loads(Path("nclt/robot_masks.json").read_text())
    masks = {}
    for camera, shapes in polygons.items():
        mask = np.ones((height, width), np.uint8)
        for shape in shapes:
            cv2.fillPoly(mask, [np.round(np.array(shape) * [width, height]).astype(np.int32)], 0)
        masks[int(camera)] = mask.astype(bool)
    return masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stretches", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--output", default="results/segmentation")
    parser.add_argument("--masks_only", action="store_true", help="only write the season masks (see top of file)")
    args = parser.parse_args()

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Full size: the default 512 x 512 resize squashes our tall 780 x 1170 photos.
    processor = SegformerImageProcessor.from_pretrained(MODEL, do_resize=False)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval().to(device)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    group_ids = {g: [labels.index(c) for c in classes] for g, classes in GROUPS.items()}
    unstable_ids = np.array(group_ids["vegetation"] + group_ids["terrain"])
    (Path(args.output) / "masks").mkdir(parents=True, exist_ok=True)
    out = Path(args.output)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    print(f"Model {MODEL} on {device}", flush=True)

    for stretch in args.stretches:
        root = Path(f"data/nclt/stretch_{stretch}/queries")
        result = {}
        for session in SESSIONS:
            meta = json.loads((root / session / "poses.json").read_text())
            width, height = meta["width"], meta["height"]
            masks = robot_masks(width, height)
            names = sorted(meta["poses"])
            examples = {names[int(len(names) * (i + 0.5) / EXAMPLES_PER_SESSION)] for i in range(EXAMPLES_PER_SESSION)}
            result[session] = {}
            packed = {}
            start = time.time()
            for name in names:
                image = cv2.cvtColor(cv2.imread(str(root / session / "images" / name)), cv2.COLOR_BGR2RGB)
                with torch.no_grad():
                    inputs = processor(images=image, return_tensors="pt").to(device)
                    logits = model(**inputs).logits
                    logits = torch.nn.functional.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
                    seg = logits.argmax(1)[0].cpu().numpy()
                if args.masks_only:
                    packed[name] = np.packbits(np.isin(seg, unstable_ids))
                    continue
                camera = int(name.rsplit("cam", 1)[1].split(".")[0])
                usable = masks.get(camera, np.ones_like(seg, bool))
                counts = np.bincount(seg[usable], minlength=len(labels)) / usable.sum()
                entry = {g: float(counts[ids].sum()) for g, ids in group_ids.items()}
                entry["raw"] = {labels[i]: round(float(counts[i]), 5) for i in range(len(labels)) if counts[i] > 0}
                result[session][name] = entry
                if name in examples:
                    overlay = (0.5 * image + 0.5 * PALETTE[seg]).astype(np.uint8)
                    overlay[~usable] = 0
                    canvas = np.hstack([image, overlay])[..., ::-1]
                    cv2.imwrite(str(out / "examples" / f"{stretch}_{session}_{name[:-4]}.jpg"),
                                cv2.resize(canvas, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            if args.masks_only:
                np.savez_compressed(out / "masks" / f"stretch_{stretch}_{session}.npz", height=height, width=width,
                                    names=np.array(list(packed)), bits=np.stack(list(packed.values())))
                print(f"stretch {stretch} {session}: {len(names)} masks, {time.time() - start:.0f} s", flush=True)
                continue
            mean = {g: float(np.mean([e[g] for e in result[session].values()])) for g in GROUPS}
            print(f"stretch {stretch} {session}: {len(names)} photos, {time.time() - start:.0f} s, mean fractions "
                  + " ".join(f"{g} {v:.2f}" for g, v in mean.items()), flush=True)
        if not args.masks_only:
            (out / f"stretch_{stretch}.json").write_text(json.dumps(result))
    print("SEGMENTATION COMPLETE")


if __name__ == "__main__":
    main()
