"""Convert BDD100K detection labels (JSON) to YOLO format.

Writes one ``<image>.txt`` per image with lines ``class x_center y_center width height``
(normalised to [0, 1]), using the class order of this project:

    0 bicycle   1 bus   2 car   3 motorcycle   4 pedestrian
    5 rider     6 traffic light   7 traffic sign   8 train   9 truck

This alphabetical order is NOT the order of the official BDD100K categories; the
notebooks and the trained models rely on it, so keep it unchanged.

Both BDD100K label formats are supported:
- ``bdd100k_labels_images_{train,val}.json`` (2018: "person", "bike", "motor", ...)
- ``det_20/det_{train,val}.json`` (2020: "pedestrian", "bicycle", "motorcycle", ...)

Other categories ("lane", "drivable area", "other vehicle", "trailer", ...) are skipped.

Example (labels written next to the images, as the notebooks expect):

    python scripts/bdd100k_to_yolo.py \
        --labels bdd100k/labels/det_20/det_train.json \
        --images bdd100k/images/100k/train \
        --out    BDD100K/train --copy-images

With ``--copy-images`` only images found in ``--images`` are converted and copied to
``--out``. ``--limit N`` keeps the first N images, to build a smaller subset
(this project used about 20 000 training and 2 000 validation images).
"""
import argparse
import json
import shutil
from pathlib import Path

CLASS_NAMES = [
    'bicycle', 'bus', 'car', 'motorcycle', 'pedestrian',
    'rider', 'traffic light', 'traffic sign', 'train', 'truck',
]

# BDD100K category name (both label formats) -> project class name
CATEGORY_MAP = {
    'bike': 'bicycle', 'bicycle': 'bicycle',
    'bus': 'bus',
    'car': 'car',
    'motor': 'motorcycle', 'motorcycle': 'motorcycle',
    'person': 'pedestrian', 'pedestrian': 'pedestrian',
    'rider': 'rider',
    'traffic light': 'traffic light',
    'traffic sign': 'traffic sign',
    'train': 'train',
    'truck': 'truck',
}
CLASS_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

IMG_W, IMG_H = 1280, 720  # all BDD100K images have this size


def to_yolo(box, w=IMG_W, h=IMG_H):
    """box2d {x1, y1, x2, y2} in pixels -> normalised (xc, yc, bw, bh), or None."""
    x1, x2 = sorted((max(0.0, box['x1']), min(float(w), box['x2'])))
    y1, y2 = sorted((max(0.0, box['y1']), min(float(h), box['y2'])))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1 or bh <= 1:
        return None
    return (x1 + bw / 2) / w, (y1 + bh / 2) / h, bw / w, bh / h


def convert(labels_json, out_dir, images_dir=None, copy_images=False, limit=None):
    frames = json.loads(Path(labels_json).read_text())
    if isinstance(frames, dict):  # some exports wrap the list in {"frames": [...]}
        frames = frames.get('frames', [])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = [0] * len(CLASS_NAMES)
    n_images = n_missing = 0
    for frame in frames:
        if limit is not None and n_images >= limit:
            break
        name = frame['name']
        if images_dir is not None:
            src = Path(images_dir) / name
            if not src.exists():
                n_missing += 1
                continue
            if copy_images:
                shutil.copy2(src, out_dir / name)

        lines = []
        for obj in frame.get('labels') or []:
            cls = CATEGORY_MAP.get(obj.get('category'))
            if cls is None or 'box2d' not in obj:
                continue
            box = to_yolo(obj['box2d'])
            if box is None:
                continue
            cid = CLASS_ID[cls]
            counts[cid] += 1
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in box))

        # an empty .txt marks a background image (no objects)
        (out_dir / Path(name).with_suffix('.txt').name).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_images += 1

    print(f"Images converted: {n_images}" + (f" (skipped, image not found: {n_missing})" if n_missing else ""))
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i} {name:<14} {counts[i]:>8}")
    return counts


def write_yaml(path, dataset_root):
    lines = [f"path: {dataset_root}", "train: train", "val: val", f"nc: {len(CLASS_NAMES)}", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--labels', required=True, help='BDD100K detection label JSON')
    ap.add_argument('--out', required=True, help='output folder for the .txt labels')
    ap.add_argument('--images', help='folder with the BDD100K images of the same split')
    ap.add_argument('--copy-images', action='store_true', help='copy the images next to the labels')
    ap.add_argument('--limit', type=int, help='convert only the first N images')
    ap.add_argument('--yaml', help='also write a data.yaml with this dataset root (parent of train/ and val/)')
    args = ap.parse_args()
    if args.copy_images and not args.images:
        ap.error('--copy-images needs --images')

    convert(args.labels, args.out, args.images, args.copy_images, args.limit)
    if args.yaml:
        write_yaml(Path(args.yaml) / 'data.yaml', args.yaml)


if __name__ == '__main__':
    main()
