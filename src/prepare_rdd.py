# Unpacks the RDD2022 country zips, converts the Pascal VOC xml labels to YOLO
# txt and makes a train/val/test split.
#
# The official RDD2022 "test" folders have no labels (they were for the CRDDC
# leaderboard), so my held-out test set is carved out of the labelled train
# folders instead. Split is per image, stratified by country, fixed seed.

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

CLASSES = ["D00", "D10", "D20", "D40"]
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def unzip_country(zip_path, out_dir):
    country = zip_path.stem
    if (out_dir / country).exists():
        return out_dir / country
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    return out_dir / country


def read_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    boxes = []
    skipped = Counter()
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            skipped[name] += 1
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            skipped["degenerate_box"] += 1
            continue
        boxes.append((CLASSES.index(name), (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return boxes, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default="data/raw/rdd2022")
    ap.add_argument("--out", default="data/rdd_yolo")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    zips = sorted(Path(args.zips).glob("*.zip"))
    extract_dir = Path(args.zips) / "extracted"
    out = Path(args.out)
    rng = random.Random(args.seed)

    all_skipped = Counter()
    box_counts = {s: Counter() for s in ("train", "val", "test")}
    img_counts = {s: Counter() for s in ("train", "val", "test")}

    for zp in zips:
        country_dir = unzip_country(zp, extract_dir)
        xmls = sorted((country_dir / "train" / "annotations" / "xmls").glob("*.xml"))
        rng.shuffle(xmls)
        n_test = int(len(xmls) * args.test)
        n_val = int(len(xmls) * args.val)
        splits = {"test": xmls[:n_test], "val": xmls[n_test:n_test + n_val], "train": xmls[n_test + n_val:]}

        for split, files in splits.items():
            (out / split / "images").mkdir(parents=True, exist_ok=True)
            (out / split / "labels").mkdir(parents=True, exist_ok=True)
            for xp in files:
                img = country_dir / "train" / "images" / (xp.stem + ".jpg")
                if not img.exists():
                    all_skipped["missing_image"] += 1
                    continue
                boxes, skipped = read_voc(xp)
                all_skipped.update(skipped)
                dst = out / split / "images" / img.name
                if not dst.exists():
                    # hard links so I don't double the disk use
                    try:
                        dst.hardlink_to(img)
                    except OSError:
                        shutil.copy2(img, dst)
                with open(out / split / "labels" / (xp.stem + ".txt"), "w") as f:
                    for c, x, y, bw, bh in boxes:
                        f.write(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
                img_counts[split][country_dir.name] += 1
                for b in boxes:
                    box_counts[split][NAMES[b[0]]] += 1

    yaml = out / "dataset.yaml"
    yaml.write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    )

    for split in ("train", "val", "test"):
        print(split, sum(img_counts[split].values()), "images", dict(img_counts[split]))
        print("   boxes", dict(box_counts[split]))
    print("dropped labels:", dict(all_skipped))
    print("wrote", yaml)


if __name__ == "__main__":
    main()
