# mAP on the held-out test split (never seen during training or model selection),
# plus the confidence threshold survey.py should use.
#
# The threshold is picked on the val split, where mean F1 over the four classes
# peaks, so the test numbers stay clean. Note that the precision/recall that
# Ultralytics reports for the test split are at the test set's own best-F1 point,
# so I also report P/R/F1 on test at the val-chosen threshold, which is the
# fairer number for how the survey will actually behave.

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from ultralytics import YOLO

RUNS = Path(__file__).resolve().parent.parent / "runs"


def at_conf(box, conf):
    i = int(np.argmin(np.abs(box.px - conf)))
    p, r, f1 = box.p_curve[:, i], box.r_curve[:, i], box.f1_curve[:, i]
    return float(p.mean()), float(r.mean()), float(f1.mean()), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/rdd_yolo26n/weights/best.pt")
    ap.add_argument("--data", default="data/rdd_yolo/dataset.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="notes/eval_test.json")
    ap.add_argument("--by-country", action="store_true", help="also mAP per RDD country on the test split")
    args = ap.parse_args()

    model = YOLO(args.weights)
    common = dict(data=args.data, imgsz=args.imgsz, device=args.device, batch=16, conf=0.001, iou=0.6,
                  plots=True, project=str(RUNS), exist_ok=True)

    v = model.val(split="val", name="val_eval", **common)
    mean_f1 = v.box.f1_curve.mean(0)
    best_conf = float(v.box.px[int(mean_f1.argmax())])
    print(f"val: mAP50 {v.box.map50:.4f}, best mean F1 {mean_f1.max():.4f} at conf {best_conf:.3f}")

    t = model.val(split="test", name="test_eval", **common)
    p, r, f1, pc, rc = at_conf(t.box, best_conf)

    names = model.names
    per_class = {}
    for i, c in enumerate(t.box.ap_class_index):
        _, _, ap50, ap5095 = t.box.class_result(i)
        per_class[names[int(c)]] = {
            "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap5095), 4),
            "precision_at_survey_conf": round(float(pc[i]), 4), "recall_at_survey_conf": round(float(rc[i]), 4),
        }

    summary = {
        "weights": args.weights,
        "split": "test",
        "imgsz": args.imgsz,
        "mAP50": round(float(t.box.map50), 4),
        "mAP50_95": round(float(t.box.map), 4),
        "survey_conf": round(best_conf, 3),
        "survey_conf_chosen_on": "val, max mean F1",
        "precision_at_survey_conf": round(p, 4),
        "recall_at_survey_conf": round(r, 4),
        "f1_at_survey_conf": round(f1, 4),
        "val_mAP50": round(float(v.box.map50), 4),
        "val_mAP50_95": round(float(v.box.map), 4),
        "per_class": per_class,
    }
    if args.by_country:
        summary["by_country"] = by_country(model, args, common)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def by_country(model, args, common):
    # test split cut up by the country prefix in the file names, via symlinks
    data_root = Path(args.data).resolve().parent
    test_imgs = sorted((data_root / "test" / "images").glob("*.jpg"))
    countries = sorted({p.stem.rsplit("_", 1)[0] for p in test_imgs})
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for country in countries:
            root = Path(tmp) / country
            (root / "images").mkdir(parents=True)
            (root / "labels").mkdir()
            for img in test_imgs:
                if img.stem.rsplit("_", 1)[0] != country:
                    continue
                (root / "images" / img.name).symlink_to(img)
                (root / "labels" / (img.stem + ".txt")).symlink_to(data_root / "test" / "labels" / (img.stem + ".txt"))
            yaml = root / "d.yaml"
            yaml.write_text(f"path: {root}\ntrain: images\nval: images\nnames:\n"
                            + "".join(f"  {i}: {n}\n" for i, n in model.names.items()))
            m = model.val(**{**common, "data": str(yaml), "plots": False, "name": "country_eval"})
            out[country] = {"images": len(list((root / "images").iterdir())),
                            "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4)}
            print(country, out[country])
    return out


if __name__ == "__main__":
    main()
