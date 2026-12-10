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
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
