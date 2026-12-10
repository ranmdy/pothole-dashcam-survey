# mAP on the held-out test split (never seen during training or model selection).

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

RUNS = Path(__file__).resolve().parent.parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/rdd_yolo26n/weights/best.pt")
    ap.add_argument("--data", default="data/rdd_yolo/dataset.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="notes/eval_test.json")
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                  batch=16, conf=0.001, iou=0.6, plots=True, project=str(RUNS), name="test_eval", exist_ok=True)

    names = model.names
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class[names[int(c)]] = {"precision": round(p, 4), "recall": round(r, 4),
                                   "mAP50": round(ap50, 4), "mAP50_95": round(ap, 4)}
    summary = {
        "weights": args.weights,
        "split": "test",
        "imgsz": args.imgsz,
        "precision": round(m.box.mp, 4),
        "recall": round(m.box.mr, 4),
        "mAP50": round(m.box.map50, 4),
        "mAP50_95": round(m.box.map, 4),
        "per_class": per_class,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
