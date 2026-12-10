# Fine-tune a COCO-pretrained YOLO26 on the RDD2022 subset made by prepare_rdd.py.

import argparse
from pathlib import Path

from ultralytics import YOLO

RUNS = Path(__file__).resolve().parent.parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/yolo26n.pt")
    ap.add_argument("--data", default="data/rdd_yolo/dataset.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="rdd_yolo26n")
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the train set for quick runs")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        # has to be absolute, a relative "runs" ends up in ~/runs/detect/runs/
        device=args.device, project=str(RUNS), name=args.name, exist_ok=True,
        fraction=args.fraction, workers=4, seed=42, patience=10, deterministic=False,
        # cracks have a direction (longitudinal vs transverse), so no vertical
        # flips or rotation. Left-right flip is fine.
        fliplr=0.5, flipud=0.0, degrees=0.0,
        plots=True,
    )


if __name__ == "__main__":
    main()
