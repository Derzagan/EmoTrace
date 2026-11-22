"""Дообучение YOLO26n на WIDER FACE (запускать на GPU).

    python scripts/train_face_detector.py --data /content/widerface_yolo/widerface.yaml --epochs 50
    python scripts/train_face_detector.py --resume runs/face/yolo26n-face/weights/last.pt

Лучшие веса копируются в --export (по умолчанию weights/yolo26n-face.pt);
чтобы EmoTrace их использовал, в configs/default.yaml поставьте detector.backend: yolo
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="widerface.yaml из prepare_widerface.py")
    ap.add_argument("--model", default="yolo26n.pt", help="стартовые веса (COCO)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = подобрать по памяти GPU")
    ap.add_argument("--project", default="runs/face")
    ap.add_argument("--name", default="yolo26n-face")
    ap.add_argument("--resume", help="путь к last.pt, чтобы продолжить после обрыва сессии")
    ap.add_argument("--export", default="weights/yolo26n-face.pt")
    args = ap.parse_args()

    if args.resume:
        results = YOLO(args.resume).train(resume=True)
    else:
        model = YOLO(args.model)
        results = model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            project=args.project, name=args.name, exist_ok=True,
            patience=15, cos_lr=True, close_mosaic=10,
            fliplr=0.5, degrees=0.0, mosaic=1.0,
        )

    best = Path(results.save_dir) / "weights" / "best.pt"
    metrics = YOLO(best).val(data=args.data, imgsz=args.imgsz, verbose=False) if args.data else None
    if metrics is not None:
        print(f"val mAP50 = {metrics.box.map50:.3f}   mAP50-95 = {metrics.box.map:.3f}")
    Path(args.export).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.export)
    print("веса:", args.export)


if __name__ == "__main__":
    main()
