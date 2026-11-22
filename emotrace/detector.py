"""Детекция лиц.

Два бэкенда с одинаковым интерфейсом:
- YuNetDetector — готовая лёгкая модель из OpenCV Zoo (бейзлайн, сразу работает на CPU);
- YoloDetector  — наша YOLO26n, дообученная на WIDER FACE (scripts/train_face_detector.py).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .structures import Face


class YuNetDetector:
    def __init__(self, model_path: str | Path, score_threshold: float = 0.6, nms_threshold: float = 0.3):
        self.net = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, nms_threshold, 5000)
        self._size: tuple[int, int] | None = None

    def __call__(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self.net.setInputSize((w, h))
            self._size = (w, h)
        _, raw = self.net.detect(frame)
        faces: list[Face] = []
        if raw is None:
            return faces
        for row in raw:
            x, y, bw, bh = row[:4]
            faces.append(Face(
                bbox=np.array([x, y, x + bw, y + bh], dtype=np.float32),
                score=float(row[14]),
                landmarks=row[4:14].reshape(5, 2).astype(np.float32),
            ))
        return faces


class YoloDetector:
    def __init__(self, model_path: str | Path, score_threshold: float = 0.5):
        from ultralytics import YOLO  # импорт здесь: ultralytics нужен только этому бэкенду

        self.model = YOLO(str(model_path))
        self.conf = score_threshold

    def __call__(self, frame: np.ndarray) -> list[Face]:
        res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        faces: list[Face] = []
        kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
        for i, (box, score) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())):
            lm = kpts[i] if kpts is not None and kpts.shape[1] == 5 else None
            faces.append(Face(bbox=box.astype(np.float32), score=float(score), landmarks=lm))
        return faces


def build_detector(cfg: dict, resolve) -> YuNetDetector | YoloDetector:
    backend = cfg["backend"]
    if backend == "yunet":
        return YuNetDetector(resolve(cfg["yunet_model"]), cfg["score_threshold"])
    if backend == "yolo":
        return YoloDetector(resolve(cfg["yolo_model"]), cfg["score_threshold"])
    raise ValueError(f"Неизвестный detector.backend: {backend}")
