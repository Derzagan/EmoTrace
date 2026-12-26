"""Классификация эмоции по кропу лица (ONNX Runtime, CPU).

Модель описывается JSON-файлом рядом с .onnx (тот же путь, расширение .json):
    {"labels": [...], "input_size": 224, "mean": [...], "std": [...], "color": "rgb" | "gray"}
scripts/train_emotion.py создаёт такой файл сам. Для готовой HSEmotion
метаданные встроены ниже.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .structures import Face

# Единые русские подписи для любых моделей
LABELS_RU = {
    "anger": "злость", "contempt": "презрение", "disgust": "отвращение", "fear": "страх",
    "happiness": "радость", "neutral": "нейтрально", "sadness": "грусть", "surprise": "удивление",
}
# Синонимы из разных датасетов -> единое имя
_ALIASES = {"angry": "anger", "disgusted": "disgust", "fearful": "fear", "happy": "happiness",
            "sad": "sadness", "surprised": "surprise"}

HSEMOTION_META = {
    "labels": ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"],
    "input_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "color": "rgb",
}


def normalize_label(name: str) -> str:
    name = name.strip().lower()
    return _ALIASES.get(name, name)


class EmotionClassifier:
    def __init__(self, model_path: str | Path):
        model_path = Path(model_path)
        meta_path = model_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else HSEMOTION_META
        self.labels = [normalize_label(x) for x in meta["labels"]]
        self.size = int(meta["input_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.color = meta.get("color", "rgb")
        self.name = model_path.name
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def crop(self, frame: np.ndarray, face: Face, margin: float = 0.1) -> np.ndarray:
        x1, y1, x2, y2 = face.bbox
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        h, w = frame.shape[:2]
        x1, y1 = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
        x2, y2 = int(min(x2 + mx, w)), int(min(y2 + my, h))
        return frame[y1:y2, x1:x2]

    def predict(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Вероятности по self.labels."""
        img = self.crop(frame, face)
        if img.size == 0:
            return np.full(len(self.labels), 1 / len(self.labels), dtype=np.float32)
        img = cv2.resize(img, (self.size, self.size))
        if self.color == "gray":  # модель обучена на серых лицах (FER2013), 3 одинаковых канала
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        elif self.color == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        x = x.transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input_name: x})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()
