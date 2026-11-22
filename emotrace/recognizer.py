"""Распознавание: кто на лице.

Используется SFace из OpenCV Zoo — модель с тем же подходом, что ArcFace
(обучение с угловым отступом, эмбеддинг 128-d, сравнение по косинусу).
Её плюс: работает через cv2 без сборки insightface на Windows.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .structures import Face


class FaceRecognizer:
    def __init__(self, model_path: str | Path):
        self.net = cv2.FaceRecognizerSF.create(str(model_path), "")

    def align(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Выровненное лицо 112x112. Без ключевых точек — просто кроп с ресайзом."""
        if face.landmarks is not None:
            x1, y1, x2, y2 = face.bbox
            row = np.concatenate([[x1, y1, x2 - x1, y2 - y1], face.landmarks.reshape(-1), [face.score]])
            return self.net.alignCrop(frame, row.astype(np.float32))
        x1, y1, x2, y2 = face.bbox.astype(int)
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        return cv2.resize(crop, (112, 112))

    def embed(self, frame: np.ndarray, face: Face) -> np.ndarray:
        feat = self.net.feature(self.align(frame, face)).reshape(-1)
        return feat / (np.linalg.norm(feat) + 1e-9)


class Gallery:
    """База известных людей: имя -> средний нормированный эмбеддинг. Фото не храним."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.names: list[str] = []
        self.vectors = np.zeros((0, 128), dtype=np.float32)
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.names = [str(n) for n in data["names"]]
            self.vectors = data["vectors"].astype(np.float32)

    def add(self, name: str, embeddings: list[np.ndarray]) -> None:
        vec = np.mean(embeddings, axis=0)
        vec /= np.linalg.norm(vec) + 1e-9
        if name in self.names:
            self.vectors[self.names.index(name)] = vec
        else:
            self.names.append(name)
            self.vectors = np.vstack([self.vectors, vec[None]])

    def remove(self, name: str) -> None:
        if name in self.names:
            i = self.names.index(name)
            self.names.pop(i)
            self.vectors = np.delete(self.vectors, i, axis=0)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, names=np.array(self.names), vectors=self.vectors)

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str, float]:
        if not self.names:
            return "Unknown", 0.0
        sims = self.vectors @ embedding
        i = int(np.argmax(sims))
        return (self.names[i], float(sims[i])) if sims[i] >= threshold else ("Unknown", float(sims[i]))
