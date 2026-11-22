"""Общие структуры данных."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Face:
    """Одно найденное лицо на кадре."""

    bbox: np.ndarray                      # [x1, y1, x2, y2] в пикселях
    score: float
    landmarks: np.ndarray | None = None   # 5 точек (глаза, нос, углы рта), shape (5, 2)

    @property
    def size(self) -> float:
        return float(min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))


@dataclass
class Track:
    """Лицо, которое ведётся через несколько кадров."""

    track_id: int
    face: Face
    hits: int = 1
    missed: int = 0
    first_frame: int = 0
    last_frame: int = 0
    # распознавание: копим эмбеддинги и сравниваем их среднее с базой
    embeddings: list[np.ndarray] = field(default_factory=list)
    identity: str = "Unknown"
    identity_score: float = 0.0
    # эмоции: сглаженные (EMA) вероятности по треку
    emotion_probs: np.ndarray | None = None
