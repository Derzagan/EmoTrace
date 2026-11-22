"""Простой IoU-трекер.

Лица двигаются медленно и почти не перекрываются, поэтому жадного сопоставления
по IoU (с запасным вариантом по расстоянию между центрами) достаточно,
и тяжёлый ByteTrack не нужен.
"""
from __future__ import annotations

import numpy as np

from .structures import Face, Track


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU между наборами рамок a (N,4) и b (M,4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15, min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self.finished: list[Track] = []   # треки, которые закончились, — для отчёта
        self._next_id = 1

    def update(self, faces: list[Face], frame_idx: int) -> list[Track]:
        """Обновляет треки по детекциям кадра и возвращает активные подтверждённые треки."""
        unmatched_faces = set(range(len(faces)))
        unmatched_tracks = set(range(len(self.tracks)))

        if self.tracks and faces:
            ious = iou_matrix(np.stack([t.face.bbox for t in self.tracks]), np.stack([f.bbox for f in faces]))
            # жадно: сначала самые уверенные пары
            for ti, fi in zip(*np.unravel_index(np.argsort(-ious, axis=None), ious.shape)):
                if ious[ti, fi] < self.iou_threshold:
                    break
                if ti in unmatched_tracks and fi in unmatched_faces:
                    self._assign(self.tracks[ti], faces[fi], frame_idx)
                    unmatched_tracks.discard(ti)
                    unmatched_faces.discard(fi)

        for ti in unmatched_tracks:
            self.tracks[ti].missed += 1

        for fi in unmatched_faces:
            self.tracks.append(Track(self._next_id, faces[fi], first_frame=frame_idx, last_frame=frame_idx))
            self._next_id += 1

        alive = []
        for t in self.tracks:
            if t.missed > self.max_missed:
                if t.hits >= self.min_hits:
                    self.finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]

    def all_tracks(self) -> list[Track]:
        """Все треки за видео (закончившиеся + ещё активные), без коротких ложных."""
        return self.finished + [t for t in self.tracks if t.hits >= self.min_hits]

    @staticmethod
    def _assign(track: Track, face: Face, frame_idx: int) -> None:
        track.face = face
        track.hits += 1
        track.missed = 0
        track.last_frame = frame_idx
