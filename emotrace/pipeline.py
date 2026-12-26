"""Главный конвейер EmoTrace: кадр -> лица -> треки -> кто + эмоция -> лог событий."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import load_config, resolve
from .detector import build_detector
from .emotion import EmotionClassifier
from .recognizer import FaceRecognizer, Gallery
from .report import VideoReport
from .structures import Track
from .tracker import IoUTracker

# Цвета рамок (BGR) по эмоциям
EMOTION_COLORS = {
    "happiness": (80, 200, 80), "neutral": (200, 200, 200), "sadness": (200, 120, 40),
    "anger": (40, 40, 220), "surprise": (0, 200, 240), "fear": (160, 60, 160),
    "disgust": (40, 140, 100), "contempt": (120, 120, 60),
}


class EmoTrace:
    def __init__(self, config: dict | str | Path | None = None):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        c = self.cfg
        self.detector = build_detector(c["detector"], resolve)
        self.recognizer = FaceRecognizer(resolve(c["recognizer"]["model"]))
        self.gallery = Gallery(resolve(c["recognizer"]["gallery"]))
        emotion_model = resolve(c["emotion"]["model"])
        fallback = c["emotion"].get("fallback_model")
        if not emotion_model.exists() and fallback:
            print(f"[EmoTrace] нет {emotion_model.name}, используется {Path(fallback).name}")
            emotion_model = resolve(fallback)
        self.emotion = EmotionClassifier(emotion_model)
        self.reset()

    # ---------- состояние для нового видео ----------
    def reset(self) -> None:
        t = self.cfg["tracker"]
        self.tracker = IoUTracker(t["iou_threshold"], t["max_missed"], t["min_hits"])
        self.records: list[dict] = []
        self._identity_votes: dict[int, Counter] = {}

    # ---------- база лиц ----------
    def embed_image(self, image: np.ndarray) -> np.ndarray | None:
        """Эмбеддинг самого крупного лица на фото (для регистрации)."""
        faces = self.detector(image)
        if not faces:
            return None
        face = max(faces, key=lambda f: f.size)
        return self.recognizer.embed(image, face)

    def register(self, name: str, images: list[np.ndarray]) -> int:
        """Добавляет человека в базу. Возвращает, на скольких фото нашлось лицо."""
        embs = [e for e in (self.embed_image(img) for img in images) if e is not None]
        if embs:
            self.gallery.add(name, embs)
            self.gallery.save()
        return len(embs)

    # ---------- обработка кадра ----------
    def process_frame(self, frame: np.ndarray, frame_idx: int, t_sec: float) -> list[Track]:
        min_size = self.cfg["detector"]["min_face_size"]
        faces = [f for f in self.detector(frame) if f.size >= min_size]
        tracks = self.tracker.update(faces, frame_idx)
        rc, ec = self.cfg["recognizer"], self.cfg["emotion"]

        for tr in tracks:
            age = frame_idx - tr.first_frame
            if age % rc["every_n_frames"] == 0 or not tr.embeddings:
                self._update_identity(frame, tr, rc["threshold"])
            if age % ec["every_n_frames"] == 0 or tr.emotion_probs is None:
                probs = self.emotion.predict(frame, tr.face)
                a = ec["ema_alpha"]
                tr.emotion_probs = probs if tr.emotion_probs is None else a * probs + (1 - a) * tr.emotion_probs

            self.records.append({
                "frame": frame_idx,
                "time": round(t_sec, 3),
                "track_id": tr.track_id,
                "identity": tr.identity,
                "emotion": self.emotion.labels[int(np.argmax(tr.emotion_probs))],
                **{f"p_{lab}": float(p) for lab, p in zip(self.emotion.labels, tr.emotion_probs)},
                "x1": float(tr.face.bbox[0]), "y1": float(tr.face.bbox[1]),
                "x2": float(tr.face.bbox[2]), "y2": float(tr.face.bbox[3]),
            })
        return tracks

    def _update_identity(self, frame: np.ndarray, tr: Track, threshold: float) -> None:
        emb = self.recognizer.embed(frame, tr.face)
        tr.embeddings = (tr.embeddings + [emb])[-10:]          # скользящее окно
        mean = np.mean(tr.embeddings, axis=0)
        mean /= np.linalg.norm(mean) + 1e-9
        name, score = self.gallery.match(mean, threshold)
        votes = self._identity_votes.setdefault(tr.track_id, Counter())
        votes[name] += 1
        tr.identity, tr.identity_score = votes.most_common(1)[0][0], score

    # ---------- отрисовка ----------
    def annotate(self, frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
        out = frame.copy()
        for tr in tracks:
            x1, y1, x2, y2 = tr.face.bbox.astype(int)
            i = int(np.argmax(tr.emotion_probs))
            emo = self.emotion.labels[i]
            color = EMOTION_COLORS.get(emo, (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"#{tr.track_id} {tr.identity} | {emo} {tr.emotion_probs[i]:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        return out

    # ---------- видео целиком ----------
    def analyze_video(
        self,
        source: str | Path | int,
        out_video: str | Path | None = None,
        progress: Callable[[float], None] | None = None,
        max_seconds: float | None = None,
    ) -> VideoReport:
        self.reset()
        vc = self.cfg["video"]
        cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        step = max(1, int(vc["process_every_n_frames"]))
        writer = None
        out_path = None
        frame_idx = 0
        last_tracks: list[Track] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = frame_idx / fps
            if max_seconds is not None and t_sec > max_seconds:
                break
            frame = _resize(frame, vc["max_width"])
            if frame_idx % step == 0:
                last_tracks = self.process_frame(frame, frame_idx, t_sec)
            if out_video is not None:
                if writer is None:
                    writer, out_path = open_writer(out_video, fps, frame.shape[1], frame.shape[0])
                writer.write(self.annotate(frame, last_tracks))
            frame_idx += 1
            if progress and total and frame_idx % 10 == 0:
                progress(min(frame_idx / total, 1.0))

        cap.release()
        if writer is not None:
            writer.release()
            out_path = finalize_video(out_path)
        if progress:
            progress(1.0)
        final_ids = {tid: v.most_common(1)[0][0] for tid, v in self._identity_votes.items()}
        return VideoReport(self.records, self.emotion.labels, fps=fps, final_identities=final_ids,
                           annotated_video=out_path)


def _resize(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))


def open_writer(path: str | Path, fps: float, w: int, h: int) -> tuple[cv2.VideoWriter, Path]:
    """Пишем во временный mp4v: он есть в любой сборке OpenCV. В H.264 перекодирует finalize_video."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.with_name(path.stem + "_raw.mp4")
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError(f"Не удалось создать видеофайл: {raw}")
    return wr, raw


def finalize_video(raw: Path) -> Path:
    """mp4v браузеры не показывают, поэтому перекодируем в H.264 через ffmpeg из imageio-ffmpeg.
    Если его нет, оставляем mp4v: файл можно скачать и открыть в плеере."""
    try:
        import subprocess

        import imageio_ffmpeg
    except ImportError:
        return raw
    out = raw.with_name(raw.name.replace("_raw.mp4", ".mp4"))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    if subprocess.run(cmd).returncode == 0 and out.exists():
        raw.unlink(missing_ok=True)
        return out
    return raw
