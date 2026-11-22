"""Скачивает готовые модели в weights/.

    python scripts/download_models.py

- YuNet   — детектор лиц (OpenCV Zoo, MIT)
- SFace   — эмбеддинги лиц для распознавания (OpenCV Zoo, Apache-2.0)
- HSEmotion enet_b0_8_best_afew — эмоции, 8 классов, обучена на AffectNet (A. Savchenko, Apache-2.0)
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"

MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "enet_b0_8_best_afew.onnx":
        "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
}


def download(name: str, url: str) -> None:
    dst = WEIGHTS / name
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"[ok]   {name} уже есть")
        return
    print(f"[load] {name} ...", end=" ", flush=True)
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    head = tmp.read_bytes()[:200]
    if tmp.stat().st_size < 10_000 or b"git-lfs" in head or b"<html" in head.lower():
        tmp.unlink()
        raise RuntimeError(f"по ссылке пришла не модель: {url}")
    tmp.replace(dst)
    print(f"{dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    failed = []
    for n, u in MODELS.items():
        try:
            download(n, u)
        except Exception as e:  # noqa: BLE001
            print(f"\n[fail] {n}: {e}")
            failed.append(n)
    sys.exit(1 if failed else 0)
