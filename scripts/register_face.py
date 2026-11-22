"""Добавить человека в базу лиц по одной или нескольким фотографиям.

    python scripts/register_face.py "Айдана" photos/aidana1.jpg photos/aidana2.jpg
    python scripts/register_face.py --list
    python scripts/register_face.py --remove "Айдана"

В базе (data/gallery.npz) хранится только усреднённый эмбеддинг, сами фото не сохраняются.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotrace import EmoTrace  # noqa: E402


def imread(path: str) -> np.ndarray | None:
    # cv2.imread не открывает пути с кириллицей на Windows — читаем байты сами
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--remove", metavar="NAME")
    args = ap.parse_args()

    app = EmoTrace()
    if args.list:
        print("\n".join(app.gallery.names) or "База пуста")
        return
    if args.remove:
        app.gallery.remove(args.remove)
        app.gallery.save()
        print(f"Удалён: {args.remove}")
        return
    if not args.name or not args.images:
        ap.error("нужно имя и хотя бы одно фото")

    images = [img for img in (imread(p) for p in args.images) if img is not None]
    n = app.register(args.name, images)
    print(f"{args.name}: лицо найдено на {n} из {len(args.images)} фото" + ("" if n else " — не добавлен"))


if __name__ == "__main__":
    main()
