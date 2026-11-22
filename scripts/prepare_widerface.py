"""WIDER FACE -> формат YOLO (для дообучения YOLO26 на лицах).

Ожидаемая структура --src (как в официальных архивах):
    WIDER_train/images/<event>/*.jpg
    WIDER_val/images/<event>/*.jpg
    wider_face_split/wider_face_train_bbx_gt.txt
    wider_face_split/wider_face_val_bbx_gt.txt

    python scripts/prepare_widerface.py --src /content/widerface --dst /content/widerface_yolo
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from PIL import Image


def parse_annotations(txt: Path):
    """Формат: имя файла / число лиц / строки 'x y w h blur expr illum invalid occl pose'."""
    lines = txt.read_text().splitlines()
    i = 0
    while i < len(lines):
        name = lines[i].strip()
        n = int(lines[i + 1])
        boxes = []
        for line in lines[i + 2: i + 2 + max(n, 1)]:
            v = line.split()
            x, y, w, h, invalid = int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[7])
            if n and not invalid and w > 0 and h > 0:
                boxes.append((x, y, w, h))
        yield name, boxes
        i += 2 + max(n, 1)   # при n == 0 в файле всё равно есть одна строка из нулей


def convert(split: str, src: Path, dst: Path, min_size: int, link: bool) -> int:
    ann = src / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"
    img_root = src / f"WIDER_{split}" / "images"
    out_img, out_lbl = dst / "images" / split, dst / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    count = 0
    for name, boxes in parse_annotations(ann):
        src_img = img_root / name
        flat = name.replace("/", "__")
        with Image.open(src_img) as im:
            W, H = im.size
        rows = []
        for x, y, w, h in boxes:
            if min(w, h) < min_size:
                continue  # крошечные лица из толпы только шумят для нашей задачи
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            rows.append(f"0 {min(cx, 1):.6f} {min(cy, 1):.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}")
        dst_img = out_img / flat
        if not dst_img.exists():
            if link:
                try:
                    os.symlink(src_img.resolve(), dst_img)
                except OSError:
                    shutil.copy2(src_img, dst_img)
            else:
                shutil.copy2(src_img, dst_img)
        (out_lbl / Path(flat).with_suffix(".txt").name).write_text("\n".join(rows))
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--min-size", type=int, default=8, help="минимальный размер лица, px")
    ap.add_argument("--copy", action="store_true", help="копировать картинки вместо симлинков")
    args = ap.parse_args()
    for split in ("train", "val"):
        n = convert(split, args.src, args.dst, args.min_size, link=not args.copy)
        print(f"{split}: {n} изображений")
    yaml = args.dst / "widerface.yaml"
    yaml.write_text(f"path: {args.dst.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: face\n")
    print("конфиг датасета:", yaml)


if __name__ == "__main__":
    main()
