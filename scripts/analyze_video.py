"""Анализ видео из командной строки.

    python scripts/analyze_video.py путь/к/видео.mp4 --out outputs/run1
    python scripts/analyze_video.py 0 --out outputs/webcam --seconds 20   # веб-камера
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotrace import EmoTrace  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="EmoTrace: кто в кадре и какие эмоции")
    ap.add_argument("source", help="путь к видео или номер камеры (0)")
    ap.add_argument("--out", default="outputs/run", help="папка для отчёта")
    ap.add_argument("--config", default=None, help="YAML с настройками (по умолчанию configs/default.yaml)")
    ap.add_argument("--seconds", type=float, default=None, help="обработать только первые N секунд")
    ap.add_argument("--no-video", action="store_true", help="не сохранять видео с разметкой")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    app = EmoTrace(args.config)
    out = Path(args.out)

    t0 = time.time()
    report = app.analyze_video(
        source,
        out_video=None if args.no_video else out / "annotated.mp4",
        progress=lambda p: print(f"\r{p:6.1%}", end="", flush=True),
        max_seconds=args.seconds,
    )
    dt = time.time() - t0
    frames = report.df["frame"].nunique() if not report.empty else 0
    print(f"\nГотово за {dt:.1f} с ({frames / max(dt, 1e-6):.1f} кадров/с с лицами)")

    report.save(out)
    if report.empty:
        print("Лиц не найдено.")
        return
    print(report.summary().to_string(index=False))
    print(f"\nОтчёт: {out.resolve()}")
    if report.annotated_video:
        print(f"Видео: {report.annotated_video}")


if __name__ == "__main__":
    main()
