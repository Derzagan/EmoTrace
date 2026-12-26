"""Дообучение модели эмоций (запускать на GPU: Colab / Kaggle).

Датасет — папки по классам (формат ImageFolder):
    fer2013/train/angry/*.jpg ... fer2013/test/surprise/*.jpg      (Kaggle: msambare/fer2013)
    raf-db/DATASET/train/1..7/*.jpg                                  (Kaggle: shuvoalok/raf-db-dataset, флаг --rafdb)

Примеры:
    python scripts/train_emotion.py --data /content/fer2013 --backbone efficientnet_b0 --epochs 15
    python scripts/train_emotion.py --data /content/raf-db/DATASET --rafdb --backbone resnet18

Результат в --out:
    best.pt, last.pt (чекпойнты, можно продолжить через --resume),
    emotion_custom.onnx + emotion_custom.json (то, что подключается в EmoTrace),
    metrics.json, confusion_matrix.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RAFDB_NAMES = {"1": "surprise", "2": "fear", "3": "disgust", "4": "happiness", "5": "sadness", "6": "anger", "7": "neutral"}


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    else:
        raise ValueError(name)
    return m


def make_loaders(data: Path, size: int, batch: int, val_frac: float, workers: int, seed: int):
    train_tf = transforms.Compose([
        transforms.Grayscale(3),  # FER2013 серый; приводим все датасеты к одному виду
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(3), transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    full_train = datasets.ImageFolder(data / "train", transform=train_tf)
    full_eval = datasets.ImageFolder(data / "train", transform=eval_tf)
    test = datasets.ImageFolder(data / "test", transform=eval_tf)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(full_train))
    n_val = int(len(idx) * val_frac)
    train_ds, val_ds = Subset(full_train, idx[n_val:]), Subset(full_eval, idx[:n_val])
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **kw), DataLoader(val_ds, **kw),
            DataLoader(test, **kw), full_train.classes, np.array(full_train.targets)[idx[n_val:]])


@torch.no_grad()
def evaluate(model, loader, device, n_cls):
    model.eval()
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for x, y in loader:
        pred = model(x.to(device, non_blocking=True)).argmax(1).cpu().numpy()
        np.add.at(cm, (y.numpy(), pred), 1)
    acc = np.trace(cm) / cm.sum()
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {"accuracy": float(acc), "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(), "confusion_matrix": cm.tolist()}


def save_confusion(cm, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("на самом деле")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rafdb", action="store_true", help="папки 1..7 -> имена эмоций RAF-DB")
    ap.add_argument("--backbone", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18", "mobilenet_v3"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--class-weights", action="store_true", help="взвешивать редкие классы (disgust в FER2013)")
    ap.add_argument("--out", type=Path, default=Path("runs/emotion"))
    ap.add_argument("--resume", action="store_true", help="продолжить с out/last.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="без весов ImageNet (только для быстрой проверки)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    args.out.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, test_dl, classes, train_targets = make_loaders(
        args.data, args.size, args.batch, args.val_frac, args.workers, args.seed)
    labels = [RAFDB_NAMES.get(c, c) for c in classes] if args.rafdb else classes
    print("классы:", labels, "| train:", len(train_dl.dataset), "val:", len(val_dl.dataset), "test:", len(test_dl.dataset))

    model = build_model(args.backbone, len(classes), pretrained=not args.no_pretrained).to(device)
    weight = None
    if args.class_weights:
        counts = np.bincount(train_targets, minlength=len(classes))
        weight = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    start_epoch, best_f1, history = 0, -1.0, []
    if args.resume and (args.out / "last.pt").exists():
        ck = torch.load(args.out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best_f1, history = ck["epoch"] + 1, ck["best_f1"], ck["history"]
        print(f"продолжаем с эпохи {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            seen += len(y)
        val = evaluate(model, val_dl, device, len(classes))
        history.append({"epoch": epoch, "loss": total / seen, "val_acc": val["accuracy"], "val_f1": val["macro_f1"]})
        print(f"эпоха {epoch + 1}/{args.epochs}  loss {total / seen:.3f}  val acc {val['accuracy']:.3f}  "
              f"val macro-F1 {val['macro_f1']:.3f}  ({time.time() - t0:.0f} с)")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save(model.state_dict(), args.out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_f1": best_f1, "history": history}, args.out / "last.pt")

    # ---- финальная оценка на test лучшей модели ----
    model.load_state_dict(torch.load(args.out / "best.pt", map_location=device))
    test = evaluate(model, test_dl, device, len(classes))
    print(f"TEST: accuracy {test['accuracy']:.4f}  macro-F1 {test['macro_f1']:.4f}")
    metrics = {"backbone": args.backbone, "data": str(args.data), "labels": labels, "test": test, "history": history,
               "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    save_confusion(test["confusion_matrix"], labels, args.out / "confusion_matrix.png")

    # ---- экспорт в ONNX для EmoTrace ----
    model.eval().cpu()
    onnx_path = args.out / "emotion_custom.onnx"
    torch.onnx.export(model, torch.randn(1, 3, args.size, args.size), onnx_path,
                      input_names=["input"], output_names=["logits"], dynamic_axes={"input": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = {"labels": labels, "input_size": args.size, "mean": MEAN, "std": STD, "color": "gray",
            "backbone": args.backbone, "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"]}
    onnx_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("сохранено:", onnx_path)


if __name__ == "__main__":
    main()
