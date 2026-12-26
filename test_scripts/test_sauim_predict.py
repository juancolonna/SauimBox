#!/usr/bin/env python3
"""Evaluate a Sauim YOLO detector on test using a user-supplied confidence.
The confidence must be read from the training run's BoxF1_curve.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

IOU_MATCH = 0.50


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="YOLO .pt checkpoint")
    parser.add_argument("--conf", type=float, required=True,
                        help="Confidence selected from the training BoxF1_curve")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    return parser.parse_args()


def read_dataset_config(yaml_path: Path) -> dict:
    """Read the path and split entries used by this script without PyYAML."""
    config = {}
    current_key = None
    for raw_line in yaml_path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("-") and current_key:
            value = stripped[1:].strip().strip("\"'")
            config.setdefault(current_key, []).append(value)
            continue
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        current_key = key if key in {"path", "test"} else None
        if key not in {"path", "test"}:
            continue
        if not value:
            config[key] = []
        elif value.startswith("[") and value.endswith("]"):
            config[key] = [item.strip().strip("\"'") for item in value[1:-1].split(",") if item.strip()]
        else:
            config[key] = value.strip("\"'")
    return config


def resolve_split(yaml_path: Path, config: dict, split: str) -> list[Path]:
    dataset_root = Path(config.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    value = config.get(split)
    if value is None:
        raise ValueError(f"A chave '{split}' não foi encontrada em {yaml_path}")

    entries = value if isinstance(value, list) else [value]
    image_paths: list[Path] = []
    for entry in entries:
        path = Path(entry)
        if not path.is_absolute():
            path = dataset_root / path
        if path.is_dir():
            image_paths.extend(p for p in path.rglob("*")
                               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
        elif path.is_file():
            if path.suffix.lower() == ".txt":
                for line in path.read_text().splitlines():
                    item = Path(line.strip())
                    image_paths.append(item if item.is_absolute() else (path.parent / item).resolve())
            else:
                image_paths.append(path)
        else:
            raise FileNotFoundError(f"Caminho do split '{split}' não encontrado: {path}")

    image_paths = sorted(set(p.resolve() for p in image_paths))
    if not image_paths:
        raise RuntimeError(f"Nenhuma imagem encontrada no split '{split}'.")
    return image_paths


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    except ValueError:
        raise ValueError(f"Não encontrei o diretório 'images' no caminho: {image_path}")


def load_labels(image_path: Path, width: int, height: int) -> np.ndarray:
    path = label_path_for(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de anotação não encontrado: {path}")
    boxes = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Formato inválido em {path}:{line_no}: {line}")
        cls, xc, yc, bw, bh = map(float, fields)
        if int(cls) != 0:
            raise ValueError(f"Classe diferente de 0 em {path}:{line_no}: {cls}")
        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height
        boxes.append([x1, y1, x2, y2])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_boxes(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray,
                conf: float, iou_threshold: float = IOU_MATCH):
    keep = np.flatnonzero(scores >= conf)
    order = keep[np.argsort(-scores[keep])]
    ious = box_iou_matrix(gt, pred)
    used_gt = set()
    matches = []
    for pred_idx in order:
        if len(gt) == 0:
            break
        candidates = np.argsort(-ious[:, pred_idx])
        for gt_idx in candidates:
            if ious[gt_idx, pred_idx] >= iou_threshold and int(gt_idx) not in used_gt:
                used_gt.add(int(gt_idx))
                matches.append((int(gt_idx), int(pred_idx), float(ious[gt_idx, pred_idx])))
                break
    matched_pred = {p for _, p, _ in matches}
    tp = len(matches)
    fp = len(order) - tp
    fn = len(gt) - tp
    return tp, fp, fn, order, matches


def calculate_ap(records, iou_threshold: float) -> float:
    total_gt = sum(len(record["gt"]) for record in records)
    if total_gt == 0:
        return 0.0

    all_predictions = []
    for image_idx, record in enumerate(records):
        for pred_idx, score in enumerate(record["scores"]):
            all_predictions.append((float(score), image_idx, pred_idx))
    all_predictions.sort(key=lambda item: item[0], reverse=True)

    matched = [set() for _ in records]
    tp_flags = np.zeros(len(all_predictions), dtype=np.float64)
    fp_flags = np.zeros(len(all_predictions), dtype=np.float64)

    for rank, (_, image_idx, pred_idx) in enumerate(all_predictions):
        record = records[image_idx]
        gt = record["gt"]
        if len(gt) == 0:
            fp_flags[rank] = 1.0
            continue
        ious = box_iou_matrix(gt, record["pred"][pred_idx:pred_idx + 1]).ravel()
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_threshold and best_gt not in matched[image_idx]:
            matched[image_idx].add(best_gt)
            tp_flags[rank] = 1.0
        else:
            fp_flags[rank] = 1.0

    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(fp_flags)
    recall = tp_cum / total_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    # COCO-style 101-point interpolated AP.
    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated = [np.max(precision[recall >= level]) if np.any(recall >= level) else 0.0
                    for level in recall_levels]
    return float(np.mean(interpolated))


def calculate_counts(records, conf):
    tp = fp = fn = 0
    for record in records:
        a, b, c, *_ = match_boxes(record["gt"], record["pred"], record["scores"], conf)
        tp += a
        fp += b
        fn += c
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall, "F1": f1}

def run_predictions(model, image_paths, args, description):
    records = []
    print(f"\nInferência: {description} ({len(image_paths)} imagens)")
    # Processa pequenos lotes sucessivos; nunca envia a lista inteira de imagens
    # ao predictor em uma única chamada.
    batch_size = 16
    for start in range(0, len(image_paths), batch_size):
        image_batch = image_paths[start:start + batch_size]
        results = model.predict(
            source=[str(p) for p in image_batch],
            conf=0.001,
            iou=0.7,
            imgsz=256,
            batch=batch_size,
            device=0,
            stream=True,
            verbose=False,
        )
        for result in results:
            image_path = Path(result.path).resolve()
            with Image.open(image_path) as im:
                width, height = im.size
            gt = load_labels(image_path, width, height)
            if result.boxes is None or len(result.boxes) == 0:
                pred = np.empty((0, 4), dtype=np.float32)
                scores = np.empty((0,), dtype=np.float32)
            else:
                pred = result.boxes.xyxy.cpu().numpy().astype(np.float32)
                scores = result.boxes.conf.cpu().numpy().astype(np.float32)
                classes = result.boxes.cls.cpu().numpy().astype(int)
                if np.any(classes != 0):
                    raise ValueError("O modelo produziu classe diferente de 0; este script espera uma única classe.")
            records.append({"path": image_path, "width": width, "height": height,
                            "gt": gt, "pred": pred, "scores": scores})
    return records


def main():
    args = parse_args()
    yaml_path = Path("SauimDataset/sauim.yaml").resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML não encontrado: {yaml_path}")
    config = read_dataset_config(yaml_path)
    
    base_output_dir = Path(args.output_dir)

    output_dir = base_output_dir.with_name(
        f"{base_output_dir.name}_{args.conf:.3f}"
    ).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    test_images = resolve_split(yaml_path, config, "test")
    model = YOLO(args.model)

    test_records = run_predictions(model, test_images, args, "test")
    test_metrics = calculate_counts(test_records, args.conf)
    test_metrics.update({"confidence": args.conf, "IoU_match": IOU_MATCH,
                         "images": len(test_records),
                         "ground_truth_instances": sum(len(r["gt"]) for r in test_records)})
    test_metrics["mAP50"] = calculate_ap(test_records, 0.50)
    test_metrics["mAP50-95"] = float(np.mean([
        calculate_ap(test_records, threshold)
        for threshold in np.arange(0.50, 0.96, 0.05)
    ]))

    # Object-detection confusion matrix: rows=true [sauim, background],
    # columns=predicted [sauim, background]. TN is not defined for boxes.
    cm = np.array([[test_metrics["TP"], test_metrics["FN"]],
                   [test_metrics["FP"], 0]], dtype=int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["sauim_call", "background"])
    ax.set_yticks([0, 1], labels=["sauim_call", "background"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Test confusion matrix (conf={args.conf:.3f}, IoU=0.50)")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    with (output_dir / "metrics.json").open("w") as f:
        json.dump(test_metrics, f, indent=2)
    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(test_metrics.keys()))
        writer.writeheader()
        writer.writerow(test_metrics)

    detections_json = []
    for record in test_records:
        tp, fp, fn, keep, matches = match_boxes(record["gt"], record["pred"],
                                                record["scores"], args.conf)
        detections_json.append({
            "image": str(record["path"]),
            "ground_truth": record["gt"].tolist(),
            "predictions": [
                {"xyxy": record["pred"][i].tolist(),
                 "confidence": float(record["scores"][i]),
                 "matched": bool(i in {p for _, p, _ in matches})}
                for i in keep
            ],
            "TP": tp, "FP": fp, "FN": fn,
        })

    with (output_dir / "detections.json").open("w") as f:
        json.dump(detections_json, f, indent=2)

    print("\nRESULTADO NO TESTE")
    for key in ["confidence", "TP", "FP", "FN", "precision", "recall", "F1", "mAP50", "mAP50-95"]:
        print(f"{key}: {test_metrics[key]}")
    print(f"Imagens de teste: {test_metrics['images']}")
    print(f"Resultados: {output_dir}")


if __name__ == "__main__":
    main()
