#!/usr/bin/env python3
"""Evaluate detect_continuous.py at confidence thresholds 0.1 through 0.9.

Runs audio inference and duplicate merging once, then reuses the resulting
detections to calculate metrics at each operational confidence threshold.

Usage:
    python evaluate_confidence_thresholds.py \
        --audio "audio/Parque do Mindú/Mindu_S.bicolor_filtered.wav" \
        --model models/SauimBox.pt \
        --annotations "audio/Parque do Mindú/Mindu_S.bicolor_filtered.csv"
""" 

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

import detect_continuous as detector


CONFIDENCE_THRESHOLDS = [round(value / 10, 1) for value in range(1, 10)]
OUTPUT_SUFFIX = "_confidence_sweep"

METRIC_COLUMNS = [
    "confidence_threshold",
    "TP",
    "FP",
    "FN",
    "precision",
    "recall",
    "F1",
    "AP50",
    "mAP50-95",
    "ground_truth_instances",
    "final_detections_for_AP",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate detect_continuous.py at confidence thresholds "
            "0.1 through 0.9, running inference only once."
        )
    )
    parser.add_argument("--audio", required=True, type=Path, help="Original audio file.")
    parser.add_argument("--model", required=True, type=Path, help="YOLO .pt model. Ex: SauimBox.pt")
    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
        help="Sonic Visualiser ground-truth CSV.",
    )
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    if not args.model.is_file():
        parser.error(f"YOLO model not found: {args.model}")
    if not args.annotations.is_file():
        parser.error(f"Annotations CSV not found: {args.annotations}")
    return args


def save_results(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {key: row.get(key) for key in METRIC_COLUMNS}
            for row in rows
        )


def main() -> None:
    args = parse_args()

    print("=" * 72)
    print("CONFIDENCE THRESHOLD EVALUATION")
    print("=" * 72)
    print(f"Audio:        {args.audio}")
    print(f"Model:        {args.model}")
    print(f"Annotations:  {args.annotations}")
    print(f"Thresholds:   {CONFIDENCE_THRESHOLDS}")

    # Load and preprocess audio once.
    print("\\n[1/5] Loading and preprocessing audio...")
    filtered_audio, sample_rate = detector.load_and_filter_audio(args.audio)
    audio_duration_seconds = len(filtered_audio) / sample_rate
    waveform = torch.from_numpy(filtered_audio).contiguous()
    del filtered_audio

    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "0"
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    # Load model and run inference once.
    print("\\n[2/5] Loading YOLO model...")
    model = YOLO(str(args.model))

    print("\\n[3/5] Running continuous inference (once)...")
    raw_detections = detector.process_audio_in_blocks(
        waveform=waveform,
        sample_rate=sample_rate,
        audio_duration_seconds=audio_duration_seconds,
        model=model,
        device=device,
        device_name=device_name,
    )
    print(
        f"Window-level detections "
        f"(confidence >= {detector.INFERENCE_CONFIDENCE}): "
        f"{len(raw_detections)}"
    )

    # Merge duplicate detections once.
    print("\\n[4/5] Merging consecutive-window detections...")
    final_detections, merged_groups, duplicate_links = (
        detector.merge_detections_connected_components(raw_detections)
    )
    print(f"Final post-merge detections: {len(final_detections)}")
    print(f"Merged groups: {merged_groups}")
    print(f"Accepted duplicate links: {duplicate_links}")

    # Read annotations once.
    annotations = detector.load_sonic_visualiser_annotations(
        args.annotations, audio_duration_seconds
    )
    print(f"Ground-truth instances: {len(annotations)}")

    # Reuse the same detections for all operational thresholds.
    print("\\n[5/5] Calculating metrics for each threshold...")
    rows: list[dict[str, Any]] = []
    for threshold in CONFIDENCE_THRESHOLDS:
        metrics = detector.calculate_metrics(
            annotations=annotations,
            detections=final_detections,
            confidence_threshold=float(threshold),
        )
        rows.append(metrics)
        print(
            f"conf={threshold:.1f} | "
            f"TP={metrics['TP']:4d} | "
            f"FP={metrics['FP']:4d} | "
            f"FN={metrics['FN']:4d} | "
            f"P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | "
            f"F1={metrics['F1']:.4f} | "
            f"AP50={metrics['AP50']:.4f} | "
            f"mAP50-95={metrics['mAP50-95']:.4f}"
        )

    output_dir = (
        args.audio.resolve().parent
        / f"{args.audio.stem}{OUTPUT_SUFFIX}"
    )
    output_csv = output_dir / "confidence_threshold_metrics.csv"
    save_results(rows, output_csv)

    print("\\n" + "=" * 72)
    print(f"Evaluation table saved to:\\n{output_csv}")
    print("=" * 72)


if __name__ == "__main__":
    main()
