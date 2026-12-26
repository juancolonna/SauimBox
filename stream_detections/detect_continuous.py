#!/usr/bin/env python3
"""Continuous bioacoustic event detection with YOLO and SauimBox preprocessing.

The implementation follows the project's current spectrogram generator,
Sonic Visualiser annotation reader, and BirdBox consecutive-window
deduplication criteria.

How to use:
    python detect_continuous.py --audio audio/CIGS/S.bicolor_CIGS_filtered.wav \
        --model models/SauimBox.pt \
        --conf 0.5 \
        --annotations audio/CIGS/S.bicolor_CIGS_filtered.csv 

Annotations are optional; if provided, the script will compute precision, recall, F1, and mAP metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import torch
import torch.nn.functional as torchF
import torchaudio.functional as audioF
from scipy import signal
from ultralytics import YOLO


# -----------------------------------------------------------------------------
# Audio and spectrogram parameters (matching spectrogram_patches_generator.py)
# -----------------------------------------------------------------------------
TARGET_SR = 32_000
N_FFT = 2_048
WIN_LENGTH = 2_048
HOP_LENGTH = 375
N_FILTERS = 256
F_MIN = 50.0
F_MAX = 15_000.0

CLIP_SECONDS = 3.0
PATCH_HOP_SECONDS = 1.5
CLIP_FRAMES = int(CLIP_SECONDS * TARGET_SR / HOP_LENGTH)  # 256

FLOOR_WINDOW_SECONDS = 60.0
FLOOR_PERCENTILE = 20.0
FLOOR_LOW_DB = -3.0
FLOOR_HIGH_DB = 45.0

PROCESS_BLOCK_SECONDS = 600.0
INFERENCE_CONFIDENCE = 0.01
YOLO_NMS_IOU = 0.7
INFERENCE_BATCH_SIZE = 16

# BirdBox duplicate criteria (intersection / shorter interval).
MIN_TIME_OVERLAP = 0.30
MIN_FREQ_OVERLAP = 0.80
MAX_CONSECUTIVE_WINDOWS = 6

FRAME_ORIGIN = -(N_FFT // 2)
OUTPUT_SUFFIX = "_detection_results"


# -----------------------------------------------------------------------------
# Audio loading and preprocessing
# -----------------------------------------------------------------------------
def load_and_filter_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load mono audio at 32 kHz and apply the project's zero-phase band-pass."""
    waveform, sample_rate = librosa.load(
        str(audio_path), sr=TARGET_SR, mono=True
    )
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    sos = signal.butter(
        N=4,
        Wn=[5000.0, 10000.0],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )

    waveform = signal.sosfiltfilt(sos, waveform, axis=0)

    # Same amplitude scaling used by the current spectrogram generator.
    waveform = np.asarray(waveform, dtype=np.float32) * float(2**31)
    return waveform, sample_rate


def get_clip_hop_frames(sample_rate: int) -> int:
    """Convert the 1.5 s window step to the global STFT frame grid."""
    frames = round(PATCH_HOP_SECONDS * sample_rate / HOP_LENGTH)
    if frames <= 0:
        raise ValueError("Invalid patch hop; it must span at least one STFT frame.")
    effective_seconds = frames * HOP_LENGTH / sample_rate
    if not math.isclose(effective_seconds, PATCH_HOP_SECONDS, abs_tol=1e-9):
        raise RuntimeError(
            f"The requested {PATCH_HOP_SECONDS}s hop is not representable on "
            f"the STFT grid (effective hop: {effective_seconds}s)."
        )
    return int(frames)


def pad_to_complete_clip_grid(
    waveform: torch.Tensor,
    sample_rate: int,
    clip_hop_frames: int,
) -> tuple[torch.Tensor, int, int]:
    """Right-pad so the final 3 s window containing real audio is complete."""
    clip_samples = int(round(CLIP_SECONDS * sample_rate))
    n_samples = int(waveform.numel())
    if n_samples <= 0:
        raise ValueError("Audio contains no samples.")

    hop_samples = clip_hop_frames * HOP_LENGTH
    extra = max(0, n_samples - clip_samples)
    n_hops = (extra + hop_samples - 1) // hop_samples
    n_clips = n_hops + 1
    target_samples = (n_clips - 1) * hop_samples + clip_samples
    padded = torchF.pad(waveform, (0, max(0, target_samples - n_samples)))
    return padded, n_clips, n_samples


# -----------------------------------------------------------------------------
# Spectrogram, linear filterbank, and rolling log-floor
# -----------------------------------------------------------------------------
def make_flattop_window(length: int, device: torch.device) -> torch.Tensor:
    """Periodic 5-term flat-top window matching scipy/librosa 'flattop'."""
    n = torch.arange(length, dtype=torch.float32, device=device)
    phase = (2.0 * math.pi * n) / length
    return (
        0.21557895
        - 0.41663158 * torch.cos(phase)
        + 0.277263158 * torch.cos(2.0 * phase)
        - 0.083578947 * torch.cos(3.0 * phase)
        + 0.006947368 * torch.cos(4.0 * phase)
    )


def build_linear_filterbank(sample_rate: int, device: torch.device) -> torch.Tensor:
    """Build the 256 linear filters spanning 50 Hz to 15 kHz."""
    if F_MAX > sample_rate / 2.0:
        raise ValueError(
            f"F_MAX ({F_MAX:g} Hz) exceeds Nyquist ({sample_rate / 2.0:g} Hz)."
        )
    return audioF.linear_fbanks(
        n_freqs=N_FFT // 2 + 1,
        f_min=F_MIN,
        f_max=F_MAX,
        n_filter=N_FILTERS,
        sample_rate=sample_rate,
    ).to(device)


def compute_linear_power_spectrogram(
    audio_segment: torch.Tensor,
    device: torch.device,
    filterbank: torch.Tensor,
) -> torch.Tensor:
    """Compute linear-filterbank power using the centered global STFT grid."""
    audio_segment = audio_segment.to(device=device, dtype=torch.float32)
    window = make_flattop_window(WIN_LENGTH, device)
    stft = torch.stft(
        audio_segment,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    power = stft.abs().square()
    linear_power = filterbank.T @ power
    if linear_power.shape[0] != N_FILTERS:
        raise RuntimeError(
            f"Expected {N_FILTERS} linear bands, got {linear_power.shape[0]}."
        )
    return linear_power


def rolling_logfloor_for_clip(
    db: torch.Tensor,
    sound: torch.Tensor,
    clip_index: int,
    clip_hop_frames: int,
    clip_end_sample: int,
    sample_rate: int,
    stft_start_frame: int,
) -> torch.Tensor:
    """Normalize one patch from its preceding rolling 60 s history."""
    floor_window_samples = int(round(FLOOR_WINDOW_SECONDS * sample_rate))

    # Global frame indices, anchored at the beginning of the recording.
    hi_global = (clip_end_sample - N_FFT - FRAME_ORIGIN) // HOP_LENGTH + 1
    lo_numerator = clip_end_sample - floor_window_samples - FRAME_ORIGIN
    lo_global = max(0, -((-lo_numerator) // HOP_LENGTH))  # ceil division

    # Convert global indices into the current block-local STFT tensor.
    lo = max(0, lo_global - stft_start_frame)
    hi = min(db.shape[1], hi_global - stft_start_frame)
    if hi <= lo:
        raise RuntimeError(
            "The current processing block does not contain the complete "
            "rolling-normalization window: "
            f"global frames [{lo_global}, {hi_global}), "
            f"block starts at frame {stft_start_frame}."
        )

    floor_window_db = db[:, lo:hi]
    floor_window_sound = sound[lo:hi]
    if bool(floor_window_sound.any()):
        floor_values = floor_window_db[:, floor_window_sound]
    else:
        floor_values = floor_window_db

    floor = torch.quantile(
        floor_values,
        q=FLOOR_PERCENTILE / 100.0,
        dim=1,
        keepdim=True,
    )

    clip_start_frame_global = clip_index * clip_hop_frames
    clip_start_frame = clip_start_frame_global - stft_start_frame
    clip_stop_frame = clip_start_frame + CLIP_FRAMES
    if clip_start_frame < 0 or clip_stop_frame > db.shape[1]:
        raise RuntimeError(
            f"Insufficient STFT frames for clip {clip_index}: "
            f"need local frames [{clip_start_frame}, {clip_stop_frame}), "
            f"available range is [0, {db.shape[1]})."
        )

    clip_db = db[:, clip_start_frame:clip_stop_frame]
    features = (clip_db - floor - FLOOR_LOW_DB) * (
        100.0 / (FLOOR_HIGH_DB - FLOOR_LOW_DB)
    )
    return features.clamp(0.0, 100.0)


def features_to_bgr_image(features: torch.Tensor) -> np.ndarray:
    """Render the normalized patch exactly like the current generator."""
    if tuple(features.shape) != (N_FILTERS, CLIP_FRAMES):
        raise ValueError(f"Unexpected patch shape: {tuple(features.shape)}")

    image_array = (features.clamp(0.0, 100.0) / 100.0).detach().cpu().numpy()
    image_array = np.flipud(image_array)
    cmap = matplotlib.colormaps.get_cmap("inferno")
    rgb = (cmap(image_array)[..., :3] * 255.0).round().astype(np.uint8)
    # Ultralytics expects OpenCV-style BGR arrays for ndarray input.
    return np.ascontiguousarray(rgb[:, :, ::-1])


# -----------------------------------------------------------------------------
# Sonic Visualiser annotations
# -----------------------------------------------------------------------------
def load_sonic_visualiser_annotations(
    csv_path: Path,
    audio_duration_seconds: float,
) -> list[tuple[float, float, float, float]]:
    """Read Sonic Visualiser regions as (time_start,time_end,freq_low,freq_high)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    annotations: list[tuple[float, float, float, float]] = []
    required_columns = ("START", "END", "EXTENT START", "EXTENT END")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Sonic Visualiser CSV has no header: {csv_path}")

        normalized_headers = {
            " ".join(header.strip().upper().split()): header
            for header in reader.fieldnames
            if header is not None
        }
        missing = [name for name in required_columns if name not in normalized_headers]
        if missing:
            raise ValueError(
                "Invalid Sonic Visualiser CSV. Missing columns: " + ", ".join(missing)
            )

        for row_number, row in enumerate(reader, start=2):
            raw_values = [row.get(normalized_headers[name], "") for name in required_columns]
            if all(value is None or not str(value).strip() for value in raw_values):
                continue
            if any(value is None or not str(value).strip() for value in raw_values):
                raise ValueError(
                    f"Incomplete annotation at CSV line {row_number}: {raw_values}"
                )
            try:
                time_start, time_end, freq_low, freq_high = map(float, raw_values)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Non-numeric annotation at CSV line {row_number}: {raw_values}"
                ) from exc

            values = (time_start, time_end, freq_low, freq_high)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite annotation value at CSV line {row_number}.")
            if time_end <= time_start:
                raise ValueError(f"END must exceed START at CSV line {row_number}.")
            if freq_high <= freq_low:
                raise ValueError(
                    f"EXTENT END must exceed EXTENT START at CSV line {row_number}."
                )

            # Match the clipping performed by the existing YOLO-label generator.
            time_start = max(0.0, time_start)
            time_end = min(audio_duration_seconds, time_end)
            freq_low = max(F_MIN, freq_low)
            freq_high = min(F_MAX, freq_high)
            if time_end <= time_start or freq_high <= freq_low:
                continue
            annotations.append((time_start, time_end, freq_low, freq_high))

    print(f"Loaded {len(annotations)} ground-truth annotations from: {csv_path}")
    return annotations


# -----------------------------------------------------------------------------
# Detection coordinate conversion
# -----------------------------------------------------------------------------
def frequency_from_image_y(y_normalized: float) -> float:
    """Invert the exact linear-filterbank coordinate mapping used for YOLO labels."""
    filter_spacing_hz = (F_MAX - F_MIN) / (N_FILTERS + 1)
    return F_MIN + (N_FILTERS + 0.5 - y_normalized * N_FILTERS) * filter_spacing_hz


def detection_from_yolo_box(
    xyxy: np.ndarray,
    confidence: float,
    clip_index: int,
    clip_start: float,
    audio_duration_seconds: float,
) -> dict[str, Any] | None:
    """Convert a 256x256 YOLO box into absolute time/frequency coordinates."""
    x1, y1, x2, y2 = map(float, xyxy)
    x1 = min(256.0, max(0.0, x1))
    x2 = min(256.0, max(0.0, x2))
    y1 = min(256.0, max(0.0, y1))
    y2 = min(256.0, max(0.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None

    time_start = clip_start + (x1 / 256.0) * CLIP_SECONDS
    time_end = clip_start + (x2 / 256.0) * CLIP_SECONDS
    time_start = max(0.0, min(audio_duration_seconds, time_start))
    time_end = max(0.0, min(audio_duration_seconds, time_end))

    # Image y grows downward: the top edge corresponds to high frequency.
    freq_high = frequency_from_image_y(y1 / 256.0)
    freq_low = frequency_from_image_y(y2 / 256.0)
    freq_low = max(F_MIN, min(F_MAX, freq_low))
    freq_high = max(F_MIN, min(F_MAX, freq_high))

    if time_end <= time_start or freq_high <= freq_low:
        return None

    return {
        "window_index": int(clip_index),
        "clip_start": float(clip_start),
        "clip_end": float(clip_start + CLIP_SECONDS),
        "start_time": float(time_start),
        "end_time": float(time_end),
        "min_frequency": float(freq_low),
        "max_frequency": float(freq_high),
        "confidence": float(confidence),
    }


# -----------------------------------------------------------------------------
# BirdBox-style consecutive-window duplicate matching and bounded components
# -----------------------------------------------------------------------------
def interval_overlap_ratio(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
) -> float:
    """Return interval intersection divided by the shorter interval length."""
    a0, a1 = sorted((float(start_a), float(end_a)))
    b0, b1 = sorted((float(start_b), float(end_b)))
    shorter_length = min(a1 - a0, b1 - b0)
    if shorter_length <= 0.0:
        return 0.0
    intersection = max(0.0, min(a1, b1) - max(a0, b0))
    return intersection / shorter_length


def are_duplicate_detections(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Apply the project's BirdBox criteria to detections from adjacent clips."""
    if abs(int(a["window_index"]) - int(b["window_index"])) != 1:
        return False

    clip_overlap = min(float(a["clip_end"]), float(b["clip_end"])) - max(
        float(a["clip_start"]), float(b["clip_start"])
    )
    if clip_overlap <= 0.0:
        return False

    time_overlap = interval_overlap_ratio(
        a["start_time"], a["end_time"], b["start_time"], b["end_time"]
    )
    if time_overlap < MIN_TIME_OVERLAP:
        return False

    freq_overlap = interval_overlap_ratio(
        a["min_frequency"], a["max_frequency"],
        b["min_frequency"], b["max_frequency"],
    )
    return freq_overlap >= MIN_FREQ_OVERLAP


def merge_detections_connected_components(
    detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge adjacent-window duplicates using union-find, capped at 6 windows."""
    if not detections:
        return [], 0, 0

    detections_by_window: dict[int, list[int]] = defaultdict(list)
    for detection_index, detection in enumerate(detections):
        detections_by_window[int(detection["window_index"])].append(detection_index)

    parent = list(range(len(detections)))
    rank = [0] * len(detections)
    component_min_window = [int(d["window_index"]) for d in detections]
    component_max_window = [int(d["window_index"]) for d in detections]

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union_if_within_limit(item_a: int, item_b: int) -> bool:
        root_a = find(item_a)
        root_b = find(item_b)
        if root_a == root_b:
            return False

        merged_min = min(component_min_window[root_a], component_min_window[root_b])
        merged_max = max(component_max_window[root_a], component_max_window[root_b])
        span = merged_max - merged_min + 1
        if span > MAX_CONSECUTIVE_WINDOWS:
            return False

        if rank[root_a] < rank[root_b]:
            root_a, root_b = root_b, root_a
        parent[root_b] = root_a
        component_min_window[root_a] = merged_min
        component_max_window[root_a] = merged_max
        if rank[root_a] == rank[root_b]:
            rank[root_a] += 1
        return True

    duplicate_links = 0
    # Same deterministic traversal order as the existing BirdBox routine:
    # window index first, then original detection order within each window.
    for window_index in sorted(detections_by_window):
        current_indices = detections_by_window[window_index]
        next_indices = detections_by_window.get(window_index + 1, [])
        for index_a in current_indices:
            for index_b in next_indices:
                if are_duplicate_detections(detections[index_a], detections[index_b]):
                    if union_if_within_limit(index_a, index_b):
                        duplicate_links += 1

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(detections)):
        components[find(index)].append(index)

    merged: list[dict[str, Any]] = []
    merged_groups = 0
    for indices in components.values():
        group = [detections[index] for index in indices]
        if len(group) > 1:
            merged_groups += 1

        merged.append(
            {
                "start_time": min(item["start_time"] for item in group),
                "end_time": max(item["end_time"] for item in group),
                "min_frequency": sum(item["min_frequency"] for item in group) / len(group),
                "max_frequency": sum(item["max_frequency"] for item in group) / len(group),
                "confidence": max(item["confidence"] for item in group),
                "source_windows": sorted({item["window_index"] for item in group}),
                "n_detections_merged": len(group),
            }
        )

    merged.sort(key=lambda item: (item["start_time"], item["end_time"]))
    return merged, merged_groups, duplicate_links


# -----------------------------------------------------------------------------
# Evaluation metrics (matching test_sauim_predict.py)
# -----------------------------------------------------------------------------
def box_iou_matrix(
    gt: np.ndarray,
    pred: np.ndarray,
) -> np.ndarray:
    """Calculate 2-D IoU for [time_start, freq_low, time_end, freq_high] boxes."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)), dtype=np.float64)

    top_left = np.maximum(gt[:, None, :2], pred[None, :, :2])
    bottom_right = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0.0, None)
    intersection = wh[..., 0] * wh[..., 1]

    area_gt = np.clip(gt[:, 2] - gt[:, 0], 0.0, None) * np.clip(
        gt[:, 3] - gt[:, 1], 0.0, None
    )
    area_pred = np.clip(pred[:, 2] - pred[:, 0], 0.0, None) * np.clip(
        pred[:, 3] - pred[:, 1], 0.0, None
    )
    union = area_gt[:, None] + area_pred[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def records_from_events(
    annotations: list[tuple[float, float, float, float]],
    detections: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert GT and final events into 2-D boxes and confidence scores."""
    # Axis order is [time_start, frequency_min, time_end, frequency_max].
    gt = np.asarray(
        [[t0, f0, t1, f1] for t0, t1, f0, f1 in annotations],
        dtype=np.float64,
    ).reshape(-1, 4)
    pred = np.asarray(
        [
            [d["start_time"], d["min_frequency"], d["end_time"], d["max_frequency"]]
            for d in detections
        ],
        dtype=np.float64,
    ).reshape(-1, 4)
    scores = np.asarray([d["confidence"] for d in detections], dtype=np.float64)
    return gt, pred, scores


def match_boxes(
    gt: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray,
    confidence_threshold: float,
    iou_threshold: float = 0.50,
) -> tuple[int, int, int]:
    """Greedy one-to-one matching in descending confidence order."""
    keep = np.flatnonzero(scores >= confidence_threshold)
    order = keep[np.argsort(-scores[keep], kind="stable")]
    ious = box_iou_matrix(gt, pred)
    used_gt: set[int] = set()
    matches = 0

    for pred_index in order:
        if len(gt) == 0:
            break
        candidates = np.argsort(-ious[:, pred_index], kind="stable")
        for gt_index in candidates:
            if ious[gt_index, pred_index] >= iou_threshold and int(gt_index) not in used_gt:
                used_gt.add(int(gt_index))
                matches += 1
                break

    tp = matches
    fp = len(order) - tp
    fn = len(gt) - tp
    return tp, fp, fn


def calculate_ap(
    gt: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> float:
    """Calculate 101-point interpolated AP over all retained predictions."""
    total_gt = len(gt)
    if total_gt == 0:
        return 0.0
    if len(pred) == 0:
        return 0.0

    order = np.argsort(-scores, kind="stable")
    ious = box_iou_matrix(gt, pred)
    matched_gt: set[int] = set()
    tp_flags = np.zeros(len(order), dtype=np.float64)
    fp_flags = np.zeros(len(order), dtype=np.float64)

    for rank_index, pred_index in enumerate(order):
        candidates = np.argsort(-ious[:, pred_index], kind="stable")
        matched = False
        for gt_index in candidates:
            if (
                ious[gt_index, pred_index] >= iou_threshold
                and int(gt_index) not in matched_gt
            ):
                matched_gt.add(int(gt_index))
                tp_flags[rank_index] = 1.0
                matched = True
                break
        if not matched:
            fp_flags[rank_index] = 1.0

    tp_cumulative = np.cumsum(tp_flags)
    fp_cumulative = np.cumsum(fp_flags)
    recall = tp_cumulative / total_gt
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)

    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated_precision = [
        np.max(precision[recall >= level]) if np.any(recall >= level) else 0.0
        for level in recall_levels
    ]
    return float(np.mean(interpolated_precision))


def calculate_metrics(
    annotations: list[tuple[float, float, float, float]],
    detections: list[dict[str, Any]],
    confidence_threshold: float,
) -> dict[str, Any]:
    gt, pred, scores = records_from_events(annotations, detections)

    # Operational metrics use --conf and IoU=0.50.
    tp, fp, fn = match_boxes(gt, pred, scores, confidence_threshold, 0.50)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0

    # The event list contains every post-merge prediction >= inference floor 0.001.
    ap50 = calculate_ap(gt, pred, scores, 0.50)
    iou_thresholds = np.arange(0.50, 0.96, 0.05)
    ap_values = [calculate_ap(gt, pred, scores, float(threshold)) for threshold in iou_thresholds]
    map_50_95 = float(np.mean(ap_values)) if ap_values else 0.0

    return {
        "confidence_threshold": float(confidence_threshold),
        "inference_confidence_floor": float(INFERENCE_CONFIDENCE),
        "IoU_operational": 0.50,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
        "AP50": float(ap50),
        "mAP50-95": float(map_50_95),
        "ground_truth_instances": int(len(gt)),
        "final_detections_for_AP": int(len(pred)),
    }


# -----------------------------------------------------------------------------
# YOLO inference over batches of generated spectrogram windows
# -----------------------------------------------------------------------------
def run_yolo_batch(
    model: YOLO,
    images: list[np.ndarray],
    window_metadata: list[tuple[int, float]],
    audio_duration_seconds: float,
    device_name: str,
) -> list[dict[str, Any]]:
    if not images:
        return []

    results = model.predict(
        source=images,
        conf=INFERENCE_CONFIDENCE,
        iou=YOLO_NMS_IOU,
        imgsz=256,
        batch=len(images),
        device=device_name,
        verbose=False,
        stream=False,
    )
    if len(results) != len(window_metadata):
        raise RuntimeError(
            f"YOLO returned {len(results)} results for {len(window_metadata)} windows."
        )

    batch_detections: list[dict[str, Any]] = []
    for result, (clip_index, clip_start) in zip(results, window_metadata):
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confidences = boxes.conf.detach().cpu().numpy().astype(np.float32)
        for box, confidence in zip(xyxy, confidences):
            detection = detection_from_yolo_box(
                xyxy=box,
                confidence=float(confidence),
                clip_index=clip_index,
                clip_start=clip_start,
                audio_duration_seconds=audio_duration_seconds,
            )
            if detection is not None and detection["confidence"] >= INFERENCE_CONFIDENCE:
                batch_detections.append(detection)
    return batch_detections


def process_audio_in_blocks(
    waveform: torch.Tensor,
    sample_rate: int,
    audio_duration_seconds: float,
    model: YOLO,
    device: torch.device,
    device_name: str,
) -> list[dict[str, Any]]:
    """Generate rolling-normalized patches in 10-minute blocks and infer YOLO."""
    clip_hop_frames = get_clip_hop_frames(sample_rate)
    padded_audio, n_clips, original_num_samples = pad_to_complete_clip_grid(
        waveform, sample_rate, clip_hop_frames
    )
    del waveform

    filterbank = build_linear_filterbank(sample_rate, device)
    clips_per_block = max(1, int(round(PROCESS_BLOCK_SECONDS / PATCH_HOP_SECONDS)))
    n_blocks = (n_clips + clips_per_block - 1) // clips_per_block

    context_frames = math.ceil(
        (FLOOR_WINDOW_SECONDS * sample_rate + N_FFT) / HOP_LENGTH
    )
    all_detections: list[dict[str, Any]] = []

    print(f"Audio duration: {audio_duration_seconds:.3f} s")
    print(f"Sample rate: {sample_rate} Hz; planned windows: {n_clips}")
    print(f"Processing blocks: {PROCESS_BLOCK_SECONDS:.0f} s; context: {FLOOR_WINDOW_SECONDS:.0f} s")
    print(f"Inference device: {device_name}; confidence floor: {INFERENCE_CONFIDENCE}")

    for block_number, first_clip_index in enumerate(
        range(0, n_clips, clips_per_block), start=1
    ):
        stop_clip_index = min(first_clip_index + clips_per_block, n_clips)
        first_clip_start_frame = first_clip_index * clip_hop_frames
        last_clip_start_frame = (stop_clip_index - 1) * clip_hop_frames
        last_required_frame = last_clip_start_frame + CLIP_FRAMES - 1

        stft_start_frame = max(0, first_clip_start_frame - context_frames)
        segment_start_sample = stft_start_frame * HOP_LENGTH
        segment_end_sample = min(
            padded_audio.numel(),
            last_required_frame * HOP_LENGTH + N_FFT // 2 + 1,
        )
        if segment_end_sample <= segment_start_sample:
            raise RuntimeError(f"Invalid audio segment in processing block {block_number}.")

        audio_segment = padded_audio[segment_start_sample:segment_end_sample]
        print(
            f"\nBlock {block_number}/{n_blocks}: windows "
            f"{first_clip_index + 1}-{stop_clip_index}; context segment "
            f"{segment_start_sample / sample_rate:.2f}-"
            f"{segment_end_sample / sample_rate:.2f} s"
        )

        linear_power = compute_linear_power_spectrogram(
            audio_segment, device, filterbank
        )
        db = 10.0 * torch.log10(linear_power.clamp_min(1e-10))
        sound = linear_power.sum(dim=0) > 0.0
        del linear_power, audio_segment

        pending_images: list[np.ndarray] = []
        pending_metadata: list[tuple[int, float]] = []

        def flush_batch() -> None:
            nonlocal pending_images, pending_metadata, all_detections
            if not pending_images:
                return
            all_detections.extend(
                run_yolo_batch(
                    model=model,
                    images=pending_images,
                    window_metadata=pending_metadata,
                    audio_duration_seconds=audio_duration_seconds,
                    device_name=device_name,
                )
            )
            pending_images = []
            pending_metadata = []

        for clip_index in range(first_clip_index, stop_clip_index):
            start_sample = clip_index * clip_hop_frames * HOP_LENGTH
            end_sample = start_sample + int(round(CLIP_SECONDS * sample_rate))
            features = rolling_logfloor_for_clip(
                db=db,
                sound=sound,
                clip_index=clip_index,
                clip_hop_frames=clip_hop_frames,
                clip_end_sample=end_sample,
                sample_rate=sample_rate,
                stft_start_frame=stft_start_frame,
            )

            pending_images.append(features_to_bgr_image(features))
            pending_metadata.append((clip_index, start_sample / sample_rate))

            if len(pending_images) >= INFERENCE_BATCH_SIZE:
                flush_batch()

        flush_batch()
        del db, sound
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"Detections accumulated: {len(all_detections)}")

    return all_detections


# -----------------------------------------------------------------------------
# Output helpers
# -----------------------------------------------------------------------------
def save_detections_csv(path: Path, detections: list[dict[str, Any]]) -> None:
    """Save detections as Sonic Visualiser region annotations."""
    fieldnames = ["START", "END", "EXTENT START", "EXTENT END", "LABEL"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for detection in detections:
            writer.writerow(
                {
                    "START": detection["start_time"],
                    "END": detection["end_time"],
                    "EXTENT START": detection["min_frequency"],
                    "EXTENT END": detection["max_frequency"],
                    "LABEL": detection["confidence"],
                }
            )


def save_metrics(path_json: Path, path_csv: Path, metrics: dict[str, Any]) -> None:
    with path_json.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    with path_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous YOLO vocalization detection with SauimBox preprocessing."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Original audio file.")
    parser.add_argument("--model", required=True, type=Path, help="Single YOLO .pt model. Ex: SauimBox.pt")
    parser.add_argument(
        "--conf", required=True, type=float,
        help="Operational confidence threshold for TP/FP/FN, Precision, Recall and F1.",
    )
    parser.add_argument(
        "--annotations", type=Path, default=None,
        help="Optional Sonic Visualiser CSV ground truth.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    if not args.model.is_file():
        parser.error(f"YOLO model not found: {args.model}")
    if args.annotations is not None and not args.annotations.is_file():
        parser.error(f"Annotations CSV not found: {args.annotations}")
    return args


def main() -> None:
    args = parse_args()
    output_dir = args.audio.resolve().parent / f"{args.audio.stem}{OUTPUT_SUFFIX}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading audio: {args.audio}")
    filtered_audio, sample_rate = load_and_filter_audio(args.audio)
    audio_duration_seconds = len(filtered_audio) / sample_rate
    waveform = torch.from_numpy(filtered_audio).contiguous()
    del filtered_audio

    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "0"
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    print(f"Loading YOLO model: {args.model}")
    model = YOLO(str(args.model))

    raw_detections = process_audio_in_blocks(
        waveform=waveform,
        sample_rate=sample_rate,
        audio_duration_seconds=audio_duration_seconds,
        model=model,
        device=device,
        device_name=device_name,
    )
    print(f"\nWindow-level detections (confidence >= {INFERENCE_CONFIDENCE}): {len(raw_detections)}")

    final_detections, merged_groups, duplicate_links = merge_detections_connected_components(
        raw_detections
    )
    # Keep all post-merge detections for AP50 and mAP50-95 evaluation,
    # but export only detections meeting the operational confidence threshold.
    export_detections = [
        detection
        for detection in final_detections
        if detection["confidence"] >= args.conf
    ]

    detections_csv = output_dir / "detections.csv"
    save_detections_csv(detections_csv, export_detections)

    print(f"Duplicate links accepted: {duplicate_links}")
    print(f"Merged groups: {merged_groups}")
    print(f"Final detections (post-merge): {len(final_detections)}")
    print(
        f"Detections exported (confidence >= {args.conf:.3f}): "
        f"{len(export_detections)}"
    )
    print(f"Detections CSV: {detections_csv}")

    if args.annotations is not None:
        annotations = load_sonic_visualiser_annotations(
            args.annotations, audio_duration_seconds
        )
        metrics = calculate_metrics(
            annotations=annotations,
            detections=final_detections,
            confidence_threshold=float(args.conf),
        )
        metrics["audio"] = str(args.audio.resolve())
        metrics["model"] = str(args.model.resolve())
        metrics["annotations"] = str(args.annotations.resolve())
        metrics["merged_groups"] = int(merged_groups)
        metrics["duplicate_links_accepted"] = int(duplicate_links)

        metrics_json = output_dir / "metrics.json"
        metrics_csv = output_dir / "metrics.csv"
        save_metrics(metrics_json, metrics_csv, metrics)

        print("\nEVALUATION RESULTS")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")
        print(f"Metrics JSON: {metrics_json}")
        print(f"Metrics CSV: {metrics_csv}")

    print(f"\nAll outputs: {output_dir}")


if __name__ == "__main__":
    main()
