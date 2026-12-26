#!/usr/bin/env python3
"""Generate 3 s linear-filterbank spectrogram patches with BirdBox-style rolling log-floor.

The linear filterbank spans 50 Hz to 15 kHz. YOLO labels use the same linear
frequency interval so their vertical coordinates remain aligned.

The rolling normalization follows BirdBox's log-floor method:
- per-band 20th percentile over up to 60 s ending at the end of each clip;
- digital-silence frames are excluded from the floor estimate;
- values from -3 to +45 dB relative to the floor are mapped to [0, 100].
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as torchF
import torchaudio
import torchaudio.functional as audioF
from PIL import Image


# -----------------------------------------------------------------------------
# Spectrogram parameters
# -----------------------------------------------------------------------------
TARGET_SR = 32_000
N_FFT = 2_048
WIN_LENGTH = 2_048
HOP_LENGTH = 375                 # BirdBox frame grid: about 11.72 ms
N_FILTERS = 256                 # 256 linear frequency filters
F_MIN = 50.0                    # Lower frequency limit in Hz
F_MAX = 15_000.0                # Upper frequency limit in Hz

CLIP_SECONDS = 3.0
DEFAULT_PATCH_HOP_SECONDS = 1.5
# At 32 kHz with a 375-sample STFT hop, 3 s contain exactly 256 frames.
CLIP_FRAMES = int(CLIP_SECONDS * TARGET_SR / HOP_LENGTH)

FLOOR_WINDOW_SECONDS = 60.0
FLOOR_PERCENTILE = 20.0
FLOOR_LOW_DB = -3.0
FLOOR_HIGH_DB = 45.0

# Process a long recording in consecutive blocks. Each block also loads the
# preceding FLOOR_WINDOW_SECONDS as context for the rolling normalization.
PROCESS_BLOCK_SECONDS = 600.0

# With center=True, frame m is centered at m * HOP_LENGTH. Its analysis
# window therefore starts N_FFT // 2 samples before that center.
FRAME_ORIGIN = -(N_FFT // 2)

DEFAULT_CMAP = "inferno"


def make_flattop_window(length: int, *, device: torch.device) -> torch.Tensor:
    """Periodic 5-term flat-top window, matching scipy/librosa 'flattop'."""
    n = torch.arange(length, dtype=torch.float32, device=device)
    phase = (2.0 * math.pi * n) / length
    return (
        0.21557895
        - 0.41663158 * torch.cos(phase)
        + 0.277263158 * torch.cos(2.0 * phase)
        - 0.083578947 * torch.cos(3.0 * phase)
        + 0.006947368 * torch.cos(4.0 * phase)
    )


def load_audio_mono(path: Path, target_sr: int) -> tuple[torch.Tensor, int, int]:
    """Load audio, mix to mono and resample. Returns audio, SR, original sample count at target SR."""
    waveform, sr = torchaudio.load(str(path))
    if waveform.numel() == 0:
        raise ValueError(f"Audio file is empty: {path}")

    waveform = waveform.mean(dim=0).to(torch.float32)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
        sr = target_sr

    original_num_samples = int(waveform.numel())

    # The scale cancels in log-floor subtraction; this scale follows BirdBox's
    # preprocessing and keeps the 1e-10 power floor far below normal signal.
    waveform = waveform * float(2**31)
    return waveform.contiguous(), sr, original_num_samples


def get_clip_hop_frames(hop_seconds: float, sample_rate: int = TARGET_SR) -> int:
    """Convert the forward step between 3 s patches into STFT frames."""
    if not 0.0 < hop_seconds <= CLIP_SECONDS:
        raise ValueError(
            f"hop-length must be strictly greater than 0 and at most "
            f"{CLIP_SECONDS:g} seconds; got {hop_seconds}"
        )

    frames = round(hop_seconds * sample_rate / HOP_LENGTH)
    return max(1, int(frames))


def pad_to_complete_clip_grid(
    audio: torch.Tensor,
    sr: int,
    clip_hop_frames: int,
    clip_seconds: float = CLIP_SECONDS,
) -> tuple[torch.Tensor, int, int]:
    """Right-pad so the final 3 s window containing real audio is complete."""
    clip_samples = int(round(clip_seconds * sr))
    n_samples = int(audio.numel())

    if n_samples <= 0:
        raise ValueError("Audio contains no samples")

    hop_samples = clip_hop_frames * HOP_LENGTH
    extra = max(0, n_samples - clip_samples)
    n_hops = (extra + hop_samples - 1) // hop_samples
    n_clips = n_hops + 1
    target_samples = (n_clips - 1) * hop_samples + clip_samples

    padded = torchF.pad(audio, (0, max(0, target_samples - n_samples)))
    return padded, n_clips, n_samples


def build_linear_filterbank(
    sample_rate: int,
    n_fft: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 256 linearly spaced filters spanning F_MIN to F_MAX."""
    if F_MAX > sample_rate / 2.0:
        raise ValueError(
            f"F_MAX ({F_MAX:g} Hz) cannot exceed Nyquist ({sample_rate / 2.0:g} Hz)"
        )

    fb = audioF.linear_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=F_MIN,
        f_max=F_MAX,
        n_filter=N_FILTERS,
        sample_rate=sample_rate,
    ).to(device)

    # Shape: [frequency_bins, 256]; transpose @ STFT power gives [256, frames].
    return fb


def compute_linear_power_spectrogram(
    audio: torch.Tensor,
    sample_rate: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 256-band linear-filterbank power with a centered STFT time grid."""
    audio = audio.to(device)

    # Center each STFT frame at t = frame_index * HOP_LENGTH / sample_rate.
    # PyTorch supplies N_FFT // 2 samples of reflected padding at both ends.
    # No manually constructed prefix is needed.
    window = make_flattop_window(WIN_LENGTH, device=device)
    stft = torch.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )

    power = stft.abs().square()
    fb = build_linear_filterbank(sample_rate, N_FFT, device)
    linear_power = fb.T @ power

    if linear_power.shape[0] != N_FILTERS:
        raise RuntimeError(
            f"Expected {N_FILTERS} linear bands, got {linear_power.shape[0]}"
        )

    return linear_power, fb


def rolling_logfloor_for_clip(
    db: torch.Tensor,
    sound: torch.Tensor,
    clip_index: int,
    clip_hop_frames: int,
    clip_end_sample: int,
    sample_rate: int,
    stft_start_frame: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize one clip using the preceding 60 s of a block-local STFT."""
    floor_window_samples = int(round(FLOOR_WINDOW_SECONDS * sample_rate))

    # These are global STFT-frame indices, anchored at the start of the
    # original recording (not at the start of the current processing block).
    hi_global = (clip_end_sample - N_FFT - FRAME_ORIGIN) // HOP_LENGTH + 1
    lo_numerator = clip_end_sample - floor_window_samples - FRAME_ORIGIN
    lo_global = max(0, -((-lo_numerator) // HOP_LENGTH))  # ceil(... / HOP_LENGTH)

    # Convert global frame indices to indices in this block's STFT tensor.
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

    # Exclude digitally silent frames from the percentile, as in BirdBox.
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
    features = features.clamp(0.0, 100.0)

    return features, floor.squeeze(1)



def load_sonic_visualiser_annotations(csv_path: Path) -> list[tuple[float, float, float, float]]:
    """Read Sonic Visualiser regions as (time_start, time_end, freq_low, freq_high)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Labels CSV not found: {csv_path}")

    annotations: list[tuple[float, float, float, float]] = []
    required_columns = ("START", "END", "EXTENT START", "EXTENT END")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Labels CSV has no header: {csv_path}")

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
                time_start, time_end, freq_low, freq_high = map(
                    float, raw_values
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Non-numeric annotation at CSV line {row_number}: {raw_values}"
                ) from exc

            if not all(math.isfinite(value) for value in (time_start, time_end, freq_low, freq_high)):
                raise ValueError(f"Non-finite annotation value at CSV line {row_number}")
            if time_end <= time_start:
                raise ValueError(
                    f"END must be greater than START at CSV line {row_number}"
                )
            if freq_high <= freq_low:
                raise ValueError(
                    f"EXTENT END must be greater than EXTENT START at CSV line {row_number}"
                )

            annotations.append((time_start, time_end, freq_low, freq_high))

    print(f"Loaded {len(annotations)} annotations from: {csv_path}")
    return annotations


def annotations_to_yolo_lines(
    annotations: list[tuple[float, float, float, float]],
    patch_start_seconds: float,
    audio_duration_seconds: float,
    sample_rate: int,
) -> list[str]:
    """Clip time-frequency boxes to one patch and convert them to YOLO xywh."""
    # torchaudio.linear_fbanks places N_FILTERS filter centers at equally
    # spaced points in the linear-Hz interval [F_MIN, F_MAX], excluding its edges.
    filter_spacing_hz = (F_MAX - F_MIN) / (N_FILTERS + 1)

    patch_end_seconds = min(
        patch_start_seconds + CLIP_SECONDS,
        audio_duration_seconds,
    )
    if patch_end_seconds <= patch_start_seconds:
        return []

    lines: list[str] = []
    for time_start, time_end, freq_low, freq_high in annotations:
        # Clip the annotation to the current 3 s patch and real (non-padded) audio.
        clipped_t0 = max(time_start, patch_start_seconds, 0.0)
        clipped_t1 = min(time_end, patch_end_seconds)
        if clipped_t1 <= clipped_t0:
            continue

        # Clip annotation frequencies to the same range used by the linear filterbank.
        clipped_f0 = max(F_MIN, freq_low)
        clipped_f1 = min(F_MAX, freq_high)
        if clipped_f1 <= clipped_f0:
            continue

        # X grows left-to-right in time. Y grows top-to-bottom in the image,
        # matching render_patch()'s flipud(). Linear filter centers are evenly
        # spaced in Hz, from center 1 through center N_FILTERS.
        x0 = (clipped_t0 - patch_start_seconds) / CLIP_SECONDS
        x1 = (clipped_t1 - patch_start_seconds) / CLIP_SECONDS
        y0 = (
            N_FILTERS + 0.5 - (clipped_f1 - F_MIN) / filter_spacing_hz
        ) / N_FILTERS
        y1 = (
            N_FILTERS + 0.5 - (clipped_f0 - F_MIN) / filter_spacing_hz
        ) / N_FILTERS
        y0 = min(1.0, max(0.0, y0))
        y1 = min(1.0, max(0.0, y1))

        x_center = (x0 + x1) / 2.0
        y_center = (y0 + y1) / 2.0
        box_width = x1 - x0
        box_height = y1 - y0

        if box_width <= 0.0 or box_height <= 0.0:
            continue

        # One class only: 0 = sauim_call.
        lines.append(
            f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )

    return lines


def save_yolo_labels(
    annotations: list[tuple[float, float, float, float]],
    labels_dir: Path,
    patch_name: str,
    patch_start_seconds: float,
    audio_duration_seconds: float,
    sample_rate: int,
) -> int:
    """Write a YOLO label file for a patch; empty file means no sauim call."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    lines = annotations_to_yolo_lines(
        annotations=annotations,
        patch_start_seconds=patch_start_seconds,
        audio_duration_seconds=audio_duration_seconds,
        sample_rate=sample_rate,
    )
    label_path = labels_dir / f"{patch_name}.txt"
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)

def render_patch(
    features: torch.Tensor,
    output_path: Path,
    cmap_name: str = DEFAULT_CMAP,
) -> None:
    """Save the native 256x256 feature patch, flipping frequency to image coordinates."""
    if features.shape != (N_FILTERS, CLIP_FRAMES):
        raise ValueError(f"Unexpected patch shape: {tuple(features.shape)}")

    # Time is already represented by exactly 256 STFT frames over 3 seconds;
    # do not interpolate the temporal axis before writing the image.
    image_array = (features.clamp(0, 100) / 100.0).cpu().numpy()
    image_array = np.flipud(image_array)

    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgb = (cmap(image_array)[..., :3] * 255.0).round().astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(output_path, format="PNG", optimize=True)


def generate_patches(
    audio_path: Path,
    output_dir: Path,
    patch_hop_seconds: float = DEFAULT_PATCH_HOP_SECONDS,
    labels_csv: Path | None = None,
    cmap_name: str = DEFAULT_CMAP,
    device_name: str = "auto",
) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Input audio not found: {audio_path}")

    clip_hop_frames = get_clip_hop_frames(patch_hop_seconds, TARGET_SR)
    effective_step_seconds = clip_hop_frames * HOP_LENGTH / TARGET_SR
    effective_overlap_seconds = max(0.0, CLIP_SECONDS - effective_step_seconds)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    # The waveform stays on CPU. Only one processing block at a time is sent
    # to the selected device for STFT and filterbank computation.
    audio, sr, original_num_samples = load_audio_mono(audio_path, TARGET_SR)
    audio_duration_seconds = original_num_samples / sr
    annotations = load_sonic_visualiser_annotations(labels_csv) if labels_csv else None

    # Keep outputs from different recordings separate. The audio filename stem
    # becomes the recording-specific directory name.
    recording_output_dir = output_dir / audio_path.stem
    patches_dir = recording_output_dir / "patches"
    labels_dir = recording_output_dir / "labels"

    padded_audio, n_clips, _ = pad_to_complete_clip_grid(
        audio, sr, clip_hop_frames=clip_hop_frames
    )
    del audio

    print(f"Audio: {audio_path}")
    print(f"Sample rate: {sr} Hz")
    print(f"Original duration: {original_num_samples / sr:.3f} s")
    print(f"Padded duration: {padded_audio.numel() / sr:.3f} s")
    print(f"Patch duration: {CLIP_SECONDS:.3f} s")
    print(f"Requested hop between patches: {patch_hop_seconds:.3f} s")
    print(f"Effective hop between patches: {effective_step_seconds:.3f} s")
    print(f"Effective overlap: {effective_overlap_seconds:.3f} s")
    print(f"Planned windows: {n_clips}")
    print(f"Processing block: {PROCESS_BLOCK_SECONDS:.1f} s")
    print(f"Rolling-normalization context: {FLOOR_WINDOW_SECONDS:.1f} s")
    print(f"Device: {device}")

    patches_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    clips_per_block = max(1, int(round(PROCESS_BLOCK_SECONDS / effective_step_seconds)))
    n_blocks = (n_clips + clips_per_block - 1) // clips_per_block

    # Include slightly more than 60 s so the earliest clip in each block has
    # every STFT frame needed by its rolling log-floor calculation.
    context_frames = math.ceil(
        (FLOOR_WINDOW_SECONDS * sr + N_FFT) / HOP_LENGTH
    )

    for block_number, first_clip_index in enumerate(
        range(0, n_clips, clips_per_block), start=1
    ):
        stop_clip_index = min(first_clip_index + clips_per_block, n_clips)
        first_clip_start_frame = first_clip_index * clip_hop_frames
        last_clip_start_frame = (stop_clip_index - 1) * clip_hop_frames
        last_required_frame = last_clip_start_frame + CLIP_FRAMES - 1

        # The segment starts on the original STFT frame grid. Its 60 s history
        # is context only; patches are emitted only for this block's clip range.
        stft_start_frame = max(0, first_clip_start_frame - context_frames)
        segment_start_sample = stft_start_frame * HOP_LENGTH

        # Include the complete analysis window of the final required frame.
        # At the end of the recording, retain the original global right edge so
        # torch.stft applies the same reflect padding as in whole-file STFT.
        segment_end_sample = min(
            padded_audio.numel(),
            last_required_frame * HOP_LENGTH + N_FFT // 2 + 1,
        )
        audio_segment = padded_audio[segment_start_sample:segment_end_sample]

        print(
            f"\nBlock {block_number}/{n_blocks}: "
            f"patches {first_clip_index + 1}-{stop_clip_index}; "
            f"audio context {segment_start_sample / sr:.2f}-"
            f"{segment_end_sample / sr:.2f} s"
        )

        linear_power, filterbank = compute_linear_power_spectrogram(
            audio_segment, sr, device
        )
        db = 10.0 * torch.log10(linear_power.clamp_min(1e-10))
        sound = linear_power.sum(dim=0) > 0.0
        del linear_power, filterbank, audio_segment

        print(
            f"Linear spectrogram block shape: {tuple(db.shape)} "
            f"(frequency range: {F_MIN:g}-{F_MAX:g} Hz)"
        )

        for clip_index in range(first_clip_index, stop_clip_index):
            start_sample = clip_index * clip_hop_frames * HOP_LENGTH
            end_sample = start_sample + int(round(CLIP_SECONDS * sr))

            features, _floor = rolling_logfloor_for_clip(
                db=db,
                sound=sound,
                clip_index=clip_index,
                clip_hop_frames=clip_hop_frames,
                clip_end_sample=end_sample,
                sample_rate=sr,
                stft_start_frame=stft_start_frame,
            )

            # Keep patch names and temporal indices global across all blocks.
            patch_name = f"{audio_path.stem.lower()}_{clip_index + 1:06d}"
            image_name = f"{patch_name}.png"
            render_patch(features, patches_dir / image_name, cmap_name=cmap_name)

            if annotations is not None:
                n_boxes = save_yolo_labels(
                    annotations=annotations,
                    labels_dir=labels_dir,
                    patch_name=patch_name,
                    patch_start_seconds=start_sample / sr,
                    audio_duration_seconds=audio_duration_seconds,
                    sample_rate=sr,
                )
            else:
                # No annotation CSV means this recording is intentionally unlabeled
                # for sauim calls: create an empty YOLO file (negative sample).
                empty_label = labels_dir / f"{patch_name}.txt"
                empty_label.write_text("", encoding="utf-8")
                n_boxes = 0

            print(
                f"Saved patches/{image_name} and labels/{patch_name}.txt "
                f"[{start_sample / sr:.2f}, {end_sample / sr:.2f}] s; boxes={n_boxes}"
            )

        # Release block tensors before loading the next block onto the GPU.
        del db, sound
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nDone. Patches saved in: {patches_dir}")
    print(f"YOLO labels saved in: {labels_dir}")
    print(f"Recording output directory: {recording_output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SauimBox 3 s linear spectrogram patches (50 Hz-15 kHz) and optional YOLO labels."
    )
    parser.add_argument(
        "audio",
        help="Input WAV/audio file (required).",
    )
    parser.add_argument(
        "--output-dir",
        default="spectrogram_patches",
        help=(
            "Base output directory; each audio is saved under "
            "<output-dir>/<audio-name>/{patches,labels} "
            "(default: spectrogram_patches)"
        ),
    )
    parser.add_argument(
        "--hop-length",
        type=float,
        default=DEFAULT_PATCH_HOP_SECONDS,
        help=(
            "Forward step between consecutive 3 s patches, in seconds "
            f"(0 < hop-length <= {CLIP_SECONDS:g}; default: {DEFAULT_PATCH_HOP_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--labels",
        "--labels-csv",
        dest="labels_csv",
        type=Path,
        default=None,
        help="Optional Sonic Visualiser CSV with time/frequency bounding boxes.",
    )
    args = parser.parse_args()
    if not 0.0 < args.hop_length <= CLIP_SECONDS:
        parser.error(
            f"--hop-length must be strictly greater than 0 and at most {CLIP_SECONDS:g} seconds"
        )
    return args

if __name__ == "__main__":
    args = parse_args()
    generate_patches(
        audio_path=Path(args.audio),
        output_dir=Path(args.output_dir),
        patch_hop_seconds=args.hop_length,
        labels_csv=args.labels_csv,
    )
