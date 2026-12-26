#!/usr/bin/env python3

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Diretório raiz do projeto SauimBox
BASE_DIR = Path(__file__).resolve().parent.parent

GENERATOR = BASE_DIR / "build_dataset_scripts/spectrogram_patches_generator.py"
DATASET_DIR = BASE_DIR / "SauimDataset"

# Percentage of the final patches from each training recording assigned to val.
VALIDATION_PERCENTAGE = 0.30


# Each entry defines: audio file, annotation CSV (or None), hop length,
# and dataset split. All images and labels are stored directly in split folders.
JOBS = [
    # TRAIN: positive Sauim recordings
    ("audio/INPA/Sauim_INPA_filtered.wav", "audio/INPA/Sauim_INPA.csv", 0.5, "train"),

    # TRAIN: negative recordings
    ("audio/Negative_classes/Anthrophony_filtered.wav", None, 1.5, "train"),
    ("audio/Negative_classes/Anurans_filtered.wav", None, 1.5, "train"),
    ("audio/Negative_classes/Background_filtered.wav", None, 1.5, "train"),
    ("audio/Negative_classes/Birds_filtered.wav", None, 1.5, "train"),
    ("audio/Negative_classes/Geophony_filtered.wav", None, 1.5, "train"),
    ("audio/Negative_classes/Soundsacape_filtered.wav", None, 1.5, "train"),

    # TEST: Parque do Mindu recordings
    ("audio/Parque do Mindú/Mindu_S.bicolor_filtered.wav", "audio/Parque do Mindú/Mindu_S.bicolor_filtered.csv", 1.5, "test"),
]


def main():
    if not GENERATOR.is_file():
        raise FileNotFoundError(f"Generator not found: {GENERATOR}")

    # Check all inputs before starting, so a missing file does not leave
    # a partially generated dataset.
    for audio_rel, labels_rel, _hop, _split in JOBS:
        audio_path = BASE_DIR / audio_rel
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if labels_rel is not None:
            labels_path = BASE_DIR / labels_rel
            if not labels_path.is_file():
                raise FileNotFoundError(f"Annotation CSV not found: {labels_path}")

    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Total recordings: {len(JOBS)}")
    print(f"Validation percentage per training recording: "
          f"{VALIDATION_PERCENTAGE:.0%}")

    with tempfile.TemporaryDirectory(prefix="sauim_patches_") as temp_dir:
        temp_root = Path(temp_dir)

        for index, (audio_rel, labels_rel, hop, original_split) in enumerate(JOBS, 1):
            audio_path = BASE_DIR / audio_rel
            output_dir = temp_root / f"job_{index:02d}"

            command = [
                sys.executable,
                str(GENERATOR),
                str(audio_path),
                "--output-dir", str(output_dir),
                "--hop-length", str(hop),
            ]

            if labels_rel is not None:
                command.extend(["--labels", str(BASE_DIR / labels_rel)])

            print(f"\n[{index}/{len(JOBS)}] {audio_rel}")
            print(f"  Original split: {original_split}")
            print(f"  Hop length: {hop} s")

            result = subprocess.run(command, cwd=BASE_DIR)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Patch generation failed for {audio_rel} "
                    f"(exit code {result.returncode})"
                )

            generated_recording_dir = output_dir / audio_path.stem
            generated_images = generated_recording_dir / "patches"
            generated_labels = generated_recording_dir / "labels"

            if not generated_images.is_dir() or not generated_labels.is_dir():
                raise RuntimeError(
                    f"Expected patches/ and labels/ were not created for {audio_rel}"
                )

            image_files = sorted(generated_images.glob("*.png"))
            label_files = sorted(generated_labels.glob("*.txt"))

            # Every patch must have a matching label file, including empty labels.
            labels_by_stem = {label.stem: label for label in label_files}
            if len(image_files) != len(label_files):
                raise RuntimeError(
                    f"Image/label count mismatch for {audio_rel}: "
                    f"{len(image_files)} images and {len(label_files)} labels"
                )

            missing_labels = [
                image.stem for image in image_files
                if image.stem not in labels_by_stem
            ]
            if missing_labels:
                raise RuntimeError(
                    f"Missing label files for {audio_rel}: {missing_labels[:5]}"
                )

            # For each TRAIN recording, send its final 30% of patches to val.
            # TEST recordings remain entirely in test.
            validation_count = 0
            if original_split == "train" and image_files:
                validation_count = math.ceil(
                    len(image_files) * VALIDATION_PERCENTAGE
                )
            validation_start = len(image_files) - validation_count

            copied_train = 0
            copied_val = 0
            copied_test = 0

            for patch_index, image_file in enumerate(image_files):
                if original_split == "train":
                    split = "val" if patch_index >= validation_start else "train"
                else:
                    split = original_split

                destination_images = DATASET_DIR / "images" / split
                destination_labels = DATASET_DIR / "labels" / split
                destination_images.mkdir(parents=True, exist_ok=True)
                destination_labels.mkdir(parents=True, exist_ok=True)

                label_file = labels_by_stem[image_file.stem]
                shutil.copy2(image_file, destination_images / image_file.name)
                shutil.copy2(label_file, destination_labels / label_file.name)

                if split == "train":
                    copied_train += 1
                elif split == "val":
                    copied_val += 1
                elif split == "test":
                    copied_test += 1

            print(f"  Generated patches: {len(image_files)}")
            if original_split == "train":
                print(f"  Copied to train: {copied_train}")
                print(f"  Copied to val (last 30%): {copied_val}")
            else:
                print(f"  Copied to test: {copied_test}")

    print("\nDataset generation completed successfully.")
    print(f"Images: {DATASET_DIR / 'images'}")
    print(f"Labels: {DATASET_DIR / 'labels'}")


if __name__ == "__main__":
    main()
