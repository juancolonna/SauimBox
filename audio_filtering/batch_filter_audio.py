#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
FILTER_SCRIPT = BASE_DIR / "filter_audio.py"

AUDIO_PATTERNS = [
    "audio/INPA/*.wav",
    "audio/Parque do Mindú/Mindu_Saguinus_bicolor_*.wav",
    "audio/Negative_classes/*.wav",
    "audio/CIGS/*.wav",
]


def main():
    if not FILTER_SCRIPT.is_file():
        raise FileNotFoundError(f"Filter script not found: {FILTER_SCRIPT}")

    audio_files = []

    for pattern in AUDIO_PATTERNS:
        audio_files.extend(sorted(BASE_DIR.glob(pattern)))

    # Do not process files that have already been filtered.
    audio_files = [
        path for path in audio_files
        if not path.stem.endswith("_filtered")
    ]

    if not audio_files:
        print("No audio files found.")
        return

    print(f"Found {len(audio_files)} audio files. Starting filtering...\n")

    failed = []

    for index, audio_path in enumerate(audio_files, start=1):
        print(f"[{index}/{len(audio_files)}] {audio_path.relative_to(BASE_DIR)}")

        result = subprocess.run(
            [sys.executable, str(FILTER_SCRIPT), str(audio_path)],
            cwd=BASE_DIR,
        )

        if result.returncode != 0:
            failed.append(audio_path)
            print(f"ERROR filtering: {audio_path}\n")

    print("\nFiltering finished.")
    print(f"Successful: {len(audio_files) - len(failed)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFiles with errors:")
        for path in failed:
            print(f"  - {path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
