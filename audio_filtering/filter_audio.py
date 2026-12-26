#!/usr/bin/env python3

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


def load_audio(filepath, sr=32000):
    """
    Load audio as mono, resample to 32 kHz, and apply a 4th-order
    Butterworth band-pass filter from 5 to 10 kHz using zero-phase filtering.
    """
    y, sr = librosa.load(filepath, sr=sr, mono=True)

    sos = signal.butter(
        N=4,
        Wn=[5000.0, 10000.0],
        btype="bandpass",
        fs=sr,
        output="sos",
    )

    y = signal.sosfiltfilt(sos, y, axis=0)

    return y, sr


def main():
    parser = argparse.ArgumentParser(
        description="Apply a 5–10 kHz Butterworth band-pass filter to an audio file."
    )
    parser.add_argument("audio", type=Path, help="Input audio file")
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    audio_filtered, sr = load_audio(args.audio)

    output_path = args.audio.with_name(
        f"{args.audio.stem}_filtered.wav"
    )

    sf.write(output_path, audio_filtered, sr)

    print(f"Filtered audio saved to: {output_path}")
    print(f"Sample rate: {sr} Hz")


if __name__ == "__main__":
    main()
