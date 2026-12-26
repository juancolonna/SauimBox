
import subprocess
import sys

scripts = [
    "train_scripts/train_sauim_justbird.py",
    "train_scripts/train_sauim_justbird_augmentations_v1.py",
    "train_scripts/train_sauim_justbird_augmentations_v2.py",
    "train_scripts/train_sauim_justbird_augmentations_v3.py",
    "train_scripts/train_sauim_justbird_augmentations_v4.py",
    "train_scripts/train_sauim_justbird_augmentations_v5.py",
    "train_scripts/train_sauim_yolo11s.py",
    "train_scripts/train_sauim_yolo12n.py",
    "train_scripts/train_sauim_yolo12s.py",
    "train_scripts/train_sauim_yolo12m.py",
    "train_scripts/train_sauim_yolo26n.py",
    "train_scripts/train_sauim_yolo26s.py",
    "train_scripts/train_sauim_yolo26m.py",
]

for script in scripts:
    print(f"\n{'=' * 60}")
    print(f"Executing: {script}")
    print(f"{'=' * 60}\n")

    subprocess.run(
        [sys.executable, script],
        check=True
    )

print("\nAll training scripts completed successfully!")
