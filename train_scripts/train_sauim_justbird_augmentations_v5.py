from ultralytics import YOLO
import albumentations as A

augmentations = [
    A.CoarseDropout(
        num_holes_range=(1, 4),
        hole_height_range=(4, 16),
        hole_width_range=(4, 16),
        fill=0,
        p=0.15
    ),

    # Frequency masking: faixas verticais
    A.CoarseDropout(
        num_holes_range=(1, 2),
        hole_height_range=(12, 32),
        hole_width_range=(256, 256),
        fill=0,
        p=0.5
    ),

    # Time masking: faixas horizontais
    A.CoarseDropout(
        num_holes_range=(1, 2),
        hole_height_range=(256, 256),
        hole_width_range=(12, 32),
        fill=0,
        p=0.5
    ),

    A.GaussNoise(
        std_range=(0.01, 0.04),
        p=0.20
    )
]

# Load pretrained acoustic detector
model = YOLO("models/Just-Bird_fp32.pt")

# Fine-tuning
results = model.train(
    data="SauimDataset/sauim.yaml",

    epochs=200,
    imgsz=256,
    batch=16,
    device=0,
    workers=4,

    optimizer="AdamW",
    lr0=0.01,
    weight_decay=0.0005,

    patience=30,

    # Disable image augmentation initially
    mosaic=0.1,
    close_mosaic=160,
    mixup=0.2,
    fliplr=0.1,
    flipud=0.1,
    degrees=0.0,
    translate=0.05,
    scale=0.05,
    hsv_h=0.05,
    hsv_s=0.05,
    hsv_v=0.2,

    augmentations=augmentations,

    name="justbird_linear_v1_train_augmentations_v5",

    seed=42,
    plots=True
)

print("Best model:", model.trainer.best)
