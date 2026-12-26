from ultralytics import YOLO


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
    mosaic=0.0,
    mixup=0.2,
    fliplr=0.0,
    flipud=0.0,
    degrees=0.0,
    translate=0.05,
    scale=0.05,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.2,

    name="justbird_linear_v1_train_augmentations_v1",

    seed=42,
    plots=True
)

print("Best model:", model.trainer.best)
