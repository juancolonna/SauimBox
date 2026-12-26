
from ultralytics import YOLO

# Build YOLO11s architecture from scratch (random initialization)
model = YOLO("yolo11s.yaml")

results = model.train(
    data="SauimDataset/sauim.yaml",

    epochs=200,
    imgsz=256,
    batch=16,
    device=0,
    workers=4,

    pretrained=False,

    optimizer="AdamW",
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,

    warmup_epochs=3,
    cos_lr=True,

    patience=30,

    # No image augmentation
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.0,
    flipud=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,

    name="yolo11s_scratch_v1_train",

    seed=42,
    plots=True
)

print("Best model:", model.trainer.best)
