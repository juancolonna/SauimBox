
import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()

parser.add_argument("--model", required=True, help="Path to best.pt")
parser.add_argument("--conf", type=float, required=True, help="Confidence selected from the training BoxF1_curve")
parser.add_argument("--name", required=True, help="Name for the experiment")

args = parser.parse_args()
print(args)

# Load model
model = YOLO(args.model)

# Dataset YAML
data_yaml = "SauimDataset/sauim.yaml"

# Evaluate on test split

metrics = model.val(
    data=str(data_yaml),
    split="test",
    imgsz=256,
    batch=8,
    device=0,
    conf=args.conf,
    seed=42,
    plots=True,
    name=f'{args.name}_{args.conf}',
)

print(f"\nConfidence: {args.conf}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")
