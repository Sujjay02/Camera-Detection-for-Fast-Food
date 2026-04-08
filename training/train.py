"""
train.py — Fine-tune YOLOv8 on your fast food kitchen dataset.

Supports two workflows:
  1. Fine-tune from a public Roboflow dataset (recommended first step)
  2. Fine-tune from your own labeled footage

Usage
-----
  # Download a public dataset from Roboflow and train:
  python train.py --roboflow --workspace MY_WORKSPACE --project fast-food-kitchen --version 1

  # Train on your own annotated dataset:
  python train.py --data data/dataset.yaml --epochs 50 --imgsz 640

  # Resume an interrupted run:
  python train.py --resume runs/detect/train/weights/last.pt

Requirements
------------
  pip install ultralytics roboflow
"""

import argparse
import os
import sys
from pathlib import Path


def train_from_yaml(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "runs/fastfood",
    name: str = "train",
    resume: str = None,
):
    from ultralytics import YOLO

    if resume:
        print(f"[Train] Resuming from {resume}")
        model = YOLO(resume)
        model.train(resume=True)
        return

    print(f"[Train] Base model : {base_model}")
    print(f"[Train] Dataset    : {data_yaml}")
    print(f"[Train] Epochs     : {epochs}")
    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=10,
        cache=True,
        workers=4,
        verbose=True,
        # Augmentation — important for kitchen environments
        degrees=10.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )
    print(f"\n[Train] Done! Best weights: {results.save_dir}/weights/best.pt")
    print(f"[Train] To run the dashboard with your model:")
    print(f"  python app.py --model {results.save_dir}/weights/best.pt")
    return results


def download_roboflow_dataset(workspace: str, project: str, version: int, api_key: str = None):
    """
    Download a dataset from Roboflow Universe.

    Recommended public datasets for fast food:
    - Search roboflow.com/universe for: "kitchen", "food preparation",
      "restaurant", "cooking activity"

    Popular starting points:
    - roboflow-universe: food-detection-eoh3x (food items)
    - roboflow-universe: kitchen-safety-detection
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Install roboflow: pip install roboflow")
        sys.exit(1)

    if not api_key:
        api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("\nYou need a Roboflow API key.")
        print("1. Sign up at roboflow.com (free)")
        print("2. Get your API key from app.roboflow.com/settings/api")
        print("3. Set env var: export ROBOFLOW_API_KEY=your_key")
        print("   or pass --api-key YOUR_KEY\n")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8")
    return dataset.location + "/data.yaml"


def create_dataset_yaml_template(output_path: str = "data/dataset.yaml"):
    """
    Creates a template dataset.yaml for your own labeled data.

    Label your videos with:
    - Roboflow Annotate (free, browser-based) — roboflow.com
    - CVAT (open source) — cvat.ai
    - Label Studio (open source) — labelstud.io

    Recommended classes for fast food productivity:
    """
    template = """# Fast Food CV Dataset Configuration
# Place your images in data/images/ and labels in data/labels/
# Labels should be in YOLOv8 format (class cx cy w h, normalized)

path: ./data          # dataset root
train: images/train
val:   images/val
test:  images/test    # optional

# Number of classes
nc: 12

# Class names — customize to your kitchen setup
names:
  0: person_idle
  1: person_cooking
  2: person_assembling
  3: person_packaging
  4: person_serving

  # Food items — add specific items for your restaurant
  5: food_raw
  6: food_cooking
  7: food_assembled
  8: food_packaged
  9: food_ready

  # Equipment / stations
  10: grill_station
  11: assembly_station

# ── Notes ──────────────────────────────────────────────────────────────────
# For activity recognition (person states), consider labeling videos at
# 1-2 fps to reduce annotation effort. Each frame is a training sample.
#
# Minimum recommended dataset size:
#   - ~500 labeled frames per class for decent accuracy
#   - ~2000+ frames per class for production quality
#
# Data collection tips:
#   - Capture across different times of day (lighting changes)
#   - Include both peak and quiet periods
#   - Capture from the same camera angle you'll deploy at
#   - Balance classes (similar number of examples per class)
"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(template)
    print(f"[Template] Dataset YAML written to: {output_path}")
    return output_path


def evaluate_model(model_path: str, data_yaml: str):
    """Run validation and print metrics."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, verbose=True)
    print(f"\n[Eval] mAP50    : {metrics.box.map50:.3f}")
    print(f"[Eval] mAP50-95 : {metrics.box.map:.3f}")
    return metrics


# ─────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for fast food CV")
    subparsers = parser.add_subparsers(dest="command")

    # Train from YAML
    p_train = subparsers.add_parser("train", help="Train from a data.yaml")
    p_train.add_argument("--data",       required=True, help="Path to dataset.yaml")
    p_train.add_argument("--model",      default="yolov8n.pt", help="Base model (n/s/m/l/x)")
    p_train.add_argument("--epochs",     type=int, default=50)
    p_train.add_argument("--imgsz",      type=int, default=640)
    p_train.add_argument("--batch",      type=int, default=16)
    p_train.add_argument("--resume",     help="Resume from checkpoint")

    # Download from Roboflow
    p_rf = subparsers.add_parser("roboflow", help="Download dataset from Roboflow")
    p_rf.add_argument("--workspace", required=True)
    p_rf.add_argument("--project",   required=True)
    p_rf.add_argument("--version",   type=int, default=1)
    p_rf.add_argument("--api-key",   default=None)
    p_rf.add_argument("--then-train", action="store_true", help="Train immediately after download")

    # Create template
    p_tpl = subparsers.add_parser("template", help="Create dataset.yaml template")
    p_tpl.add_argument("--output", default="data/dataset.yaml")

    # Evaluate
    p_eval = subparsers.add_parser("eval", help="Evaluate a trained model")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--data",  required=True)

    args = parser.parse_args()

    if args.command == "train":
        train_from_yaml(
            data_yaml=args.data,
            base_model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            resume=args.resume,
        )
    elif args.command == "roboflow":
        yaml_path = download_roboflow_dataset(
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            api_key=getattr(args, "api_key", None),
        )
        if args.then_train:
            train_from_yaml(data_yaml=yaml_path)
    elif args.command == "template":
        create_dataset_yaml_template(args.output)
    elif args.command == "eval":
        evaluate_model(args.model, args.data)
    else:
        parser.print_help()
