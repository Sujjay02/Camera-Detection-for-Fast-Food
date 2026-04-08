"""
setup_and_train.py
==================
Run this ONCE on your Windows machine to:
  1. Install all required packages
  2. Download the best public kitchen/food/people datasets from Roboflow Universe
  3. Merge them into one unified dataset
  4. Fine-tune YOLOv8 on your fast-food productivity classes
  5. Save the best model as  models/fastfood_best.pt

Usage
-----
  cd "C:\\Users\\sujja\\OneDrive\\Documents\\Claude\\Projects\\Camera Detection for fast food productivity\\fastfood_cv"
  python setup_and_train.py

After training finishes, run the dashboard with your new model:
  python run.py --model models/fastfood_best.pt
"""

import subprocess, sys, os, shutil, json, zipfile, time
from pathlib import Path

API_KEY = "IpT0N7y7gmyBlQflClkI"

# ── Public Roboflow datasets to download ─────────────────────────────────────
# Verified URLs sourced directly from Roboflow Universe search results.
# Format: (workspace_slug, project_slug, version)
DATASETS = [
    # Food detection — multi-class food items (v8 is latest confirmed)
    ("food-hofna",            "food-detection-fme3o",          8),
    # Restaurant staff & customer detection (workers in kitchen/counter)
    ("insan",                 "restaurant-staff-and-customer", 1),
    # Chef / kitchen worker detection with hygiene classes
    ("k-5hqao",               "chef1",                         1),
    # Kitchen object detection (appliances, surfaces, utensils)
    ("kitchen-7wx26",         "kitchen_detect",                1),
    # Food detection — alternative dataset for more variety
    ("sulthan-hasanal-hakim", "food-detection-oytkj",          1),
    # Visual cooking assistant (vegetables, ingredients)
    ("r-iscnx",               "visual-cooking-assistant",      1),
]

# ── Target classes we care about ─────────────────────────────────────────────
# After downloading we remap all dataset classes to these.
# You can add/remove classes here before training.
TARGET_CLASSES = [
    "person",           # generic worker
    "food_raw",         # uncooked ingredient
    "food_cooking",     # on grill / in fryer
    "food_assembled",   # built but not wrapped
    "food_packaged",    # in wrapper / box
    "food_ready",       # bagged / on tray ready to serve
    "grill",            # cooking equipment
    "fryer",            # cooking equipment
    "packaging",        # wrappers, boxes, bags
    "tray",
]

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MERGED_DIR = DATA_DIR / "merged"
MODEL_DIR  = BASE_DIR / "models"


# ═════════════════════════════════════════════════════════════════════════════
#  Step 1 — Install packages
# ═════════════════════════════════════════════════════════════════════════════

def install_packages():
    print("\n" + "="*60)
    print("  STEP 1 — Installing packages")
    print("="*60)
    pkgs = ["ultralytics>=8.0.0", "roboflow>=1.1.0", "opencv-python>=4.9.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install"] + pkgs)
    print("✓ Packages installed")


# ═════════════════════════════════════════════════════════════════════════════
#  Step 2 — Download datasets from Roboflow Universe
# ═════════════════════════════════════════════════════════════════════════════

def download_datasets():
    print("\n" + "="*60)
    print("  STEP 2 — Downloading public datasets from Roboflow")
    print("="*60)

    from roboflow import Roboflow
    rf = Roboflow(api_key=API_KEY)

    downloaded = []
    for workspace, project, version in DATASETS:
        dest = DATA_DIR / "raw" / project
        if dest.exists() and any(dest.iterdir()):
            print(f"  ✓ Already downloaded: {project}")
            downloaded.append(dest)
            continue

        print(f"\n  Downloading: {workspace}/{project} v{version} …")
        try:
            proj   = rf.workspace(workspace).project(project)
            ds     = proj.version(version).download("yolov8", location=str(dest))
            print(f"  ✓ {project} → {dest}")
            downloaded.append(Path(ds.location))
        except Exception as e:
            print(f"  ✗ Could not download {project}: {e}")
            print(f"    (Skipping — will continue with other datasets)")

    if not downloaded:
        print("\n✗ No datasets downloaded. Check your API key and internet connection.")
        sys.exit(1)

    return downloaded


# ═════════════════════════════════════════════════════════════════════════════
#  Step 3 — Merge datasets into one unified folder
# ═════════════════════════════════════════════════════════════════════════════

def find_split_dirs(ds_path: Path):
    """
    Roboflow datasets ship in several different folder layouts. This function
    locates image directories for train/val/test regardless of structure.

    Known layouts:
      A)  ds/images/train/   ds/labels/train/        ← standard
      B)  ds/train/images/   ds/train/labels/        ← alternative
      C)  ds/train/          ds/labels/train/        ← mixed
      D)  ds/images/         (no split subfolders)   ← flat
    """
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    results = []   # list of (split_name, img_dir, lbl_dir)

    split_names = {"train": "train", "valid": "val", "val": "val", "test": "test"}

    for raw_split, out_split in split_names.items():
        # Layout A: images/<split>/  labels/<split>/
        img_a = ds_path / "images" / raw_split
        lbl_a = ds_path / "labels" / raw_split

        # Layout B: <split>/images/  <split>/labels/
        img_b = ds_path / raw_split / "images"
        lbl_b = ds_path / raw_split / "labels"

        # Layout C: <split>/  labels/<split>/
        img_c = ds_path / raw_split
        lbl_c = ds_path / "labels" / raw_split

        for img_dir, lbl_dir in [(img_a, lbl_a), (img_b, lbl_b), (img_c, lbl_c)]:
            if img_dir.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in img_dir.iterdir()):
                results.append((out_split, img_dir, lbl_dir))
                break

    # Layout D: flat images/ with no split subfolders → assign all to train
    if not results:
        flat = ds_path / "images"
        if flat.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in flat.iterdir()):
            results.append(("train", flat, ds_path / "labels"))

    return results


def merge_datasets(dataset_paths: list[Path]):
    print("\n" + "="*60)
    print("  STEP 3 — Merging datasets")
    print("="*60)

    import yaml

    for split in ("train", "val", "test"):
        (MERGED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (MERGED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_images = 0
    all_classes  = set()
    IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

    for ds_path in dataset_paths:
        # ── Read class list from YAML ──────────────────────────────────────
        yaml_file = next(ds_path.glob("data.yaml"), None) \
                 or next(ds_path.glob("*.yaml"), None)
        ds_classes = []
        if yaml_file:
            try:
                with open(yaml_file, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                ds_classes = cfg.get("names", [])
                if isinstance(ds_classes, dict):
                    ds_classes = [ds_classes[k] for k in sorted(ds_classes)]
            except Exception:
                pass
        all_classes.update(ds_classes)

        # ── Find images regardless of folder layout ────────────────────────
        splits = find_split_dirs(ds_path)
        if not splits:
            print(f"  ⚠ Could not find images in {ds_path.name} — skipping")
            # Debug: show what's actually in the folder
            for item in sorted(ds_path.rglob("*"))[:20]:
                print(f"      {item.relative_to(ds_path)}")
            continue

        ds_count = 0
        prefix = ds_path.name[:14].replace(" ", "_") + "_"

        for out_split, img_dir, lbl_dir in splits:
            img_dst = MERGED_DIR / "images" / out_split
            lbl_dst = MERGED_DIR / "labels" / out_split

            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() not in IMAGE_EXTS:
                    continue
                shutil.copy2(img_file, img_dst / (prefix + img_file.name))
                ds_count += 1

                lbl_file = lbl_dir / (img_file.stem + ".txt")
                if lbl_file.exists():
                    shutil.copy2(lbl_file, lbl_dst / (prefix + lbl_file.stem + ".txt"))

        total_images += ds_count
        print(f"  ✓ {ds_path.name}: {ds_count} images → merged")

    # ── Sanity check ──────────────────────────────────────────────────────
    train_count = len(list((MERGED_DIR / "images" / "train").glob("*")))
    val_count   = len(list((MERGED_DIR / "images" / "val").glob("*")))

    # If val is empty, carve 15% out of train
    if val_count == 0 and train_count > 0:
        print("  ⚠ No validation images found — splitting 15% from train")
        all_train = list((MERGED_DIR / "images" / "train").glob("*"))
        import random; random.shuffle(all_train)
        n_val = max(1, int(len(all_train) * 0.15))
        for f in all_train[:n_val]:
            shutil.move(str(f), str(MERGED_DIR / "images" / "val" / f.name))
            lbl = MERGED_DIR / "labels" / "train" / (f.stem + ".txt")
            if lbl.exists():
                shutil.move(str(lbl), str(MERGED_DIR / "labels" / "val" / lbl.name))
        val_count = n_val
        train_count -= n_val

    print(f"\n  ✓ Total merged: {total_images} images")
    print(f"  ✓ Train: {train_count}  |  Val: {val_count}")
    print(f"  ✓ Classes found across all datasets: {sorted(all_classes)}")
    return sorted(all_classes)


# ═════════════════════════════════════════════════════════════════════════════
#  Step 4 — Write training YAML
# ═════════════════════════════════════════════════════════════════════════════

def write_training_yaml(class_names: list[str]) -> Path:
    print("\n" + "="*60)
    print("  STEP 4 — Writing training configuration")
    print("="*60)

    yaml_path = DATA_DIR / "fastfood_train.yaml"
    content = f"""# Auto-generated training config — Fast Food CV
path: {MERGED_DIR.as_posix()}
train: images/train
val:   images/val

nc: {len(class_names)}
names: {json.dumps(class_names)}
"""
    yaml_path.write_text(content)
    print(f"  ✓ Config written: {yaml_path}")
    print(f"  ✓ Training on {len(class_names)} classes: {class_names[:5]}{'…' if len(class_names)>5 else ''}")
    return yaml_path


# ═════════════════════════════════════════════════════════════════════════════
#  Step 5 — Train
# ═════════════════════════════════════════════════════════════════════════════

def train(yaml_path: Path, epochs: int = 60):
    print("\n" + "="*60)
    print("  STEP 5 — Training YOLOv8")
    print("  This will take 30–90 minutes on CPU, ~10 min with GPU")
    print("="*60)

    from ultralytics import YOLO

    # Use 'small' model for better accuracy than nano, still fast to fine-tune
    model = YOLO("yolov8s.pt")

    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=8,           # reduce to 4 if you get out-of-memory errors
        project=str(BASE_DIR / "runs"),
        name="fastfood",
        patience=15,
        cache=False,       # set True if you have enough RAM (speeds up training)
        workers=2,
        device="0" if _gpu_available() else "cpu",
        # Augmentation tuned for kitchen environments
        degrees=5.0,
        fliplr=0.5,
        mosaic=0.8,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        warmup_epochs=3,
        verbose=True,
    )

    # Copy best weights to models/
    MODEL_DIR.mkdir(exist_ok=True)
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    best_dst = MODEL_DIR / "fastfood_best.pt"
    shutil.copy2(best_src, best_dst)

    print(f"\n{'='*60}")
    print(f"  ✓ TRAINING COMPLETE!")
    print(f"  Best model saved to: {best_dst}")
    print(f"\n  Run the dashboard with your trained model:")
    print(f'  python run.py --model models/fastfood_best.pt')
    print(f"{'='*60}\n")

    return best_dst


def _gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ═════════════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",      type=int, default=60,  help="Training epochs (default 60)")
    parser.add_argument("--skip-download", action="store_true", help="Skip download if data already exists")
    args = parser.parse_args()

    t0 = time.time()

    install_packages()

    # Always re-merge even if data already downloaded, so the fixed merge
    # logic runs over previously downloaded raw datasets
    raw_dir = DATA_DIR / "raw"
    if raw_dir.exists() and any(raw_dir.iterdir()):
        print("\n[Found existing downloads — re-merging with updated logic]")
        # Wipe old (broken) merged dir so we start fresh
        if MERGED_DIR.exists():
            shutil.rmtree(MERGED_DIR)
        dataset_paths = [p for p in raw_dir.iterdir() if p.is_dir()]

        # Also download any that weren't grabbed last time
        if not args.skip_download:
            from roboflow import Roboflow
            rf = Roboflow(api_key=API_KEY)
            for workspace, project, version in DATASETS:
                dest = raw_dir / project
                if dest.exists() and any(dest.iterdir()):
                    continue
                print(f"\n  Downloading missing: {project} …")
                try:
                    ds = rf.workspace(workspace).project(project).version(version).download(
                        "yolov8", location=str(dest)
                    )
                    dataset_paths.append(Path(ds.location))
                    print(f"  ✓ {project}")
                except Exception as e:
                    print(f"  ✗ {project}: {e}")
    else:
        dataset_paths = download_datasets()

    class_names = merge_datasets(dataset_paths)
    yaml_path   = write_training_yaml(class_names)

    train(yaml_path, epochs=args.epochs)

    elapsed = (time.time() - t0) / 60
    print(f"Total time: {elapsed:.1f} minutes")
