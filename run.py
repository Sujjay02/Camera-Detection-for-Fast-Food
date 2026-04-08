#!/usr/bin/env python3
"""
run.py — One-click launcher for the Fast Food CV Dashboard.

Run this file to start everything:
  python run.py

Options:
  python run.py --model path/to/your/best.pt   # use your fine-tuned model
  python run.py --camera 1                      # use second camera
  python run.py --port 8080                     # different port
"""

import sys
import subprocess
import importlib.util


def check_dependencies():
    missing = []
    for pkg in ["ultralytics", "flask", "cv2"]:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            missing.append(pkg)

    if "cv2" in missing:
        missing.remove("cv2")
        missing.append("opencv-python")

    if missing:
        print(f"[Setup] Missing packages: {', '.join(missing)}")
        print(f"[Setup] Installing…")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install"] + missing
        )
        print("[Setup] Done. Restarting…\n")


if __name__ == "__main__":
    check_dependencies()

    import argparse
    parser = argparse.ArgumentParser(description="Fast Food CV Dashboard Launcher")
    parser.add_argument("--model",  default="yolov8n.pt",
                        help="Path to YOLO model (default: yolov8n.pt — downloads automatically)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (0 = laptop webcam)")
    parser.add_argument("--port",   type=int, default=5000)
    parser.add_argument("--debug",  action="store_true")
    args = parser.parse_args()

    # Import here so checks above run first
    from app import start_server
    start_server(
        model_path=args.model,
        camera_index=args.camera,
        port=args.port,
        debug=args.debug,
    )
