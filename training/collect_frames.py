"""
collect_frames.py — Utility to extract labeled training frames from video files.

Use this to build your dataset from existing kitchen footage.

Usage
-----
  # Extract 2 frames per second from a video (sampled, not every frame)
  python collect_frames.py --video kitchen_video.mp4 --output data/images/train --fps 2

  # Extract frames and open Roboflow Annotate URL after
  python collect_frames.py --video kitchen_video.mp4 --output data/images/train --fps 1 --open-annotator
"""

import cv2
import argparse
import os
import time
from pathlib import Path


def extract_frames(
    video_path: str,
    output_dir: str,
    target_fps: float = 2.0,
    max_frames: int = 5000,
    prefix: str = "frame",
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / source_fps

    step = max(1, int(source_fps / target_fps))
    expected = min(max_frames, total_frames // step)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"[Collect] Source  : {video_path}")
    print(f"[Collect] FPS     : {source_fps:.1f} → sampling at {target_fps} fps (every {step} frames)")
    print(f"[Collect] Duration: {duration_s:.1f}s → ~{expected} frames to extract")
    print(f"[Collect] Output  : {output_dir}")

    count = 0
    frame_idx = 0

    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            fname = Path(output_dir) / f"{prefix}_{count:05d}.jpg"
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            count += 1
            if count % 100 == 0:
                print(f"  {count}/{expected} frames extracted…")
        frame_idx += 1

    cap.release()
    print(f"[Collect] Done — {count} frames saved to {output_dir}")
    return count


def live_capture_for_labeling(
    output_dir: str,
    camera_index: int = 0,
    target_fps: float = 1.0,
    duration_s: float = 60.0,
):
    """
    Capture frames directly from the live camera feed for a set duration.
    Use this to quickly build a dataset from your actual kitchen camera setup.
    """
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    interval = 1.0 / target_fps
    start = time.time()
    count = 0

    print(f"[Capture] Recording for {duration_s}s at {target_fps} fps → {output_dir}")
    print("[Capture] Press Ctrl+C to stop early")

    try:
        while time.time() - start < duration_s:
            ret, frame = cap.read()
            if not ret:
                break
            fname = Path(output_dir) / f"live_{count:05d}.jpg"
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            count += 1
            print(f"\r  Captured {count} frames…", end="", flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[Capture] Stopped by user")
    finally:
        cap.release()

    print(f"\n[Capture] Done — {count} frames saved")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames for labeling")
    subparsers = parser.add_subparsers(dest="cmd")

    # From video file
    pv = subparsers.add_parser("video")
    pv.add_argument("--video",   required=True)
    pv.add_argument("--output",  default="data/images/train")
    pv.add_argument("--fps",     type=float, default=2.0)
    pv.add_argument("--max",     type=int, default=5000)
    pv.add_argument("--prefix",  default="frame")
    pv.add_argument("--open-annotator", action="store_true",
                    help="Print Roboflow annotator URL after extraction")

    # From live camera
    pl = subparsers.add_parser("live")
    pl.add_argument("--output",   default="data/images/train")
    pl.add_argument("--camera",   type=int, default=0)
    pl.add_argument("--fps",      type=float, default=1.0)
    pl.add_argument("--duration", type=float, default=60.0)

    args = parser.parse_args()

    if args.cmd == "video":
        n = extract_frames(args.video, args.output, args.fps, args.max, args.prefix)
        if args.open_annotator:
            print("\n[Next step] Upload these frames to Roboflow Annotate:")
            print("  https://app.roboflow.com/annotate")
            print("  (Create a free account, upload your images, draw bounding boxes)")

    elif args.cmd == "live":
        live_capture_for_labeling(args.output, args.camera, args.fps, args.duration)
    else:
        parser.print_help()
