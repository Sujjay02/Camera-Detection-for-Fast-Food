"""
app.py — Flask web server for the fast food camera detection dashboard.

Streams the annotated camera feed via MJPEG, serves a live dashboard via
Server-Sent Events (SSE), and exposes REST endpoints for order management.
"""

import cv2
import json
import time
import threading
import base64
from pathlib import Path
from flask import Flask, Response, render_template, jsonify, request, stream_with_context

from detector import FastFoodDetector

# ─────────────────────────────────────────
#  App setup
# ─────────────────────────────────────────

app = Flask(__name__, template_folder="templates", static_folder="static")

# Global detector instance + camera
detector: FastFoodDetector = None
camera: cv2.VideoCapture = None
latest_frame: bytes = None
latest_snapshot: dict = {}
_frame_lock = threading.Lock()
_running = False


def init_camera(camera_index: int = 0):
    global camera
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")
    return cap


def capture_loop(cam: cv2.VideoCapture):
    """Background thread: reads frames, runs detection, encodes JPEG."""
    global latest_frame, latest_snapshot, _running
    while _running:
        ret, frame = cam.read()
        if not ret:
            time.sleep(0.05)
            continue

        result = detector.process_frame(frame)
        annotated = result.pop("annotated_frame")
        latest_snapshot = result

        ret2, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret2:
            with _frame_lock:
                latest_frame = buf.tobytes()

        time.sleep(0.01)  # ~100 fps cap; YOLO is the real bottleneck


# ─────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────

@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream of the annotated camera feed."""
    def generate():
        while True:
            with _frame_lock:
                frame = latest_frame
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.033)  # ~30 fps to client

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream")
def stream():
    """Server-Sent Events stream of live detection data."""
    def event_stream():
        while True:
            payload = json.dumps(latest_snapshot)
            yield f"data: {payload}\n\n"
            time.sleep(0.5)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/snapshot")
def api_snapshot():
    return jsonify(latest_snapshot)


@app.route("/api/orders/new", methods=["POST"])
def new_order():
    detector.add_new_order()
    return jsonify({"status": "ok", "message": "New order started"})


@app.route("/api/orders/<int:order_id>/advance", methods=["POST"])
def advance_order(order_id: int):
    detector.manually_advance_order(order_id)
    return jsonify({"status": "ok"})


@app.route("/api/metrics")
def metrics():
    return jsonify(detector.get_productivity_metrics())


# ─────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────

def start_server(
    model_path: str = "yolov8n.pt",
    camera_index: int = 0,
    host: str = "0.0.0.0",
    port: int = 5000,
    debug: bool = False,
):
    global detector, camera, _running

    detector = FastFoodDetector(model_path=model_path)
    camera = init_camera(camera_index)
    _running = True

    capture_thread = threading.Thread(target=capture_loop, args=(camera,), daemon=True)
    capture_thread.start()

    print(f"\n{'='*50}")
    print(f"  Fast Food CV Dashboard")
    print(f"  Open: http://localhost:{port}")
    print(f"{'='*50}\n")

    try:
        app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True)
    finally:
        _running = False
        camera.release()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fast Food CV Dashboard")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO model")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    start_server(
        model_path=args.model,
        camera_index=args.camera,
        port=args.port,
        debug=args.debug,
    )
