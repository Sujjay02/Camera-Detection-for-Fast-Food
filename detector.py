"""
detector.py — Core detection engine for fast food productivity camera system.

Uses YOLOv8 for real-time person and object detection, plus a rule-based
activity classifier and food prep stage tracker.
"""

import cv2
import time
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
import threading

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ─────────────────────────────────────────
#  Data structures
# ─────────────────────────────────────────

FOOD_PREP_STAGES = [
    "idle",
    "prep_started",
    "cooking",
    "assembly",
    "packaging",
    "ready",
]

ACTIVITY_LABELS = {
    "standing":    "Standing / Idle",
    "reaching":    "Reaching / Grabbing",
    "cooking":     "Cooking (at station)",
    "assembling":  "Assembling order",
    "packaging":   "Packaging item",
    "serving":     "Serving customer",
}

# Average seconds spent in each prep stage (used for wait time estimation).
# These are tunable defaults; fine-tuned values will come from observed data.
STAGE_DURATIONS = {
    "idle":         0,
    "prep_started": 15,
    "cooking":      90,
    "assembly":     30,
    "packaging":    15,
    "ready":        0,
}


@dataclass
class TrackedPerson:
    track_id: int
    bbox: tuple          # (x1, y1, x2, y2)
    activity: str = "standing"
    activity_confidence: float = 0.0
    last_seen: float = field(default_factory=time.time)
    position_history: deque = field(default_factory=lambda: deque(maxlen=30))
    time_in_activity: float = 0.0
    activity_start: float = field(default_factory=time.time)


@dataclass
class FoodOrder:
    order_id: int
    stage: str = "prep_started"
    stage_start: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    stage_history: list = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        if self.completed_at:
            return self.completed_at - self.created_at
        return time.time() - self.created_at

    def advance_stage(self):
        idx = FOOD_PREP_STAGES.index(self.stage)
        if idx < len(FOOD_PREP_STAGES) - 1:
            self.stage_history.append((self.stage, time.time() - self.stage_start))
            self.stage = FOOD_PREP_STAGES[idx + 1]
            self.stage_start = time.time()
            if self.stage == "ready":
                self.completed_at = time.time()


# ─────────────────────────────────────────
#  Detector class
# ─────────────────────────────────────────

class FastFoodDetector:
    """
    Wraps YOLOv8 inference + custom tracking + activity classification
    + food prep state machine.
    """

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.4):
        print(f"[Detector] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.confidence = confidence

        # State
        self._lock = threading.Lock()
        self.tracked_persons: dict[int, TrackedPerson] = {}
        self.active_orders: dict[int, FoodOrder] = {}
        self._order_counter = 0
        self._frame_count = 0
        self._fps = 0.0
        self._fps_timer = time.time()
        self._fps_frames = 0

        # Metrics
        self.session_start = time.time()
        self.completed_orders: list[FoodOrder] = []

        # Simulated stage advance timer (for demo without full custom model)
        self._auto_advance = True  # Set False once you have a trained model

    # ── Inference ──────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Run detection on a single BGR frame. Returns a results dict with
        annotated frame and all state information.
        """
        self._frame_count += 1
        self._fps_frames += 1
        now = time.time()

        if now - self._fps_timer >= 1.0:
            self._fps = self._fps_frames / (now - self._fps_timer)
            self._fps_frames = 0
            self._fps_timer = now

        # Run YOLO with tracking
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            classes=[0],        # class 0 = person (COCO)
            verbose=False,
        )

        with self._lock:
            self._update_tracked_persons(results, frame)
            self._update_orders()
            annotated = self._draw_annotations(frame.copy())
            snapshot = self._snapshot()

        snapshot["annotated_frame"] = annotated
        return snapshot

    # ── Person tracking ────────────────────────────────────────────────────

    def _update_tracked_persons(self, results, frame):
        now = time.time()
        seen_ids = set()

        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            if boxes.id is None:
                continue

            for box, track_id in zip(boxes.xyxy, boxes.id.int()):
                track_id = int(track_id)
                seen_ids.add(track_id)
                x1, y1, x2, y2 = map(int, box.tolist())
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if track_id not in self.tracked_persons:
                    self.tracked_persons[track_id] = TrackedPerson(
                        track_id=track_id, bbox=(x1, y1, x2, y2)
                    )

                person = self.tracked_persons[track_id]
                person.bbox = (x1, y1, x2, y2)
                person.last_seen = now
                person.position_history.append((cx, cy, now))

                # Classify activity from motion + position
                activity, confidence = self._classify_activity(person, frame)
                if activity != person.activity:
                    person.activity = activity
                    person.activity_confidence = confidence
                    person.activity_start = now
                person.time_in_activity = now - person.activity_start

        # Remove stale tracks (not seen for > 3s)
        stale = [tid for tid, p in self.tracked_persons.items()
                 if now - p.last_seen > 3.0 and tid not in seen_ids]
        for tid in stale:
            del self.tracked_persons[tid]

    def _classify_activity(self, person: TrackedPerson, frame: np.ndarray) -> tuple[str, float]:
        """
        Lightweight heuristic activity classifier based on motion and
        vertical position of detected person.

        Replace this with a proper action recognition model when available
        (e.g. SlowFast, MoViNet, or a fine-tuned YOLOv8-pose model).
        """
        if len(person.position_history) < 5:
            return "standing", 0.5

        history = list(person.position_history)
        xs = [p[0] for p in history[-10:]]
        ys = [p[1] for p in history[-10:]]

        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        motion = np.sqrt(dx**2 + dy**2)

        x1, y1, x2, y2 = person.bbox
        h = y2 - y1
        w = x2 - x1
        aspect = h / max(w, 1)

        # Heuristic rules — replace with ML model for production
        if motion < 5:
            return "standing", 0.7
        elif motion < 20:
            return "cooking", 0.6
        elif motion < 40:
            if aspect < 1.2:
                return "assembling", 0.55
            return "reaching", 0.55
        else:
            return "serving", 0.5

    # ── Order state machine ─────────────────────────────────────────────────

    def _update_orders(self):
        """
        Simulates order progression based on detected activity.
        In production, replace simulation with signals from your trained model.
        """
        now = time.time()
        active_workers = [p for p in self.tracked_persons.values()
                          if p.activity != "standing"]

        # Start a new order if workers are active and no recent order
        if active_workers and not self.active_orders:
            self._start_new_order()

        # Auto-advance stages based on elapsed time (demo mode)
        if self._auto_advance:
            for order in list(self.active_orders.values()):
                time_in_stage = now - order.stage_start
                expected = STAGE_DURATIONS.get(order.stage, 30)
                # Advance at 5x speed for demo; set to 1.0 for real use
                if expected > 0 and time_in_stage >= expected / 5.0:
                    order.advance_stage()
                    if order.stage == "ready":
                        self.completed_orders.append(order)
                        del self.active_orders[order.order_id]

    def _start_new_order(self):
        self._order_counter += 1
        order = FoodOrder(order_id=self._order_counter)
        self.active_orders[order.order_id] = order

    def manually_advance_order(self, order_id: int):
        """API endpoint can call this to manually advance an order stage."""
        with self._lock:
            if order_id in self.active_orders:
                self.active_orders[order_id].advance_stage()

    def add_new_order(self):
        """Manually trigger a new order (e.g. from dashboard button)."""
        with self._lock:
            self._start_new_order()

    # ── Wait time estimation ────────────────────────────────────────────────

    def estimate_wait_time(self, order: FoodOrder) -> float:
        """
        Estimate remaining seconds until an order is ready.
        Uses stage durations and time already spent in current stage.
        """
        idx = FOOD_PREP_STAGES.index(order.stage)
        remaining_stages = FOOD_PREP_STAGES[idx:]
        total = 0.0

        for i, stage in enumerate(remaining_stages):
            duration = STAGE_DURATIONS.get(stage, 0)
            if i == 0:
                elapsed_in_stage = time.time() - order.stage_start
                duration = max(0, duration - elapsed_in_stage)
            total += duration

        return total

    # ── Productivity metrics ────────────────────────────────────────────────

    def get_productivity_metrics(self) -> dict:
        now = time.time()
        session_duration = now - self.session_start

        person_metrics = {}
        for tid, person in self.tracked_persons.items():
            person_metrics[tid] = {
                "activity": person.activity,
                "activity_label": ACTIVITY_LABELS.get(person.activity, person.activity),
                "time_in_activity": round(person.time_in_activity, 1),
            }

        total_orders = len(self.completed_orders) + len(self.active_orders)
        completed = len(self.completed_orders)

        avg_completion_time = 0.0
        if self.completed_orders:
            avg_completion_time = sum(o.elapsed for o in self.completed_orders) / len(self.completed_orders)

        throughput_per_hour = (completed / max(session_duration, 1)) * 3600

        active_worker_pct = 0.0
        if self.tracked_persons:
            active = sum(1 for p in self.tracked_persons.values() if p.activity != "standing")
            active_worker_pct = (active / len(self.tracked_persons)) * 100

        return {
            "session_duration_min": round(session_duration / 60, 1),
            "total_orders": total_orders,
            "completed_orders": completed,
            "avg_completion_time_sec": round(avg_completion_time, 1),
            "throughput_per_hour": round(throughput_per_hour, 1),
            "active_worker_pct": round(active_worker_pct, 1),
            "person_metrics": person_metrics,
        }

    # ── Snapshot ───────────────────────────────────────────────────────────

    def _snapshot(self) -> dict:
        orders_info = []
        for order in self.active_orders.values():
            orders_info.append({
                "order_id": order.order_id,
                "stage": order.stage,
                "stage_index": FOOD_PREP_STAGES.index(order.stage),
                "total_stages": len(FOOD_PREP_STAGES),
                "elapsed_sec": round(order.elapsed, 1),
                "estimated_wait_sec": round(self.estimate_wait_time(order), 1),
            })

        return {
            "fps": round(self._fps, 1),
            "person_count": len(self.tracked_persons),
            "orders": orders_info,
            "metrics": self.get_productivity_metrics(),
            "prep_stages": FOOD_PREP_STAGES,
        }

    # ── Annotations ────────────────────────────────────────────────────────

    def _draw_annotations(self, frame: np.ndarray) -> np.ndarray:
        for tid, person in self.tracked_persons.items():
            x1, y1, x2, y2 = person.bbox
            activity = person.activity
            label = ACTIVITY_LABELS.get(activity, activity)

            color = {
                "standing":   (150, 150, 150),
                "reaching":   (0, 200, 255),
                "cooking":    (0, 120, 255),
                "assembling": (0, 200, 100),
                "packaging":  (200, 100, 0),
                "serving":    (0, 255, 50),
            }.get(activity, (200, 200, 200))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"#{tid} {label}"
            cv2.rectangle(frame, (x1, y1 - 22), (x1 + len(tag) * 9, y1), color, -1)
            cv2.putText(frame, tag, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # FPS overlay
        cv2.putText(frame, f"FPS: {self._fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)

        return frame
