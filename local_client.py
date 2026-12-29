import os
import csv
import json
import time
import base64
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import requests

# Must be set before opening RTSP streams with cv2.CAP_FFMPEG.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# ---------------------------------------------------------
# Config (Your Live Kaggle ngrok Tunnel)
# ---------------------------------------------------------
SOURCE = 0  # 0 for webcam, or "rtsp://..." for an IP CCTV camera

ENDPOINT = "https://whisking-crumb-cushy.ngrok-free.dev/v1/chat/completions"
HEALTH_URL = "https://whisking-crumb-cushy.ngrok-free.dev/health"

REQUEST_TIMEOUT_SEC = 20.0
MAX_TOKENS = 90
GRID_ROWS = 2
GRID_COLS = 3
WINDOW_SIZE = GRID_ROWS * GRID_COLS   # 6 frames
TILE_SIZE = (320, 240)                # 2x3 grid -> 960x480 total
JPEG_QUALITY = 75
SAMPLE_INTERVAL = 0.55                # 6 frames x 0.55s = ~3.3s window
MIN_MOTION_PIXELS = 2200              # Slight bump to reduce idle repeats
MIN_FRAME_STD = 12.0                  # Skip occluded / flat-color frames

LOG_DIR = Path("logs")
CSV_PATH = LOG_DIR / "events.csv"
JSONL_PATH = LOG_DIR / "events.jsonl"


# ---------------------------------------------------------
# Step 1.1: Camera Capture & Buffer-Draining Thread
# ---------------------------------------------------------
class CameraStream:
    def __init__(self, source=0, reconnect_delay=2.0):
        self.source = source
        self.reconnect_delay = reconnect_delay
        self.cap = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_ts = 0.0

    def _open_camera(self):
        if self.cap is not None:
            self.cap.release()
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self):
        if self.running:
            return self
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        return self

    def _capture_loop(self):
        self.cap = self._open_camera()
        while self.running:
            if not self.cap or not self.cap.isOpened():
                print(f"[Camera] Disconnected. Reconnecting in {self.reconnect_delay}s...")
                time.sleep(self.reconnect_delay)
                self.cap = self._open_camera()
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                print("[Camera] Failed to read frame. Resetting stream...")
                self.cap.release()
                self.cap = None
                time.sleep(self.reconnect_delay)
                continue

            now = time.time()
            with self.lock:
                self.latest_frame = frame
                self.latest_ts = now

    def get_latest(self):
        with self.lock:
            if self.latest_frame is None:
                return None, 0.0
            return self.latest_frame.copy(), self.latest_ts

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------
# Step 1.2: Rolling Multi-Frame Buffer & Motion Gate
# ---------------------------------------------------------
class MotionSampler:
    def __init__(
        self,
        window_size=WINDOW_SIZE,
        sample_interval=SAMPLE_INTERVAL,
        motion_threshold=25,
        min_motion_pixels=MIN_MOTION_PIXELS,
    ):
        self.window_size = window_size
        self.sample_interval = sample_interval
        self.motion_threshold = motion_threshold
        self.min_motion_pixels = min_motion_pixels
        self.buffer = deque(maxlen=window_size)
        self.prev_gray = None
        self.last_sample_time = 0.0

    def _compute_motion(self, frame):
        small = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (15, 15), 0)
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0
        diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
        motion_score = int(cv2.countNonZero(thresh))
        self.prev_gray = gray
        return motion_score

    def update(self, frame, ts):
        if (ts - self.last_sample_time) < self.sample_interval:
            return False
        self.last_sample_time = ts
        stamp = time.strftime("%H:%M:%S", time.localtime(ts))
        motion_score = self._compute_motion(frame)
        self.buffer.append((frame.copy(), stamp, motion_score))
        return True

    def get_active_window(self):
        if len(self.buffer) < self.window_size:
            return None
        max_motion = max(score for _, _, score in self.buffer)
        if max_motion >= self.min_motion_pixels:
            return list(self.buffer)
        return None


# ---------------------------------------------------------
# Step 1.3: Shared Union ROI Cropping
# ---------------------------------------------------------
def compute_shared_roi(
    frames,
    motion_threshold=25,
    min_contour_area=400,
    pad_ratio=0.25,
    max_area_ratio=0.70,
):
    h, w = frames[0].shape[:2]
    full_box = (0, 0, w, h)
    if len(frames) < 2:
        return full_box

    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (15, 15), 0) for f in frames]
    xs, ys, x2s, y2s = [], [], [], []

    for i in range(1, len(grays)):
        diff = cv2.absdiff(grays[i - 1], grays[i])
        _, thresh = cv2.threshold(diff, motion_threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_contour_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            xs.append(x)
            ys.append(y)
            x2s.append(x + bw)
            y2s.append(y + bh)

    if not xs:
        return full_box

    x1, y1, x2, y2 = min(xs), min(ys), max(x2s), max(y2s)
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = int(bw * pad_ratio), int(bh * pad_ratio)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    if ((x2 - x1) * (y2 - y1)) / float(w * h) > max_area_ratio:
        return full_box

    return (x1, y1, x2, y2)


def crop_frames_with_roi(frames, box):
    x1, y1, x2, y2 = box
    return [f[y1:y2, x1:x2] for f in frames]


# ---------------------------------------------------------
# Step 1.4: Configurable Storyboard Builder & JPEG/Base64 Encoder
# ---------------------------------------------------------
def build_storyboard(
    frames,
    stamps,
    grid_rows=GRID_ROWS,
    grid_cols=GRID_COLS,
    tile_size=TILE_SIZE,
    jpeg_quality=JPEG_QUALITY,
):
    expected = grid_rows * grid_cols
    assert len(frames) == expected and len(stamps) == expected, f"Expected {expected} frames."
    tw, th = tile_size
    tiles = []

    for idx, (frame, stamp) in enumerate(zip(frames, stamps), start=1):
        tile = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        label = f"{idx} | {stamp}"
        (txt_w, txt_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(tile, (5, 5), (5 + txt_w + 8, 5 + txt_h + baseline + 6), (0, 0, 0), -1)
        cv2.putText(
            tile, label, (9, 5 + txt_h + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)

    rows = [
        np.hstack(tiles[r * grid_cols : (r + 1) * grid_cols])
        for r in range(grid_rows)
    ]
    grid = np.vstack(rows)
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode storyboard grid.")

    jpeg_bytes = buf.tobytes()
    b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
    return grid, jpeg_bytes, b64_str


# ---------------------------------------------------------
# Steps 1.5 & 1.6: Sender (Drop-Oldest) & Logger
# ---------------------------------------------------------
class InferenceLogger:
    def __init__(self):
        LOG_DIR.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.csv_exists = CSV_PATH.exists()

    def record(self, start_ts, end_ts, description, jpeg_kb, prep_ms, api_ms, total_ms):
        row = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "description": description,
            "jpeg_kb": round(jpeg_kb, 1),
            "prep_ms": round(prep_ms, 1),
            "api_ms": round(api_ms, 1),
            "total_ms": round(total_ms, 1),
        }

        with self.lock:
            with open(JSONL_PATH, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(row, ensure_ascii=False) + "\n")

            with open(CSV_PATH, "a", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=list(row.keys()))
                if not self.csv_exists:
                    writer.writeheader()
                    self.csv_exists = True
                writer.writerow(row)

        print(
            f"[{start_ts} -> {end_ts}] {description} "
            f"| prep={prep_ms:.0f}ms api={api_ms:.0f}ms total={total_ms:.0f}ms "
            f"({jpeg_kb:.1f} KB)",
            flush=True,
        )


class VLMSender:
    def __init__(self, endpoint, logger, timeout=REQUEST_TIMEOUT_SEC):
        self.endpoint = endpoint
        self.logger = logger
        self.timeout = timeout

        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.latest_job = None  # Overwritten on every new window -> drop-oldest
        self.dropped_count = 0
        self.last_description = ""

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()
        return self

    def submit(self, job):
        """Stores only the newest completed window (drops stale older ones)."""
        with self.lock:
            if self.latest_job is not None:
                self.dropped_count += 1
            self.latest_job = job
        self.event.set()

    def _build_payload(self, b64_str):
        prev = f"Previous moment: {self.last_description}\n" if self.last_description else ""
        prompt = (
            f"{prev}"
            f"These {WINDOW_SIZE} chronological frames read left-to-right, top-to-bottom "
            f"({GRID_ROWS}x{GRID_COLS} grid). "
            "Describe the visible actions, object interactions, and posture or expression changes "
            "in 1-2 concise, factual sentences (20-35 words). "
            "Focus on what changes compared to the previous moment. "
            "Do not mention frames, grids, timestamps, or speculation (e.g., 'possibly')."
        )
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.15,
            "presence_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _worker_loop(self):
        while self.running:
            self.event.wait(timeout=0.5)
            with self.lock:
                job = self.latest_job
                self.latest_job = None
                self.event.clear()

            if job is None:
                continue

            start_ts, end_ts, jpeg_bytes, b64_str, prep_ms, t_submit = job
            payload = self._build_payload(b64_str)

            t_api = time.perf_counter()
            try:
                resp = self.session.post(self.endpoint, json=payload, timeout=self.timeout)
                api_ms = (time.perf_counter() - t_api) * 1000
                total_ms = (time.perf_counter() - t_submit) * 1000 + prep_ms

                if resp.status_code != 200:
                    print(f"[API ERROR] HTTP {resp.status_code}: {resp.text[:200]}", flush=True)
                    continue

                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip().replace("\n", " ")
                self.last_description = text
                self.logger.record(
                    start_ts=start_ts,
                    end_ts=end_ts,
                    description=text,
                    jpeg_kb=len(jpeg_bytes) / 1024,
                    prep_ms=prep_ms,
                    api_ms=api_ms,
                    total_ms=total_ms,
                )
            except requests.exceptions.RequestException as e:
                print(f"[TUNNEL ERROR] {e} — skipping window and continuing.", flush=True)
            except Exception as e:
                print(f"[PARSE ERROR] {e}", flush=True)

    def stop(self):
        self.running = False
        self.event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        self.session.close()


# ---------------------------------------------------------
# Main Loop
# ---------------------------------------------------------
def check_health():
    try:
        r = requests.get(
            HEALTH_URL,
            headers={"ngrok-skip-browser-warning": "true"},
            timeout=8,
        )
        print(f"[Health] {r.status_code} -> {r.json()}")
    except Exception as e:
        print(f"[Health] Warning: could not reach tunnel ({e})")


if __name__ == "__main__":
    check_health()

    logger = InferenceLogger()
    sender = VLMSender(ENDPOINT, logger).start()
    cam = CameraStream(source=SOURCE).start()
    sampler = MotionSampler(
        window_size=WINDOW_SIZE,
        sample_interval=SAMPLE_INTERVAL,
        min_motion_pixels=MIN_MOTION_PIXELS,
    )

    print(f"[local_client] Live monitoring started ({GRID_ROWS}x{GRID_COLS} grid). Press 'q' or Ctrl+C to quit.")
    last_grid = None
    window_title = f"Local Client - {GRID_ROWS}x{GRID_COLS} Storyboard"

    try:
        while True:
            frame, ts = cam.get_latest()
            if frame is None:
                time.sleep(0.05)
                continue

            if sampler.update(frame, ts):
                active = sampler.get_active_window()
                if active is not None:
                    frames = [f for f, _, _ in active]
                    stamps = [s for _, s, _ in active]

                    t0 = time.perf_counter()
                    box = compute_shared_roi(frames)
                    cropped = crop_frames_with_roi(frames, box)
                    grid, jpeg_bytes, b64_str = build_storyboard(cropped, stamps)
                    prep_ms = (time.perf_counter() - t0) * 1000

                    last_grid = grid
                    if grid.std() >= MIN_FRAME_STD:
                        sender.submit(
                            (stamps[0], stamps[-1], jpeg_bytes, b64_str, prep_ms, time.perf_counter())
                        )
                        sampler.buffer.clear()

            if last_grid is not None:
                cv2.imshow(window_title, last_grid)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n[local_client] Stopped by user.")
    finally:
        cam.stop()
        sender.stop()
        cv2.destroyAllWindows()