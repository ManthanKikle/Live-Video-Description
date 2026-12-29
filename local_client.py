import os
import time
import base64
import threading
from collections import deque

import cv2
import numpy as np

# Must be set before opening RTSP streams with cv2.CAP_FFMPEG.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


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
# Step 1.2: Rolling 4-Frame Buffer & Motion Gate
# ---------------------------------------------------------
class MotionSampler:
    def __init__(
        self,
        window_size=4,
        sample_interval=0.75,
        motion_threshold=25,
        min_motion_pixels=1800,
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
# Step 1.4: 2x2 Storyboard Builder & JPEG/Base64 Encoder
# ---------------------------------------------------------
def build_storyboard(frames, stamps, tile_size=(384, 288), jpeg_quality=72):
    assert len(frames) == 4 and len(stamps) == 4, "Expected 4 frames and 4 timestamps."
    tw, th = tile_size
    tiles = []

    for idx, (frame, stamp) in enumerate(zip(frames, stamps), start=1):
        tile = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        label = f"{idx} | {stamp}"
        (txt_w, txt_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(tile, (6, 6), (6 + txt_w + 10, 6 + txt_h + baseline + 8), (0, 0, 0), -1)
        cv2.putText(
            tile, label, (11, 6 + txt_h + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)

    grid = np.vstack((np.hstack((tiles[0], tiles[1])), np.hstack((tiles[2], tiles[3]))))
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode storyboard grid.")

    jpeg_bytes = buf.tobytes()
    b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
    return grid, jpeg_bytes, b64_str


# ---------------------------------------------------------
# Main Loop (Steps 1.5 & 1.6 plug in right here next)
# ---------------------------------------------------------
if __name__ == "__main__":
    SOURCE = 0  # Change to "rtsp://..." for an IP CCTV camera
    cam = CameraStream(source=SOURCE).start()
    sampler = MotionSampler(window_size=4, sample_interval=0.75, min_motion_pixels=1800)

    print("[local_client] Running Steps 1.1-1.4. Press 'q' or Ctrl+C to quit.")
    last_grid = None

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
                    elapsed_ms = (time.perf_counter() - t0) * 1000

                    last_grid = grid
                    print(
                        f"[GRID] {stamps[0]}->{stamps[-1]} | "
                        f"{grid.shape[1]}x{grid.shape[0]} | "
                        f"{len(jpeg_bytes) / 1024:.1f} KB JPEG | "
                        f"built in {elapsed_ms:.1f} ms"
                    )

            if last_grid is not None:
                cv2.imshow("Local Client - 2x2 Storyboard", last_grid)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n[local_client] Stopped by user.")
    finally:
        cam.stop()
        cv2.destroyAllWindows()