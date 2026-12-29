import os
import time
import threading
import cv2

# Must be set before opening RTSP streams with cv2.CAP_FFMPEG.
# Use "rtsp_transport;udp" only if your camera rejects TCP.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


class CameraStream:
    def __init__(self, source=0, reconnect_delay=2.0):
        """
        source: 0 (or 1) for Windows webcam, or "rtsp://user:pass@ip:554/stream"
        """
        self.source = source
        self.reconnect_delay = reconnect_delay

        self.cap = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_ts = 0.0
        self.frame_count = 0

    def _open_camera(self):
        if self.cap is not None:
            self.cap.release()

        if isinstance(self.source, int):
            # Windows webcams work best with DirectShow
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            # RTSP / network streams use FFmpeg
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
                self.frame_count += 1

    def get_latest(self):
        """Returns (frame_copy, wall_clock_timestamp) or (None, 0.0)."""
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


if __name__ == "__main__":
    # Use 0 for your laptop webcam, or replace with your RTSP URL string
    SOURCE = 0
    cam = CameraStream(SOURCE).start()
    print("[Main] Waiting for first frame... Press 'q' to quit.")

    try:
        while True:
            frame, ts = cam.get_latest()
            if frame is not None:
                stamp = time.strftime("%H:%M:%S", time.localtime(ts))
                cv2.putText(
                    frame,
                    f"LIVE {stamp}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Step 1.1 - Camera Test", frame)

            # Simulate a slow consumer? Uncomment the line below to prove
            # the timestamp still jumps straight to real time (zero backlog!):
            # time.sleep(1.5)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()