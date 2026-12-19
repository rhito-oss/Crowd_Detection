import os
import sys
import threading
import time

import cv2

NETWORK_PREFIXES = ("http://", "https://", "rtsp://", "rtsps://")
RTSP_FFMPEG_OPTIONS = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"


class LatestFrameCapture:
    def __init__(self, cap):
        self.cap = cap
        self._lock = threading.Lock()
        self._new_frame_cond = threading.Condition(self._lock)
        self._ok = False
        self._frame = None
        self._frame_seq = 0
        self._last_frame_at = None
        self._stopped = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stopped:
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                ok, frame = False, None
            with self._new_frame_cond:
                self._ok = ok
                self._frame = frame
                if ok and frame is not None:
                    self._frame_seq += 1
                    self._last_frame_at = time.time()
                    self._new_frame_cond.notify_all()
            if not ok:
                time.sleep(0.02)

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def read(self):
        with self._lock:
            if self._frame is None:
                return self._ok, None
            return self._ok, self._frame.copy()

    def read_if_new(self, last_seq, wait_timeout=0.015):
        with self._new_frame_cond:
            if not self._stopped and self._frame_seq == last_seq:
                self._new_frame_cond.wait(timeout=wait_timeout)
            if self._frame is None or self._frame_seq == last_seq:
                return self._ok, None, self._frame_seq
            return self._ok, self._frame.copy(), self._frame_seq

    def get_latency_ms(self):
        with self._lock:
            if self._last_frame_at is None:
                return None
            return (time.time() - self._last_frame_at) * 1000.0

    def release(self):
        with self._new_frame_cond:
            self._stopped = True
            self._new_frame_cond.notify_all()
        self._thread.join(timeout=1.0)
        self.cap.release()


def resolve_source_fps(cap, default=30.0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return float(fps) if fps and 1 <= fps <= 240 else default


def open_source(arg):
    if arg.startswith(NETWORK_PREFIXES):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = RTSP_FFMPEG_OPTIONS
        print(f"Opening network stream: {arg}")
        cap = cv2.VideoCapture(arg, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return (LatestFrameCapture(cap) if cap.isOpened() else cap), False
    if arg.isdigit():
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        print(f"Opening webcam {arg}...")
        cap = cv2.VideoCapture(int(arg), backend)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except cv2.error as exc:
            print(f"Warning: could not set webcam format: {exc}", file=sys.stderr)
        return cap, False
    if not os.path.isfile(arg):
        print(f"Error: file not found: {arg}", file=sys.stderr)
        print(f"Current folder: {os.getcwd()}", file=sys.stderr)
        sys.exit(1)
    print(f"Opening video: {arg}")
    return cv2.VideoCapture(arg), True
