import contextlib
import os
import threading
import time
import traceback

import cv2
import numpy as np
import torch

from combine.models import vgg19

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "models",
    "model_qnrf.pth",
)
MODEL_FILE_ID = "1nnIHPaV9RGqK8JHL645zmRvkNrahD9ru"
_TORCH_THREAD_LOCK = threading.Lock()
_TORCH_INTEROP_CONFIGURED = False


def ensure_model_weights(model_path):
    if os.path.exists(model_path):
        return model_path
    if os.path.basename(model_path) != "model_qnrf.pth":
        raise FileNotFoundError(f"Model not found at '{model_path}'.")

    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    import gdown

    print(
        f"Model weights not found at '{model_path}'. Downloading DM-Count QNRF weights..."
    )
    gdown.download(id=MODEL_FILE_ID, output=model_path, quiet=False)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Download completed, but '{model_path}' was not found."
        )
    return model_path


def configure_cpu_threads():
    global _TORCH_INTEROP_CONFIGURED
    total_cores = os.cpu_count() or 4
    intra_threads = max(1, total_cores - 1)
    with _TORCH_THREAD_LOCK:
        torch.set_num_threads(intra_threads)
        if not _TORCH_INTEROP_CONFIGURED:
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(1)
            _TORCH_INTEROP_CONFIGURED = True


class CrowdCounter:
    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        device=None,
        count_scale=1.0,
        max_infer_width=None,
    ):
        model_path = ensure_model_weights(model_path)
        self.count_scale = count_scale
        self.max_infer_width = max_infer_width
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cpu":
            configure_cpu_threads()

        self.model = vgg19().to(self.device)
        state = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        if not isinstance(state, dict):
            raise TypeError(
                f"Checkpoint at '{model_path}' does not contain a state dictionary."
            )
        self.model.load_state_dict(
            {k.removeprefix("module."): v for k, v in state.items()}, strict=True
        )
        self.model.to(memory_format=torch.channels_last).eval()

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._density_peak_ema = None

    def infer_frame(self, frame_bgr):
        if (
            self.max_infer_width
            and self.max_infer_width > 0
            and frame_bgr.shape[1] > self.max_infer_width
        ):
            h, w = frame_bgr.shape[:2]
            frame_bgr = cv2.resize(
                frame_bgr,
                (self.max_infer_width, max(1, round(h * self.max_infer_width / w))),
                interpolation=cv2.INTER_AREA,
            )

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inp = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
            .div_(255.0)
        )
        inp = ((inp - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )
        amp_ctx = (
            torch.amp.autocast("cuda")
            if self.device.type == "cuda"
            and hasattr(torch, "amp")
            and hasattr(torch.amp, "autocast")
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            density, _ = self.model(inp)

        count = round(torch.sum(density).item() * self.count_scale)
        vis_img = density[0, 0].cpu().numpy().astype(np.float32, copy=False)
        peak = float(vis_img.max()) if vis_img.size else 0.0
        if self._density_peak_ema is None:
            self._density_peak_ema = max(peak, 1e-6)
        elif peak > self._density_peak_ema:
            self._density_peak_ema = peak
        else:
            self._density_peak_ema = max(
                1e-6, 0.95 * self._density_peak_ema + 0.05 * peak
            )

        vis_img = (np.clip(vis_img / self._density_peak_ema, 0.0, 1.0) * 255).astype(
            np.uint8
        )
        return cv2.applyColorMap(vis_img, cv2.COLORMAP_JET), count


class AsyncCrowdCounter:
    def __init__(self, counter):
        self.counter = counter
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop_event = threading.Event()
        self._latest_frame = None
        self._submitted_seq = -1
        self._density = None
        self._count = 0
        self._infer_ms = 0.0
        self._result_seq = -1
        self._error = None
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        self._new_frame.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def submit(self, frame_bgr, copy=True):
        frame = frame_bgr.copy() if copy else frame_bgr
        with self._lock:
            self._submitted_seq += 1
            self._latest_frame = frame
            seq = self._submitted_seq
            self._new_frame.set()
        return seq

    def get_latest_status(self):
        with self._lock:
            return (
                self._density,
                self._count,
                self._infer_ms,
                self._result_seq,
                self._error,
            )

    def _worker(self):
        last_seen = -1
        while not self._stop_event.is_set():
            self._new_frame.wait()
            if self._stop_event.is_set():
                break
            with self._lock:
                if self._latest_frame is None or self._submitted_seq == last_seen:
                    self._new_frame.clear()
                    continue
                frame = self._latest_frame
                frame_seq = self._submitted_seq
                last_seen = frame_seq
                self._new_frame.clear()

            t0 = time.perf_counter()
            try:
                density_bgr, count = self.counter.infer_frame(frame)
            except (RuntimeError, ValueError, TypeError, cv2.error, OSError) as exc:
                traceback.print_exc()
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._density = density_bgr
                self._count = count
                self._infer_ms = elapsed_ms
                self._result_seq = frame_seq
                self._error = None
