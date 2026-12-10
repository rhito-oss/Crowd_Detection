import os  # File paths and directory handling
from collections import deque  # Fixed-size history buffer for count trends

import cv2  # OpenCV for video/image processing
import joblib  # Load/save trained risk model files
import numpy as np  # Numerical arrays and math operations

from combine.motion import analyze_flow  # Optical flow motion metrics

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
ZONE_ROWS = 3
ZONE_COLS = 3

# One feature vector per zone, in this orderj
FEATURES = ["count", "speed", "acc", "chaos", "spread", "moving", "count_trend"]
ACC_IDX = FEATURES.index("acc")

FEATURE_SMOOTH = 0.25       # smoothing of every feature (0..1, higher = faster)
ACC_FEATURE_SMOOTH = 0.15   # acceleration is noisier, so smooth it more
WARMUP_UPDATES = 8          # no scores until the features have settled
TREND_STEPS = 20            # count_trend compares with this many flow updates ago

RISK_SENSITIVITY = 1.0      # higher = reaches 1.0 sooner. Tune on your clips
RISK_SMOOTH = 0.3           # smoothing of the displayed risk
RISK_WARN = 0.4             # zone turns yellow
RISK_DANGER = 0.7           # zone turns red

DEFAULT_RISK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "risk_model.joblib",
)


# ---------------------------------------------------------------
# Features
# ---------------------------------------------------------------
class ZoneFeatureExtractor:
    """Turns (flow, density map) into one feature row per zone.

    The same class is used for training and for live scoring, so the
    numbers the model sees are computed identically in both cases.
    """

    def __init__(self, rows=ZONE_ROWS, cols=ZONE_COLS):
        self.rows = rows
        self.cols = cols
        self.n = rows * cols
        self.reset()

    def reset(self):
        self.prev_speed = [None] * self.n
        self.count_hist = [deque(maxlen=TREND_STEPS) for _ in range(self.n)]
        self.smooth = None
        self.steps = 0

    def update(self, flow, density_raw, dt):
        """flow: (H, W, 2) Farneback flow. density_raw: 2D DM-Count density map
        (its sum is the people count). Returns an (n_zones, n_features) array,
        or None while warming up or before the first density map exists."""
        if flow is None or density_raw is None:
            return None

        fh, fw = flow.shape[:2]
        dh, dw = density_raw.shape[:2]
        feats = np.zeros((self.n, len(FEATURES)), dtype=np.float32)

        i = 0
        for r in range(self.rows):
            for c in range(self.cols):
                fy0, fy1 = r * fh // self.rows, (r + 1) * fh // self.rows
                fx0, fx1 = c * fw // self.cols, (c + 1) * fw // self.cols
                dy0, dy1 = r * dh // self.rows, (r + 1) * dh // self.rows
                dx0, dx1 = c * dw // self.cols, (c + 1) * dw // self.cols

                # Motion statistics for this zone only
                zone = analyze_flow(flow[fy0:fy1, fx0:fx1], self.prev_speed[i], dt)
                valid = zone.get("valid", True)
                self.prev_speed[i] = zone["speed"] if valid else None

                # People in this zone = sum of the density map inside it
                count = float(density_raw[dy0:dy1, dx0:dx1].sum())
                hist = self.count_hist[i]
                trend = count - hist[0] if len(hist) == hist.maxlen else 0.0
                hist.append(count)

                feats[i] = [
                    count,
                    zone["speed"],
                    zone["acc"],
                    zone["chaos"],
                    zone["spread"],
                    zone["moving"],
                    trend,
                ]
                i += 1

        # Exponential smoothing, starting from the first real values
        if self.smooth is None:
            self.smooth = feats.copy()
        else:
            alpha = np.full(len(FEATURES), FEATURE_SMOOTH, dtype=np.float32)
            alpha[ACC_IDX] = ACC_FEATURE_SMOOTH
            self.smooth = (1.0 - alpha) * self.smooth + alpha * feats

        self.steps += 1
        if self.steps < WARMUP_UPDATES:
            return None
        return self.smooth.copy()


# ---------------------------------------------------------------
# Score -> risk
# ---------------------------------------------------------------
def scores_to_risk(scores, t0, scale, sensitivity=RISK_SENSITIVITY):
    """Isolation Forest scores are lower for more unusual samples.

    t0    : the 5th percentile of the training scores (still 'normal')
    scale : gap between the training median and t0
    Risk is 0 at or above t0 and reaches 1 when a score is about one
    'scale' below t0.
    """
    denom = max(scale / max(sensitivity, 1e-6), 1e-9)
    return np.clip((t0 - np.asarray(scores)) / denom, 0.0, 1.0)


class ZoneRiskScorer:
    """Live scoring: features -> Isolation Forest -> smoothed risk per zone."""

    def __init__(self, bundle):
        self.model = bundle["model"]
        self.t0 = bundle["t0"]
        self.scale = bundle["scale"]
        self.rows = bundle.get("rows", ZONE_ROWS)
        self.cols = bundle.get("cols", ZONE_COLS)
        self.extractor = ZoneFeatureExtractor(self.rows, self.cols)
        self.risk = None

    @classmethod
    def load_or_none(cls, path):
        if not os.path.isfile(path):
            print(f"Risk model not found at '{path}'. Zone risk is disabled.\n"
                  f"Train one with: python -m combine.train_risk <normal_video.mp4>")
            return None
        bundle = joblib.load(path)
        if bundle.get("features") != FEATURES:
            print("Risk model was trained with different features. "
                  "Retrain it with combine.train_risk. Zone risk is disabled.")
            return None
        return cls(bundle)

    def reset(self):
        self.extractor.reset()
        self.risk = None

    def update(self, flow, density_raw, dt):
        """Returns a (rows, cols) risk array in 0..1, or None if not ready."""
        feats = self.extractor.update(flow, density_raw, dt)
        if feats is None:
            return None
        scores = self.model.score_samples(feats)
        raw = scores_to_risk(scores, self.t0, self.scale)
        if self.risk is None:
            self.risk = raw
        else:
            self.risk = (1.0 - RISK_SMOOTH) * self.risk + RISK_SMOOTH * raw
        return self.risk.reshape(self.rows, self.cols)


# ---------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------
def _risk_color(r):
    if r >= RISK_DANGER:
        return (0, 0, 255)       # red
    if r >= RISK_WARN:
        return (0, 220, 255)     # yellow
    return (0, 200, 0)           # green


def draw_zone_risk(vis, risk):
    """Draw the zone grid on vis (in place). Zones at warn level or above are
    tinted. Every zone shows its risk as a percentage."""
    rows, cols = risk.shape
    h, w = vis.shape[:2]

    overlay = vis.copy()
    for r in range(rows):
        for c in range(cols):
            if risk[r, c] >= RISK_WARN:
                x0, x1 = c * w // cols, (c + 1) * w // cols
                y0, y1 = r * h // rows, (r + 1) * h // rows
                cv2.rectangle(overlay, (x0, y0), (x1, y1), _risk_color(risk[r, c]), -1)
    cv2.addWeighted(overlay, 0.3, vis, 0.7, 0, dst=vis)

    for r in range(rows):
        for c in range(cols):
            x0, x1 = c * w // cols, (c + 1) * w // cols
            y0, y1 = r * h // rows, (r + 1) * h // rows
            color = _risk_color(risk[r, c])
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1)
            text = f"{risk[r, c] * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            tx = x0 + (x1 - x0 - tw) // 2
            ty = y0 + (y1 - y0 + th) // 2
            cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4)
            cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2)


if __name__ == "__main__":
    import argparse
    from combine.counter import AsyncCrowdCounter, CrowdCounter
    from combine.motion import FRAME_GAP, PROC_WIDTH, compute_flow

    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_risk = os.path.join(base_dir, "risk_model.joblib")
    default_video = os.path.join(os.path.dirname(base_dir), "assets", "vids", "2.mp4")

    parser = argparse.ArgumentParser(description="Run ZoneRiskScorer on a video")
    parser.add_argument("--model", default=default_risk, help="Path to risk_model.joblib")
    parser.add_argument("--video", default=default_video, help="Path to input video")
    args = parser.parse_args()

    scorer = ZoneRiskScorer.load_or_none(args.model)
    if scorer is None:
        raise SystemExit(1)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps < 1 or video_fps > 240:
        video_fps = 30.0
    dt = FRAME_GAP / video_fps

    counter = AsyncCrowdCounter(CrowdCounter()).start()
    prev_gray = None
    frame_idx = 0
    risk = None

    print("Running ml_tester. Press Q or ESC to quit.")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        h, w = frame.shape[:2]
        infer_w = 640
        counter.submit(cv2.resize(frame, (infer_w, int(h * infer_w / w))))
        density_raw, _, _, _, _ = counter.get_latest_status()

        proc_h = int(h * PROC_WIDTH / w)
        small = cv2.resize(frame, (PROC_WIDTH, proc_h))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_gray is None:
            prev_gray = gray
        elif frame_idx % FRAME_GAP == 0:
            flow = compute_flow(prev_gray, gray)
            prev_gray = gray
            new_risk = scorer.update(flow, density_raw, dt)
            if new_risk is not None:
                risk = new_risk

        vis = cv2.resize(frame, (720, int(h * 720 / w)))
        if risk is not None:
            draw_zone_risk(vis, risk)

        cv2.imshow("Zone Risk Tester", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
