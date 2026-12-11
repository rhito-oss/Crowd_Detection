# Importing nessesary external libraries
import argparse
from collections import deque
import ctypes
import os
import shutil
import subprocess
import sys
import time
import cv2
import joblib
import numpy as np

# Importing functions and deafult model path from the counter file
from combine.counter import AsyncCrowdCounter, CrowdCounter, DEFAULT_MODEL_PATH
from combine.emailer import send_alert_async
import combine.motion as motion

from combine.motion import (
    ACC_SMOOTH,
    CHAOS_LIMIT,
    COLORS,
    FAST_SPEED,
    FRAME_GAP,
    PROC_WIDTH,
    SMOOTH,
    STILL_SPEED,
    WARM_UP_STEPS,
    analyze_flow,
    classify,
    compute_flow,
    draw_arrows,
    draw_heat,
)

DISPLAY_WIDTH = 720
VIEW_NAMES = ["FLOW ARROWS", "FLOW HEAT", "DENSITY OVERLAY", "ZONE RISK", "OFF"]

# Zone Risk (Isolation Forest) settings
ZONE_ROWS = 3
ZONE_COLS = 3
FEATURES = ["count", "speed", "acc", "chaos", "spread", "moving", "count_trend"]
ACC_IDX = FEATURES.index("acc")
FEATURE_SMOOTH = 0.25
ACC_FEATURE_SMOOTH = 0.15
WARMUP_UPDATES = 8
TREND_STEPS = 20
RISK_SENSITIVITY = 1.0
RISK_SMOOTH = 0.12
RISK_WARN = 0.4
RISK_DANGER = 0.7
DEFAULT_RISK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "risk_model.joblib",
)
VIDEO_PATH = os.path.join("assets", "vids", "4.mp4")
# VIDEO_PATH = "0"


ALERT_HOLD_SECONDS = 0.5
EMAIL_CONSECUTIVE_AGITATED = 2
EMAIL_COOLDOWN_SECONDS = 120
_MCI_ALERT_ALIAS = "combine_crowd_alert"
_MCI_ALERT_OPEN = False

# Per-video threshold overrides
COUNT_SCALE = 1.0
match os.path.basename(VIDEO_PATH):
    case "1.mp4":
        motion.STILL_SPEED = 1.0
        motion.FAST_SPEED = 1.5
        motion.CHAOS_LIMIT = 0.6
        motion.CROWD_COUNT_CONF_PARAMS = (40, 75, 3)
        motion.CHAOS_CONF_PARAMS = (0.35, 0.55, 2)
        motion.ACC_CONF_PARAMS = (-0.5, 0.5, 1)
        motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)
        COUNT_SCALE = 1.0

    case "2.mp4":
        motion.STILL_SPEED = 1.0
        motion.FAST_SPEED = 1.0
        motion.CHAOS_LIMIT = 1.0
        motion.CROWD_COUNT_CONF_PARAMS = (60, 80, 3)
        motion.CHAOS_CONF_PARAMS = (0.50, 0.70, 2)
        motion.ACC_CONF_PARAMS = (-0.5, 0.5, 1)
        motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)
        COUNT_SCALE = 0.7
    case "3.mp4":
        motion.STILL_SPEED = STILL_SPEED
        motion.FAST_SPEED = FAST_SPEED
        motion.CHAOS_LIMIT = CHAOS_LIMIT
        motion.CROWD_COUNT_CONF_PARAMS = (250, 800, 3)
        motion.CHAOS_CONF_PARAMS = (0.80, 0.95, 2)
        motion.ACC_CONF_PARAMS = (-1.0, 1.0, 1)
        motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)
        COUNT_SCALE = 1.0

    case "4.mp4":
        motion.STILL_SPEED = STILL_SPEED
        motion.FAST_SPEED = FAST_SPEED
        motion.CHAOS_LIMIT = CHAOS_LIMIT
        motion.CROWD_COUNT_CONF_PARAMS = (100, 400, 3)
        motion.CHAOS_CONF_PARAMS = (0.70, 0.90, 2)
        motion.ACC_CONF_PARAMS = (-0.5, 0.5, 1)
        motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)
        COUNT_SCALE = 1.0
    case "5.mp4":
        motion.STILL_SPEED = STILL_SPEED
        motion.FAST_SPEED = FAST_SPEED
        motion.CHAOS_LIMIT = CHAOS_LIMIT
        motion.CROWD_COUNT_CONF_PARAMS = (75, 500, 3)
        motion.CHAOS_CONF_PARAMS = (0.80, 0.90, 2)
        motion.ACC_CONF_PARAMS = (-0.5, 0.5, 1)
        motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)
        COUNT_SCALE = 0.9

ALERT_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "crowd_alert.mp3",
)


class ZoneFeatureExtractor:
    """Turns (flow, density map) into one feature row per zone."""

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

                zone = analyze_flow(flow[fy0:fy1, fx0:fx1], self.prev_speed[i], dt)
                valid = zone.get("valid", True)
                self.prev_speed[i] = zone["speed"] if valid else None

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


def scores_to_risk(scores, t0, scale, sensitivity=RISK_SENSITIVITY):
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
            print(f"Risk model not found at '{path}'. Zone risk is disabled.")
            return None
        bundle = joblib.load(path)
        if bundle.get("features") != FEATURES:
            print("Risk model was trained with different features. Zone risk is disabled.")
            return None
        return cls(bundle)

    def reset(self):
        self.extractor.reset()
        self.risk = None

    def update(self, flow, density_raw, dt):
        feats = self.extractor.update(flow, density_raw, dt)
        if feats is None:
            return None
        scores = self.model.score_samples(feats)
        raw = scores_to_risk(scores, self.t0, self.scale)
        # Gate out empty/inactive zones so empty floors don't trigger false anomalies
        inactive = (feats[:, FEATURES.index("moving")] < 0.05) | (feats[:, FEATURES.index("speed")] < 0.3)
        raw[inactive] = 0.0
        if self.risk is None:
            self.risk = raw
        else:
            self.risk = (1.0 - RISK_SMOOTH) * self.risk + RISK_SMOOTH * raw
        return self.risk.reshape(self.rows, self.cols)


def _risk_color(r):
    if r >= RISK_DANGER:
        return (0, 0, 255)
    if r >= RISK_WARN:
        return (0, 220, 255)
    return (0, 200, 0)


def draw_zone_risk(vis, risk):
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
            cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


class EmailAlertPersistence:

    def __init__(self, consecutive_required, cooldown_seconds):
        self.consecutive_required = consecutive_required
        self.cooldown_seconds = cooldown_seconds
        self.consecutive_agitated = 0
        self.last_sent_at = None

    def reset(self):
        self.consecutive_agitated = 0

    def update(self, level, now):
        if level != "AGITATED":
            self.consecutive_agitated = 0
            return False
        self.consecutive_agitated += 1
        if self.consecutive_agitated < self.consecutive_required:
            return False
        if self.last_sent_at is not None and now - self.last_sent_at < self.cooldown_seconds:
            return False
        self.last_sent_at = now
        self.consecutive_agitated = 0
        return True


class AlertPersistence:

    def __init__(self, hold_seconds):
        self.hold_seconds = hold_seconds
        self.agitated_since = None
        self.played = False

    def reset(self):
        self.agitated_since = None
        self.played = False

    def update(self, level, now):
        if level != "AGITATED":
            self.reset()
            return False
        if self.agitated_since is None:
            self.agitated_since = now
            return False
        if now - self.agitated_since >= self.hold_seconds and not self.played:
            self.played = True
            return True
        return False


def play_crowd_alert():
    global _MCI_ALERT_OPEN
    if not os.path.isfile(ALERT_SOUND_PATH):
        print(f"Alert sound not found: {ALERT_SOUND_PATH}", file=sys.stderr)
        return

    ffplay = shutil.which("ffplay")
    if ffplay:
        try:
            subprocess.Popen(
                [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", ALERT_SOUND_PATH],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return
        except OSError as exc:
            print(f"Could not start ffplay for the crowd alert: {exc}", file=sys.stderr)

    if os.name == "nt":
        winmm = ctypes.WinDLL("winmm")

        def mci(command):
            return winmm.mciSendStringW(command, None, 0, 0)

        if not _MCI_ALERT_OPEN:
            quoted_path = ALERT_SOUND_PATH.replace('"', '')
            if mci(f'open "{quoted_path}" type mpegvideo alias {_MCI_ALERT_ALIAS}') != 0:
                print("Could not open the crowd alert MP3.", file=sys.stderr)
                return
                
            _MCI_ALERT_OPEN = True
        mci(f"seek {_MCI_ALERT_ALIAS} to start")
        if mci(f"play {_MCI_ALERT_ALIAS}") != 0:
            print("Could not play the crowd alert MP3.", file=sys.stderr)
        return

    print("MP3 alert playback requires ffplay on this platform.", file=sys.stderr)


def open_source(arg):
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


def draw_hud(vis, metrics, level, count, infer_ms, fps, view_name, density_lag=None, counter_error=None):
    color = COLORS[level]
    roi = vis[0:195, 0:360]
    bg = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(bg, 0.8, roi, 0.2, 0, dst=roi)
    cv2.putText(vis, f"Motion: {level}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    lag_text = "n/a" if density_lag is None else f"{density_lag}f"
    count_line = (
        "Count : inference error"
        if counter_error
        else f"Count : {count} (DM-Count {infer_ms:.0f} ms, lag {lag_text})"
    )
    lines = [
        count_line,
        f"Accel : {metrics['acc']:+.1f}  (%w/s^2)",
        f"Speed : {metrics['speed']:.2f}  (% width/s)",
        f"Chaos : {metrics['chaos']:.2f}  (0-1)",
        f"Spread: {metrics['spread']:+.3f}",
        f"Moving: {metrics['moving'] * 100:.0f}% of frame",
        f"View  : {view_name}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            vis, text, (10, 52 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    cv2.putText(
        vis, f"FPS {fps:.0f}", (vis.shape[1] - 105, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Combined Crowd Motion (Farneback) + Crowd Counting (DM-Count)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to DM-Count .pth checkpoint")
    parser.add_argument("--risk-model", default=DEFAULT_RISK_PATH, help="Path to risk_model.joblib")
    parser.add_argument("--save", default=None, help="Optional output .mp4 path to record")
    parser.add_argument(
        "--loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Loop video playback (enabled by default; use --no-loop to stop at the end)",
    )
    parser.add_argument(
        "--alert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Play audio alert on AGITATED state (enabled by default; use --no-alert to disable)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_source(VIDEO_PATH, args)


def run_source(source, args):
    cap, is_file = open_source(source)
    if not cap.isOpened():
        print("Error: could not open the source.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading DM-Count model from {args.model}...")
    counter = AsyncCrowdCounter(CrowdCounter(model_path=args.model, count_scale=COUNT_SCALE)).start()
    risk_scorer = ZoneRiskScorer.load_or_none(args.risk_model)

    window = "Combined Crowd Analysis (Farneback + DM-Count)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps < 1 or video_fps > 240:
        video_fps = 30.0
    dt = FRAME_GAP / video_fps
    print(f"Source FPS: {video_fps:.1f}, time step between flow updates: {dt:.3f}s")

    prev_gray = None
    prev_speed_ps = None
    steps = 0
    frame_idx = 0
    flow = None
    risk = None
    smooth = {"speed": 0.0, "acc": 0.0, "chaos": 0.0, "spread": 0.0, "moving": 0.0}
    level = "CALM"
    view = 1  # 0 = arrows, 1 = flow heat, 2 = density overlay, 3 = off
    paused = False
    fps = 0.0
    prev_time = time.time()
    last_print = 0.0
    display = None
    writer = None
    alert_persistence = AlertPersistence(ALERT_HOLD_SECONDS)
    email_alert_persistence = EmailAlertPersistence(
        EMAIL_CONSECUTIVE_AGITATED, EMAIL_COOLDOWN_SECONDS
    )
    last_counter_error = None

    print("Running. q/ESC = quit, SPACE = pause, V = change view")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file:
                        if args.loop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            prev_gray = None
                            prev_speed_ps = None
                            frame_idx = 0
                            flow = None
                            steps = 0
                            smooth = {key: 0.0 for key in smooth}
                            level = "CALM"
                            alert_persistence.reset()
                            email_alert_persistence.reset()
                            if risk_scorer is not None:
                                risk_scorer.reset()
                            risk = None
                            continue
                        print("End of video.")
                        break
                    time.sleep(0.05)
                    continue

                submitted_seq = counter.submit(frame)
                density, count, infer_ms, result_seq, counter_error = counter.get_latest_status()
                density_lag = submitted_seq - result_seq if result_seq >= 0 else None
                if counter_error and counter_error != last_counter_error:
                    print(f"Crowd counter inference failed: {counter_error}", file=sys.stderr)
                last_counter_error = counter_error

                h, w = frame.shape[:2]
                proc_h = int(h * PROC_WIDTH / w)
                small = cv2.resize(frame, (PROC_WIDTH, proc_h))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)

                if prev_gray is None:
                    prev_gray = gray
                elif frame_idx % FRAME_GAP == 0:
                    flow = compute_flow(prev_gray, gray)
                    prev_gray = gray
                    raw = analyze_flow(flow, prev_speed_ps, dt)
                    for k in smooth:
                        if steps == 0:
                            smooth[k] = raw[k]
                        else:
                            alpha = ACC_SMOOTH if k == "acc" else SMOOTH
                            smooth[k] = (1 - alpha) * smooth[k] + alpha * raw[k]
                    prev_speed_ps = raw["speed"] if raw["valid"] else None
                    steps += 1
                    if steps < WARM_UP_STEPS:
                        smooth["acc"] = 0.0

                    level = classify(smooth["spread"], smooth["chaos"], smooth["acc"], count)
                    if risk_scorer is not None:
                        new_risk = risk_scorer.update(flow, density, dt)
                        if new_risk is not None:
                            risk = new_risk

                    now = time.time()
                    if args.alert and alert_persistence.update(level, now):
                        play_crowd_alert()
                    if args.alert and email_alert_persistence.update(level, now):
                        send_alert_async(
                            subject="ALERT! Agitated Crowd Detected",
                            body=f"State: {level} | Count: {count} | Chaos: {smooth['chaos']:.2f} | Spread: {smooth['spread']:.3f}",
                        )

                    if now - last_print > 1.0:
                        print(
                            f"{level:8s} count={count:4d} speed={smooth['speed']:.2f}%w/s "
                            f"acc={smooth['acc']:+.1f} "
                            f"chaos={smooth['chaos']:.2f} spread={smooth['spread']:+.3f}"
                        )
                        last_print = now
                frame_idx += 1

                disp_h = int(h * DISPLAY_WIDTH / w)
                vis_left = cv2.resize(frame, (DISPLAY_WIDTH, disp_h))

                if view == 0:
                    if flow is not None:
                        draw_arrows(vis_left, flow, DISPLAY_WIDTH / PROC_WIDTH)
                    vis = vis_left
                elif view == 1:
                    vis = draw_heat(vis_left, flow) if flow is not None else vis_left
                elif view == 2:
                    if density is not None:
                        dens_resized = cv2.resize(density, (DISPLAY_WIDTH, disp_h), interpolation=cv2.INTER_LINEAR)
                        vis = cv2.addWeighted(vis_left, 0.55, dens_resized, 0.45, 0)
                    else:
                        vis = vis_left
                elif view == 3:
                    vis = vis_left
                    if risk is not None:
                        draw_zone_risk(vis, risk)
                else:
                    vis = vis_left

                t = time.time()
                if t > prev_time:
                    inst = 1.0 / (t - prev_time)
                    fps = 0.9 * fps + 0.1 * inst if fps > 0 else inst
                prev_time = t

                draw_hud(
                    vis,
                    smooth,
                    level,
                    count,
                    infer_ms,
                    fps,
                    VIEW_NAMES[view],
                    density_lag=density_lag,
                    counter_error=counter_error,
                )
                display = vis

                if args.save and display is not None:
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            args.save,
                            fourcc,
                            video_fps,
                            (display.shape[1], display.shape[0]),
                        )
                    writer.write(display)

            if display is not None:
                cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                alert_persistence.reset()
                if not paused:
                    prev_gray = None
                    prev_speed_ps = None
                    frame_idx = 0
                    flow = None
                    steps = 0
                    smooth = {key: 0.0 for key in smooth}
                    level = "CALM"
                prev_time = time.time()
            if key == ord("v"):
                view = (view + 1) % len(VIEW_NAMES)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        counter.stop()
        if writer is not None:
            writer.release()
            print(f"Saved output video to: {args.save}")
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
