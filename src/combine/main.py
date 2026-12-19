import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2

from combine import motion
from combine.alerts import AlertPersistence, AudioAlertPlayer, EmailAlertPersistence
from combine.capture import LatestFrameCapture, open_source, resolve_source_fps
from combine.counter import DEFAULT_MODEL_PATH, AsyncCrowdCounter, CrowdCounter
from combine.emailer import send_alert_async
from combine.motion import (
    ACC_SMOOTH,
    FRAME_GAP,
    PROC_WIDTH,
    SMOOTH,
    WARM_UP_STEPS,
    analyze_flow,
    classify,
    compute_flow,
)
from combine.overlay import DISPLAY_WIDTH, ViewMode, draw_hud, render_overlay
from combine.risk import ZoneRiskScorer

VIDEO_PATH = "assets/vids/1.mp4"
MODEL_PATH = DEFAULT_MODEL_PATH
RISK_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "assets",
    "models",
    "risk_model.joblib",
)
INFER_WIDTH = 384
COUNT_SCALE = 1.0
_VIDEO_PRESETS = {
    "1.mp4": ((40, 75, 3), (0.35, 0.55, 2), (-0.5, 0.5, 1), 1.0),
    "2.mp4": ((60, 80, 3), (0.50, 0.70, 2), (-0.5, 0.5, 1), 0.7),
    "3.mp4": ((250, 800, 3), (0.80, 0.95, 2), (-1.0, 1.0, 1), 1.0),
    "4.mp4": ((100, 400, 3), (0.70, 0.90, 2), (-0.5, 0.5, 1), 1.0),
    "5.mp4": ((75, 500, 3), (0.80, 0.90, 2), (-0.5, 0.5, 1), 0.9),
}
if (_preset := _VIDEO_PRESETS.get(os.path.basename(VIDEO_PATH))) is not None:
    (
        motion.CROWD_COUNT_CONF_PARAMS,
        motion.CHAOS_CONF_PARAMS,
        motion.ACC_CONF_PARAMS,
        COUNT_SCALE,
    ) = _preset
    motion.SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)


def _zero_smooth():
    return {"speed": 0.0, "acc": 0.0, "chaos": 0.0, "spread": 0.0, "moving": 0.0}


@dataclass
class MonitorState:
    prev_gray: object = None
    prev_speed_ps: float | None = None
    last_flow_time: float | None = None
    steps: int = 0
    frame_idx: int = 0
    flow: object = None
    risk: object = None
    smooth: dict = field(default_factory=_zero_smooth)
    level: str = "CALM"
    submitted_seq: int = -1
    stream_seq: int = 0
    last_frame: object = None

    def reset(self):
        self.prev_gray = None
        self.prev_speed_ps = None
        self.last_flow_time = None
        self.steps = 0
        self.frame_idx = 0
        self.flow = None
        self.risk = None
        self.smooth = _zero_smooth()
        self.level = "CALM"


def _step_motion(state, frame, count, density, dt, is_file, risk_scorer):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (PROC_WIDTH, max(1, int(h * PROC_WIDTH / w))))
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    updated = False
    if state.prev_gray is None:
        state.prev_gray = gray
        state.last_flow_time = time.perf_counter()
    elif state.frame_idx % FRAME_GAP == 0:
        if is_file:
            flow_dt = dt
        else:
            now_perf = time.perf_counter()
            flow_dt = min(max(now_perf - (state.last_flow_time or now_perf), 1e-3), 1.0)
            state.last_flow_time = now_perf

        state.flow = compute_flow(state.prev_gray, gray)
        state.prev_gray = gray
        raw = analyze_flow(state.flow, state.prev_speed_ps, flow_dt)

        for key in state.smooth:
            alpha = ACC_SMOOTH if key == "acc" else SMOOTH
            state.smooth[key] = (
                raw[key]
                if state.steps == 0
                else (1 - alpha) * state.smooth[key] + alpha * raw[key]
            )

        state.prev_speed_ps = raw["speed"] if raw["valid"] else None
        state.steps += 1
        if state.steps < WARM_UP_STEPS:
            state.smooth["acc"] = 0.0

        state.level = classify(
            state.smooth["spread"],
            state.smooth["chaos"],
            state.smooth["acc"],
            count,
        )
        if (
            risk_scorer is not None
            and (new_risk := risk_scorer.update(state.flow, density, flow_dt))
            is not None
        ):
            state.risk = new_risk
        updated = True

    state.frame_idx += 1
    return updated


def _render_frame(frame, state, status, view_mode, show_hud, fps, cap, is_live_stream):
    density, count, infer_ms, result_seq, counter_error = status
    density_lag = (
        state.submitted_seq - result_seq
        if state.submitted_seq >= 0 and result_seq >= 0
        else None
    )
    h, w = frame.shape[:2]
    vis_left = cv2.resize(frame, (DISPLAY_WIDTH, max(1, int(h * DISPLAY_WIDTH / w))))
    vis = render_overlay(vis_left, view_mode, state.flow, density, state.risk)
    if show_hud:
        draw_hud(
            vis,
            state.smooth,
            state.level,
            count,
            infer_ms,
            fps,
            view_mode,
            density_lag=density_lag,
            counter_error=counter_error,
            stream_latency_ms=cap.get_latency_ms() if is_live_stream else None,
        )
    return vis


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combined Crowd Motion (Farneback) + Crowd Counting (DM-Count)"
    )
    parser.add_argument(
        "--source",
        default=VIDEO_PATH,
        help="Video file path, webcam index (e.g. 0), or stream URL",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH, help="Path to DM-Count .pth checkpoint"
    )
    parser.add_argument(
        "--risk-model", default=RISK_MODEL_PATH, help="Path to risk_model.joblib"
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=INFER_WIDTH,
        help="Max width before DM-Count inference",
    )
    parser.add_argument(
        "--save", default=None, help="Optional output .mp4 path to record"
    )
    parser.add_argument(
        "--loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Loop video playback",
    )
    parser.add_argument(
        "--alert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable AGITATED alerts",
    )
    return parser.parse_args()


def run_source(source, args):
    cap, is_file = open_source(source)
    if not cap.isOpened():
        print("Error: could not open the source.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading DM-Count ({args.model}) and risk model ({args.risk_model})...")
    state = MonitorState()
    is_live_stream = isinstance(cap, LatestFrameCapture)
    pending_frame = None

    with ThreadPoolExecutor(max_workers=2) as pool:
        counter_fut = pool.submit(
            CrowdCounter,
            model_path=args.model,
            count_scale=COUNT_SCALE,
            max_infer_width=args.infer_width,
        )
        risk_fut = pool.submit(ZoneRiskScorer.load_or_none, args.risk_model)

        counter_sync = counter_fut.result()
        print(
            f"DM-Count ready on {counter_sync.device} (infer width: {args.infer_width})"
        )
        counter = AsyncCrowdCounter(counter_sync).start()
        if is_live_stream:
            _, fresh, next_seq = cap.read_if_new(state.stream_seq, wait_timeout=0.0)
            if fresh is not None:
                state.stream_seq = next_seq
                state.last_frame = fresh
                pending_frame = fresh
                state.submitted_seq = counter.submit(fresh, copy=False)
        else:
            ok, seed = cap.read()
            if ok and seed is not None:
                state.last_frame = seed
                pending_frame = seed
                state.submitted_seq = counter.submit(seed, copy=False)
        risk_scorer = risk_fut.result()

    audio_persist = AlertPersistence()
    email_persist = EmailAlertPersistence()
    player = AudioAlertPlayer()

    window = "Combined Crowd Analysis (Farneback + DM-Count)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    video_fps = resolve_source_fps(cap)
    file_dt = FRAME_GAP / video_fps
    print(
        f"Source FPS: {video_fps:.1f}, time step between flow updates: {file_dt:.3f}s"
    )
    print("Running. q/ESC = quit, SPACE = pause, V = change view, H = toggle HUD")

    view_mode, show_hud, paused = ViewMode.FLOW_HEAT, True, False
    fps, prev_time, last_print = 0.0, time.time(), 0.0
    display, writer, last_counter_error = None, None, None

    def _reset_all():
        state.reset()
        audio_persist.reset()
        email_persist.reset()
        if risk_scorer is not None:
            risk_scorer.reset()

    try:
        while True:
            if not paused:
                frame, got_new = None, False
                if pending_frame is not None:
                    frame = pending_frame
                    got_new = True
                    pending_frame = None
                elif is_live_stream:
                    ok, fresh, next_seq = cap.read_if_new(state.stream_seq)
                    if fresh is not None:
                        state.stream_seq = next_seq
                        state.last_frame = fresh
                        frame = fresh
                        got_new = True
                        state.submitted_seq = counter.submit(fresh, copy=False)
                    elif state.last_frame is not None:
                        frame = state.last_frame
                    elif not ok:
                        time.sleep(0.03)
                else:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        state.last_frame, got_new = frame, True
                        state.submitted_seq = counter.submit(frame, copy=False)
                    elif is_file:
                        if args.loop and state.frame_idx > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            _reset_all()
                            frame = None
                        else:
                            print("End of video.")
                            break
                    else:
                        time.sleep(0.03)
                        frame = None

                if frame is not None:
                    status = counter.get_latest_status()
                    density, count, _, _, counter_error = status
                    if counter_error and counter_error != last_counter_error:
                        print(
                            f"Crowd counter inference failed: {counter_error}",
                            file=sys.stderr,
                        )
                    last_counter_error = counter_error

                    if got_new:
                        flow_updated = _step_motion(
                            state, frame, count, density, file_dt, is_file, risk_scorer
                        )
                        now = time.time()
                        if flow_updated:
                            if args.alert and audio_persist.update(state.level, now):
                                player.play()
                            if args.alert and email_persist.update(state.level, now):
                                send_alert_async(
                                    subject="ALERT! Agitated Crowd Detected",
                                    body=(
                                        f"State: {state.level} | Count: {count} | "
                                        f"Chaos: {state.smooth['chaos']:.2f} | "
                                        f"Spread: {state.smooth['spread']:.3f}"
                                    ),
                                )
                            if now - last_print > 1.0:
                                lat = cap.get_latency_ms() if is_live_stream else None
                                lat_str = (
                                    f" latency={lat:.0f}ms" if lat is not None else ""
                                )
                                print(
                                    f"{state.level:8s} count={count:4d} "
                                    f"speed={state.smooth['speed']:.2f}%w/s "
                                    f"acc={state.smooth['acc']:+.1f} "
                                    f"chaos={state.smooth['chaos']:.2f} "
                                    f"spread={state.smooth['spread']:+.3f}{lat_str}"
                                )
                                last_print = now

                        if now > prev_time:
                            inst = 1.0 / (now - prev_time)
                            fps = 0.9 * fps + 0.1 * inst if fps > 0 else inst
                        prev_time = now

                    display = _render_frame(
                        frame,
                        state,
                        status,
                        view_mode,
                        show_hud,
                        fps,
                        cap,
                        is_live_stream,
                    )
                    if got_new and args.save:
                        if writer is None:
                            writer = cv2.VideoWriter(
                                args.save,
                                cv2.VideoWriter_fourcc(*"mp4v"),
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
                if not paused:
                    _reset_all()
                prev_time = time.time()
            elif key in (ord("v"), ord("V"), ord("h"), ord("H")):
                if key in (ord("v"), ord("V")):
                    view_mode = ViewMode((view_mode + 1) % len(ViewMode))
                else:
                    show_hud = not show_hud
                if paused and state.last_frame is not None:
                    display = _render_frame(
                        state.last_frame,
                        state,
                        counter.get_latest_status(),
                        view_mode,
                        show_hud,
                        fps,
                        cap,
                        is_live_stream,
                    )
                    cv2.imshow(window, display)

            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        counter.stop()
        player.close()
        if writer is not None:
            writer.release()
            print(f"Saved output video to: {args.save}")
        cap.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    run_source(args.source, args)


if __name__ == "__main__":
    main()
