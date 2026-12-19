from enum import IntEnum

import cv2
import numpy as np

from combine.motion import COLORS, PROC_WIDTH, draw_arrows, draw_heat
from combine.risk import draw_zone_risk

DISPLAY_WIDTH = 720
_HUD_WIDTH = 360
_HUD_BASE_HEIGHT = 195
_HUD_STREAM_HEIGHT = 215
_HUD_BG_PATCH = np.full(
    (_HUD_STREAM_HEIGHT, _HUD_WIDTH, 3), (20, 20, 20), dtype=np.uint8
)
VIEW_NAMES = ("FLOW ARROWS", "FLOW HEAT", "DENSITY OVERLAY", "ZONE RISK", "OFF")


class ViewMode(IntEnum):
    FLOW_ARROWS = 0
    FLOW_HEAT = 1
    DENSITY_OVERLAY = 2
    ZONE_RISK = 3
    OFF = 4


def render_overlay(vis_left, view_mode, flow, density, risk):
    h, w = vis_left.shape[:2]
    if view_mode == ViewMode.FLOW_ARROWS:
        if flow is not None:
            draw_arrows(vis_left, flow, w / PROC_WIDTH)
        return vis_left
    if view_mode == ViewMode.FLOW_HEAT:
        return draw_heat(vis_left, flow) if flow is not None else vis_left
    if view_mode == ViewMode.DENSITY_OVERLAY:
        if density is None:
            return vis_left
        dens_resized = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(vis_left, 0.55, dens_resized, 0.45, 0)
    if view_mode == ViewMode.ZONE_RISK and risk is not None:
        draw_zone_risk(vis_left, risk)
    return vis_left


def draw_hud(
    vis,
    metrics,
    level,
    count,
    infer_ms,
    fps,
    view_mode,
    density_lag=None,
    counter_error=None,
    stream_latency_ms=None,
):
    hud_h = min(
        _HUD_STREAM_HEIGHT if stream_latency_ms is not None else _HUD_BASE_HEIGHT,
        vis.shape[0],
    )
    hud_w = min(_HUD_WIDTH, vis.shape[1])
    if hud_h > 0 and hud_w > 0:
        roi = vis[0:hud_h, 0:hud_w]
        cv2.addWeighted(_HUD_BG_PATCH[0:hud_h, 0:hud_w], 0.8, roi, 0.2, 0, dst=roi)

    cv2.putText(
        vis,
        f"Motion: {level}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COLORS[level],
        2,
    )
    if counter_error:
        count_line = "Count : inference error"
    elif density_lag is None:
        count_line = "Count : computing..."
    else:
        count_line = f"Count : {count} (DM-Count {infer_ms:.0f} ms, lag {density_lag}f)"
    lines = [
        count_line,
        f"Accel : {metrics['acc']:+.1f}  (%w/s^2)",
        f"Speed : {metrics['speed']:.2f}  (% width/s)",
        f"Chaos : {metrics['chaos']:.2f}  (0-1)",
        f"Spread: {metrics['spread']:+.3f}",
        f"Moving: {metrics['moving'] * 100:.0f}% of frame",
        f"View  : {VIEW_NAMES[view_mode]}",
    ]
    if stream_latency_ms is not None:
        lines.append(f"Stream: {stream_latency_ms:.0f} ms latency")

    for i, text in enumerate(lines):
        cv2.putText(
            vis,
            text,
            (10, 52 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
    cv2.putText(
        vis,
        f"FPS {fps:.0f}",
        (max(10, vis.shape[1] - 105), 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
