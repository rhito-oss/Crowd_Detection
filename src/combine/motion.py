import cv2
import numpy as np

PROC_WIDTH = 320
FRAME_GAP = 3
MIN_MAG = 0.3
MIN_MAG_FRACTION = MIN_MAG / PROC_WIDTH
HEATMAP_MAG_AT_PROC_WIDTH = 5.0
SMOOTH = 0.2
ACC_SMOOTH = 0.15
WARM_UP_STEPS = 5
AGITATION = 8

COLORS = {
    "CALM": (0, 200, 0),
    "NORMAL": (0, 165, 255),
    "AGITATED": (0, 0, 255),
}

CROWD_COUNT_CONF_PARAMS = (75, 345, 3)
CHAOS_CONF_PARAMS = (0.70, 0.90, 2)
ACC_CONF_PARAMS = (-0.5, 0.5, 1)
SPREAD_CONF_PARAMS = (-0.003, 0.003, 1)


def compute_flow(prev_gray, gray):
    return cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 5, 5, 1.2, 0)


def analyze_flow(flow, prev_speed=None, dt=0.1):
    fx, fy = flow[..., 0], flow[..., 1]
    mag = np.sqrt(fx**2 + fy**2)
    _, w = mag.shape

    moving = mag > MIN_MAG_FRACTION * w
    moving_ratio = float(moving.mean())

    if np.count_nonzero(moving) < 50:
        return {
            "speed": 0.0,
            "acc": 0.0,
            "chaos": 0.0,
            "spread": 0.0,
            "moving": moving_ratio,
            "valid": False,
        }

    speed = float(mag[moving].mean()) / w * 100.0 / dt
    acc = 0.0 if prev_speed is None else (speed - prev_speed) / dt

    ux = fx[moving] / mag[moving]
    uy = fy[moving] / mag[moving]
    chaos = float(1.0 - np.sqrt(ux.mean() ** 2 + uy.mean() ** 2))
    div = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)

    return {
        "speed": speed,
        "acc": acc,
        "chaos": chaos,
        "spread": float(div[moving].mean()),
        "moving": moving_ratio,
        "valid": True,
    }


def confidence_parser(x, y, n, w):
    if w == 3:
        m = (x + y) / 2
        if n <= x:
            return 1
        if n <= m:
            return 2
        return 3 if m < n < y else 4
    if w == 2:
        m = (x + y) / 2
        if n < x:
            return 1
        return 2 if n <= m else 3
    if w == 1:
        return 1 if x < n < y else 2
    return 0


def classify(spread, chaos, acc, crowd_count=0):
    confidence_sum = sum(
        confidence_parser(lo, hi, val, weight)
        for (lo, hi, weight), val in (
            (CROWD_COUNT_CONF_PARAMS, crowd_count),
            (CHAOS_CONF_PARAMS, chaos),
            (ACC_CONF_PARAMS, acc),
            (SPREAD_CONF_PARAMS, spread),
        )
    )
    if confidence_sum <= 4:
        return "CALM"
    return "NORMAL" if confidence_sum <= AGITATION else "AGITATED"


def draw_arrows(vis, flow, scale, step=12):
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    dx, dy = flow[ys, xs, 0], flow[ys, xs, 1]
    moving = dx * dx + dy * dy >= (MIN_MAG_FRACTION * w) ** 2
    for x, y, vx, vy in zip(
        xs[moving], ys[moving], dx[moving], dy[moving], strict=True
    ):
        p1 = (int(x * scale), int(y * scale))
        p2 = (int((x + vx * 4) * scale), int((y + vy * 4) * scale))
        cv2.arrowedLine(vis, p1, p2, (0, 255, 255), 1, tipLength=0.4)


def draw_heat(vis, flow):
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    mag_scale = HEATMAP_MAG_AT_PROC_WIDTH * mag.shape[1] / PROC_WIDTH
    mag = np.clip(mag / mag_scale, 0, 1)
    mag = cv2.resize(mag, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((mag * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(vis, 0.5, heat, 0.5, 0)
