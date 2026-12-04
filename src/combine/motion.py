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

STILL_SPEED = 1.0
FAST_SPEED = 1.5
CHAOS_LIMIT = 0.6

COLORS = {
    "CALM": (0, 200, 0),
    "NORMAL": (0, 165, 255),
    "AGITATED": (0, 0, 255),
}


def compute_flow(prev_gray, gray):
    """Farneback dense optical flow. Returns an (H, W, 2) array of (dx, dy)."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def analyze_flow(flow, prev_speed=None, dt=0.1):
    """Turn a flow field into crowd-level motion metrics."""
    fx, fy = flow[..., 0], flow[..., 1]
    mag = np.sqrt(fx ** 2 + fy ** 2)
    _, w = mag.shape

    moving = mag > MIN_MAG_FRACTION * w
    moving_ratio = float(moving.mean())

    if moving.sum() < 50:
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
    resultant = np.sqrt(ux.mean() ** 2 + uy.mean() ** 2)
    chaos = float(1.0 - resultant)

    div = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)
    spread = float(div[moving].mean())

    return {
        "speed": speed,
        "acc": acc,
        "chaos": chaos,
        "spread": spread,
        "moving": moving_ratio,
        "valid": True,
    }


def confidence_parser(x, y, n, w):
    """Map a value to the original weighted confidence bands, including boundaries."""
    c = 0
    if w == 3:
        m = (x + y) / 2
        if n <= x:
            c = 1
        elif n <= m:
            c = 2
        elif m < n < y:
            c = 3
        else:
            c = 4
    elif w == 2:
        m = (x + y) / 2
        if n < x:
            c = 1
        elif n <= m:
            c = 2
        else:
            c = 3
    elif w == 1:
        if x < n < y:
            c = 1
        else:
            c = 2
    return c


def classify(spread, chaos, acc, crowd_count=0):
    crowd_count_confidence = confidence_parser(500, 1000, crowd_count, 3)
    chaos_confidence = confidence_parser(0.70, 0.90, chaos, 2)
    acc_confidence = confidence_parser(-0.5, 0.5, acc, 1)
    spread_confidence = confidence_parser(-0.003, 0.003, spread, 1)

    confidence_sum = (
        crowd_count_confidence
        + chaos_confidence
        + acc_confidence
        + spread_confidence
    )
    # Maximum score is 11: count (4), chaos (3), acceleration (2), spread (2).
    if confidence_sum <= 4:
        return "CALM"
    if confidence_sum <= 7:
        return "NORMAL"
    return "AGITATED"


def draw_arrows(vis, flow, scale, step=12):
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    vectors = flow[ys, xs]
    dx, dy = vectors[..., 0], vectors[..., 1]
    min_mag_px = MIN_MAG_FRACTION * w
    moving = dx * dx + dy * dy >= min_mag_px ** 2
    for x, y, vx, vy in zip(xs[moving], ys[moving], dx[moving], dy[moving]):
        p1 = (int(x * scale), int(y * scale))
        p2 = (int((x + vx * 4) * scale), int((y + vy * 4) * scale))
        cv2.arrowedLine(vis, p1, p2, (0, 255, 255), 1, tipLength=0.4)


def draw_heat(vis, flow):
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    proc_width = mag.shape[1]
    mag_scale = HEATMAP_MAG_AT_PROC_WIDTH * proc_width / PROC_WIDTH
    mag = np.clip(mag / mag_scale, 0, 1)
    mag = cv2.resize(
        mag, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    heat = cv2.applyColorMap((mag * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(vis, 0.5, heat, 0.5, 0)
