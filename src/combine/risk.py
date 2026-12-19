import os
from collections import deque

import cv2
import joblib
import numpy as np

from combine.motion import analyze_flow

ZONE_ROWS = 3
ZONE_COLS = 3
FEATURES = ["count", "speed", "acc", "chaos", "spread", "moving", "count_trend"]
ACC_IDX = FEATURES.index("acc")
MOVING_IDX = FEATURES.index("moving")
SPEED_IDX = FEATURES.index("speed")

FEATURE_SMOOTH = 0.25
ACC_FEATURE_SMOOTH = 0.15
WARMUP_UPDATES = 8
TREND_STEPS = 20
RISK_SENSITIVITY = 1.0
RISK_SMOOTH = 0.12
RISK_WARN = 0.4
RISK_DANGER = 0.7


class ZoneFeatureExtractor:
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

    def update(self, flow, density_map, dt):
        if flow is None or density_map is None:
            return None

        fh, fw = flow.shape[:2]
        dh, dw = density_map.shape[:2]
        feats = np.zeros((self.n, len(FEATURES)), dtype=np.float32)

        i = 0
        for r in range(self.rows):
            fy0, fy1 = r * fh // self.rows, (r + 1) * fh // self.rows
            dy0, dy1 = r * dh // self.rows, (r + 1) * dh // self.rows
            for c in range(self.cols):
                fx0, fx1 = c * fw // self.cols, (c + 1) * fw // self.cols
                dx0, dx1 = c * dw // self.cols, (c + 1) * dw // self.cols

                zone = analyze_flow(flow[fy0:fy1, fx0:fx1], self.prev_speed[i], dt)
                self.prev_speed[i] = zone["speed"] if zone.get("valid", True) else None

                count = float(density_map[dy0:dy1, dx0:dx1].sum())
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
        return None if self.steps < WARMUP_UPDATES else self.smooth.copy()


def scores_to_risk(scores, t0, scale, sensitivity=RISK_SENSITIVITY):
    denom = max(scale / max(sensitivity, 1e-6), 1e-9)
    return np.clip((t0 - np.asarray(scores)) / denom, 0.0, 1.0)


class ZoneRiskScorer:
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
            print(
                "Risk model was trained with different features. Zone risk is disabled."
            )
            return None
        return cls(bundle)

    def reset(self):
        self.extractor.reset()
        self.risk = None

    def update(self, flow, density_map, dt):
        feats = self.extractor.update(flow, density_map, dt)
        if feats is None:
            return None
        raw = scores_to_risk(self.model.score_samples(feats), self.t0, self.scale)
        raw[(feats[:, MOVING_IDX] < 0.05) | (feats[:, SPEED_IDX] < 0.3)] = 0.0
        self.risk = (
            raw
            if self.risk is None
            else (1.0 - RISK_SMOOTH) * self.risk + RISK_SMOOTH * raw
        )
        return self.risk.reshape(self.rows, self.cols)


def _risk_color(r):
    if r >= RISK_DANGER:
        return (0, 0, 255)
    return (0, 220, 255) if r >= RISK_WARN else (0, 200, 0)


def draw_zone_risk(vis, risk):
    rows, cols = risk.shape
    h, w = vis.shape[:2]

    if np.any(risk >= RISK_WARN):
        overlay = vis.copy()
        for r in range(rows):
            y0, y1 = r * h // rows, (r + 1) * h // rows
            for c in range(cols):
                if risk[r, c] >= RISK_WARN:
                    x0, x1 = c * w // cols, (c + 1) * w // cols
                    cv2.rectangle(
                        overlay, (x0, y0), (x1, y1), _risk_color(risk[r, c]), -1
                    )
        cv2.addWeighted(overlay, 0.3, vis, 0.7, 0, dst=vis)

    for r in range(rows):
        y0, y1 = r * h // rows, (r + 1) * h // rows
        for c in range(cols):
            x0, x1 = c * w // cols, (c + 1) * w // cols
            color = _risk_color(risk[r, c])
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1)
            text = f"{risk[r, c] * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            pos = (x0 + (x1 - x0 - tw) // 2, y0 + (y1 - y0 + th) // 2)
            cv2.putText(vis, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
