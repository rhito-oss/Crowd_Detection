import glob
import os

import cv2
import joblib
import numpy as np
from joblib_runner import FEATURES, ZONE_COLS, ZONE_ROWS, ZoneFeatureExtractor
from sklearn.ensemble import IsolationForest

from combine.counter import AsyncCrowdCounter, CrowdCounter
from combine.motion import FRAME_GAP, PROC_WIDTH, compute_flow

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
TRAINING_DIR = os.path.join(PROJECT_ROOT, "assets", "training_vids")
VIDEO_PATHS = sorted(glob.glob(os.path.join(TRAINING_DIR, "*.mp4")))
OUTPUT_MODEL_PATH = os.path.join(BASE_DIR, "risk_model.joblib")


def extract_video_features(video_path, counter, extractor):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps < 1 or video_fps > 240:
        video_fps = 30.0
    dt = FRAME_GAP / video_fps

    extractor.reset()
    prev_gray = None
    frame_idx = 0
    samples = []

    print(f"Processing {video_path} (FPS={video_fps:.1f})...")
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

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
            infer_w = 640
            infer_h = int(h * infer_w / w)
            infer_frame_img = cv2.resize(frame, (infer_w, infer_h))
            counter.submit(infer_frame_img)
            density_raw, _, _, _, _ = counter.get_latest_status()
            feats = extractor.update(flow, density_raw, dt)
            if feats is not None:
                samples.append(feats)
            print(
                f"  [{os.path.basename(video_path)}] frame={frame_idx} | batches={len(samples)}",
                flush=True,
            )

        frame_idx += 1

    cap.release()
    if not samples:
        return np.empty((0, len(FEATURES)), dtype=np.float32)
    return np.vstack(samples)


def main():
    counter = AsyncCrowdCounter(CrowdCounter()).start()
    extractor = ZoneFeatureExtractor(ZONE_ROWS, ZONE_COLS)

    all_features = []
    for path in VIDEO_PATHS:
        feats = extract_video_features(path, counter, extractor)
        print(f"  Collected {len(feats)} zone samples from {os.path.basename(path)}")
        if len(feats) > 0:
            all_features.append(feats)

    if not all_features:
        raise RuntimeError(
            "No training samples were collected from the provided videos."
        )

    X = np.vstack(all_features)
    print(f"Training IsolationForest on {len(X)} total zone samples...")

    model = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    model.fit(X)

    scores = model.score_samples(X)
    t0 = float(np.percentile(scores, 5))
    scale = float(np.median(scores) - t0)

    bundle = {
        "model": model,
        "t0": t0,
        "scale": scale,
        "features": FEATURES,
        "rows": ZONE_ROWS,
        "cols": ZONE_COLS,
    }
    joblib.dump(bundle, OUTPUT_MODEL_PATH)
    print(f"Saved trained risk model to: {OUTPUT_MODEL_PATH}")


if __name__ == "__main__":
    main()
