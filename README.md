# Combine: Crowd Motion and Crowd Counting
```powershell
$env:COMBINE_EMAIL_SEND="rhitabrata41@gmail.com"; $env:COMBINE_EMAIL_RECEIVE="saurabhchaturvedi0807@gmail.com";
$env:COMBINE_EMAIL_PASSWORD="bkpv wihk cesd pfcq"; uv run combine --risk-model D:\projects\Crowd_Detection\Final\tests\risk_model.joblib --no-alert 
```
or 
uv run combine --risk-model D:\projects\Crowd_Detection\Final\tests\risk_model.joblib
uv run python D:\projects\Crowd_Detection\Final\tests\joblib_trainer.py


**Combine** is a real-time crowd monitoring and anomaly detection system that fuses **crowd counting** with **crowd motion analysis** to detect overcrowding and panic events in video streams or live webcam feeds.

## Overview & Purpose

- **Role:** Automated surveillance and crowd safety assistant that continuously estimates crowd size, tracks movement dynamics, classifies the scene state (`NORMAL`, `CROWDED`, or `PANIC`), and triggers an audio alert (`assets\crowd_alert.mp3`) when thresholds are exceeded.
- **Why OpenCV (Farneback Optical Flow):** OpenCV (`cv2.calcOpticalFlowFarneback`) computes dense pixel-level motion vectors between consecutive frames without requiring per-person tracking. From these vectors, Combine derives speed, directional spread, chaos, and acceleration—making it effective at detecting sudden dispersion, surging, or panic in dense crowds.
- **Why DM-Count (VGG-19 Backbone):** Combine uses **DM-Count** (`model_qnrf.pth`), an AI crowd-counting model built on **VGG-19**. Instead of trying to draw a box around every individual person (which often fails when people overlap or are far away), it creates a heat-like **density map** showing where people are concentrated and adds it up to estimate the total crowd size—even in very dense scenes.

## Installation

These steps start from an existing Combine project folder; **you do not need to clone a Git repository**.

### 1. Install uv

Open Windows Terminal or PowerShell. Install uv with WinGet:

```powershell
winget install --id astral-sh.uv -e
```

If WinGet is unavailable, use uv's official PowerShell installer instead:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal, then confirm uv is available:

```powershell
uv --version
```

### 2. Clone the project and install <name>'s Python environment

Change to the Combine folder (adjust this path if your folder is elsewhere):

```powershell
git clone https://github.com/rhito-oss/Crowd_Detection.git 
cd Crowd_Detection\
uv sync
```

`uv sync` creates `.venv`, installs the project and its dependencies, and uses Python 3.14 as specified by the project. The DM-Count checkpoint is expected at `assets\model_qnrf.pth`; if it is missing, Combine attempts to download it on first run.

Requirements: Windows, a working webcam or video file(To be stored inside the `assets/`), and `ffplay` on `PATH` for MP3 alert playback. `ffplay` is included with FFmpeg.

## Choose a video or webcam

The default video is `assets\CD.mp4`. Set `VIDEO_PATH` near the top of `src\combine\main.py` to choose another video:

```python
VIDEO_PATH = os.path.join("assets", "CD.mp4")
```

To use webcam 0 instead, set:

```python
VIDEO_PATH = "0"
```

The alert sound is read from `assets\crowd_alert.mp3`. Keep that file there, and make sure `ffplay` is available on `PATH` for playback.

## Run

```powershell
uv run combine
```

By default, video playback loops. Useful options:

```powershell
uv run combine --no-loop                 # stop when the video ends
uv run combine --model path\to\model.pth # use another DM-Count checkpoint
```

## Controls

- `V`: cycle through flow arrows, flow heatmap, density overlay, and no overlay
- `Space`: pause or resume
- `Q` or `Esc`: quit

## Architecture and Code Flow

### Runtime Pipeline (`src/combine/`)

```mermaid
flowchart TD
    Init["__init__.py: exports main()"] --> MainStart["main.py: main() parses --model and --no-loop"]

    subgraph CounterInit["counter.py: Model & Async Thread Setup"]
        EnsureW["ensure_model_weights(): checks assets/model_qnrf.pth, downloads if missing"]
        BuildModel["models.py: vgg19() builds VGG(make_layers(cfg['E'])) + reg_layer + density_layer"]
        LoadWeights["CrowdCounter.__init__(): loads state_dict onto CUDA/CPU, sets eval()"]
        StartThread["AsyncCrowdCounter.__init__(): starts daemon worker thread"]
        EnsureW --> BuildModel --> LoadWeights --> StartThread
    end

    MainStart --> EnsureW
    StartThread --> OpenCap["main.py: cv2.VideoCapture(VIDEO_PATH or webcam 0), reads video_fps & dt"]
    OpenCap --> ReadFrame["main.py: read frame (loop if --no-loop is not set) & resize to 640x360"]

    subgraph MotionPipe["motion.py: Optical Flow & Classification"]
        Gray["Convert frame to grayscale"]
        Farneback["analyze_flow(): cv2.calcOpticalFlowFarneback(prev_gray, gray)"]
        FlowStats["Compute mag/ang, speed (dt-scaled), spread, chaos, acc (EMA smoothed)"]
        Gray --> Farneback --> FlowStats
    end

    subgraph AsyncInfer["counter.py: Background Inference"]
        Submit["AsyncCrowdCounter.submit(frame): stores latest frame under lock"]
        Worker["Worker thread: CrowdCounter.predict() -> preprocess (RGB, resize <=1024, normalize) -> VGG.forward() -> mu.sum()"]
        GetLatest["AsyncCrowdCounter.get_latest(): returns (count, density_map)"]
        Submit --> Worker --> GetLatest
    end

    ReadFrame --> Gray
    ReadFrame --> Submit

    FlowStats --> Classify["motion.py: classify(spread, chaos, acc, crowd_count)"]
    GetLatest --> Classify
    Classify --> Conf["confidence_parser(): computes NORMAL / CROWDED / PANIC + confidence"]

    Conf --> AlertCheck{"PANIC or count >= threshold?"}
    AlertCheck -->|Yes| PlayAlert["main.py: spawn ffplay on assets/crowd_alert.mp3"]
    AlertCheck -->|No| Overlay

    PlayAlert --> Overlay["main.py: apply overlay mode (V key cycles)"]
    Overlay --> Mode1["FLOW ARROWS: motion.draw_arrows()"]
    Overlay --> Mode2["FLOW HEAT: motion.draw_heat()"]
    Overlay --> Mode3["DENSITY OVERLAY: colormap blend of density_map"]
    Overlay --> Mode4["OFF: raw frame"]

    Mode1 --> HUD["main.py: draw_hud() renders state, confidence, count, spread, chaos, acc, FPS"]
    Mode2 --> HUD
    Mode3 --> HUD
    Mode4 --> HUD

    HUD --> Display["main.py: cv2.imshow() + Space (pause) / Q or Esc (quit)"]
    Display --> ReadFrame
```
