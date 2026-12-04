# Combine: Crowd Motion and Crowd Counting

Combine combines Farneback optical flow for crowd motion analysis with DM-Count for crowd counting and density estimation.

## Install from scratch on Windows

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

### 2. Install Combine's Python environment

Change to the Combine folder (adjust this path if your folder is elsewhere):

```powershell
cd D:\projects\Crowd_Detection\Final
uv sync
```

`uv sync` creates `.venv`, installs the project and its dependencies, and uses Python 3.14 as specified by the project. The DM-Count checkpoint is expected at `assets\model_qnrf.pth`; if it is missing, Combine attempts to download it on first run.

Requirements: Windows, a working webcam or video file, and `ffplay` on `PATH` for MP3 alert playback. `ffplay` is included with FFmpeg.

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
uv run combine --save output.mp4         # save the annotated output
uv run combine --model path\to\model.pth # use another DM-Count checkpoint
```

## Controls

- `V`: cycle through flow arrows, flow heatmap, density overlay, and no overlay
- `Space`: pause or resume
- `Q` or `Esc`: quit
