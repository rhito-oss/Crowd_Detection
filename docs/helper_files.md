# Project Files & Directories Reference

### `.venv/` *(Don't modify!)*
Virtual environment directory created by `uv`. It appears after running `uv sync` or `uv run`.

### `.git/` *(Don't modify!)*
Hidden directory used by Git to manage version control history and push/pull code with remote repositories (e.g., GitHub).

### `assets/` *(Safely Modifiable)*
Directory that stores:
  - Crowding alert sound
  - Testing video(s)
  - DM-Count model weights

### `.gitignore` *(Better left alone)*
Tells Git which files and directories to ignore so they are not tracked or uploaded.

### `.python-version` *(Don't modify!)*
Stores the Python version used by this project, created by `uv`.

### `LICENSE` *(Don't modify!)*
Stores the license for the project (MIT License).

### `pyproject.toml` *(Don't modify!)*
Project configuration file created by `uv` that stores:
  - Name
  - Version
  - Description
  - README file path
  - Python version requirement
  - Dependencies
  - Project scripts
  - Build system

### `uv.lock` *(Don't modify!)*
Lockfile created and maintained by `uv` that stores the exact resolved package versions and hashes for reproducible installs.
