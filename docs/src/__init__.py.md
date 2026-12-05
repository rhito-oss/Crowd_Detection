# `src/combine/__init__.py`

Package initialization file for the `combine` package.

# Breakdown

- `from combine.main import main`  
  Imports the `main` entry-point function from `combine.main` so it can be accessed directly from the `combine` package.

- `__all__ = ["main"]`  
  Explicitly defines the public API of the `combine` package, exporting `main` for `from combine import *`.
