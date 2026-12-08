"""
File: src/visualization/utils.py
Role: Visualization Utilities & Robust I/O
Description: Provides Windows/OneDrive-safe atomic figure saving with retry logic
and preserved file extensions to prevent file-lock collisions during plot generation.
Dependencies: matplotlib, os, shutil, time
"""

import os
import shutil
import time


def safe_savefig(fig, save_path: str, dpi: int = 300, bbox_inches: str = "tight", **kwargs):
    """Saves a Matplotlib figure atomically with retries for OneDrive/Windows file locks."""
    abs_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    _, ext = os.path.splitext(abs_path)
    suffix = ext if ext else ".png"
    temp_path = f"{abs_path}.tmp_{os.getpid()}_{time.time_ns()}{suffix}"

    fig.savefig(temp_path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)

    last_err = None
    for _ in range(8):
        try:
            os.replace(temp_path, abs_path)
            return
        except (PermissionError, OSError) as exc:
            last_err = exc
            time.sleep(0.25)

    try:
        shutil.copy2(temp_path, abs_path)
    except Exception as copy_exc:
        raise RuntimeError(f"Failed to save figure to {abs_path}: {last_err or copy_exc}") from copy_exc
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
