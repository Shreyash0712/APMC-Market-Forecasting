"""
File: src/visualization/utils.py
Role: Visualization Utilities & Robust I/O
Description: Provides Windows/OneDrive-safe file saving routines with atomic swaps 
and retry logic to prevent file lock collisions during rapid plot generation.
Dependencies: matplotlib, os, time
"""

import os
import time
import matplotlib.pyplot as plt

def safe_savefig(fig, save_path: str, dpi: int = 300, bbox_inches: str = "tight", **kwargs):
    """
    Saves a Matplotlib figure safely on Windows/OneDrive environments.
    Uses atomic replacement and retries to bypass momentary OneDrive file sync locks.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    temp_path = f"{save_path}.tmp_{os.getpid()}_{time.time_ns()}.png"
    
    # Save to unique temporary file
    fig.savefig(temp_path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
    
    # Atomically replace target
    success = False
    for attempt in range(8):
        try:
            if os.path.exists(save_path):
                try:
                    os.remove(save_path)
                except Exception:
                    pass
            os.replace(temp_path, save_path)
            success = True
            break
        except (PermissionError, OSError):
            time.sleep(0.25)
            
    if not success and os.path.exists(temp_path):
        # Fallback copy
        try:
            import shutil
            shutil.copy2(temp_path, save_path)
            os.remove(temp_path)
        except Exception:
            pass
