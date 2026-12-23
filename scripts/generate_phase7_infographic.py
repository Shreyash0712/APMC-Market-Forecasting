"""
File: scripts/generate_phase7_infographic.py
Role: Phase 7 Infographic Builder & Web Portal Sync Script
Description: Invokes plot_phase7_st_gnn_v3_infographic() to render Figure 13 directly from
verified Phase 7 JSON outputs into docs/visuals/13_phase7_st_gnn_v3_infographic.png and
syncs a copy to web/public/visuals/13_phase7_st_gnn_v3_infographic.png.
Dependencies: shutil, pathlib, src/visualization/phase7_infographic.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.visualization.phase7_infographic import plot_phase7_st_gnn_v3_infographic


def main() -> None:
    doc_out = BASE_DIR / "docs" / "visuals" / "13_phase7_st_gnn_v3_infographic.png"
    web_out = BASE_DIR / "web" / "public" / "visuals" / "13_phase7_st_gnn_v3_infographic.png"
    plot_phase7_st_gnn_v3_infographic(BASE_DIR, doc_out)
    web_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(doc_out, web_out)
    print(f"Generated: {doc_out.relative_to(BASE_DIR)} ({doc_out.stat().st_size:,} bytes)")
    print(f"Synced:    {web_out.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
