"""
File: scripts/launch_web_portal.py
Role: Web Portal Launcher Script
Description: Launches the React Single-Page Application research portal using pnpm.
Verifies node_modules installation before starting the Vite dev server on the requested port.
Dependencies: sys, os, subprocess
"""

import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB_DIR = os.path.join(BASE_DIR, "web")


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "5173"
    node_modules_dir = os.path.join(WEB_DIR, "node_modules")

    print("==================================================================")
    print("   LAUNCHING APMC SPATIAL INTELLIGENCE RESEARCH WEB PORTAL")
    print("==================================================================")
    print(f"Target Directory: {WEB_DIR}")

    if not os.path.isdir(node_modules_dir):
        print("Error: web/node_modules not found. Run 'pnpm --dir web install' first.")
        sys.exit(1)

    cmd = ["pnpm", "dev", "--port", port]
    print(f"Executing: {' '.join(cmd)} (http://localhost:{port})\n")
    try:
        subprocess.run(cmd, cwd=WEB_DIR, check=True, shell=(os.name == "nt"))
    except KeyboardInterrupt:
        print("\nWeb portal server terminated by user.")
    except subprocess.CalledProcessError as exc:
        print(f"\nWeb portal exited with status {exc.returncode}.")
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
