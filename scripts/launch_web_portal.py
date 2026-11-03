"""
File: scripts/launch_web_portal.py
Role: Web Portal Launcher Script
Description: Launches the high-performance React Single-Page Application research 
portal using pnpm. Serves client-side Frank-Wolfe Wardrop equilibrium solvers, 
interactive Mesa macroeconomic simulations, and KaTeX mathematical typography.
Dependencies: sys, os, subprocess
"""

import os
import sys
import subprocess

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB_DIR = os.path.join(BASE_DIR, "web")

def main():
    print("==================================================================")
    print("   LAUNCHING APMC SPATIAL INTELLIGENCE RESEARCH WEB PORTAL")
    print("==================================================================")
    print(f"Target Directory: {WEB_DIR}")
    print("Executing: pnpm dev --open ...\n")
    
    port = sys.argv[1] if len(sys.argv) > 1 else "5173"
    cmd = ["pnpm", "dev", "--port", port]
    try:
        subprocess.run(cmd, cwd=WEB_DIR, check=True, shell=True)
    except KeyboardInterrupt:
        print("\nWeb portal server terminated by user.")

if __name__ == "__main__":
    main()
