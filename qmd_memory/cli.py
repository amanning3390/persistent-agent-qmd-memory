#!/usr/bin/env python3
"""CLI for QMD Memory daemon."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="QMD Memory - Persistent Agent Memory Layer")
    parser.add_argument("--port", type=int, default=8766, help="Port to run on (default: 8766)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--daemon", action="store_true", help="Run as daemon")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--http", action="store_true", help="Start HTTP server (default)")
    
    args = parser.parse_args()
    
    # Build command
    cmd = [
        sys.executable, "-m", "qmd_memory.memoryd",
        "--port", str(args.port),
        "--host", args.host,
        "--log-level", args.log_level
    ]
    
    if args.daemon:
        cmd.append("--daemon")
    
    # Run the daemon
    subprocess.run(cmd)


if __name__ == "__main__":
    main()
