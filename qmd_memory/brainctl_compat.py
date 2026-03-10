#!/usr/bin/env python3
"""
Semantic Brain Compatibility Wrapper

Maps old semantic-brain CLI commands to QMD-Memory.
This provides backward compatibility for scripts using brainctl.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

# Fallback to QMD-Memory (port 8766)
BASE_URL = os.environ.get("BRAIN_URL", "http://127.0.0.1:8766")


def _post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def cmd_startup(args: argparse.Namespace) -> int:
    """Map to QMD-Memory /memory/startup"""
    payload = {
        "agent": args.agent,
        "cwd": args.cwd,
        "goal": args.goal,
        "top_k": args.top_k,
        "max_chars": args.max_chars,
    }
    try:
        out = _post("/memory/startup", payload)
    except urllib.error.URLError as e:
        print(f"Error: Could not connect to QMD-Memory: {e}", file=sys.stderr)
        return 1
    
    brief = out.get("brief", "").strip()
    if brief:
        print(brief)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Map to QMD-Memory /memory/ingest (high-value format)"""
    payload = {
        "agent": args.agent,
        "summary": args.text[:100] if args.text else "",
        "decision": args.text if args.text else "",
        "evidence": "Migrated from semantic-brain",
        "impact": "Migrated memory",
        "next_step": "Continue work",
        "project": args.project,
        "category": "general",
    }
    try:
        out = _post("/memory/ingest", payload)
    except urllib.error.URLError as e:
        print(f"Error: Could not connect to QMD-Memory: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    """Map to QMD-Memory /memory/retrieve"""
    payload = {
        "query": args.query,
        "agent": args.agent,
        "project": args.project,
        "top_k": args.top_k,
    }
    try:
        out = _post("/memory/retrieve", payload)
    except urllib.error.URLError as e:
        print(f"Error: Could not connect to QMD-Memory: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_scan(_args: argparse.Namespace) -> int:
    """Map to QMD-Memory /memory/stats"""
    try:
        out = _post("/memory/stats", {})
    except urllib.error.URLError as e:
        print(f"Error: Could not connect to QMD-Memory: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Semantic Brain Compatibility Wrapper - redirects to QMD-Memory"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_startup = sub.add_parser("startup")
    p_startup.add_argument("--agent", required=True)
    p_startup.add_argument("--cwd", default=os.getcwd())
    p_startup.add_argument("--goal", default="")
    p_startup.add_argument("--top-k", type=int, default=8)
    p_startup.add_argument("--max-chars", type=int, default=3200)
    p_startup.set_defaults(func=cmd_startup)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--agent", required=True)
    p_ing.add_argument("--source", default="manual")
    p_ing.add_argument("--text", required=True)
    p_ing.add_argument("--project", default=None)
    p_ing.set_defaults(func=cmd_ingest)

    p_ret = sub.add_parser("retrieve")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--agent", default=None)
    p_ret.add_argument("--project", default=None)
    p_ret.add_argument("--top-k", type=int, default=8)
    p_ret.set_defaults(func=cmd_retrieve)

    p_scan = sub.add_parser("scan")
    p_scan.set_defaults(func=cmd_scan)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
