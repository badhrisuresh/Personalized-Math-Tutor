#!/usr/bin/env python3
"""
CLI for the Excalidraw API server. Send commands to update the canvas live.

Usage:
  python excalidraw_cli.py add text 100 200 --text "Hello"
  python excalidraw_cli.py add rect 50 50 200 100
  python excalidraw_cli.py add ellipse 300 100 80 80
  python excalidraw_cli.py add diamond 400 200 120 80
  python excalidraw_cli.py delete <element_id>
  python excalidraw_cli.py scene
  python excalidraw_cli.py scene --json

Server must be running: uvicorn excalidraw_api.server:app --reload --port 8050
"""

import argparse
import json
import sys
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

DEFAULT_BASE = "http://127.0.0.1:8050"


def request(method: str, path: str, body: Optional[dict] = None, base: str = DEFAULT_BASE) -> dict:
    url = f"{base.rstrip('/')}{path}"
    data = json.dumps(body).encode() if body else None
    req = Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode()) if r.length else {}
    except HTTPError as e:
        try:
            err = json.loads(e.read().decode())
        except Exception:
            err = {"error": e.reason or str(e)}
        print(json.dumps(err, indent=2), file=sys.stderr)
        sys.exit(1)
    except URLError as e:
        print(f"Error: cannot reach server at {url}: {e.reason}", file=sys.stderr)
        sys.exit(1)


def cmd_add(args, base: str) -> None:
    elements = []
    kind = args.kind.lower()
    if kind == "text":
        elements.append({
            "type": "text",
            "x": float(args.x),
            "y": float(args.y),
            "text": args.text or "",
            **({"width": float(args.width)} if args.width is not None else {}),
            **({"height": float(args.height)} if args.height is not None else {}),
        })
    elif kind in ("rect", "rectangle"):
        elements.append({
            "type": "rectangle",
            "x": float(args.x),
            "y": float(args.y),
            "width": float(args.width or 200),
            "height": float(args.height or 120),
        })
    elif kind == "ellipse":
        elements.append({
            "type": "ellipse",
            "x": float(args.x),
            "y": float(args.y),
            "width": float(args.width or 150),
            "height": float(args.height or 100),
        })
    elif kind == "diamond":
        elements.append({
            "type": "diamond",
            "x": float(args.x),
            "y": float(args.y),
            "width": float(args.width or 120),
            "height": float(args.height or 80),
        })
    else:
        print(f"Unknown shape: {kind}. Use text, rect, ellipse, diamond.", file=sys.stderr)
        sys.exit(1)

    out = request("POST", "/api/elements", body={"elements": elements}, base=base)
    added = out.get("added", [])
    for el in added:
        print(f"Added {el.get('type')} id={el.get('id')}")


def cmd_delete(args, base: str) -> None:
    out = request("DELETE", f"/api/elements/{args.id}", base=base)
    if out.get("ok"):
        print("Deleted", args.id)
    else:
        print(out.get("error", "Delete failed"), file=sys.stderr)
        sys.exit(1)


def cmd_scene(args, base: str) -> None:
    out = request("GET", "/api/scene", base=base)
    elements = out.get("elements", [])
    if args.json:
        print(json.dumps(elements, indent=2))
    else:
        for el in elements:
            tid = el.get("type", "?")
            eid = el.get("id", "?")
            x, y = el.get("x", 0), el.get("y", 0)
            if tid == "text":
                print(f"{eid}  text @ ({x:.0f},{y:.0f})  {el.get('text', '')!r}")
            else:
                w, h = el.get("width", 0), el.get("height", 0)
                print(f"{eid}  {tid} @ ({x:.0f},{y:.0f})  {w:.0f}x{h:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Excalidraw API CLI – add/delete elements and view scene.",
        epilog="Server: uvicorn excalidraw_api.server:app --reload --port 8050",
    )
    parser.add_argument("--base", default=DEFAULT_BASE, help="API base URL")
    sub = parser.add_subparsers(dest="command", required=True)

    # add
    add_p = sub.add_parser("add", help="Add element(s)")
    add_p.add_argument("kind", choices=["text", "rect", "rectangle", "ellipse", "diamond"])
    add_p.add_argument("x", type=float, help="X position")
    add_p.add_argument("y", type=float, help="Y position")
    add_p.add_argument("width", type=float, nargs="?", default=None, help="Width (shapes) or optional for text")
    add_p.add_argument("height", type=float, nargs="?", default=None, help="Height (shapes only)")
    add_p.add_argument("--text", "-t", type=str, default="", help="Text content when kind=text")

    # delete
    del_p = sub.add_parser("delete", help="Delete element by id")
    del_p.add_argument("id", help="Element id (from 'scene' command)")

    # scene
    scene_p = sub.add_parser("scene", help="Print current scene (elements)")
    scene_p.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args()
    base = args.base.rstrip("/")

    if args.command == "add":
        cmd_add(args, base)
    elif args.command == "delete":
        cmd_delete(args, base)
    elif args.command == "scene":
        cmd_scene(args, base)


if __name__ == "__main__":
    main()
