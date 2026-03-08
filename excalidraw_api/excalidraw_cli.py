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

LLM integration:
  - EXCALIDRAW_FUNCTION_DECLARATIONS: OpenAI-style tool definitions to send to the model.
  - execute_excalidraw_function(name, arguments, base): run a declared function and return result.
  Flow: send user prompt + get_excalidraw_tools() → LLM may return a function_call → call
  execute_excalidraw_function → send result back to LLM for a final user-friendly response.
"""

import argparse
import json
import sys
from typing import Any, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

DEFAULT_BASE = "http://127.0.0.1:8050"


# ---------------------------------------------------------------------------
# LLM function declarations (OpenAI-style). Send these to the model so it can
# choose to call Excalidraw APIs. The model returns structured JSON; your app
# must execute the function and send the result back for a final response.
# ---------------------------------------------------------------------------

EXCALIDRAW_FUNCTION_DECLARATIONS = [
    {
        "type": "function",
        "function": {
            "name": "excalidraw_get_scene",
            "description": (
                "Get the current Excalidraw canvas scene (all elements). "
                "Use this to see what is on the canvas, list elements and their ids, "
                "or before adding/deleting elements. Returns a list of elements with id, type, x, y, width, height, text."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "excalidraw_add_elements",
            "description": (
                "Add one or more elements (shapes or text) to the Excalidraw canvas. "
                "Elements are placed at the given x,y positions. The canvas updates live for anyone viewing it. "
                "Returns the added elements with their assigned ids."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "elements": {
                        "type": "array",
                        "description": "List of elements to add. Each needs type, x, y; optional width, height, text (for text), and optional styling.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["rectangle", "ellipse", "diamond", "text", "arrow", "line"],
                                    "description": "Kind of element: rectangle, ellipse, diamond, text, arrow, or line.",
                                },
                                "x": {"type": "number", "description": "X position on the canvas."},
                                "y": {"type": "number", "description": "Y position on the canvas."},
                                "width": {"type": "number", "description": "Width of the element (optional for text)."},
                                "height": {"type": "number", "description": "Height of the element."},
                                "text": {"type": "string", "description": "Text content when type is 'text'."},
                                "strokeColor": {"type": "string", "description": "Stroke color (optional)."},
                                "backgroundColor": {"type": "string", "description": "Background/fill color (optional)."},
                            },
                            "required": ["type", "x", "y"],
                        },
                    },
                },
                "required": ["elements"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "excalidraw_delete_element",
            "description": (
                "Delete a single element from the Excalidraw canvas by its id. "
                "Use excalidraw_get_scene first to get element ids."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {
                        "type": "string",
                        "description": "The id of the element to delete (from get_scene).",
                    },
                },
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "excalidraw_set_scene",
            "description": (
                "Replace the entire Excalidraw canvas with a new list of elements. "
                "Use when you need to set or reset the whole scene (e.g. load a diagram). "
                "Existing elements are removed. Pass the full elements array from a previous get_scene if you only want to modify a subset (get_scene, edit in code, then set_scene)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "elements": {
                        "type": "array",
                        "description": "Full list of elements that will become the new canvas. Each element is an object with at least type, x, y; optional id, width, height, text, and styling.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "Optional; server can generate if omitted."},
                                "type": {
                                    "type": "string",
                                    "enum": ["rectangle", "ellipse", "diamond", "text", "arrow", "line"],
                                    "description": "Kind of element.",
                                },
                                "x": {"type": "number", "description": "X position."},
                                "y": {"type": "number", "description": "Y position."},
                                "width": {"type": "number", "description": "Width."},
                                "height": {"type": "number", "description": "Height."},
                                "text": {"type": "string", "description": "Text content for type 'text'."},
                            },
                            "required": ["type", "x", "y"],
                        },
                    },
                },
                "required": ["elements"],
            },
        },
    },
]


def get_excalidraw_tools():
    """Return the list of Excalidraw function declarations for the LLM (OpenAI tools format)."""
    return list(EXCALIDRAW_FUNCTION_DECLARATIONS)


def execute_excalidraw_function(
    name: str,
    arguments: dict,
    base: str = DEFAULT_BASE,
) -> dict[str, Any]:
    """
    Execute an Excalidraw API function by name with the given arguments.
    Use this when the LLM returns a function_call: extract name and args, call this,
    then send the returned dict back to the LLM for a final user-friendly response.

    Returns a dict with at least "success" (bool) and "result" or "error".
    """
    args = arguments if isinstance(arguments, dict) else (json.loads(arguments) if isinstance(arguments, str) else {})
    try:
        if name == "excalidraw_get_scene":
            out, err = _request_no_exit("GET", "/api/scene", base=base)
            if err:
                return {"success": False, "error": err}
            return {"success": True, "result": out, "elements": out.get("elements", [])}

        if name == "excalidraw_add_elements":
            elements = args.get("elements", [])
            if not elements:
                return {"success": False, "error": "elements array is required and must not be empty"}
            out, err = _request_no_exit("POST", "/api/elements", body={"elements": elements}, base=base)
            if err:
                return {"success": False, "error": err}
            return {"success": True, "result": out, "added": out.get("added", [])}

        if name == "excalidraw_delete_element":
            element_id = args.get("element_id") or args.get("elementId")
            if not element_id:
                return {"success": False, "error": "element_id is required"}
            out, err = _request_no_exit("DELETE", f"/api/elements/{element_id}", base=base)
            if err:
                return {"success": False, "error": err}
            if out.get("ok"):
                return {"success": True, "result": out, "deleted_id": element_id}
            return {"success": False, "error": out.get("error", "Delete failed"), "result": out}

        if name == "excalidraw_set_scene":
            elements = args.get("elements", [])
            if not isinstance(elements, list):
                return {"success": False, "error": "elements must be an array"}
            out, err = _request_no_exit("POST", "/api/scene", body={"elements": elements}, base=base)
            if err:
                return {"success": False, "error": err}
            if out.get("ok"):
                return {"success": True, "result": out, "elements": out.get("elements", [])}
            return {"success": False, "error": out.get("error", "Set scene failed"), "result": out}

        return {"success": False, "error": f"Unknown function: {name!r}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _request_no_exit(
    method: str, path: str, body: Optional[dict] = None, base: str = DEFAULT_BASE
) -> tuple[Optional[dict], Optional[str]]:
    """Like request() but returns (result, None) or (None, error_message). For use in execute_excalidraw_function."""
    url = f"{base.rstrip('/')}{path}"
    data = json.dumps(body).encode() if body else None
    req = Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urlopen(req, timeout=10) as r:
            return (json.loads(r.read().decode()) if r.length else {}, None)
    except HTTPError as e:
        try:
            err = json.loads(e.read().decode())
            msg = err.get("error", str(err))
        except Exception:
            msg = e.reason or str(e)
        return (None, f"HTTP {e.code}: {msg}")
    except URLError as e:
        return (None, f"Cannot reach server at {url}: {e.reason}")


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
