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
  - EXCALIDRAW_API_DECLARATION: Plain-text summary of GET/POST/DELETE + JSON. Send with your prompt.
  - get_excalidraw_tools(): Optional OpenAI-style tools (same 4 actions, minimal schema) for tool-calling APIs.
  - execute_excalidraw_function(name, arguments, base): Run the chosen action; returns {success, result/error}.
  - execute_excalidraw_request(method, path, body, base): Run a raw HTTP request (if LLM outputs method+path+body).
"""

import argparse
import json
import sys
from typing import Any, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

DEFAULT_BASE = "http://127.0.0.1:8050"


# ---------------------------------------------------------------------------
# REST-style API declaration: send this with your prompt so the LLM understands
# the API as simple GET/POST/DELETE + JSON. Easier to read than function schemas.
# ---------------------------------------------------------------------------

EXCALIDRAW_API_DECLARATION = """
Excalidraw canvas API (JSON over HTTP). Base URL: {base}

1) GET /api/scene
   Returns: {{ "elements": [ {{ "id", "type", "x", "y", "width?", "height?", "text?" }}, ... ] }}

2) POST /api/elements
   Body: {{ "elements": [ {{ "type", "x", "y", "width?", "height?", "text?" }}, ... ] }}
   type: "rectangle" | "ellipse" | "diamond" | "text" | "arrow" | "line"
   Returns: {{ "added": [...], "elements": [...] }}

3) DELETE /api/elements/{{element_id}}
   Returns: {{ "ok": true, "elements": [...] }} or {{ "ok": false, "error": "..." }}

4) POST /api/scene
   Body: {{ "elements": [ ... ] }}
   Replaces the whole canvas. Returns: {{ "ok": true, "elements": [...] }}
""".strip()


def get_excalidraw_api_declaration(base: str = DEFAULT_BASE) -> str:
    """Return the REST-style API declaration to send with your prompt (with base URL filled in)."""
    return EXCALIDRAW_API_DECLARATION.format(base=base.rstrip("/"))


# ---------------------------------------------------------------------------
# Optional: OpenAI-style tool definitions (minimal). Use if your LLM API expects
# tools with name + parameters. Names match the 4 actions for easy execution.
# ---------------------------------------------------------------------------

EXCALIDRAW_FUNCTION_DECLARATIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_scene",
            "description": "GET /api/scene — returns current canvas elements (id, type, x, y, width, height, text).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_elements",
            "description": "POST /api/elements — add shapes or text. Body: {\"elements\": [{\"type\", \"x\", \"y\", \"width?\", \"height?\", \"text?\"}]}. type: rectangle | ellipse | diamond | text | arrow | line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "elements": {
                        "type": "array",
                        "description": "Array of {type, x, y} plus optional width, height, text.",
                        "items": {"type": "object"},
                    },
                },
                "required": ["elements"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_element",
            "description": "DELETE /api/elements/{element_id} — remove one element. Get ids from get_scene.",
            "parameters": {
                "type": "object",
                "properties": {"element_id": {"type": "string", "description": "Element id from get_scene."}},
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_scene",
            "description": "POST /api/scene — replace entire canvas. Body: {\"elements\": [...]}.",
            "parameters": {
                "type": "object",
                "properties": {"elements": {"type": "array", "description": "Full list of elements.", "items": {"type": "object"}}},
                "required": ["elements"],
            },
        },
    },
]


def get_excalidraw_tools():
    """Return minimal tool definitions for LLM tool-calling (OpenAI format)."""
    return list(EXCALIDRAW_FUNCTION_DECLARATIONS)


def execute_excalidraw_request(
    method: str,
    path: str,
    body: Optional[dict] = None,
    base: str = DEFAULT_BASE,
) -> dict[str, Any]:
    """
    Run one HTTP request to the Excalidraw API. Use when the LLM outputs method + path + body.
    Returns {"success": True, "result": ...} or {"success": False, "error": "..."}.
    """
    out, err = _request_no_exit(method.upper(), path, body=body, base=base)
    if err:
        return {"success": False, "error": err}
    return {"success": True, "result": out}


def execute_excalidraw_function(
    name: str,
    arguments: dict,
    base: str = DEFAULT_BASE,
) -> dict[str, Any]:
    """
    Execute an Excalidraw action by name (get_scene, add_elements, delete_element, set_scene).
    Use when the LLM returns a tool_call: pass tool name and arguments, then send the returned
    dict back to the LLM for a final user-friendly response.
    """
    args = arguments if isinstance(arguments, dict) else (json.loads(arguments) if isinstance(arguments, str) else {})
    try:
        if name == "get_scene":
            out, err = _request_no_exit("GET", "/api/scene", base=base)
            if err:
                return {"success": False, "error": err}
            return {"success": True, "result": out, "elements": out.get("elements", [])}

        if name == "add_elements":
            elements = args.get("elements", [])
            if not elements:
                return {"success": False, "error": "elements array is required and must not be empty"}
            out, err = _request_no_exit("POST", "/api/elements", body={"elements": elements}, base=base)
            if err:
                return {"success": False, "error": err}
            return {"success": True, "result": out, "added": out.get("added", [])}

        if name == "delete_element":
            element_id = args.get("element_id") or args.get("elementId")
            if not element_id:
                return {"success": False, "error": "element_id is required"}
            out, err = _request_no_exit("DELETE", f"/api/elements/{element_id}", base=base)
            if err:
                return {"success": False, "error": err}
            if out.get("ok"):
                return {"success": True, "result": out, "deleted_id": element_id}
            return {"success": False, "error": out.get("error", "Delete failed"), "result": out}

        if name == "set_scene":
            elements = args.get("elements", [])
            if not isinstance(elements, list):
                return {"success": False, "error": "elements must be an array"}
            out, err = _request_no_exit("POST", "/api/scene", body={"elements": elements}, base=base)
            if err:
                return {"success": False, "error": err}
            if out.get("ok"):
                return {"success": True, "result": out, "elements": out.get("elements", [])}
            return {"success": False, "error": out.get("error", "Set scene failed"), "result": out}

        return {"success": False, "error": f"Unknown action: {name!r}. Use get_scene, add_elements, delete_element, set_scene."}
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
