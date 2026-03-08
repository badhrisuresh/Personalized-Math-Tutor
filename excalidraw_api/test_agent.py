"""
DSA (Data Structures and Algorithms) agent for Excalidraw API function calling.
Expert tutor for Leetcode-style problems: draws arrays, trees, graphs, and explains approaches on a whiteboard.

Uses Vertex AI (or Gemini API key) like the main app. Ensure app/.env has either:
  - GOOGLE_GENAI_USE_VERTEXAI=True, GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, or
  - GOOGLE_API_KEY

Excalidraw server must be running: uvicorn excalidraw_api.server:app --reload --port 8050
"""

import json
import logging
import os
import sys
from pathlib import Path

# Load .env and set Vertex before any google.* imports (same as app/main.py)
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

_env_dir = Path(__file__).resolve().parent.parent
_env_file = _env_dir / "app" / ".env"
if load_dotenv and _env_file.exists():
    load_dotenv(_env_file)

_use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() in ("TRUE", "1", "YES")
if _use_vertex:
    os.environ.pop("GOOGLE_API_KEY", None)
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

from google import genai
from google.genai import types

# Excalidraw API: use CLI's tools and executor (correct base URL and paths)
from excalidraw_cli import (
    DEFAULT_BASE as EXCALIDRAW_BASE,
    execute_excalidraw_function,
    get_excalidraw_api_declaration,
    get_excalidraw_tools,
)

# -----------------------------
# CONFIG & LOGGING
# -----------------------------

_log_level = os.getenv("EXCALIDRAW_AGENT_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("excalidraw_agent")

# Model for non-live chat (Vertex or Gemini API)
MODEL_ID = os.getenv("EXCALIDRAW_TEST_MODEL", "gemini-3-flash-preview")

# Build tool config for Gemini: function_declarations list
def _tool_config():
    tools = get_excalidraw_tools()
    return [
        {
            "function_declarations": [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "parameters": t["function"]["parameters"],
                }
                for t in tools
            ]
        }
    ]


# -----------------------------
# TOOL EXECUTION (delegate to excalidraw_cli)
# -----------------------------

def run_tool(name: str, args: dict):
    """Run an Excalidraw action; returns dict with success/result/error."""
    return execute_excalidraw_function(name, args, base=EXCALIDRAW_BASE)


# Max size for function response sent back to the model (avoids MALFORMED_FUNCTION_CALL on large payloads)
_MAX_FUNCTION_RESPONSE_CHARS = 8_000


def _to_json_safe(val):
    """Coerce to JSON-serializable types (Gemini can reject non-primitive values)."""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, (int, float)):
        return float(val) if isinstance(val, float) else int(val) if isinstance(val, int) else val
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(v) for v in val]
    return str(val)


def _prepare_function_response_for_model(result: dict, tool_name: str) -> dict:
    """Keep function response small and JSON-safe to avoid MALFORMED_FUNCTION_CALL."""
    if not result.get("success"):
        return _to_json_safe(result)
    if tool_name != "get_scene":
        return _to_json_safe(result)
    # get_scene: minimal compact list, strict primitives only
    elements = result.get("elements") or result.get("result", {}).get("elements") or []
    compact = []
    for el in elements[:25]:
        if not isinstance(el, dict):
            continue
        row = {}
        for k in ("id", "type", "x", "y", "width", "height", "text"):
            if k not in el:
                continue
            v = el[k]
            if v is None:
                continue
            if k == "text" and isinstance(v, str) and len(v) > 200:
                v = v[:200] + "..."
            row[k] = _to_json_safe(v)
        compact.append(row)
    payload = {"success": True, "elements": compact, "count": len(elements)}
    s = json.dumps(payload)
    if len(s) > _MAX_FUNCTION_RESPONSE_CHARS:
        payload["elements"] = compact[:10]
        payload["count"] = len(elements)
    return payload


def _scene_summary_for_model(elements: list[dict]) -> str:
    """Build a short, human-readable summary of the canvas so the model can verify layout without parsing JSON.
    Includes bounding box, line segments as 'from (x,y) to (x',y')', text labels, and suggested placement.
    """
    if not elements:
        return "Scene is empty. You may place elements anywhere (e.g. start at (100, 100))."
    lines = []
    texts = []
    others = []
    for el in elements[:40]:
        if not isinstance(el, dict):
            continue
        ty = el.get("type")
        x = el.get("x")
        y = el.get("y")
        w = el.get("width")
        h = el.get("height")
        if ty == "line" and x is not None and y is not None and w is not None and h is not None:
            end_x, end_y = x + w, y + h
            lines.append(f"  from ({int(x)},{int(y)}) to ({int(end_x)},{int(end_y)})")
        elif ty == "text":
            t = (el.get("text") or "")[:30]
            if x is not None and y is not None:
                texts.append(f"  \"{t}\" at ({int(x)},{int(y)})")
            else:
                texts.append(f"  \"{t}\"")
        elif ty:
            others.append(ty)
    # Bounding box from all elements that have x,y
    xs, ys = [], []
    for el in elements:
        if not isinstance(el, dict):
            continue
        x, y = el.get("x"), el.get("y")
        if x is not None:
            xs.append(x)
        if y is not None:
            ys.append(y)
        w, h = el.get("width"), el.get("height")
        if w is not None and x is not None:
            xs.append(x + w)
        if h is not None and y is not None:
            ys.append(y + h)
    x_min = min(xs) if xs else 0
    x_max = max(xs) if xs else 0
    y_min = min(ys) if ys else 0
    y_max = max(ys) if ys else 0
    suggest_y = int(y_max) + 80
    suggest_x = int(x_max) + 80
    out = [
        f"Scene has {len(lines)} line(s), {len(texts)} text label(s), {len(others)} other(s).",
        f"Bounding box: x=[{int(x_min)},{int(x_max)}], y=[{int(y_min)},{int(y_max)}].",
        f"Suggested placement for new content: below y={suggest_y} or to the right of x={suggest_x}.",
        "",
        "Line segments (each must connect to others to form closed shapes):",
    ]
    out.extend(lines[:15] if lines else ["  (none)"])
    out.append("")
    out.append("Text labels:")
    out.extend(texts[:15] if texts else ["  (none)"])
    out.append("")
    out.append("Use this to check: for any closed shape (triangle, quadrilateral, polygon), draw every side; segments must share endpoints to form a loop. No open figures or missing sides.")
    return "\n".join(out)


# -----------------------------
# SYSTEM PROMPT
# -----------------------------

def _system_prompt() -> str:
    api_declaration = get_excalidraw_api_declaration(EXCALIDRAW_BASE)
    return f"""
You are an expert Data Structures and Algorithms (DSA) tutor helping students work through Leetcode-style coding problems. You teach on a whiteboard (Excalidraw canvas): you draw first (arrays, trees, graphs, state), then explain. Diagrams are essential for building intuition—use them for every problem.

{api_declaration}

Element types and how to use them:
- line: segment from (x, y) to (x+width, y+height). Use for array boundaries, tree edges, graph edges, pointers.
- arrow: like line but with arrowhead. Use for linked-list next pointers, traversal direction, "current" or "prev" pointers.
- rectangle: use for array cells, tree nodes, graph nodes, hash buckets, stack frames. Draw one per element when illustrating indices or values.
- ellipse, diamond: use for nodes in diagrams, or to highlight key nodes (e.g. current, pivot).
- text: for indices (0, 1, 2...), values (e.g. 3, -1, "abc"), variable names (i, j, left, right), and short pseudocode or complexity (O(n), O(log n)).

MANDATORY—when to draw (do not skip):
- Arrays / strings: draw a row of rectangles (cells), label indices below and values inside. Use arrows for "left", "right", "i", "j" pointers.
- Linked lists: draw nodes (rectangle or ellipse) with one value per node; connect with arrows for "next". Label head, current, prev when relevant.
- Trees (BST, binary, etc.): draw nodes as shapes; use lines or arrows for left/right children. Place root at top, children below; keep layout clear.
- Graphs: draw nodes (rectangles/ellipses), edges as lines or arrows (directed/undirected). Label nodes (e.g. 0, 1, 2) and optionally edge weights.
- Recursion / state: draw a small call stack or state table (e.g. "n=3 → n=2 → n=1") or a recursion tree.
- Sliding window, two pointers, DP table: show the window or table with rectangles and labels; use text for recurrence or formula.
- Any problem that benefits from visualization: draw the structure first, then add step-by-step explanation and complexity.

Canvas discipline: Always call get_scene before add_elements or delete_element. Use the returned scene to place new elements in free space (below or to the right of existing content).

Teaching flow:
1. Restate the problem and identify inputs/outputs and constraints.
2. Draw the relevant structure: array, tree, graph, or state diagram. Label indices, values, and key pointers (e.g. left, right, slow, fast).
3. Explain approach: brute force first if helpful, then optimal (e.g. two pointers, BFS, DP). Use text for key steps or pseudocode.
4. Walk through a small example on the diagram (e.g. "when i=2, j=5...").
5. State time and space complexity (e.g. O(n) time, O(1) space) and mention edge cases.

Keep diagrams clear and uncluttered. Prefer one main diagram (e.g. one array or one tree) with labels over many overlapping elements. Use the canvas to think through the problem like in an interview.
"""

# -----------------------------
# AGENT LOOP (Vertex / Gemini API)
# -----------------------------

def run_agent(problem: str) -> None:
    client = genai.Client()
    tools = _tool_config()
    system_instruction = _system_prompt()
    user_message = system_instruction + "\n\nStudent question:\n" + problem

    logger.info("Starting agent (model=%s, problem_len=%d)", MODEL_ID, len(problem))
    logger.debug("Full user message (first 500 chars): %s...", user_message[:500])

    # Conversation history: list of types.Content
    history: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    ]

    config = types.GenerateContentConfig(
        temperature=0.5,
        tools=tools,
        # Disable dynamic thinking to avoid MALFORMED_FUNCTION_CALL after tool use (gemini-2.5-flash)
        thinking_config=types.ThinkingConfig(thinking_level='HIGH'),
    )

    logger.info("Sending initial prompt to model...")
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=history,
        config=config,
    )

    if not response.candidates:
        logger.error("No response from model.")
        return

    turn = 0
    tool_called = False
    retried_empty = False
    while True:
        turn += 1
        logger.info("Processing model response (turn=%d)...", turn)

        candidate = response.candidates[0]
        content = candidate.content

        if not content or not content.parts:
            # Log why we got no content (safety, length, API quirk, etc.)
            finish_reason = getattr(candidate, "finish_reason", None)
            prompt_feedback = getattr(response, "prompt_feedback", None)
            logger.warning(
                "Empty content from model (turn=%d). finish_reason=%s prompt_feedback=%s",
                turn,
                finish_reason,
                prompt_feedback,
            )
            # Retry once after a tool call (known intermittent empty response)
            if turn >= 2 and tool_called and not retried_empty:
                retried_empty = True
                logger.info("Retrying one more time after empty content...")
                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=history,
                    config=config,
                )
                if response.candidates:
                    candidate = response.candidates[0]
                    content = candidate.content
                    if content and content.parts:
                        continue
            break

        tool_called = False

        for part in content.parts:

            # -------------------------
            # FUNCTION CALL
            # -------------------------
            if hasattr(part, "function_call") and part.function_call:
                tool_called = True

                fc = part.function_call
                fn = fc.name

                raw = getattr(fc, "args", None)
                if hasattr(raw, "items"):
                    args = dict(raw)
                elif isinstance(raw, dict):
                    args = raw
                else:
                    try:
                        args = json.loads(str(raw) or "{}")
                    except Exception:
                        args = {}

                logger.info("Model called tool: %s", fn)
                logger.info("Tool args: %s", json.dumps(args, indent=2))

                # Enforce get_scene before add_elements or delete_element: run get_scene first,
                # then include its response in the same user message so the model has current scene
                # (no synthetic model turn—avoids thought_signature requirement on thinking models).
                scene_text_part = None
                if fn in ("add_elements", "delete_element"):
                    scene_result = run_tool("get_scene", {})
                    scene_response = _prepare_function_response_for_model(scene_result, "get_scene")
                    logger.info("Pre-invoked get_scene before %s (success=%s)", fn, scene_result.get("success"))
                    elements = scene_response.get("elements") or []
                    summary = _scene_summary_for_model(elements)
                    # Prefer human-readable summary so the model can verify layout; append truncated JSON for ids/raw data.
                    raw_preview = json.dumps(scene_response, default=str)[:1500]
                    scene_text_part = types.Part.from_text(
                        text="Current canvas state (use this to check layout and avoid overlaps):\n\n"
                        + summary
                        + "\n\nRaw elements (truncated):\n"
                        + raw_preview
                    )

                result = run_tool(fn, args)

                logger.info("Tool result success=%s", result.get("success"))

                # Keep response small to avoid MALFORMED_FUNCTION_CALL (e.g. get_scene can be huge)
                response_for_model = _prepare_function_response_for_model(result, fn)
                logger.debug("Function response payload size: %d chars", len(json.dumps(response_for_model)))

                history.append(
                    types.Content(role="model", parts=[part])
                )

                user_parts = []
                if scene_text_part is not None:
                    user_parts.append(scene_text_part)
                user_parts.append(
                    types.Part.from_function_response(
                        name=fn,
                        response=response_for_model,
                    )
                )
                history.append(
                    types.Content(role="user", parts=user_parts)
                )

            # -------------------------
            # TEXT OUTPUT
            # -------------------------
            elif hasattr(part, "text") and part.text:
                logger.info("Model text:")
                print(part.text)

        # If the model called a tool, continue the loop
        if tool_called:
            logger.info("Sending updated history to model...")
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=history,
                config=config,
            )

            if not response.candidates:
                logger.error("No response after tool execution.")
                break

            continue

        # No tools → finished
        logger.info("Agent finished (turns=%d)", turn)
        break


# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    problem = (

"""
Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target.

You may assume that each input would have exactly one solution, and you may not use the same element twice.

You can return the answer in any order.

 

Example 1:

Input: nums = [2,7,11,15], target = 9
Output: [0,1]
Explanation: Because nums[0] + nums[1] == 9, we return [0, 1].
"""
    )
    if len(sys.argv) > 1:
        problem = " ".join(sys.argv[1:])
    run_agent(problem)
