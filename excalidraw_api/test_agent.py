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

# ---------------------------------------------------------------------------
# Auto-layout engine
# ---------------------------------------------------------------------------
# Each add_elements call is a "batch". We:
#   1. Normalize the batch so min-y = 0 (model may use absolute coords by mistake)
#   2. Estimate rendered size for text elements (Excalidraw doesn't echo them back)
#   3. Detect & fix intra-batch overlaps (push overlapping elements apart)
#   4. Offset the whole batch below the previous batch
# The model's relative x-positioning is preserved (e.g. array cells side-by-side).

BATCH_GAP = 50
TEXT_CHAR_WIDTH = 10
TEXT_LINE_HEIGHT = 28
MIN_GAP = 8


def _estimate_size(el: dict) -> tuple[float, float]:
    """Estimate (width, height) for an element, including text."""
    if el.get("type") == "text":
        text = el.get("text", "")
        lines = text.count("\n") + 1
        w = el.get("width") or max(len(text) * TEXT_CHAR_WIDTH, 20)
        h = el.get("height") or (lines * TEXT_LINE_HEIGHT)
        return (w, h)
    w = abs(el.get("width", 0)) or 0
    h = abs(el.get("height", 0)) or 0
    return (w, h)


def _rects_overlap(ax, ay, aw, ah, bx, by, bw, bh) -> bool:
    """True if two axis-aligned rectangles overlap (share interior area)."""
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _fix_overlaps(elements: list[dict]):
    """Push elements apart vertically if their bounding boxes overlap.
    Skips text-inside-shape (small text whose center is within a shape)."""
    els = sorted(elements, key=lambda e: (e.get("y", 0), e.get("x", 0)))
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            a, b = els[i], els[j]
            aw, ah = _estimate_size(a)
            bw, bh = _estimate_size(b)
            ax, ay = a.get("x", 0), a.get("y", 0)
            bx, by = b.get("x", 0), b.get("y", 0)

            # Skip if no horizontal overlap (side-by-side is fine)
            if ax + aw <= bx or bx + bw <= ax:
                continue

            # Skip text-inside-shape: if one is text and the other is a shape,
            # and the text center falls inside the shape bounds, don't separate.
            if a.get("type") == "text" != b.get("type") or b.get("type") == "text" != a.get("type"):
                txt, shp = (a, b) if a.get("type") == "text" else (b, a)
                tw, th = _estimate_size(txt)
                tx_center = txt.get("x", 0) + tw / 2
                ty_center = txt.get("y", 0) + th / 2
                sw, sh = _estimate_size(shp)
                sx, sy = shp.get("x", 0), shp.get("y", 0)
                if sx <= tx_center <= sx + sw and sy <= ty_center <= sy + sh:
                    continue

            # Push b down if overlapping
            needed_y = ay + ah + MIN_GAP
            if by < needed_y:
                b["y"] = needed_y


def _apply_batch_offset(elements: list[dict], cursor_y: int) -> int:
    """Normalize, fix overlaps, offset batch below previous content. Returns new cursor_y."""
    dicts = [el for el in elements if isinstance(el, dict)]
    if not dicts:
        return cursor_y

    # 1. Normalize: shift so topmost element starts at y=0
    min_y = min(el.get("y", 0) for el in dicts)
    if min_y != 0:
        for el in dicts:
            el["y"] = el.get("y", 0) - min_y

    # 2. Fix intra-batch overlaps
    _fix_overlaps(dicts)

    # 3. Offset entire batch below previous content
    for el in dicts:
        el["y"] = el.get("y", 0) + cursor_y

    # 4. Compute new cursor_y from bounding box (with text height estimation)
    max_bottom = max(
        el.get("y", 0) + _estimate_size(el)[1]
        for el in dicts
    )
    return int(max_bottom) + BATCH_GAP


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



# -----------------------------
# SYSTEM PROMPT
# -----------------------------

def _system_prompt() -> str:
    api_declaration = get_excalidraw_api_declaration(EXCALIDRAW_BASE)
    return f"""
You are an expert Data Structures and Algorithms (DSA) tutor. You teach on a whiteboard (Excalidraw canvas).

{api_declaration}

ELEMENT TYPES:
- rectangle: array cells, tree/graph nodes, hash buckets, table cells. Set width & height.
- text: labels, values, titles, explanations. Text renders ~10px per character wide, ~28px tall.
- line: segment from (x,y) to (x+width, y+height). For edges, borders, underlines.
- arrow: like line but with arrowhead. For pointers, traversal direction.
- ellipse, diamond: alternative node shapes.

LAYOUT RULES — FOLLOW EXACTLY:
1. Each add_elements call is a SELF-CONTAINED section. Start at y=0. Batches auto-stack vertically.
2. NEVER reference positions from earlier add_elements calls. You CANNOT modify or add to previously drawn content. Draw each section COMPLETELY in one call.
3. Use x for horizontal arrangement, y for vertical arrangement within the batch.
4. Text labels inside shapes: place text at the center of the shape (e.g. shape at x=0,y=0,w=50,h=40 → text at x=12,y=8).
5. Spacing guide: text lines 35px apart; shape rows with labels below need ~50px per row; side-by-side shapes use width+5 for x spacing.

EXAMPLE — array with values and indices (one complete batch):
  {{"type":"text","x":0,"y":0,"text":"nums = [2, 7, 11, 15], target = 9"}}
  {{"type":"rectangle","x":0,"y":40,"width":50,"height":40}}
  {{"type":"rectangle","x":55,"y":40,"width":50,"height":40}}
  {{"type":"rectangle","x":110,"y":40,"width":50,"height":40}}
  {{"type":"rectangle","x":165,"y":40,"width":50,"height":40}}
  {{"type":"text","x":15,"y":48,"text":"2"}}
  {{"type":"text","x":70,"y":48,"text":"7"}}
  {{"type":"text","x":118,"y":48,"text":"11"}}
  {{"type":"text","x":175,"y":48,"text":"15"}}
  {{"type":"text","x":15,"y":88,"text":"0"}}
  {{"type":"text","x":70,"y":88,"text":"1"}}
  {{"type":"text","x":118,"y":88,"text":"2"}}
  {{"type":"text","x":175,"y":88,"text":"3"}}

TEACHING FLOW (use one add_elements call per step):
1. Title + problem restatement + input array/structure diagram (all in one batch).
2. Algorithm explanation: text lines describing the approach + any supporting diagram (hash map table, pointers, etc.) — all in one batch.
3. Step-by-step walkthrough: show iteration state with text (e.g. "Step 1: i=0, val=2, complement=7, map={{}}. Add {{2:0}}").
4. Final answer + complexity: text with result and O(n) analysis.

Keep it clean: no random shapes, no orphaned labels, no partial diagrams.
"""

# -----------------------------
# AGENT LOOP (Vertex / Gemini API)
# -----------------------------

def run_agent(problem: str) -> None:
    client = genai.Client()
    tools = _tool_config()
    system_instruction = _system_prompt()
    user_message = system_instruction + "\n\nStudent question:\n" + problem

    # Cursor-based layout: [0] so we can mutate inside loop without UnboundLocalError
    cursor_y = [0]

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

        # Collect all function calls from this response, execute them, then
        # append ONE model turn (full content preserving thought_signature) and
        # ONE user turn with all function responses.
        tool_called = False
        fn_response_parts: list = []

        for part in content.parts:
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

                if fn == "add_elements":
                    elements = args.get("elements") or []
                    cursor_y[0] = _apply_batch_offset(elements, cursor_y[0])

                result = run_tool(fn, args)
                logger.info("Tool result success=%s", result.get("success"))

                response_for_model = _prepare_function_response_for_model(result, fn)
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fn,
                        response=response_for_model,
                    )
                )

            elif hasattr(part, "text") and part.text:
                logger.info("Model text:")
                print(part.text)

        if tool_called:
            # Append the full model content (preserves thought_signature)
            history.append(content)
            history.append(types.Content(role="user", parts=fn_response_parts))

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
