"""
Test agent for Excalidraw API function calling.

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
MODEL_ID = os.getenv("EXCALIDRAW_TEST_MODEL", "gemini-2.5-flash")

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


# -----------------------------
# SYSTEM PROMPT
# -----------------------------

def _system_prompt() -> str:
    api_declaration = get_excalidraw_api_declaration(EXCALIDRAW_BASE)
    return f"""
You are a math teacher explaining problems using a whiteboard (Excalidraw canvas).

You can draw using these API actions. Prefer drawing the explanation.

{api_declaration}

Teaching style:
1. Solve problems step by step
2. Write equations clearly (use text elements)
3. Use arrows or shapes to highlight
4. Spread steps vertically on the board
5. Do not solve everything at once

Always prefer drawing the explanation when helpful.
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
        temperature=0.2,
        tools=tools,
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
    while True:
        turn += 1
        logger.info("Processing model response (turn=%d)...", turn)
        candidate = response.candidates[0]
        content = candidate.content
        if not content or not content.parts:
            logger.warning("Empty content from model (turn=%d).", turn)
            break

        part = content.parts[0]

        # Check for function call (new SDK: Part may have function_call)
        if hasattr(part, "function_call") and part.function_call:
            fc = part.function_call
            fn = fc.name
            # args: normalize to dict (SDK may give dict-like or object)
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

            logger.info("Model chose to call tool: %s (turn=%d)", fn, turn)
            logger.info("  Tool args: %s", json.dumps(args, indent=2) if args else "{}")
            logger.debug("  Full part: %s", part)

            result = run_tool(fn, args)
            success = result.get("success", False)
            logger.info("  Tool result: success=%s", success)
            if success:
                logger.debug("  Tool result body: %s", json.dumps(result, indent=2, default=str))
            else:
                logger.warning("  Tool error: %s", result.get("error", "unknown"))

            logger.info("Sending tool result back to model for next turn...")
            history.append(types.Content(role="model", parts=[part]))
            history.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_function_response(name=fn, response=result)],
                )
            )

            response = client.models.generate_content(
                model=MODEL_ID,
                contents=history,
                config=config,
            )
            if not response.candidates:
                logger.error("No response from model after function call (turn=%d).", turn)
                break
            continue

        # Text response
        text = getattr(part, "text", None) or (part.inline_data if hasattr(part, "inline_data") else None)
        if text:
            out = text if isinstance(text, str) else getattr(text, "text", str(text))
            logger.info("Model produced final text response (turn=%d).", turn)
            logger.info("--- Response ---")
            print(out)
        else:
            logger.warning("Model returned empty or non-text part (turn=%d).", turn)
        logger.info("Agent finished (total turns=%d).", turn)
        break


# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    problem = (
        "Two numbers are respectively 20% and 50% more than a 3rd number. "
        "What is the percentage of 2nd with respect to 1st?"
    )
    if len(sys.argv) > 1:
        problem = " ".join(sys.argv[1:])
    run_agent(problem)
