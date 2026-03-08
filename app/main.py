"""FastAPI application demonstrating ADK Gemini Live API Toolkit with WebSocket."""

import asyncio
import base64
import json
import logging
import os
import warnings
from pathlib import Path

# Load .env and set Vertex/API key BEFORE any google.* imports (SDK reads env at import time)
from dotenv import load_dotenv

_env_dir = Path(__file__).resolve().parent
load_dotenv(_env_dir / ".env")

_use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() in ("TRUE", "1", "YES")
if _use_vertex:
    os.environ.pop("GOOGLE_API_KEY", None)
    # Some SDK code checks for exactly "True"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from google.genai.errors import APIError

# pylint: disable=wrong-import-position
from math_tutor_agent.agent import agent  # noqa: E402
from math_tutor_agent.tools import capture_visual_context, cleanup_visual_context  # noqa: E402, F401

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

if _use_vertex:
    proj = os.environ.get("GOOGLE_CLOUD_PROJECT")
    loc = os.environ.get("GOOGLE_CLOUD_LOCATION")
    if not proj or not loc:
        logger.warning(
            "GOOGLE_GENAI_USE_VERTEXAI is True but GOOGLE_CLOUD_PROJECT (%r) and/or "
            "GOOGLE_CLOUD_LOCATION (%r) are missing. Set them in %s/.env",
            proj, loc, _env_dir,
        )
    else:
        logger.info(
            "Using Vertex AI (project=%s, location=%s). Env loaded from %s",
            proj, loc, _env_dir,
        )
else:
    if not os.environ.get("GOOGLE_API_KEY"):
        logger.warning(
            "Using Gemini API but GOOGLE_API_KEY is not set. Set it in %s/.env or "
            "use Vertex by setting GOOGLE_GENAI_USE_VERTEXAI=True with project/location.",
            _env_dir,
        )

# Suppress Pydantic serialization warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# Application name constant
APP_NAME = "bidi-demo"

# Prompt for classifying whether the user wants the assistant to see their screen
SCREEN_INTENT_CLASSIFY_PROMPT = """You are a classifier. Given the user's message (possibly from speech-to-text), determine if they are asking the assistant to look at or see their screen.

Reply with exactly one word: YES or NO.

Examples that should be YES: "look at my screen", "can you see this", "what do you see", "see what I'm seeing", "check my screen", "look at this".
Examples that should be NO: "hello", "explain calculus", "what is 2+2", "help me with this problem" (without asking to look at screen).

User message: """

# ========================================
# Phase 1: Application Initialization (once at startup)
# ========================================

app = FastAPI()

# Mount static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Define your session service
session_service = InMemorySessionService()

# Define your runner
runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)

# ========================================
# HTTP Endpoints
# ========================================


@app.get("/")
async def root():
    """Serve the index.html page."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# ========================================
# WebSocket Endpoint
# ========================================


@app.websocket("/ws/{user_id}/{session_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    user_id: str,
    session_id: str,
    proactivity: bool = False,
    affective_dialog: bool = False,
) -> None:
    """WebSocket endpoint for bidirectional streaming with ADK.

    Args:
        websocket: The WebSocket connection
        user_id: User identifier
        session_id: Session identifier
        proactivity: Enable proactive audio (native audio models only)
        affective_dialog: Enable affective dialog (native audio models only)
    """
    logger.debug(
        f"WebSocket connection request: user_id={user_id}, session_id={session_id}, "
        f"proactivity={proactivity}, affective_dialog={affective_dialog}"
    )
    await websocket.accept()
    logger.debug("WebSocket connection accepted")

    # ========================================
    # Phase 2: Session Initialization (once per streaming session)
    # ========================================

    # Automatically determine response modality based on model architecture
    # Native audio models (containing "native-audio" in name)
    # ONLY support AUDIO response modality.
    # Half-cascade models support both TEXT and AUDIO,
    # we default to TEXT for better performance.
    model_name = agent.model
    is_native_audio = "native-audio" in model_name.lower()

    if is_native_audio:
        # Native audio models require AUDIO response modality
        # with audio transcription
        response_modalities = ["AUDIO"]

        # Build RunConfig with optional proactivity and affective dialog
        # These features are only supported on native audio models
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=response_modalities,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            session_resumption=types.SessionResumptionConfig(),
            proactivity=(
                types.ProactivityConfig(proactive_audio=True) if proactivity else None
            ),
            enable_affective_dialog=affective_dialog if affective_dialog else None,
        )
        logger.debug(
            f"Native audio model detected: {model_name}, "
            f"using AUDIO response modality, "
            f"proactivity={proactivity}, affective_dialog={affective_dialog}"
        )
    else:
        # Half-cascade models support TEXT response modality
        # for faster performance
        response_modalities = ["TEXT"]
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=response_modalities,
            input_audio_transcription=None,
            output_audio_transcription=None,
            session_resumption=types.SessionResumptionConfig(),
        )
        logger.debug(
            f"Half-cascade model detected: {model_name}, "
            "using TEXT response modality"
        )
        # Warn if user tried to enable native-audio-only features
        if proactivity or affective_dialog:
            logger.warning(
                f"Proactivity and affective dialog are only supported on native "
                f"audio models. Current model: {model_name}. "
                f"These settings will be ignored."
            )
    logger.debug(f"RunConfig created: {run_config}")

    # Get or create session (handles both new sessions and reconnections)
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if not session:
        await session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )

    live_request_queue = LiveRequestQueue()

    # ========================================
    # Phase 3: Active Session (concurrent bidirectional communication)
    # ========================================

    async def upstream_task() -> None:
        """Receives messages from WebSocket and sends to LiveRequestQueue."""
        logger.debug("upstream_task started")
        while True:
            # Receive message from WebSocket (text or binary)
            message = await websocket.receive()

            # Handle binary frames (audio data)
            if "bytes" in message:
                audio_data = message["bytes"]
                logger.debug(f"Received binary audio chunk: {len(audio_data)} bytes")

                audio_blob = types.Blob(
                    mime_type="audio/pcm;rate=16000", data=audio_data
                )
                live_request_queue.send_realtime(audio_blob)

            # Handle text frames (JSON messages)
            elif "text" in message:
                text_data = message["text"]
                logger.debug(f"Received text message: {text_data[:100]}...")

                json_message = json.loads(text_data)

                # Extract text from JSON and send to LiveRequestQueue
                if json_message.get("type") == "text":
                    logger.debug(f"Sending text content: {json_message['text']}")
                    content = types.Content(
                        parts=[types.Part(text=json_message["text"])]
                    )
                    live_request_queue.send_content(content)

                # Screen query: classify intent, and if screen is needed
                # send screenshot + transcript as Content to interrupt
                # any hallucinated response and get a visually-grounded one.
                elif json_message.get("type") == "screen_query":
                    logger.debug("Received screen_query")
                    user_text = json_message.get("text", "") or ""
                    screenshot_b64 = json_message.get("data", "")
                    mime_type = json_message.get("mimeType", "image/jpeg")

                    need_screen = False
                    try:
                        def _classify():
                            client = genai.Client()
                            response = client.models.generate_content(
                                model="gemini-2.0-flash-lite",
                                contents=SCREEN_INTENT_CLASSIFY_PROMPT + user_text,
                            )
                            if response.text:
                                raw = response.text.strip().upper()
                                return "YES" in raw
                            return False

                        need_screen = await asyncio.to_thread(_classify)
                    except Exception as e:
                        logger.error(
                            "Screen intent classification failed, "
                            "defaulting to screen needed: %s",
                            e,
                            exc_info=True,
                        )
                        need_screen = True

                    if need_screen and screenshot_b64:
                        screenshot_bytes = base64.b64decode(screenshot_b64)
                        parts = []
                        if user_text:
                            parts.append(
                                types.Part(
                                    text=(
                                        "The user is sharing their screen and "
                                        f'said: "{user_text}"\n'
                                        "Here is a screenshot of their current "
                                        "screen. Look at it carefully and respond "
                                        "to their question based on what you see."
                                    )
                                )
                            )
                        parts.append(
                            types.Part(
                                inline_data=types.Blob(
                                    mime_type=mime_type,
                                    data=screenshot_bytes,
                                )
                            )
                        )
                        content = types.Content(role="user", parts=parts)
                        live_request_queue.send_content(content)
                        logger.info(
                            "Sent screen query to model: %d bytes screenshot, "
                            "transcript: %s",
                            len(screenshot_bytes),
                            user_text[:100],
                        )

                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "screen_query_resolved",
                                "needed": need_screen,
                            }
                        )
                    )

                # Handle image data (legacy / direct image send)
                elif json_message.get("type") == "image":
                    logger.debug("Received image data")

                    # Decode base64 image data
                    image_data = base64.b64decode(json_message["data"])
                    mime_type = json_message.get("mimeType", "image/jpeg")

                    logger.debug(
                        f"Sending image: {len(image_data)} bytes, " f"type: {mime_type}"
                    )

                    # Send image as blob
                    image_blob = types.Blob(mime_type=mime_type, data=image_data)
                    live_request_queue.send_realtime(image_blob)

    async def downstream_task() -> None:
        """Receives Events from run_live() and sends to WebSocket."""
        logger.debug("downstream_task started, calling runner.run_live()")
        logger.debug(
            f"Starting run_live with user_id={user_id}, " f"session_id={session_id}"
        )
        async for event in runner.run_live(
            user_id=user_id,
            session_id=session_id,
            live_request_queue=live_request_queue,
            run_config=run_config,
        ):
            event_json = event.model_dump_json(exclude_none=True, by_alias=True)
            logger.debug(f"[SERVER] Event: {event_json}")
            await websocket.send_text(event_json)
        logger.debug("run_live() generator completed")

    # Run both tasks concurrently
    # Exceptions from either task will propagate and cancel the other task
    try:
        logger.debug("Starting asyncio.gather for upstream and downstream tasks")
        await asyncio.gather(upstream_task(), downstream_task())
        logger.debug("asyncio.gather completed normally")
    except WebSocketDisconnect:
        logger.debug("Client disconnected normally")
    except APIError as e:
        # Handle normal WebSocket closure (code 1000) as a normal disconnection
        if e.status_code == 1000:
            logger.debug("WebSocket closed normally (code 1000)")
        else:
            logger.error(f"APIError in streaming tasks: {e}", exc_info=True)
    except Exception as e:
        logger.error(f"Unexpected error in streaming tasks: {e}", exc_info=True)
    finally:
        # ========================================
        # Phase 4: Session Termination
        # ========================================

        # Always close the queue, even if exceptions occurred
        logger.debug("Closing live_request_queue")
        live_request_queue.close()
