"""
Standalone Excalidraw API server.

Serves an Excalidraw canvas and exposes REST + WebSocket for:
- GET /api/scene — return current scene (elements)
- POST /api/elements — add element(s)
- DELETE /api/elements/{id} — delete element by id
- WebSocket — broadcast scene updates so the canvas updates live

Run: uvicorn excalidraw_api.server:app --reload --port 8050
Then open http://localhost:8050 and use excalidraw_cli.py to send commands.
"""

import json
import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Excalidraw API")

# In-memory scene: list of element dicts (ExcalidrawElementSkeleton + id)
# Frontend will convert with convertToExcalidrawElements(..., { regenerateIds: false })
_scene: list[dict] = []
# WebSocket connections to broadcast updates
_ws_connections: list[WebSocket] = []

STATIC_DIR = Path(__file__).resolve().parent / "static"


# --- Pydantic models for API ---


class ElementSkeleton(BaseModel):
    """Minimal element for add; id is optional (server will generate)."""

    type: str = Field(..., description="rectangle | ellipse | diamond | text | arrow | line")
    x: float = 0
    y: float = 0
    width: float | None = None
    height: float | None = None
    text: str | None = None
    id: str | None = None
    # Optional styling
    strokeColor: str | None = None
    backgroundColor: str | None = None
    strokeWidth: int | None = None
    strokeStyle: str | None = None
    fillStyle: str | None = None
    roundness: dict | None = None  # e.g. {"type": 3} for round rect
    # Text-only: Excalidraw fontFamily 1=Excalifont(hand), 2=Nunito, 3=Code
    fontFamily: int | None = None


class AddElementsBody(BaseModel):
    """Body for adding one or more elements."""

    elements: list[ElementSkeleton] = Field(..., min_length=1)


# --- Helpers ---


async def _broadcast_scene():
    """Send current scene to all connected WebSocket clients."""
    payload = json.dumps({"type": "scene_updated", "elements": _scene})
    for ws in _ws_connections[:]:
        try:
            await ws.send_text(payload)
        except Exception as e:
            logger.warning("Broadcast failed for a client: %s", e)


# --- Static: serve Excalidraw app ---

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    """Serve the Excalidraw app."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"error": "static/index.html not found", "static_dir": str(STATIC_DIR)}
    return FileResponse(index_file)


@app.get("/favicon.ico")
async def favicon():
    """Avoid 404 when browser requests favicon."""
    return Response(status_code=204)


# --- REST API ---


@app.get("/api/scene")
async def get_scene():
    """Return current scene elements (what's on the canvas)."""
    return {"elements": _scene}


@app.post("/api/elements")
async def add_elements(body: AddElementsBody):
    """Insert one or more elements at the given locations. Returns added elements with ids."""
    added = []
    for el in body.elements:
        doc = el.model_dump(exclude_none=True)
        if "id" not in doc or not doc["id"]:
            doc["id"] = str(uuid.uuid4())
        _scene.append(doc)
        added.append(doc)
    await _broadcast_scene()
    return {"added": added, "elements": _scene}


@app.delete("/api/elements/{element_id}")
async def delete_element(element_id: str):
    """Delete an element by id."""
    global _scene
    before = len(_scene)
    _scene = [e for e in _scene if e.get("id") != element_id]
    if len(_scene) == before:
        return {"ok": False, "error": f"Element {element_id!r} not found"}
    await _broadcast_scene()
    return {"ok": True, "elements": _scene}


@app.post("/api/scene")
async def set_scene(body: dict):
    """Replace the entire scene (e.g. from frontend sync). Expects { \"elements\": [...] }."""
    global _scene
    elements = body.get("elements", [])
    if not isinstance(elements, list):
        return {"ok": False, "error": "elements must be an array"}
    _scene = list(elements)
    await _broadcast_scene()
    return {"ok": True, "elements": _scene}


# --- WebSocket for live updates ---


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Clients connect here to receive scene updates (e.g. when CLI adds/deletes)."""
    global _scene
    await websocket.accept()
    _ws_connections.append(websocket)
    try:
        # Send current scene immediately so new clients get state
        await websocket.send_text(json.dumps({"type": "scene_updated", "elements": _scene}))
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            if msg.get("type") == "sync_scene":
                # Optional: frontend can push its scene (e.g. after user drew something)
                _scene = msg.get("elements", [])
                await _broadcast_scene()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning("WebSocket error: %s", e)
    finally:
        if websocket in _ws_connections:
            _ws_connections.remove(websocket)
