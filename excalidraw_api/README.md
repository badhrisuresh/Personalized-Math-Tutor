# Excalidraw API

Standalone server + CLI to drive a **locally hosted** Excalidraw canvas: update the scene, insert text/shapes, delete elements, and read the current scene. Commands sent from the terminal are reflected **live** in the browser.

Based on [Excalidraw’s initialData](https://docs.excalidraw.com/docs/@excalidraw/excalidraw/api/props/initialdata) and [excalidrawAPI](https://docs.excalidraw.com/docs/@excalidraw/excalidraw/api/props/excalidraw-api) (e.g. `updateScene`, `getSceneElements`).

## Run the server

From the **repository root** (so `excalidraw_api` is a package):

```bash
uv run uvicorn excalidraw_api.server:app --reload --port 8050
```

Then open **http://localhost:8050** in your browser. You’ll see an Excalidraw canvas.

## CLI commands

From the repo root (or with `PYTHONPATH` including it):

```bash
# Add text at (100, 200)
python -m excalidraw_api.excalidraw_cli add text 100 200 --text "Hello"

# Add rectangle at (50, 50) with size 200×100
python -m excalidraw_api.excalidraw_cli add rect 50 50 200 100

# Add ellipse and diamond
python -m excalidraw_api.excalidraw_cli add ellipse 300 100 80 80
python -m excalidraw_api.excalidraw_cli add diamond 400 200 120 80

# List elements on the scene (get ids for delete)
python -m excalidraw_api.excalidraw_cli scene
python -m excalidraw_api.excalidraw_cli scene --json

# Delete an element by id
python -m excalidraw_api.excalidraw_cli delete <element_id>

# Use another port/host
python -m excalidraw_api.excalidraw_cli --base http://127.0.0.1:8050 scene
```

After each add/delete, the canvas in the browser updates immediately via WebSocket.

## API (HTTP)

- **GET /api/scene** – Current scene (list of elements).
- **POST /api/elements** – Add elements. Body: `{ "elements": [ { "type": "text"|"rectangle"|"ellipse"|"diamond", "x", "y", ... } ] }`.
- **DELETE /api/elements/{id}** – Remove element by id.
- **POST /api/scene** – Replace entire scene. Body: `{ "elements": [ ... ] }`.

**WebSocket /ws** – Connect to receive `scene_updated` messages (full `elements` array) whenever the scene changes.

## Files

- `server.py` – FastAPI app: static Excalidraw app, REST API, WebSocket broadcast.
- `static/index.html` – Page that loads Excalidraw (ESM + import map).
- `static/excalidraw-app.js` – Fetches initial scene, connects to `/ws`, applies `updateScene()` on updates.
- `excalidraw_cli.py` – CLI for add/delete/scene.
