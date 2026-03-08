/**
 * Excalidraw app: connects to backend API and WebSocket for live updates.
 * - Loads initial scene from GET /api/scene
 * - Subscribes to /ws for scene_updated; applies updateScene()
 * - Optional: syncs local edits back to server (sync_scene)
 */
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Excalidraw, convertToExcalidrawElements } from "@excalidraw/excalidraw";

const API_BASE = ""; // same origin
const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

function App() {
  const [excalidrawAPI, setExcalidrawAPI] = useState(null);
  const [initialData, setInitialData] = useState(null);
  const wsRef = useRef(null);
  const apiRef = useRef(null);

  // Load initial scene
  useEffect(() => {
    fetch(`${API_BASE}/api/scene`)
      .then((r) => r.json())
      .then((data) => {
        const elements = data.elements || [];
        setInitialData({
          elements: elements.length
            ? convertToExcalidrawElements(elements, { regenerateIds: false })
            : [],
        });
      })
      .catch((err) => {
        console.warn("Failed to load initial scene:", err);
        setInitialData({ elements: [] });
      });
  }, []);

  // WebSocket: receive scene updates and apply
  useEffect(() => {
    if (!initialData) return;

    const connect = () => {
      const ws = new WebSocket(WS_URL);
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "scene_updated" && Array.isArray(msg.elements) && apiRef.current) {
            const api = apiRef.current;
            const converted = convertToExcalidrawElements(msg.elements, { regenerateIds: false });
            api.updateScene({ elements: converted });
          }
        } catch (e) {
          console.warn("WS message parse error:", e);
        }
      };
      ws.onclose = () => {
        setTimeout(connect, 2000);
      };
      ws.onerror = () => {};
      wsRef.current = ws;
    };
    connect();
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, [initialData]);

  const handleAPI = (api) => {
    apiRef.current = api;
    setExcalidrawAPI(api);
  };

  if (initialData === null) {
    return (
      <div style={{ padding: 20, fontFamily: "sans-serif" }}>
        Loading scene…
      </div>
    );
  }

  return (
    <div style={{ height: "100%" }}>
      <Excalidraw
        initialData={initialData}
        excalidrawAPI={handleAPI}
      />
    </div>
  );
}

const root = createRoot(document.getElementById("root"));
root.render(React.createElement(App));
