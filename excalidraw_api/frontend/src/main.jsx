import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Excalidraw, convertToExcalidrawElements } from "@excalidraw/excalidraw";
import "@excalidraw/excalidraw/index.css";

const API_BASE = "";
const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

function App() {
  const [initialData, setInitialData] = useState(null);
  const wsRef = useRef(null);
  const apiRef = useRef(null);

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

  useEffect(() => {
    if (!initialData) return;
    const connect = () => {
      const ws = new WebSocket(WS_URL);
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "scene_updated" && Array.isArray(msg.elements) && apiRef.current) {
            const converted = convertToExcalidrawElements(msg.elements, { regenerateIds: false });
            apiRef.current.updateScene({ elements: converted });
          }
        } catch (e) {
          console.warn("WS message parse error:", e);
        }
      };
      ws.onclose = () => setTimeout(connect, 2000);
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
      <Excalidraw initialData={initialData} excalidrawAPI={handleAPI} />
    </div>
  );
}

const root = createRoot(document.getElementById("root"));
root.render(<App />);
