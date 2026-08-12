import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev-time proxy to the real Phase 8 backend (uvicorn backend.main:app, default port 8000) --
// avoids CORS entirely in local dev. The backend's own CORS middleware (backend/main.py) covers
// the case of running the built frontend from a different origin.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://localhost:8000",
      "/results": "http://localhost:8000",
      "/inference": "http://localhost:8000",
    },
  },
});
