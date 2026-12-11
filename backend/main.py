from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import inference, results

app = FastAPI(title="MAO Pathology")

# Phase 9's frontend (frontend/, a separate Vite dev server / static build) calls this backend
# cross-origin. Local-only dev/research tool (System Specification : no deployed/hosted instance), so this is
# restricted to local dev origins rather than left open.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(results.router)
app.include_router(inference.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
