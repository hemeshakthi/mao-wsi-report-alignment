from fastapi import FastAPI

from backend.api import inference, results

app = FastAPI(title="MAO Pathology")

app.include_router(results.router)
app.include_router(inference.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
