from fastapi import FastAPI

app = FastAPI(title="MAO Pathology")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
