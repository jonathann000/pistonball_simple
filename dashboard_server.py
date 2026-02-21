"""
dashboard_server.py  —  Serve training metrics to the live dashboard.

Exposes:
  GET /metrics        →  all lines from metrics.jsonl as JSON array
  GET /stream         →  Server-Sent Events, one event per new line appended
  GET /               →  serve dashboard.html

Run with:  python dashboard_server.py
"""

import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
import uvicorn

METRICS_FILE = Path("metrics.jsonl")
DASHBOARD_HTML = Path("dashboard.html")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/metrics")
def get_metrics():
    if not METRICS_FILE.exists():
        return JSONResponse([])
    lines = [json.loads(l) for l in METRICS_FILE.read_text().splitlines() if l.strip()]
    return JSONResponse(lines)


@app.get("/stream")
async def stream_metrics(request: Request):
    async def generator():
        position = 0
        while True:
            if await request.is_disconnected():
                break
            if METRICS_FILE.exists():
                text = METRICS_FILE.read_text()
                lines = text.splitlines()
                for line in lines[position:]:
                    if line.strip():
                        yield {"data": line}
                position = len(lines)
            await asyncio.sleep(1.0)

    return EventSourceResponse(generator())


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    if DASHBOARD_HTML.exists():
        return HTMLResponse(DASHBOARD_HTML.read_text())
    return HTMLResponse("<h1>dashboard.html not found</h1>")


if __name__ == "__main__":
    print("Dashboard server running at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
