# main.py
# ─────────────────────────────────────────────────────────────────────────────
# FastAPI entry point for the AI Harness.
# Runs on port 8000.
# Swagger UI: http://localhost:8000/docs

import logging
import os

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import flows, execute, webhooks, documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

app = FastAPI(
    title       = "AI Harness",
    description = "Provider-agnostic, modular AI platform. Supports any LLM — cloud or local.",
    version     = "2.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins     = _origins,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ─── Minimal auth middleware — reads user_id from header ─────────────────────
# Replace this with your real JWT validation (reuse your Node.js auth logic).
@app.middleware("http")
async def attach_user(request: Request, call_next):
    # Node.js backend passes X-User-Id after verifying JWT
    user_id = request.headers.get("X-User-Id", "anonymous")
    request.state.user_id = user_id
    return await call_next(request)


# ─── Global error handler ─────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_error(request: Request, exc: Exception):
    logging.getLogger("main").exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ─── Routers ──────────────────────────────────────────────────────────────────
app.include_router(flows.router)          # /flows
app.include_router(execute.router)        # /execute/{flow_id}
app.include_router(webhooks.router)       # /webhooks/{token}
app.include_router(documents.router)      # /documents/{flow_id}


# ─── Health + root ────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/", tags=["System"])
def root():
    return {
        "service":   "AI Harness",
        "docs":      "/docs",
        "engines":   ["prompt", "chain", "rag", "agent"],
        "endpoints": {
            "create_flow":      "POST /flows",
            "list_flows":       "GET  /flows",
            "execute_flow":     "POST /execute/{flow_id}",
            "webhook_trigger":  "POST /webhooks/{token}",
            "upload_document":  "POST /documents/{flow_id}",
        },
    }
