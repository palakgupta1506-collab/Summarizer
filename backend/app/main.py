"""FastAPI entry point for the research summarizer."""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.api.papers import router as papers_router

app = FastAPI(
    title="Research Paper Summarizer API",
    description="Evidence-first research discovery and synthesis API.",
    version="0.1.0",
)

allowed_origins = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins.split(",")],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Report that the API process is ready to receive requests."""
    return HealthResponse(status="ok", service="research-summarizer-api", version="0.1.0")


app.include_router(papers_router, prefix="/api/v1")
