"""FastAPI application entrypoint for PumpGuard."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.constants import REGULATORY_DISCLAIMER
from app.core.logging import logger

app = FastAPI(
    title=settings.APP_NAME,
    description="Quantitative Anomaly Risk Detection API for Indian Small/Mid-Cap Stocks",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Health check endpoint providing service status and legal disclaimer."""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
        "disclaimer": REGULATORY_DISCLAIMER,
    }


logger.info("PumpGuard API initialized successfully")
