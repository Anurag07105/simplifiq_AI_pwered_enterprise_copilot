import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .database import Base, engine
from .rag import router as rag_router
from .tickets import router as tickets_router
from .agent import router as agent_router


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup/shutdown handler.
    Ensures database tables exist and logs environment info.
    """
    settings = get_settings()
    logger.info("Starting AI Enterprise Operations Copilot backend in %s", settings.environment)
    # Create tables if they do not exist
    Base.metadata.create_all(bind=engine)
    yield
    logger.info("Shutting down backend")


app = FastAPI(
    title="AI Enterprise Operations Copilot",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS for Streamlit frontend (localhost by default)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(rag_router)
app.include_router(tickets_router)
app.include_router(agent_router)


@app.get("/health")
def health_check():
    """
    Lightweight health endpoint to verify that the backend is running.
    """
    settings = get_settings()
    return {
        "status": "ok",
        "environment": settings.environment,
    }


@app.get("/")
def root():
    return {
        "message": "AI Enterprise Operations Copilot backend is running.",
        "docs": "/docs",
    }

