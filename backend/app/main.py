"""FastAPI application entrypoint for Memory Palace."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import os
import sys
import threading
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal, init_db
from app.models import User
from app.routers import ask, auth, ephemeral, knowledge, mcp, memories, search
from app.services.consolidation import deep_cleanup_user_knowledge, should_run_weekly_cleanup
from app.services.ingestion import recover_pending_jobs

_last_api_activity_utc: datetime = datetime.now(timezone.utc)


def _is_user_idle(idle_minutes: float = 10.0) -> bool:
    return (datetime.now(timezone.utc) - _last_api_activity_utc) >= timedelta(minutes=idle_minutes)


def _weekly_cleanup_loop() -> None:
    """Periodically run weekly deep cleanup & consolidation when the user is idle."""
    while True:
        time.sleep(1800)  # Check every 30 minutes
        if not _is_user_idle(idle_minutes=10.0):
            continue
        db = SessionLocal()
        try:
            users = db.scalars(select(User)).all()
            for user in users:
                if not _is_user_idle(idle_minutes=10.0):
                    break
                if should_run_weekly_cleanup(user.id):
                    deep_cleanup_user_knowledge(db, user.id)
        except Exception:
            pass
        finally:
            db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.vault_dir.mkdir(parents=True, exist_ok=True)
    # Tests use their own SQLite files. Do not open the live palace during pytest.
    running_tests = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ
    if not running_tests:
        init_db()
        threading.Thread(target=recover_pending_jobs, daemon=True).start()
        threading.Thread(target=_weekly_cleanup_loop, daemon=True).start()
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def _track_user_activity(request: Request, call_next):
    global _last_api_activity_utc
    if request.url.path.startswith("/api/v1/"):
        _last_api_activity_utc = datetime.now(timezone.utc)
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(memories.router)
app.include_router(search.router)
app.include_router(knowledge.router)
app.include_router(ask.router)
app.include_router(ephemeral.router)
app.include_router(mcp.router)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check for mobile client and local monitoring."""
    return {"status": "ok", "app": settings.app_name}
