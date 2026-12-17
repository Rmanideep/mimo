"""Database engine, session lifecycle, and initialization."""

from collections.abc import Generator
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy models."""


def _create_engine(database_url: str):
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    eng = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True, future=True)
    if is_sqlite:

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return eng


engine = _create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _run_safe_migrations() -> None:
    """Apply additive column migrations safely to existing SQLite/PostgreSQL databases."""
    additive_columns = [
        ("users", "display_name", "VARCHAR(128)"),
        ("users", "gender", "VARCHAR(32)"),
        ("users", "date_of_birth", "VARCHAR(16)"),
        ("sources", "updated_at", "DATETIME"),
    ]
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:
            for table, col, col_type in additive_columns:
                existing = {
                    row[1]
                    for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
                }
                if existing and col not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}"))
            conn.execute(text("UPDATE sources SET updated_at = COALESCE(updated_at, created_at)"))
    elif engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            for table, col, col_type in additive_columns:
                conn.execute(
                    text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {col_type}")
                )


def init_db() -> None:
    """Create database tables, apply additive migrations, and ensure FTS5/pgvector."""
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    _run_safe_migrations()
    if engine.dialect.name == "sqlite":
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS memory_units_fts "
                        "USING fts5(unit_id UNINDEXED, user_id UNINDEXED, content_text)"
                    )
                )
                # Backfill any existing memory_units missing from FTS5
                conn.execute(
                    text(
                        "INSERT INTO memory_units_fts(unit_id, user_id, content_text) "
                        "SELECT id, user_id, content_text FROM memory_units "
                        "WHERE id NOT IN (SELECT unit_id FROM memory_units_fts)"
                    )
                )
        except Exception:
            # SQLite build without FTS5 falls back gracefully to LIKE search
            pass


def fts_upsert_unit(db: Session, unit_id: str, user_id: str, content_text: str) -> None:
    """Index or refresh a MemoryUnit in SQLite FTS5."""
    if engine.dialect.name != "sqlite":
        return
    try:
        db.execute(text("DELETE FROM memory_units_fts WHERE unit_id = :uid"), {"uid": unit_id})
        db.execute(
            text(
                "INSERT INTO memory_units_fts(unit_id, user_id, content_text) "
                "VALUES (:uid, :user_id, :content_text)"
            ),
            {"uid": unit_id, "user_id": user_id, "content_text": content_text},
        )
    except Exception:
        pass


def fts_delete_by_unit_ids(db: Session, unit_ids: list[str]) -> None:
    """Remove deleted MemoryUnit rows from SQLite FTS5."""
    if engine.dialect.name != "sqlite" or not unit_ids:
        return
    try:
        for uid in unit_ids:
            db.execute(text("DELETE FROM memory_units_fts WHERE unit_id = :uid"), {"uid": uid})
    except Exception:
        pass


def fts_search_unit_ids(db: Session, user_id: str, terms: list[str], limit: int = 30) -> list[str]:
    """Query SQLite FTS5 with BM25 ranking for fast keyword retrieval."""
    if engine.dialect.name != "sqlite" or not terms:
        return []
    cleaned = ["".join(ch for ch in t if ch.isalnum()) for t in terms]
    cleaned = [t for t in cleaned if len(t) >= 2]
    if not cleaned:
        return []
    fts_query = " OR ".join(f'"{t}"*' for t in cleaned[:10])
    try:
        rows = db.execute(
            text(
                "SELECT unit_id FROM memory_units_fts "
                "WHERE user_id = :user_id AND memory_units_fts MATCH :q "
                "ORDER BY bm25(memory_units_fts) LIMIT :lim"
            ),
            {"user_id": user_id, "q": fts_query, "lim": limit},
        ).fetchall()
        return [r[0] for r in rows]
    except Exception:
        return []


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
