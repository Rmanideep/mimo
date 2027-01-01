"""Database engine, session lifecycle, and initialization."""

from collections.abc import Generator
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy models."""


_SQLITE_VEC_LOADED = False


def _create_engine(database_url: str):
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    eng = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True, future=True)
    if is_sqlite:

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            global _SQLITE_VEC_LOADED
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
            try:
                import sqlite_vec

                dbapi_conn.enable_load_extension(True)
                sqlite_vec.load(dbapi_conn)
                dbapi_conn.enable_load_extension(False)
                _SQLITE_VEC_LOADED = True
            except Exception:
                _SQLITE_VEC_LOADED = False

    return eng


engine = _create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def sqlite_vec_available() -> bool:
    """Return True when the sqlite-vec extension loaded on this process."""
    return _SQLITE_VEC_LOADED


def _sqlite_columns(conn, table: str) -> set[str]:
    return {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()}


def _run_safe_migrations() -> None:
    """Apply additive column migrations safely to existing SQLite/PostgreSQL databases."""
    additive_columns = [
        ("users", "display_name", "VARCHAR(128)"),
        ("users", "gender", "VARCHAR(32)"),
        ("users", "date_of_birth", "VARCHAR(16)"),
        ("sources", "updated_at", "DATETIME"),
        ("sources", "original_text", "TEXT"),
        ("sources", "emotion_tags", "JSON"),
        ("sources", "supersedes_id", "VARCHAR(36)"),
        ("sources", "superseded_by_id", "VARCHAR(36)"),
        ("entities", "embedding", "JSON"),
        ("entities", "room", "VARCHAR(32) DEFAULT 'Personal'"),
        ("entities", "strength", "FLOAT DEFAULT 1.0"),
        ("entities", "mention_count", "INTEGER DEFAULT 0"),
        ("facts", "invalid_at", "DATETIME"),
        ("facts", "strength", "FLOAT DEFAULT 1.0"),
        ("facts", "reason", "TEXT"),
        ("relationships", "invalid_at", "DATETIME"),
        ("relationships", "strength", "FLOAT DEFAULT 1.0"),
        ("relationships", "reason", "TEXT"),
        ("memory_links", "connection_reason", "TEXT"),
    ]
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:
            for table, col, col_type in additive_columns:
                existing = _sqlite_columns(conn, table)
                if existing and col not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}"))
            conn.execute(text("UPDATE sources SET updated_at = COALESCE(updated_at, created_at)"))
            conn.execute(
                text(
                    "UPDATE sources SET original_text = COALESCE(original_text, raw_text, transcript_text) "
                    "WHERE original_text IS NULL"
                )
            )
            conn.execute(text("UPDATE facts SET invalid_at = valid_until WHERE invalid_at IS NULL AND valid_until IS NOT NULL"))
            conn.execute(
                text(
                    "UPDATE relationships SET invalid_at = valid_until "
                    "WHERE invalid_at IS NULL AND valid_until IS NOT NULL"
                )
            )
            conn.execute(text("UPDATE entities SET room = COALESCE(room, 'Personal')"))
            conn.execute(text("UPDATE entities SET strength = COALESCE(strength, 1.0)"))
            conn.execute(text("UPDATE entities SET mention_count = COALESCE(mention_count, 0)"))
            # Recovered SQLite rows can store empty strings in JSON columns.
            conn.execute(text("UPDATE sources SET transcript_segments = NULL WHERE transcript_segments = ''"))
            conn.execute(text("UPDATE sources SET emotion_tags = NULL WHERE emotion_tags = ''"))
            conn.execute(text("UPDATE memory_units SET embedding = NULL WHERE embedding = ''"))
            conn.execute(text("UPDATE entities SET embedding = NULL WHERE embedding = ''"))
            conn.execute(text("UPDATE entities SET aliases = '[]' WHERE aliases = '' OR aliases IS NULL"))
            conn.execute(
                text(
                    "UPDATE sources SET recorded_at = created_at "
                    "WHERE (recorded_at IS NULL OR recorded_at = '' OR recorded_at NOT LIKE '____-__-__%') "
                    "AND created_at LIKE '____-__-__%'"
                )
            )
            conn.execute(
                text(
                    "UPDATE sources SET created_at = recorded_at "
                    "WHERE (created_at IS NULL OR created_at = '' OR created_at NOT LIKE '____-__-__%') "
                    "AND recorded_at LIKE '____-__-__%'"
                )
            )
            conn.execute(
                text(
                    "UPDATE memory_units SET created_at = ("
                    "SELECT COALESCE("
                    "CASE WHEN sources.recorded_at LIKE '____-__-__%' THEN sources.recorded_at END, "
                    "CASE WHEN sources.created_at LIKE '____-__-__%' THEN sources.created_at END"
                    ") FROM sources WHERE sources.id = memory_units.source_id"
                    ") WHERE created_at IS NULL OR created_at = '' OR created_at NOT LIKE '____-__-__%'"
                )
            )
    elif engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            for table, col, col_type in additive_columns:
                pg_type = col_type.replace("DATETIME", "TIMESTAMPTZ").replace("JSON", "JSONB")
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {pg_type}"))
            conn.execute(
                text(
                    "UPDATE sources SET original_text = COALESCE(original_text, raw_text, transcript_text) "
                    "WHERE original_text IS NULL"
                )
            )
            conn.execute(text("UPDATE facts SET invalid_at = valid_until WHERE invalid_at IS NULL AND valid_until IS NOT NULL"))
            conn.execute(
                text(
                    "UPDATE relationships SET invalid_at = valid_until "
                    "WHERE invalid_at IS NULL AND valid_until IS NOT NULL"
                )
            )


def _ensure_sqlite_fts(conn) -> None:
    conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_units_fts "
            "USING fts5(unit_id UNINDEXED, user_id UNINDEXED, content_text)"
        )
    )
    conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS sources_fts "
            "USING fts5(source_id UNINDEXED, user_id UNINDEXED, title, original_text, transcript_text)"
        )
    )
    conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts "
            "USING fts5(entity_id UNINDEXED, user_id UNINDEXED, canonical_name, aliases, description)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO memory_units_fts(unit_id, user_id, content_text) "
            "SELECT id, user_id, content_text FROM memory_units "
            "WHERE id NOT IN (SELECT unit_id FROM memory_units_fts)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO sources_fts(source_id, user_id, title, original_text, transcript_text) "
            "SELECT id, user_id, COALESCE(title, ''), COALESCE(original_text, raw_text, ''), "
            "COALESCE(transcript_text, '') FROM sources "
            "WHERE deleted_at IS NULL AND superseded_by_id IS NULL "
            "AND id NOT IN (SELECT source_id FROM sources_fts)"
        )
    )
    conn.execute(
        text(
            "INSERT INTO entities_fts(entity_id, user_id, canonical_name, aliases, description) "
            "SELECT id, user_id, canonical_name, COALESCE(aliases, '[]'), COALESCE(description, '') "
            "FROM entities WHERE merged_into_id IS NULL "
            "AND id NOT IN (SELECT entity_id FROM entities_fts)"
        )
    )


def _ensure_sqlite_vec(conn) -> None:
    if not sqlite_vec_available():
        return
    conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_units_vec USING vec0("
            "unit_id TEXT PRIMARY KEY, embedding float[768])"
        )
    )
    conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS entities_vec USING vec0("
            "entity_id TEXT PRIMARY KEY, embedding float[768])"
        )
    )


def _rebuild_sqlite_vec_index(conn) -> None:
    """Reload sqlite-vec from stored JSON embeddings after a restore or restart."""
    if not sqlite_vec_available():
        return
    import json

    rows = conn.execute(text("SELECT id, embedding FROM memory_units WHERE embedding IS NOT NULL")).fetchall()
    for unit_id, embedding in rows:
        vector = embedding
        if isinstance(vector, str):
            try:
                vector = json.loads(vector)
            except Exception:
                continue
        if not isinstance(vector, list) or len(vector) != 768:
            continue
        try:
            conn.execute(text("DELETE FROM memory_units_vec WHERE unit_id = :uid"), {"uid": unit_id})
            conn.execute(
                text("INSERT INTO memory_units_vec(unit_id, embedding) VALUES (:uid, :emb)"),
                {"uid": unit_id, "emb": str(vector)},
            )
        except Exception:
            continue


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
                _ensure_sqlite_fts(conn)
                _ensure_sqlite_vec(conn)
                _rebuild_sqlite_vec_index(conn)
        except Exception:
            # SQLite build without FTS5 falls back gracefully to LIKE search
            pass
    elif engine.dialect.name == "postgresql":
        try:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE memory_units ADD COLUMN IF NOT EXISTS embedding_vec vector(768)"))
                conn.execute(text("ALTER TABLE entities ADD COLUMN IF NOT EXISTS embedding_vec vector(768)"))
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_memory_units_embedding_vec "
                        "ON memory_units USING hnsw (embedding_vec vector_cosine_ops)"
                    )
                )
        except Exception:
            pass


def _fts_query(terms: list[str]) -> str | None:
    cleaned = ["".join(ch for ch in t if ch.isalnum()) for t in terms]
    cleaned = [t for t in cleaned if len(t) >= 2]
    if not cleaned:
        return None
    return " OR ".join(f'"{t}"*' for t in cleaned[:10])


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


def fts_upsert_source(
    db: Session,
    source_id: str,
    user_id: str,
    title: str | None,
    original_text: str | None,
    transcript_text: str | None,
) -> None:
    """Index or refresh a Source episode in SQLite FTS5."""
    if engine.dialect.name != "sqlite":
        return
    try:
        db.execute(text("DELETE FROM sources_fts WHERE source_id = :sid"), {"sid": source_id})
        db.execute(
            text(
                "INSERT INTO sources_fts(source_id, user_id, title, original_text, transcript_text) "
                "VALUES (:sid, :user_id, :title, :original_text, :transcript_text)"
            ),
            {
                "sid": source_id,
                "user_id": user_id,
                "title": title or "",
                "original_text": original_text or "",
                "transcript_text": transcript_text or "",
            },
        )
    except Exception:
        pass


def fts_upsert_entity(
    db: Session,
    entity_id: str,
    user_id: str,
    canonical_name: str,
    aliases: list | None,
    description: str | None,
) -> None:
    """Index or refresh an Entity node in SQLite FTS5."""
    if engine.dialect.name != "sqlite":
        return
    try:
        db.execute(text("DELETE FROM entities_fts WHERE entity_id = :eid"), {"eid": entity_id})
        db.execute(
            text(
                "INSERT INTO entities_fts(entity_id, user_id, canonical_name, aliases, description) "
                "VALUES (:eid, :user_id, :canonical_name, :aliases, :description)"
            ),
            {
                "eid": entity_id,
                "user_id": user_id,
                "canonical_name": canonical_name,
                "aliases": " ".join(str(a) for a in (aliases or [])),
                "description": description or "",
            },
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


def fts_delete_source(db: Session, source_id: str) -> None:
    """Remove a Source from SQLite FTS5."""
    if engine.dialect.name != "sqlite":
        return
    try:
        db.execute(text("DELETE FROM sources_fts WHERE source_id = :sid"), {"sid": source_id})
    except Exception:
        pass


def fts_search_unit_ids(db: Session, user_id: str, terms: list[str], limit: int = 30) -> list[str]:
    """Query SQLite FTS5 with BM25 ranking for fast keyword retrieval."""
    if not terms:
        return []
    if engine.dialect.name == "sqlite":
        fts_query = _fts_query(terms)
        if not fts_query:
            return []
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
    if engine.dialect.name == "postgresql":
        pattern = "%" + "%".join(terms[:6]) + "%"
        rows = db.execute(
            text(
                "SELECT id FROM memory_units WHERE user_id = :user_id AND content_text ILIKE :q LIMIT :lim"
            ),
            {"user_id": user_id, "q": pattern, "lim": limit},
        ).fetchall()
        return [r[0] for r in rows]
    return []


def fts_search_source_ids(db: Session, user_id: str, terms: list[str], limit: int = 30) -> list[str]:
    """Query source episodes with BM25 / keyword ranking."""
    if not terms:
        return []
    if engine.dialect.name == "sqlite":
        fts_query = _fts_query(terms)
        if not fts_query:
            return []
        try:
            rows = db.execute(
                text(
                    "SELECT source_id FROM sources_fts "
                    "WHERE user_id = :user_id AND sources_fts MATCH :q "
                    "ORDER BY bm25(sources_fts) LIMIT :lim"
                ),
                {"user_id": user_id, "q": fts_query, "lim": limit},
            ).fetchall()
            return [r[0] for r in rows]
        except Exception:
            return []
    pattern = "%" + "%".join(terms[:6]) + "%"
    rows = db.execute(
        text(
            "SELECT id FROM sources WHERE user_id = :user_id AND deleted_at IS NULL "
            "AND superseded_by_id IS NULL AND ("
            "COALESCE(title, '') ILIKE :q OR COALESCE(original_text, raw_text, '') ILIKE :q "
            "OR COALESCE(transcript_text, '') ILIKE :q) LIMIT :lim"
        ),
        {"user_id": user_id, "q": pattern, "lim": limit},
    ).fetchall()
    return [r[0] for r in rows]


def _session_dialect(db: Session) -> str:
    bind = db.get_bind()
    return bind.dialect.name if bind is not None else engine.dialect.name


def keyword_search_unit_ids(db: Session, user_id: str, terms: list[str], limit: int = 60) -> list[str]:
    """Bounded LIKE fallback when FTS is unavailable."""
    cleaned = [t for t in terms if len(t) >= 2][:8]
    if not cleaned:
        return []
    clauses = " OR ".join(f"content_text LIKE :t{i}" for i in range(len(cleaned)))
    params: dict[str, object] = {"user_id": user_id, "lim": limit}
    for i, term in enumerate(cleaned):
        params[f"t{i}"] = f"%{term}%"
    try:
        rows = db.execute(
            text(
                "SELECT id FROM memory_units WHERE user_id = :user_id AND ("
                + clauses
                + ") LIMIT :lim"
            ),
            params,
        ).fetchall()
        return [r[0] for r in rows]
    except Exception:
        return []


def fts_search_entity_ids(db: Session, user_id: str, terms: list[str], limit: int = 20) -> list[str]:
    """Query entity nodes with BM25 / keyword ranking."""
    if not terms:
        return []
    if engine.dialect.name == "sqlite":
        fts_query = _fts_query(terms)
        if not fts_query:
            return []
        try:
            rows = db.execute(
                text(
                    "SELECT entity_id FROM entities_fts "
                    "WHERE user_id = :user_id AND entities_fts MATCH :q "
                    "ORDER BY bm25(entities_fts) LIMIT :lim"
                ),
                {"user_id": user_id, "q": fts_query, "lim": limit},
            ).fetchall()
            return [r[0] for r in rows]
        except Exception:
            return []
    pattern = "%" + "%".join(terms[:6]) + "%"
    rows = db.execute(
        text(
            "SELECT id FROM entities WHERE user_id = :user_id AND merged_into_id IS NULL "
            "AND (canonical_name ILIKE :q OR COALESCE(description, '') ILIKE :q) LIMIT :lim"
        ),
        {"user_id": user_id, "q": pattern, "lim": limit},
    ).fetchall()
    return [r[0] for r in rows]


def vec_upsert_unit(db: Session, unit_id: str, embedding: list[float] | None) -> None:
    """Store a unit embedding in sqlite-vec or pgvector when the dimension matches."""
    if not embedding or len(embedding) != 768:
        return
    dialect = _session_dialect(db)
    if dialect == "sqlite":
        if not sqlite_vec_available():
            return
        try:
            db.execute(text("DELETE FROM memory_units_vec WHERE unit_id = :uid"), {"uid": unit_id})
            db.execute(
                text("INSERT INTO memory_units_vec(unit_id, embedding) VALUES (:uid, :emb)"),
                {"uid": unit_id, "emb": str(embedding)},
            )
        except Exception:
            pass
        return
    if dialect == "postgresql":
        try:
            db.execute(
                text("UPDATE memory_units SET embedding_vec = :emb WHERE id = :uid"),
                {"uid": unit_id, "emb": str(embedding)},
            )
        except Exception:
            pass


def vec_upsert_entity(db: Session, entity_id: str, embedding: list[float] | None) -> None:
    """Store an entity embedding in sqlite-vec or pgvector when the dimension matches."""
    if not embedding or len(embedding) != 768:
        return
    dialect = _session_dialect(db)
    if dialect == "sqlite":
        if not sqlite_vec_available():
            return
        try:
            db.execute(text("DELETE FROM entities_vec WHERE entity_id = :eid"), {"eid": entity_id})
            db.execute(
                text("INSERT INTO entities_vec(entity_id, embedding) VALUES (:eid, :emb)"),
                {"eid": entity_id, "emb": str(embedding)},
            )
        except Exception:
            pass
        return
    if dialect == "postgresql":
        try:
            db.execute(
                text("UPDATE entities SET embedding_vec = :emb WHERE id = :eid"),
                {"eid": entity_id, "emb": str(embedding)},
            )
        except Exception:
            pass


def vec_search_unit_ids(
    db: Session,
    user_id: str,
    embedding: list[float] | None,
    limit: int = 40,
) -> list[str]:
    """Return nearest memory-unit ids from the vector index, or [] if unavailable."""
    if not embedding or len(embedding) != 768:
        return []
    dialect = _session_dialect(db)
    if dialect == "sqlite" and sqlite_vec_available():
        try:
            rows = db.execute(
                text(
                    "SELECT unit_id FROM memory_units_vec "
                    "WHERE embedding MATCH :emb AND k = :lim"
                ),
                {"emb": str(embedding), "lim": limit},
            ).fetchall()
            ids = [r[0] for r in rows]
            if not ids:
                return []
            owned = {
                row[0]
                for row in db.execute(
                    text(
                        "SELECT id FROM memory_units WHERE user_id = :user_id AND id IN ("
                        + ",".join(f":id{i}" for i in range(len(ids)))
                        + ")"
                    ),
                    {"user_id": user_id, **{f"id{i}": uid for i, uid in enumerate(ids)}},
                ).fetchall()
            }
            return [uid for uid in ids if uid in owned]
        except Exception:
            return []
    if dialect == "postgresql":
        try:
            rows = db.execute(
                text(
                    "SELECT id FROM memory_units "
                    "WHERE user_id = :user_id AND embedding_vec IS NOT NULL "
                    "ORDER BY embedding_vec <=> :emb LIMIT :lim"
                ),
                {"user_id": user_id, "emb": str(embedding), "lim": limit},
            ).fetchall()
            return [r[0] for r in rows]
        except Exception:
            return []
    return []


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
