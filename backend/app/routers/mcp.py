"""Read-only Model Context Protocol (MCP) JSON-RPC endpoint for Memory Palace."""

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.database import fts_search_unit_ids, get_db
from app.deps import get_current_user_id
from app.models import Entity, Fact, MemoryUnit, Source
from app.services.retrieval import answer_question

router = APIRouter(prefix="/api/v1/mcp", tags=["mcp"])

_MCP_TOOLS = [
    {
        "name": "ask_memory_palace",
        "description": "Ask a natural-language question grounded strictly in stored memories with citations.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
    {
        "name": "search_memories",
        "description": "Search raw notes and voice transcripts using FTS5 BM25 + keyword matching.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_person_profile",
        "description": "Look up a person entity and their known temporal facts.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
]


class McpRequest(BaseModel):
    """Minimal JSON-RPC 2.0 request envelope for MCP."""

    jsonrpc: str = "2.0"
    id: str | int | None = 1
    method: str
    params: dict[str, Any] = {}


@router.post("")
def mcp_dispatch(
    payload: McpRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Handle read-only MCP JSON-RPC calls (initialize, tools/list, tools/call)."""
    if payload.method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": payload.id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "memory-palace-mcp", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }

    if payload.method == "tools/list":
        return {"jsonrpc": "2.0", "id": payload.id, "result": {"tools": _MCP_TOOLS}}

    if payload.method == "tools/call":
        tool_name = payload.params.get("name", "")
        args = payload.params.get("arguments") or {}

        if tool_name == "ask_memory_palace":
            res = answer_question(db=db, user_id=user_id, question=str(args.get("question", "")))
            return {
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    "content": [{"type": "text", "text": res.answer}],
                    "data": res.model_dump(mode="json"),
                },
            }

        if tool_name == "search_memories":
            query = str(args.get("query", "")).strip()
            limit = min(max(int(args.get("limit", 10)), 1), 50)
            terms = [t for t in query.split() if t]
            unit_ids = fts_search_unit_ids(db, user_id, terms, limit=limit)
            src_ids = (
                list(db.scalars(select(MemoryUnit.source_id).where(MemoryUnit.id.in_(unit_ids))).all())
                if unit_ids
                else []
            )
            pattern = f"%{query}%"
            filters = [Source.raw_text.ilike(pattern), Source.transcript_text.ilike(pattern)]
            if src_ids:
                filters.append(Source.id.in_(src_ids))
            rows = db.scalars(
                select(Source)
                .where(Source.user_id == user_id, Source.deleted_at.is_(None), or_(*filters))
                .order_by(Source.recorded_at.desc())
                .limit(limit)
            ).all()
            items = [
                {
                    "id": s.id,
                    "recorded_at": s.recorded_at.isoformat(),
                    "text": s.raw_text or s.transcript_text or "",
                }
                for s in rows
            ]
            return {"jsonrpc": "2.0", "id": payload.id, "result": {"items": items}}

        if tool_name == "get_person_profile":
            name = str(args.get("name", "")).strip()
            ent = db.scalar(
                select(Entity).where(
                    Entity.user_id == user_id,
                    Entity.entity_type == "person",
                    Entity.merged_into_id.is_(None),
                    Entity.canonical_name.ilike(f"%{name}%"),
                )
            )
            if not ent:
                return {"jsonrpc": "2.0", "id": payload.id, "result": {"found": False}}
            facts = db.scalars(
                select(Fact).where(Fact.user_id == user_id, Fact.subject_entity_id == ent.id)
            ).all()
            return {
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    "found": True,
                    "name": ent.canonical_name,
                    "facts": [
                        {
                            "predicate": f.predicate,
                            "value": f.object_value,
                            "status": f.epistemic_status,
                        }
                        for f in facts
                    ],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": payload.id,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
        }

    return {
        "jsonrpc": "2.0",
        "id": payload.id,
        "error": {"code": -32601, "message": f"Method not found: {payload.method}"},
    }
