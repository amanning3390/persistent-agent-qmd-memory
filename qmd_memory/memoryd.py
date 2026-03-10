#!/usr/bin/env python3
"""
QMD-Memory: Shared Memory Layer for AI Agents

Always-on daemon providing idempotent, self-improving memory for AI agents.
Uses QMD's hybrid search (BM25 + vector + LLM reranking).

Usage:
    python3 memoryd.py [--http] [--port PORT] [--daemon]
"""

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .idempotent_writer import IdempotentConfig, IdempotentWriter
from .qmd_wrapper import QMDWrapper
from .token_optimizer import TokenOptimizer, InsightsCache, Memory

# Configuration - allow override via env var
CONFIG_PATH = Path(os.environ.get("QMD_MEMORY_CONFIG", Path(__file__).parent / "config.yaml"))

# Setup logging
log_dir = Path(os.environ.get("QMD_MEMORY_LOG_DIR", Path.home() / ".qmd-memory" / "logs"))
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_dir / "memoryd.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("qmd-memory")


def load_config() -> dict:
    """Load configuration from YAML file."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# Data Models
# =============================================================================

class MemoryWriteRequest(BaseModel):
    """Request to write a memory."""
    content: str
    agent: str = "unknown"
    project: Optional[str] = None
    category: str = "general"
    importance: float = 0.5


class MemoryRetrieveRequest(BaseModel):
    """Request to retrieve memories."""
    query: str
    agent: Optional[str] = None
    project: Optional[str] = None
    category: Optional[str] = None
    top_k: int = 8
    max_chars: int = 8000
    collection: Optional[str] = None


class StartupRequest(BaseModel):
    """Request for session startup briefing."""
    agent: str
    cwd: Optional[str] = None
    goal: Optional[str] = None
    top_k: int = 8
    max_chars: int = 3200


class IngestHighValueRequest(BaseModel):
    """High-value memory ingestion (like semantic-brain's ingest_high_value)."""
    agent: str
    summary: str
    decision: str
    evidence: str
    impact: str
    next_step: str
    project: Optional[str] = None
    category: str = "general"


# =============================================================================
# Memory Service
# =============================================================================

class MemoryService:
    """Core memory service with QMD integration."""
    
    def __init__(self, config: dict):
        self.config = config
        self.qmd = QMDWrapper()
        
        # Initialize components
        self.idempotent_writer = IdempotentWriter(
            IdempotentConfig(
                hash_db_path=config["storage"]["content_hash_db"],
            )
        )
        
        self.token_optimizer = TokenOptimizer(
            budget_chars=config["memory"]["budget_chars"],
        )
        
        self.insights_cache = InsightsCache(
            cache_dir=str(Path(config["storage"]["data_dir"]) / "insights_cache"),
        )
        
        # Interaction tracking
        self.interactions_db = Path(config["storage"]["interactions_db"])
        self._init_interactions_db()
        
        logger.info("Memory service initialized")
    
    def _init_interactions_db(self):
        """Initialize interaction tracking database."""
        self.interactions_db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.interactions_db))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent TEXT,
                query TEXT,
                memories_retrieved TEXT,
                memories_used TEXT,
                outcome TEXT,
                token_savings INTEGER,
                created_at INTEGER
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_agent ON interactions(agent)
        """)
        conn.commit()
        conn.close()
    
    def write_memory(self, request: MemoryWriteRequest) -> dict:
        """Write a memory with idempotency check."""
        # Check for duplicate
        memory_dict = {
            "content": request.content,
            "metadata": {
                "agent": request.agent,
                "project": request.project,
                "category": request.category,
                "action": "write",
            }
        }
        
        success, result = self.idempotent_writer.add(memory_dict)
        
        if not success:
            logger.debug(f"Duplicate memory skipped: {result}")
            return {
                "status": "skipped",
                "reason": "duplicate",
                "content_hash": result,
            }
        
        # Determine target collection based on category
        collection = self._get_collection_for_category(request.category)
        
        # Write to QMD collection
        filepath = self.qmd.write_memory(
            content=request.content,
            collection=collection,
        )
        
        # Update insights cache if high value
        if request.category in {"decision", "bugfix", "optimization", "workflow"}:
            self._cache_insight(request)
        
        return {
            "status": "written",
            "content_hash": result,
            "collection": collection,
            "path": filepath,
        }
    
    def _get_collection_for_category(self, category: str) -> str:
        """Map category to QMD collection."""
        mapping = {
            "decision": "insights-cache",
            "bugfix": "agent-sessions",
            "optimization": "skills-library",
            "workflow": "skills-library",
            "research": "project-context",
            "incident": "agent-sessions",
            "exploration": "project-context",
            "general": "agent-sessions",
        }
        return mapping.get(category, "agent-sessions")
    
    def _cache_insight(self, request: MemoryWriteRequest):
        """Cache high-value insight for fast retrieval."""
        query = f"{request.category} {request.project or ''}"
        self.insights_cache.cache_summary(
            query=query,
            summary=request.content[:500],
            source_hashes=[],
            usefulness=request.importance,
        )
    
    def retrieve(self, request: MemoryRetrieveRequest) -> dict:
        """Retrieve relevant memories for a query."""
        # Check insights cache first
        cached = self.insights_cache.get_cached_summary(request.query)
        
        # Use QMD search (BM25) which is faster and supports full content
        try:
            results = self.qmd.search(
                query=request.query,
                collection=request.collection,
                num_results=request.top_k,
                full=True,  # Get full content
            )
        except Exception as e:
            logger.error(f"QMD search failed: {e}")
            results = []
        
        # Convert to Memory objects
        memories = []
        for r in results:
            mem = Memory(
                content=r.content,
                agent=request.agent or "",
                project=request.project or "",
                category=request.category or "",
                importance=r.score,
            )
            memories.append(mem)
        
        # Compress to fit budget
        compression_result = self.token_optimizer.compress_for_context(
            memories,
            max_chars=request.max_chars,
        )
        
        # Track interaction
        self._track_interaction(
            agent=request.agent,
            query=request.query,
            memories_retrieved=[r.docid for r in results],
            memories_used=[m.content[:50] for m in compression_result.memories],
            outcome="success",
        )
        
        return {
            "query": request.query,
            "total_found": len(results),
            "returned": len(compression_result.memories),
            "total_chars": compression_result.total_chars,
            "memories": [
                {
                    "content": m.content,
                    "agent": m.agent,
                    "category": m.category,
                    "importance": m.importance,
                }
                for m in compression_result.memories
            ],
            "cached_summary": cached[0] if cached else None,
        }
    
    def startup_briefing(self, request: StartupRequest) -> dict:
        """Get briefing for a new agent session."""
        # Build query from startup params
        query_parts = [request.goal or ""]
        if request.cwd:
            # Extract project name from cwd
            project = Path(request.cwd).name
            query_parts.append(project)
        
        query = " ".join(filter(None, query_parts))
        
        # Use retrieve with startup-specific settings
        retrieve_req = MemoryRetrieveRequest(
            query=query,
            agent=request.agent,
            top_k=request.top_k,
            max_chars=request.max_chars,
        )
        
        result = self.retrieve(retrieve_req)
        
        # Format as briefing
        briefing = self._format_briefing(result, request)
        
        return {
            "query": query,
            "briefing": briefing,
            "memories": result["memories"],
            "stats": {
                "total_found": result["total_found"],
                "returned": result["returned"],
                "chars": result["total_chars"],
            },
        }
    
    def _format_briefing(self, retrieval_result: dict, request: StartupRequest) -> str:
        """Format retrieval results as a briefing."""
        lines = [
            f"## Session Briefing for {request.agent}",
            "",
        ]
        
        if request.goal:
            lines.append(f"**Goal:** {request.goal}")
        
        if request.cwd:
            lines.append(f"**Working Directory:** {request.cwd}")
        
        lines.append("")
        lines.append("### Relevant Past Context")
        lines.append("")
        
        for i, mem in enumerate(retrieval_result["memories"][:5], 1):
            lines.append(f"{i}. {mem['content'][:200]}")
            if mem.get("agent"):
                lines.append(f"   _Source: {mem['agent']}_")
            lines.append("")
        
        return "\n".join(lines)
    
    def ingest_high_value(self, request: IngestHighValueRequest) -> dict:
        """Ingest high-value memory (like semantic-brain's high-value writer)."""
        # Build comprehensive memory content
        content = f"""## {request.category.title()}: {request.summary[:100]}

**Decision:** {request.decision}

**Evidence:** {request.evidence}

**Impact:** {request.impact}

**Next Step:** {request.next_step}
"""
        
        write_req = MemoryWriteRequest(
            content=content,
            agent=request.agent,
            project=request.project,
            category=request.category,
            importance=0.9,  # High value
        )
        
        return self.write_memory(write_req)
    
    def _track_interaction(
        self,
        agent: str,
        query: str,
        memories_retrieved: list,
        memories_used: list,
        outcome: str,
    ):
        """Track agent interaction for self-improvement."""
        conn = sqlite3.connect(str(self.interactions_db))
        conn.execute("""
            INSERT INTO interactions
            (agent, query, memories_retrieved, memories_used, outcome, token_savings, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            agent,
            query,
            json.dumps(memories_retrieved),
            json.dumps(memories_used),
            outcome,
            0,  # Would calculate actual savings
            int(time.time()),
        ))
        conn.commit()
        conn.close()
    
    def get_stats(self) -> dict:
        """Get service statistics."""
        idempotent_stats = self.idempotent_writer.get_stats()
        insights_stats = self.insights_cache.get_stats()
        
        # Count QMD collections
        try:
            collections = self.qmd.collection_list()
            qmd_stats = {c["name"]: c.get("files", 0) for c in collections}
        except:
            qmd_stats = {}
        
        # Interaction stats
        conn = sqlite3.connect(str(self.interactions_db))
        cursor = conn.execute("SELECT COUNT(*) FROM interactions")
        interaction_count = cursor.fetchone()[0]
        conn.close()
        
        return {
            "idempotent": idempotent_stats,
            "insights": insights_stats,
            "qmd_collections": qmd_stats,
            "interactions": {
                "total": interaction_count,
            },
        }
    
    def optimize(self) -> dict:
        """Run self-improvement optimization."""
        # In production, this would:
        # 1. Analyze interaction patterns
        # 2. Rebuild insights cache with learned weights
        # 3. Re-index collections with optimized chunking
        
        logger.info("Running self-improvement optimization...")
        
        # For now, just flush pending writes
        self.idempotent_writer.flush()
        
        return {
            "status": "optimized",
            "timestamp": int(time.time()),
        }


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(title="QMD-Memory", version="1.0.0")
service: Optional[MemoryService] = None


@app.on_event("startup")
async def startup_event():
    """Initialize service on startup."""
    global service
    config = load_config()
    service = MemoryService(config)
    logger.info("QMD-Memory service started")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "qmd-memory"}


@app.post("/memory/write")
async def write_memory(request: MemoryWriteRequest):
    """Write a memory with idempotency."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.write_memory(request)


@app.post("/memory/retrieve")
async def retrieve_memories(request: MemoryRetrieveRequest):
    """Retrieve relevant memories."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.retrieve(request)


@app.post("/memory/startup")
async def startup_briefing(request: StartupRequest):
    """Get session startup briefing."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.startup_briefing(request)


@app.post("/memory/ingest")
async def ingest_high_value(request: IngestHighValueRequest):
    """Ingest high-value memory."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.ingest_high_value(request)


@app.get("/memory/stats")
async def get_stats():
    """Get service statistics."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.get_stats()


@app.post("/memory/optimize")
async def optimize():
    """Run self-improvement optimization."""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.optimize()


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="QMD-Memory Service")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8766, help="Port to listen on")
    parser.add_argument("--daemon", action="store_true", help="Run as daemon")
    parser.add_argument("--log-level", default="INFO", help="Log level")
    
    args = parser.parse_args()
    
    # Set log level
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    
    logger.info(f"Starting QMD-Memory on {args.host}:{args.port}")
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
