#!/usr/bin/env python3
"""
Token Optimizer for QMD-Memory

Intelligently compresses memories to fit token budget while preserving signal.
Uses importance scoring and progressive compression strategies.
"""

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


@dataclass
class Memory:
    """Represents a single memory item."""
    content: str
    agent: str = ""
    project: str = ""
    category: str = ""
    importance: float = 0.5  # 0-1 scale
    created_at: int = None
    last_accessed: int = None
    access_count: int = 0
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = int(time.time())
        if self.last_accessed is None:
            self.last_accessed = self.created_at
    
    @property
    def age_days(self) -> float:
        """Age of memory in days."""
        return (time.time() - self.created_at) / 86400
    
    @property
    def char_count(self) -> int:
        """Character count of content."""
        return len(self.content)


@dataclass
class CompressionResult:
    """Result of memory compression."""
    memories: list[Memory]
    total_chars: int
    compression_ratio: float
    original_count: int
    compressed_count: int


class TokenOptimizer:
    """
    Token optimizer that fits memories into a fixed budget.
    
    Strategies:
    1. Keep recent memories intact
    2. Summarize older memories using LLM
    3. Use importance scoring to prioritize
    4. Apply progressive compression
    """
    
    def __init__(
        self,
        budget_chars: int = 8000,
        max_recent_days: int = 2,
        summary_max_chars: int = 500,
    ):
        self.budget_chars = budget_chars
        self.max_recent_days = max_recent_days
        self.summary_max_chars = summary_max_chars
    
    def rank_by_importance(
        self,
        memories: list[Memory],
        decay_factor: float = 0.95,
    ) -> list[Memory]:
        """
        Rank memories by composite importance score.
        
        Score = importance * recency_boost * access_boost
        """
        now = time.time()
        
        scored_memories = []
        for mem in memories:
            # Recency boost: memories from last 48h get boost
            recency_days = (now - mem.created_at) / 86400
            recency_boost = 1.0
            if recency_days < self.max_recent_days:
                recency_boost = 1.0 + (1.0 - recency_days / self.max_recent_days) * 0.5
            
            # Access boost: frequently accessed memories are more valuable
            access_boost = 1.0 + min(mem.access_count / 10, 0.5)
            
            # Category boost
            category_boost = 1.0
            high_value = {"decision", "bugfix", "optimization", "workflow", "research"}
            if mem.category in high_value:
                category_boost = 1.5
            
            score = mem.importance * recency_boost * access_boost * category_boost
            scored_memories.append((score, mem))
        
        # Sort by score descending
        scored_memories.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored_memories]
    
    def compress_for_context(
        self,
        memories: list[Memory],
        max_chars: int = None,
    ) -> CompressionResult:
        """
        Compress memories to fit token budget.
        
        Returns memories that fit within the budget, with older ones summarized.
        """
        budget = max_chars or self.budget_chars
        now = time.time()
        
        # Rank by importance
        ranked = self.rank_by_importance(memories)
        
        result_memories = []
        current_chars = 0
        skipped = []
        
        for mem in ranked:
            mem_chars = mem.char_count
            
            # Check if we can fit this memory
            if current_chars + mem_chars > budget:
                # Check if it's an old memory that can be summarized
                if mem.age_days > self.max_recent_days:
                    # Summarize instead of skipping entirely
                    summary = self._create_summary(mem)
                    summary_chars = len(summary)
                    
                    if current_chars + summary_chars <= budget:
                        # Use summary instead
                        summarized_mem = Memory(
                            content=summary,
                            agent=mem.agent,
                            project=mem.project,
                            category=f"{mem.category} (summary)",
                            importance=mem.importance * 0.8,  # Slightly lower importance
                            created_at=mem.created_at,
                            last_accessed=mem.last_accessed,
                            access_count=mem.access_count,
                        )
                        result_memories.append(summarized_mem)
                        current_chars += summary_chars
                    else:
                        skipped.append(mem)
                else:
                    # Recent memory but doesn't fit - skip
                    skipped.append(mem)
            else:
                result_memories.append(mem)
                current_chars += mem_chars
        
        original_count = len(memories)
        compressed_count = len(result_memories)
        
        return CompressionResult(
            memories=result_memories,
            total_chars=current_chars,
            compression_ratio=compressed_count / original_count if original_count > 0 else 0,
            original_count=original_count,
            compressed_count=compressed_count,
        )
    
    def _create_summary(self, mem: Memory) -> str:
        """
        Create a summary of a memory.
        
        For now, creates a simple extractive summary.
        In production, would use LLM for abstractive summarization.
        """
        lines = mem.content.split("\n")
        
        # Take first few non-empty lines as summary
        summary_lines = []
        for line in lines[:5]:
            if line.strip():
                summary_lines.append(line.strip())
        
        summary = " ".join(summary_lines)
        
        # Truncate to max summary length
        if len(summary) > self.summary_max_chars:
            summary = summary[:self.summary_max_chars - 3] + "..."
        
        # Add metadata header
        age = int(mem.age_days)
        return f"[{mem.category} | {age}d ago | {mem.agent}] {summary}"
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count from character count."""
        # Rough estimate: 1 token ≈ 4 characters
        return len(text) // 4
    
    def fits_budget(self, text: str, budget: int = None) -> bool:
        """Check if text fits within token budget."""
        budget = budget or self.budget_chars
        return self.estimate_tokens(text) <= budget // 4


class InsightsCache:
    """
    Self-improving cache of high-value memory summaries.
    
    Learns which memories are most useful and creates optimized summaries.
    """
    
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_db = self.cache_dir / "insights.sqlite"
        self._init_db()
    
    def _init_db(self):
        """Initialize cache database."""
        conn = sqlite3.connect(str(self.cache_db))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS insights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_hash TEXT UNIQUE,
                query TEXT,
                summary TEXT,
                source_memory_hashes TEXT,
                usefulness_score REAL DEFAULT 0.5,
                created_at INTEGER,
                last_used INTEGER,
                use_count INTEGER DEFAULT 1
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_query_hash ON insights(query_hash)
        """)
        conn.commit()
        conn.close()
    
    def _compute_query_hash(self, query: str) -> str:
        """Compute hash for query to use as cache key."""
        import hashlib
        return hashlib.sha256(query.lower().encode()).hexdigest()[:16]
    
    def get_cached_summary(self, query: str) -> tuple[str, float] | None:
        """
        Get cached summary for query if available.
        
        Returns: (summary, usefulness_score) or None
        """
        query_hash = self._compute_query_hash(query)
        
        conn = sqlite3.connect(str(self.cache_db))
        cursor = conn.execute("""
            SELECT summary, usefulness_score
            FROM insights
            WHERE query_hash = ?
            ORDER BY usefulness_score DESC, use_count DESC
            LIMIT 1
        """, (query_hash,))
        
        row = cursor.fetchone()
        
        if row:
            # Update use stats
            conn.execute("""
                UPDATE insights
                SET last_used = ?, use_count = use_count + 1
                WHERE query_hash = ?
            """, (int(time.time()), query_hash))
            conn.commit()
        
        conn.close()
        
        if row:
            return row[0], row[1]
        return None
    
    def cache_summary(
        self,
        query: str,
        summary: str,
        source_hashes: list[str],
        usefulness: float = 0.5,
    ):
        """Cache a summary for future queries."""
        query_hash = self._compute_query_hash(query)
        now = int(time.time())
        
        conn = sqlite3.connect(str(self.cache_db))
        conn.execute("""
            INSERT OR REPLACE INTO insights
            (query_hash, query, summary, source_memory_hashes, usefulness_score, created_at, last_used, use_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
        """, (
            query_hash,
            query,
            summary,
            json.dumps(source_hashes),
            usefulness,
            now,
            now,
        ))
        conn.commit()
        conn.close()
    
    def update_usefulness(self, query: str, usefulness: float):
        """Update usefulness score based on feedback."""
        query_hash = self._compute_query_hash(query)
        
        conn = sqlite3.connect(str(self.cache_db))
        conn.execute("""
            UPDATE insights
            SET usefulness_score = ?
            WHERE query_hash = ?
        """, (usefulness, query_hash))
        conn.commit()
        conn.close()
    
    def get_stats(self) -> dict:
        """Get cache statistics."""
        conn = sqlite3.connect(str(self.cache_db))
        cursor = conn.execute("""
            SELECT 
                COUNT(*) as total,
                AVG(usefulness_score) as avg_usefulness,
                SUM(use_count) as total_uses
            FROM insights
        """)
        row = cursor.fetchone()
        conn.close()
        
        return {
            "total_insights": row[0] or 0,
            "avg_usefulness": row[1] or 0.0,
            "total_uses": row[2] or 0,
        }


if __name__ == "__main__":
    # Test token optimizer
    optimizer = TokenOptimizer(budget_chars=2000)
    
    # Create test memories
    now = int(time.time())
    memories = [
        Memory(
            content="Fixed critical bug in user authentication flow. Issue was missing token validation. Applied fix and added tests.",
            agent="codex",
            project="auth-service",
            category="bugfix",
            importance=0.9,
            created_at=now - 3600,  # 1 hour ago
            access_count=5,
        ),
        Memory(
            content="Decision: Use PostgreSQL for primary storage instead of MongoDB based on performance benchmarks.",
            agent="claude",
            project="data-layer",
            category="decision",
            importance=0.95,
            created_at=now - 86400,  # 1 day ago
            access_count=3,
        ),
        Memory(
            content="Routine code review comments addressed. Minor style improvements.",
            agent="codex",
            project="web-ui",
            category="review",
            importance=0.3,
            created_at=now - 172800,  # 2 days ago
            access_count=1,
        ),
        Memory(
            content="Explored different caching strategies for API responses. Redis performed best.",
            agent="hermes",
            project="api-gateway",
            category="exploration",
            importance=0.6,
            created_at=now - 604800,  # 7 days ago
            access_count=2,
        ),
    ]
    
    print("Ranking by importance:")
    ranked = optimizer.rank_by_importance(memories)
    for mem in ranked:
        print(f"  - [{mem.category}] {mem.content[:50]}... (age: {mem.age_days:.1f}d)")
    
    print("\nCompressing for budget:")
    result = optimizer.compress_for_context(memories, max_chars=500)
    print(f"  Original: {result.original_count} memories, {sum(m.char_count for m in memories)} chars")
    print(f"  Compressed: {result.compressed_count} memories, {result.total_chars} chars")
    print(f"  Ratio: {result.compression_ratio:.2%}")
    
    for mem in result.memories:
        print(f"  - {mem.content[:80]}...")
    
    print("\nTesting insights cache:")
    cache = InsightsCache("/tmp/test_cache")
    cache.cache_summary("authentication bug", "Fixed auth bug with token validation", ["hash1", "hash2"])
    cached = cache.get_cached_summary("authentication bug")
    print(f"  Cached: {cached}")
    print(f"  Stats: {cache.get_stats()}")
