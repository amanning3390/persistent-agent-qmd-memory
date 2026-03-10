#!/usr/bin/env python3
"""
Idempotent Write System for QMD-Memory

Ensures the same memory content is never written twice.
Uses content hashing to detect duplicates before write.
"""

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass
class IdempotentConfig:
    hash_db_path: str
    hash_algorithm: str = "sha256"
    hash_length: int = 16


class IdempotentWriter:
    """Thread-safe idempotent write queue with deduplication."""
    
    def __init__(self, config: IdempotentConfig):
        self.config = config
        self._lock = threading.RLock()
        self._seen_hashes: set[str] = set()
        self._pending_writes: list[dict] = []
        self._batch_size = 10
        self._flush_interval = 1.0  # seconds
        self._init_db()
        self._load_existing_hashes()
    
    def _init_db(self):
        """Initialize the content hash database."""
        db_path = Path(self.config.hash_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS content_hashes (
                hash TEXT PRIMARY KEY,
                content_preview TEXT,
                agent TEXT,
                category TEXT,
                project TEXT,
                created_at INTEGER,
                last_accessed INTEGER,
                access_count INTEGER DEFAULT 1
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_agent ON content_hashes(agent)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_category ON content_hashes(category)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_project ON content_hashes(project)
        """)
        conn.commit()
        conn.close()
    
    def _load_existing_hashes(self):
        """Load existing hashes into memory for fast lookup."""
        conn = sqlite3.connect(str(self.config.hash_db_path))
        cursor = conn.execute("SELECT hash FROM content_hashes")
        for (hash_val,) in cursor.fetchall():
            self._seen_hashes.add(hash_val)
        conn.close()
    
    def compute_content_hash(self, content: str, metadata: dict) -> str:
        """Compute deterministic hash for content + metadata."""
        canonical = json.dumps({
            "content": content,
            "agent": metadata.get("agent", ""),
            "project": metadata.get("project", ""),
            "category": metadata.get("category", ""),
            "action": metadata.get("action", ""),
        }, sort_keys=True)
        
        if self.config.hash_algorithm == "sha256":
            hash_val = hashlib.sha256(canonical.encode()).hexdigest()
        else:
            raise ValueError(f"Unknown hash algorithm: {self.config.hash_algorithm}")
        
        return hash_val[:self.config.hash_length]
    
    def is_duplicate(self, content_hash: str) -> bool:
        """Check if content hash already exists."""
        with self._lock:
            return content_hash in self._seen_hashes
    
    def add(self, memory: dict) -> tuple[bool, str]:
        """
        Add memory to write queue.
        
        Returns: (success: bool, hash_or_reason: str)
        - If duplicate, returns (False, "duplicate")
        - If new, returns (True, content_hash)
        """
        content = memory.get("content", "")
        metadata = memory.get("metadata", {})
        
        content_hash = self.compute_content_hash(content, metadata)
        
        with self._lock:
            if content_hash in self._seen_hashes:
                # Update access stats for existing hash
                self._update_access(content_hash)
                return False, "duplicate"
            
            # Add to pending writes
            self._pending_writes.append({
                **memory,
                "content_hash": content_hash,
                "queued_at": time.time(),
            })
            self._seen_hashes.add(content_hash)
            
            # Flush if batch full
            if len(self._pending_writes) >= self._batch_size:
                self._flush()
            
            return True, content_hash
    
    def _update_access(self, content_hash: str):
        """Update access statistics for existing hash."""
        conn = sqlite3.connect(str(self.config.hash_db_path))
        conn.execute("""
            UPDATE content_hashes 
            SET last_accessed = ?, access_count = access_count + 1
            WHERE hash = ?
        """, (int(time.time()), content_hash))
        conn.commit()
        conn.close()
    
    def _flush(self):
        """Flush pending writes to database."""
        if not self._pending_writes:
            return
        
        conn = sqlite3.connect(str(self.config.hash_db_path))
        now = int(time.time())
        
        for mem in self._pending_writes:
            conn.execute("""
                INSERT OR REPLACE INTO content_hashes 
                (hash, content_preview, agent, category, project, created_at, last_accessed, access_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """, (
                mem["content_hash"],
                mem["content"][:200],  # Preview
                mem.get("metadata", {}).get("agent", ""),
                mem.get("metadata", {}).get("category", ""),
                mem.get("metadata", {}).get("project", ""),
                now,
                now,
            ))
        
        conn.commit()
        conn.close()
        self._pending_writes = []
    
    def flush(self):
        """Public method to force flush."""
        with self._lock:
            self._flush()
    
    def get_stats(self) -> dict:
        """Get idempotency stats."""
        conn = sqlite3.connect(str(self.config.hash_db_path))
        cursor = conn.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(access_count) as total_accesses,
                MAX(created_at) as latest
            FROM content_hashes
        """)
        row = cursor.fetchone()
        conn.close()
        
        return {
            "total_unique_memories": row[0] or 0,
            "total_accesses": row[1] or 0,
            "pending_writes": len(self._pending_writes),
            "in_memory_hashes": len(self._seen_hashes),
            "latest_created": row[2] or 0,
        }


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    import sys
    
    # Test idempotent writer
    config_path = Path(__file__).parent.parent / "qmd-memory" / "config.yaml"
    config = load_config(str(config_path))
    
    writer_config = IdempotentConfig(
        hash_db_path=config["storage"]["content_hash_db"],
    )
    
    writer = IdempotentWriter(writer_config)
    
    # Test duplicate detection
    test_memory = {
        "content": "Test memory content",
        "metadata": {"agent": "test", "category": "test"}
    }
    
    success1, result1 = writer.add(test_memory)
    print(f"First add: success={success1}, result={result1}")
    
    success2, result2 = writer.add(test_memory)
    print(f"Second add (duplicate): success={success2}, result={result2}")
    
    print(f"Stats: {writer.get_stats()}")
