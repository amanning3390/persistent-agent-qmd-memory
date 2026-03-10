#!/usr/bin/env python3
"""
QMD Wrapper for QMD-Memory

Provides a clean Python interface to QMD CLI operations.
"""

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class QMDSearchResult:
    """Single search result from QMD."""
    docid: str
    file: str
    score: float
    content: str = ""
    collection: str = ""


class QMDWrapper:
    """Wrapper for QMD CLI operations."""
    
    def __init__(self, qmd_path: str = None):
        self.bun_path = os.path.expanduser("~/.bun/bin/bun")
        self.qmd_path = qmd_path or self._find_qmd()
        self.env = os.environ.copy()
        self.env["PATH"] = f"{os.path.dirname(self.bun_path)}:{self.env.get('PATH', '')}"
    
    def _find_qmd(self) -> str:
        """Find QMD executable."""
        # Check if it's in PATH
        result = subprocess.run(
            ["which", "qmd"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip()
        
        # Try bunx
        return "qmd"  # Will use bunx
    
    def _run(self, args: list, input_text: str = None) -> tuple[int, str, str]:
        """Run QMD command."""
        cmd = [self.bun_path, self.qmd_path] + args
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            input=input_text,
            env=self.env,
        )
        
        return result.returncode, result.stdout, result.stderr
    
    def search(
        self,
        query: str,
        collection: str = None,
        num_results: int = 10,
        min_score: float = 0.0,
        full: bool = False,
    ) -> list[QMDSearchResult]:
        """
        Perform BM25 keyword search.
        
        Args:
            query: Search query
            collection: Optional collection filter
            num_results: Number of results to return
            min_score: Minimum score threshold
            full: Return full document content
        
        Returns:
            List of search results
        """
        args = ["search", query, "--json", "-n", str(num_results)]
        
        if collection:
            args.extend(["-c", collection])
        
        if min_score > 0:
            args.extend(["--min-score", str(min_score)])
        
        if full:
            args.append("--full")
        
        returncode, stdout, stderr = self._run(args)
        
        if returncode != 0:
            raise RuntimeError(f"QMD search failed: {stderr}")
        
        try:
            results = json.loads(stdout)
        except json.JSONDecodeError:
            return []
        
        return [
            QMDSearchResult(
                docid=r.get("docid", ""),
                file=r.get("file", ""),
                score=r.get("score", 0.0),
                content=r.get("body") or r.get("content", ""),
                collection=collection or "",
            )
            for r in results
        ]
    
    def vsearch(
        self,
        query: str,
        collection: str = None,
        num_results: int = 10,
    ) -> list[QMDSearchResult]:
        """
        Perform vector semantic search.
        
        Args:
            query: Search query
            collection: Optional collection filter
            num_results: Number of results to return
        
        Returns:
            List of search results
        """
        args = ["vsearch", query, "--json", "-n", str(num_results)]
        
        if collection:
            args.extend(["-c", collection])
        
        returncode, stdout, stderr = self._run(args)
        
        if returncode != 0:
            raise RuntimeError(f"QMD vsearch failed: {stderr}")
        
        try:
            results = json.loads(stdout)
        except json.JSONDecodeError:
            return []
        
        return [
            QMDSearchResult(
                docid=r.get("docid", ""),
                file=r.get("file", ""),
                score=r.get("score", 0.0),
                content=r.get("body") or r.get("content", ""),
                collection=collection or "",
            )
            for r in results
        ]
    
    def query(
        self,
        query: str,
        collection: str = None,
        num_results: int = 10,
        min_score: float = 0.0,
    ) -> list[QMDSearchResult]:
        """
        Perform deep search with query expansion and reranking.
        This is the recommended method for best quality results.
        
        Args:
            query: Search query
            collection: Optional collection filter
            num_results: Number of results to return
            min_score: Minimum score threshold
        
        Returns:
            List of search results
        """
        args = ["query", query, "--json", "-n", str(num_results)]
        
        if collection:
            args.extend(["-c", collection])
        
        if min_score > 0:
            args.extend(["--min-score", str(min_score)])
        
        returncode, stdout, stderr = self._run(args)
        
        if returncode != 0:
            raise RuntimeError(f"QMD query failed: {stderr}")
        
        try:
            results = json.loads(stdout)
        except json.JSONDecodeError:
            return []
        
        return [
            QMDSearchResult(
                docid=r.get("docid", ""),
                file=r.get("file", ""),
                score=r.get("score", 0.0),
                content=r.get("body") or r.get("content", ""),
                collection=collection or "",
            )
            for r in results
        ]
    
    def get(self, docid: str, full: bool = False) -> str:
        """
        Retrieve document by docid or path.
        
        Args:
            docid: Document ID (with or without # prefix) or path
            full: Return full content
        
        Returns:
            Document content
        """
        args = ["get", docid]
        
        if full:
            args.append("--full")
        
        returncode, stdout, stderr = self._run(args)
        
        if returncode != 0:
            raise RuntimeError(f"QMD get failed: {stderr}")
        
        return stdout.strip()
    
    def multi_get(self, pattern: str, max_lines: int = None) -> dict[str, str]:
        """
        Retrieve multiple documents by glob pattern or docid list.
        
        Args:
            pattern: Glob pattern or comma-separated docids
            max_lines: Maximum lines per file
        
        Returns:
            Dict mapping file paths to content
        """
        args = ["multi-get", pattern, "--json"]
        
        if max_lines:
            args.extend(["-l", str(max_lines)])
        
        returncode, stdout, stderr = self._run(args)
        
        if returncode != 0:
            raise RuntimeError(f"QMD multi-get failed: {stderr}")
        
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            return {}
    
    def write_memory(
        self,
        content: str,
        collection: str,
        filename: str = None,
    ) -> str:
        """
        Write memory to QMD collection.
        
        Args:
            content: Memory content (markdown)
            collection: Target collection name
            filename: Optional filename (default: auto-generated)
        
        Returns:
            Path to written file
        """
        # Determine collection path from config
        collection_paths = {
            "agent-sessions": "~/.qmd-collections/agent-sessions",
            "project-context": "~/.qmd-collections/project-context",
            "skills-library": "~/.qmd-collections/skills-library",
            "insights-cache": "~/.qmd-collections/insights-cache",
        }
        
        coll_path = os.path.expanduser(collection_paths.get(collection, collection))
        
        if not filename:
            # Generate filename from content hash
            import hashlib
            hash_val = hashlib.md5(content.encode()).hexdigest()[:8]
            timestamp = datetime.now().strftime("%Y%m%d")
            filename = f"{timestamp}_{hash_val}.md"
        
        filepath = Path(coll_path) / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content)
        
        return str(filepath)
    
    def status(self) -> dict:
        """Get QMD status and collection info."""
        returncode, stdout, stderr = self._run(["status", "--json"])
        
        if returncode != 0:
            raise RuntimeError(f"QMD status failed: {stderr}")
        
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            return {}
    
    def collection_list(self) -> list[dict]:
        """List all collections."""
        returncode, stdout, stderr = self._run(["collection", "list"])
        
        if returncode != 0:
            raise RuntimeError(f"QMD collection list failed: {stderr}")
        
        # Parse output (simple text parsing)
        collections = []
        current = None
        for line in stdout.split("\n"):
            if line.strip().endswith(":"):
                name = line.strip().rstrip(":")
                current = {"name": name, "files": 0}
                collections.append(current)
            elif "Files:" in line and current:
                try:
                    current["files"] = int(line.split("Files:")[1].strip())
                except (IndexError, ValueError):
                    pass
        
        return collections


from datetime import datetime


if __name__ == "__main__":
    # Test QMD wrapper
    qmd = QMDWrapper()
    
    print("Testing QMD wrapper...")
    
    # Test status
    try:
        status = qmd.status()
        print(f"Status: {status}")
    except Exception as e:
        print(f"Status error: {e}")
    
    # Test collections
    try:
        collections = qmd.collection_list()
        print(f"Collections: {collections}")
    except Exception as e:
        print(f"Collection list error: {e}")
