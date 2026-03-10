#!/usr/bin/env python3
"""
QMD-Memory MCP Server

Exposes QMD-Memory functionality via MCP (Model Context Protocol).
Supports both stdio and HTTP transports.
"""

import json
import sys
from pathlib import Path

import requests
import yaml
from pydantic import BaseModel

# Configuration
CONFIG_PATH = Path(__file__).parent / "config.yaml"
QMD_MEMORY_URL = "http://127.0.0.1:8766"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# MCP Tools
# =============================================================================

class MCPTools:
    """MCP tools for QMD-Memory."""
    
    def __init__(self, base_url: str = QMD_MEMORY_URL):
        self.base_url = base_url
    
    def memory_write(self, content: str, agent: str, project: str = None, 
                     category: str = "general", importance: float = 0.5) -> dict:
        """Store a memory with idempotency checking."""
        payload = {
            "content": content,
            "agent": agent,
            "project": project,
            "category": category,
            "importance": importance,
        }
        response = requests.post(f"{self.base_url}/memory/write", json=payload)
        return response.json()
    
    def memory_retrieve(self, query: str, agent: str = None, project: str = None,
                        category: str = None, top_k: int = 8, max_chars: int = 8000,
                        collection: str = None) -> dict:
        """Search memories using QMD hybrid search."""
        payload = {
            "query": query,
            "agent": agent,
            "project": project,
            "category": category,
            "top_k": top_k,
            "max_chars": max_chars,
            "collection": collection,
        }
        response = requests.post(f"{self.base_url}/memory/retrieve", json=payload)
        return response.json()
    
    def memory_startup(self, agent: str, cwd: str = None, goal: str = None,
                       top_k: int = 8, max_chars: int = 3200) -> dict:
        """Get session startup briefing."""
        payload = {
            "agent": agent,
            "cwd": cwd,
            "goal": goal,
            "top_k": top_k,
            "max_chars": max_chars,
        }
        response = requests.post(f"{self.base_url}/memory/startup", json=payload)
        return response.json()
    
    def memory_ingest(self, agent: str, summary: str, decision: str, 
                      evidence: str, impact: str, next_step: str,
                      project: str = None, category: str = "general") -> dict:
        """Ingest high-value memory (like semantic-brain)."""
        payload = {
            "agent": agent,
            "summary": summary,
            "decision": decision,
            "evidence": evidence,
            "impact": impact,
            "next_step": next_step,
            "project": project,
            "category": category,
        }
        response = requests.post(f"{self.base_url}/memory/ingest", json=payload)
        return response.json()
    
    def memory_stats(self) -> dict:
        """Get service statistics."""
        response = requests.get(f"{self.base_url}/memory/stats")
        return response.json()
    
    def health_check(self) -> dict:
        """Check service health."""
        response = requests.get(f"{self.base_url}/health")
        return response.json()


# =============================================================================
# MCP Protocol Implementation
# =============================================================================

def handle_json_rpc(request: dict, tools: MCPTools) -> dict:
    """Handle JSON-RPC requests."""
    method = request.get("method")
    params = request.get("params", {})
    request_id = request.get("id")
    
    result = None
    error = None
    
    try:
        if method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "memory_write",
                        "description": "Store a memory with idempotency checking. Same content is never written twice.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string", "description": "Memory content"},
                                "agent": {"type": "string", "description": "Agent identifier"},
                                "project": {"type": "string", "description": "Project name"},
                                "category": {"type": "string", "description": "Category: decision|bugfix|optimization|workflow|research|general"},
                                "importance": {"type": "number", "description": "Importance 0-1", "default": 0.5},
                            },
                            "required": ["content", "agent"],
                        },
                    },
                    {
                        "name": "memory_retrieve",
                        "description": "Search memories using QMD hybrid search (BM25 + vector).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Search query"},
                                "agent": {"type": "string", "description": "Filter by agent"},
                                "project": {"type": "string", "description": "Filter by project"},
                                "category": {"type": "string", "description": "Filter by category"},
                                "top_k": {"type": "integer", "description": "Number of results", "default": 8},
                                "max_chars": {"type": "integer", "description": "Max chars in response", "default": 8000},
                                "collection": {"type": "string", "description": "QMD collection to search"},
                            },
                            "required": ["query"],
                        },
                    },
                    {
                        "name": "memory_startup",
                        "description": "Get session startup briefing with relevant context.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "agent": {"type": "string", "description": "Agent identifier"},
                                "cwd": {"type": "string", "description": "Current working directory"},
                                "goal": {"type": "string", "description": "Session goal"},
                                "top_k": {"type": "integer", "description": "Number of memories", "default": 8},
                                "max_chars": {"type": "integer", "description": "Max chars", "default": 3200},
                            },
                            "required": ["agent"],
                        },
                    },
                    {
                        "name": "memory_ingest",
                        "description": "Ingest high-value memory with structured fields.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "agent": {"type": "string", "description": "Agent identifier"},
                                "summary": {"type": "string", "description": "Brief summary"},
                                "decision": {"type": "string", "description": "What was decided"},
                                "evidence": {"type": "string", "description": "Supporting evidence"},
                                "impact": {"type": "string", "description": "Impact of the decision"},
                                "next_step": {"type": "string", "description": "Next action"},
                                "project": {"type": "string", "description": "Project name"},
                                "category": {"type": "string", "description": "Category", "default": "general"},
                            },
                            "required": ["agent", "summary", "decision", "evidence", "impact", "next_step"],
                        },
                    },
                    {
                        "name": "memory_stats",
                        "description": "Get QMD-Memory service statistics.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                        },
                    },
                    {
                        "name": "health_check",
                        "description": "Check if QMD-Memory service is healthy.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                        },
                    },
                ]
            }
        
        elif method == "memory_write":
            result = tools.memory_write(**params)
        
        elif method == "memory_retrieve":
            result = tools.memory_retrieve(**params)
        
        elif method == "memory_startup":
            result = tools.memory_startup(**params)
        
        elif method == "memory_ingest":
            result = tools.memory_ingest(**params)
        
        elif method == "memory_stats":
            result = tools.memory_stats()
        
        elif method == "health_check":
            result = tools.health_check()
        
        else:
            error = {"code": -32601, "message": f"Method not found: {method}"}
    
    except Exception as e:
        error = {"code": -32603, "message": str(e)}
    
    response = {"jsonrpc": "2.0", "id": request_id}
    
    if error:
        response["error"] = error
    else:
        response["result"] = result
    
    return response


def run_stdio():
    """Run MCP server with stdio transport."""
    tools = MCPTools()
    
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            
            request = json.loads(line.strip())
            response = handle_json_rpc(request, tools)
            print(json.dumps(response), flush=True)
        
        except json.JSONDecodeError:
            continue
        except Exception as e:
            error_response = {
                "jsonrpc": "2.0",
                "error": {"code": -32603, "message": str(e)},
                "id": None,
            }
            print(json.dumps(error_response), flush=True)


def run_http(port: int = 8767):
    """Run MCP server with HTTP transport."""
    from fastapi import FastAPI
    import uvicorn
    
    app = FastAPI(title="QMD-Memory MCP")
    tools = MCPTools()
    
    @app.post("/mcp")
    async def mcp_endpoint(request: dict):
        return handle_json_rpc(request, tools)
    
    @app.get("/health")
    async def health():
        return {"status": "ok"}
    
    uvicorn.run(app, host="127.0.0.1", port=port)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="QMD-Memory MCP Server")
    parser.add_argument("--http", action="store_true", help="Use HTTP transport")
    parser.add_argument("--port", type=int, default=8767, help="HTTP port")
    parser.add_argument("--daemon", action="store_true", help="Run as daemon")
    
    args = parser.parse_args()
    
    if args.http:
        if args.daemon:
            import subprocess
            import os
            pid = os.fork()
            if pid == 0:
                # Child process
                run_http(args.port)
            else:
                print(f"MCP server started on port {args.port} (PID: {pid})")
        else:
            run_http(args.port)
    else:
        run_stdio()


if __name__ == "__main__":
    main()
