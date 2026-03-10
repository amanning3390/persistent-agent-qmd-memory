# Persistent Agent QMD Memory Layer

Always-on shared memory layer for AI agents using QMD hybrid search (BM25 + vector + LLM reranking).

## Features

- **Hybrid Search**: Combines BM25, vector embeddings, and LLM reranking for superior recall
- **Idempotent Writes**: Content hashing prevents duplicate memories
- **Self-Improving**: Tracks interactions and optimizes retrieval over time
- **Token Budgeting**: Automatic context compression to fit your model's context window
- **MCP Support**: Compatible with the Model Context Protocol
- **REST API**: Simple HTTP interface for integration

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/persistent-agent-qmd-memory.git
cd persistent-agent-qmd-memory

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

Or install from PyPI (when published):
```bash
pip install persistent-agent-qmd-memory
```

## Requirements

- Python 3.11+
- [QMD](https://github.comyourusername/qmd) running on `localhost:8181` (optional, for hybrid search)

## Quick Start

### Start the Memory Daemon

```bash
# Default: runs on localhost:8766
memoryd

# Custom port
memoryd --port 9000

# Run as daemon
memoryd --daemon
```

### Using the REST API

```bash
# Write a memory
curl -X POST http://localhost:8766/memory/write \
  -H "Content-Type: application/json" \
  -d '{
    "content": "User prefers responses in bullet points",
    "agent": "hermes",
    "project": "my-project",
    "category": "preference"
  }'

# Retrieve memories
curl -X POST http://localhost:8766/memory/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does the user prefer?",
    "agent": "hermes",
    "top_k": 5
  }'

# Session startup briefing
curl -X POST http://localhost:8766/startup \
  -H "Content-Type: application/json" \
  -d '{
    "agent": "hermes",
    "cwd": "/path/to/project",
    "goal": "Implement login feature"
  }'
```

### Python Client

```python
import requests

BASE_URL = "http://localhost:8766"

# Write memory
requests.post(f"{BASE_URL}/memory/write", json={
    "content": "Remember to use type hints",
    "agent": "hermes",
    "category": "code-style"
})

# Retrieve memories
result = requests.post(f"{BASE_URL}/memory/retrieve", json={
    "query": "coding conventions",
    "agent": "hermes",
    "top_k": 5
}).json()
print(result["memories"])
```

## Configuration

Edit `config.yaml`:

```yaml
service:
  host: 127.0.0.1
  port: 8766

qmd:
  http_host: localhost
  http_port: 8181

memory:
  budget_chars: 8000      # Max characters for context
  default_top_k: 8
  idempotent_writes: true

collections:
  priority:
    - insights_cache
    - skills_library
    - project_context
    - agent_sessions
```

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/memory/write` | POST | Store a memory |
| `/memory/retrieve` | POST | Search memories |
| `/startup` | POST | Get session briefing |
| `/health` | GET | Health check |
| `/collections/list` | GET | List collections |

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Your AI Agent                      │
└─────────────────────┬───────────────────────────────┘
                      │ HTTP
                      ▼
┌─────────────────────────────────────────────────────┐
│              Memory Daemon (port 8766)              │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────┐  │
│  │   FastAPI   │  │  Idempotent  │  │   Token   │  │
│  │   Server    │──│   Writer     │  │ Optimizer │  │
│  └─────────────┘  └──────────────┘  └───────────┘  │
│         │                                       │   │
│         └───────────┬───────────────────────────┘   │
│                     ▼                                │
│  ┌─────────────────────────────────────────────┐   │
│  │         QMD (port 8181)                      │   │
│  │  BM25 + Vector + LLM Reranking              │   │
│  └─────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

## License

MIT License - see [LICENSE](LICENSE) file.
