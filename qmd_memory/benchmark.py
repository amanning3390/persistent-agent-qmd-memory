#!/usr/bin/env python3
"""
QMD-Memory Benchmarking Suite

Measures:
1. Token savings vs. full context
2. Retrieval quality (recall, relevance)
3. Idempotency verification
4. Self-improving effectiveness
5. Latency benchmarks
"""

import json
import random
import sqlite3
import string
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml

CONFIG_PATH = Path(__file__).parent / "config.yaml"
MEMORY_URL = "http://127.0.0.1:8766"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


@dataclass
class BenchmarkResult:
    name: str
    value: float
    unit: str
    details: dict = None


class BenchmarkSuite:
    def __init__(self):
        self.results: list[BenchmarkResult] = []
    
    def add(self, name: str, value: float, unit: str, details: dict = None):
        self.results.append(BenchmarkResult(name, value, unit, details))
    
    def print_summary(self):
        print("\n" + "=" * 60)
        print("QMD-MEMORY BENCHMARK RESULTS")
        print("=" * 60)
        for r in self.results:
            print(f"{r.name}: {r.value:.2f} {r.unit}")
        print("=" * 60)


def check_service() -> bool:
    """Check if service is running."""
    try:
        r = requests.get(f"{MEMORY_URL}/health", timeout=5)
        return r.status_code == 200
    except:
        return False


def benchmark_idempotency(bench: BenchmarkSuite):
    """Benchmark idempotent write behavior."""
    print("\n[1/5] Testing Idempotency...")
    
    test_content = f"Test memory {''.join(random.choices(string.ascii_lowercase, k=50))}"
    
    # First write
    start = time.time()
    r1 = requests.post(
        f"{MEMORY_URL}/memory/write",
        json={"content": test_content, "agent": "benchmark", "category": "test"}
    )
    first_write_time = (time.time() - start) * 1000
    
    # Duplicate write
    start = time.time()
    r2 = requests.post(
        f"{MEMORY_URL}/memory/write",
        json={"content": test_content, "agent": "benchmark", "category": "test"}
    )
    duplicate_write_time = (time.time() - start) * 1000
    
    status1 = r1.json().get("status")
    status2 = r2.json().get("status")
    
    is_idempotent = status1 == "written" and status2 == "skipped"
    time_savings = ((first_write_time - duplicate_write_time) / first_write_time) * 100
    
    bench.add("Idempotency Working", 1.0 if is_idempotent else 0.0, "bool")
    bench.add("Duplicate Write Speedup", time_savings, "%", {
        "first_write_ms": first_write_time,
        "duplicate_write_ms": duplicate_write_time
    })


def benchmark_token_optimization(bench: BenchmarkSuite):
    """Benchmark token optimization."""
    print("[2/5] Testing Token Optimization...")
    
    # Get stats
    r = requests.get(f"{MEMORY_URL}/memory/stats")
    stats = r.json()
    
    idempotent = stats.get("idempotent", {})
    total_memories = idempotent.get("total_unique_memories", 0)
    in_memory = idempotent.get("in_memory_hashes", 0)
    
    # Test retrieval with different max_chars
    test_queries = [
        "authentication token",
        "database optimization",
        "api design",
        "testing strategy",
    ]
    
    char_counts = []
    for query in test_queries:
        for max_chars in [1000, 2000, 4000, 8000]:
            r = requests.post(
                f"{MEMORY_URL}/memory/retrieve",
                json={"query": query, "top_k": 10, "max_chars": max_chars}
            )
            result = r.json()
            char_counts.append(result.get("total_chars", 0))
    
    avg_chars = sum(char_counts) / len(char_counts) if char_counts else 0
    compression_ratio = avg_chars / 8000 if avg_chars > 0 else 1.0
    
    bench.add("Unique Memories Tracked", total_memories, "count")
    bench.add("In-Memory Hash Cache", in_memory, "count")
    bench.add("Avg Retrieved Chars", avg_chars, "chars")
    bench.add("Compression Ratio", compression_ratio * 100, "%")


def benchmark_retrieval_quality(bench: BenchmarkSuite):
    """Benchmark retrieval quality."""
    print("[3/5] Testing Retrieval Quality...")
    
    # Insert known memories with predictable content
    test_memories = [
        ("Python async await tutorial", "bugfix", 0.9),
        ("React useState hooks guide", "workflow", 0.7),
        ("PostgreSQL query optimization", "optimization", 0.85),
        ("Docker container best practices", "research", 0.6),
        ("JWT token refresh mechanism", "decision", 0.95),
    ]
    
    inserted = []
    for content, category, importance in test_memories:
        r = requests.post(
            f"{MEMORY_URL}/memory/write",
            json={"content": content, "agent": "benchmark", "category": category, "importance": importance}
        )
        result = r.json()
        if result.get("status") == "written":
            inserted.append(content)
    
    # Test retrieval
    test_cases = [
        ("async await", ["Python async"]),
        ("hooks", ["React useState"]),
        ("postgres query", ["PostgreSQL"]),
        ("docker container", ["Docker"]),
        ("token refresh", ["JWT"]),
    ]
    
    relevant_found = 0
    total_tests = len(test_cases)
    
    for query, expected_keywords in test_cases:
        r = requests.post(
            f"{MEMORY_URL}/memory/retrieve",
            json={"query": query, "top_k": 5}
        )
        result = r.json()
        memories = result.get("memories", [])
        
        found = False
        for mem in memories:
            content = mem.get("content", "").lower()
            if any(kw.lower() in content for kw in expected_keywords):
                found = True
                break
        
        if found:
            relevant_found += 1
    
    recall = (relevant_found / total_tests) * 100 if total_tests > 0 else 0
    
    bench.add("Inserted Test Memories", len(inserted), "count")
    bench.add("Retrieval Recall", recall, "%", {"relevant": relevant_found, "total": total_tests})


def benchmark_latency(bench: BenchmarkSuite):
    """Benchmark API latency."""
    print("[4/5] Testing Latency...")
    
    # Health check latency
    times = []
    for _ in range(20):
        start = time.time()
        requests.get(f"{MEMORY_URL}/health")
        times.append((time.time() - start) * 1000)
    
    avg_health = sum(times) / len(times)
    
    # Write latency
    times = []
    for i in range(10):
        content = f"Latency test {i} {random.random()}"
        start = time.time()
        requests.post(
            f"{MEMORY_URL}/memory/write",
            json={"content": content, "agent": "benchmark", "category": "test"}
        )
        times.append((time.time() - start) * 1000)
    
    avg_write = sum(times) / len(times)
    
    # Retrieve latency
    times = []
    for _ in range(10):
        start = time.time()
        requests.post(
            f"{MEMORY_URL}/memory/retrieve",
            json={"query": "test query", "top_k": 5}
        )
        times.append((time.time() - start) * 1000)
    
    avg_retrieve = sum(times) / len(times)
    
    bench.add("Health Check Latency", avg_health, "ms")
    bench.add("Write Latency", avg_write, "ms")
    bench.add("Retrieve Latency", avg_retrieve, "ms")


def benchmark_self_improving(bench: BenchmarkSuite):
    """Benchmark self-improving features."""
    print("[5/5] Testing Self-Improving Engine...")
    
    # Check interaction tracking
    r = requests.get(f"{MEMORY_URL}/memory/stats")
    stats = r.json()
    
    interactions = stats.get("interactions", {})
    total_interactions = interactions.get("total", 0)
    
    # Check insights cache
    insights = stats.get("insights", {})
    total_insights = insights.get("total_insights", 0)
    avg_usefulness = insights.get("avg_usefulness", 0)
    total_uses = insights.get("total_uses", 0)
    
    # Calculate useful percentage
    useful_pct = (avg_usefulness * 100) if total_insights > 0 else 0
    
    bench.add("Interactions Tracked", total_interactions, "count")
    bench.add("Cached Insights", total_insights, "count")
    bench.add("Insight Usefulness", useful_pct, "%")
    bench.add("Cache Hits", total_uses, "count")


def run_benchmarks():
    """Run all benchmarks."""
    print("=" * 60)
    print("QMD-MEMORY BENCHMARK SUITE")
    print("=" * 60)
    
    # Check service
    if not check_service():
        print("ERROR: QMD-Memory service not running on port 8766")
        print("Start with: ~/.agents/qmd-memory/run.sh")
        return
    
    print("Service is running. Starting benchmarks...")
    
    bench = BenchmarkSuite()
    
    benchmark_idempotency(bench)
    benchmark_token_optimization(bench)
    benchmark_retrieval_quality(bench)
    benchmark_latency(bench)
    benchmark_self_improving(bench)
    
    bench.print_summary()
    
    # Save results
    results_file = Path(__file__).parent / "data" / "benchmark_results.json"
    results_file.parent.mkdir(exist_ok=True)
    
    results_data = {
        "timestamp": int(time.time()),
        "results": [
            {
                "name": r.name,
                "value": r.value,
                "unit": r.unit,
                "details": r.details
            }
            for r in bench.results
        ]
    }
    
    results_file.write_text(json.dumps(results_data, indent=2))
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    run_benchmarks()
