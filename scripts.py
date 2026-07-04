"""
Test functions for inspecting Karen's internals.

Run from the project root (Karen must not be running — the file-based
Qdrant store allows only one process at a time):

    python scripts.py episodic      # print episodic memory
    python scripts.py semantic      # print semantic memory
    python scripts.py memory        # print both
"""

import sys

from qdrant_client import QdrantClient

QDRANT_PATH = "data/qdrant_db"


def _get_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_PATH)


def _scroll_all(client: QdrantClient, collection_name: str):
    """Yield every point in a collection."""
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=50,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        yield from points
        if offset is None:
            break


def print_episodic_memory(client: QdrantClient = None):
    """Print every conversation exchange stored in episodic memory."""
    client = client or _get_client()

    count = client.count(collection_name="episodic").count
    print("=" * 60)
    print(f"EPISODIC memory — {count} entries")
    print("=" * 60)

    for i, point in enumerate(_scroll_all(client, "episodic"), start=1):
        timestamp = point.payload.get("timestamp", "?")
        text = point.payload.get("text", str(point.payload))
        print(f"\n[{i}] ({timestamp})")
        for line in text.splitlines():
            print(f"    {line}")
    print()


def print_semantic_memory(client: QdrantClient = None):
    """Print every extracted fact stored in semantic memory."""
    client = client or _get_client()

    count = client.count(collection_name="semantic").count
    print("=" * 60)
    print(f"SEMANTIC memory — {count} entries")
    print("=" * 60)

    for i, point in enumerate(_scroll_all(client, "semantic"), start=1):
        timestamp = point.payload.get("timestamp", "?")
        fact = point.payload.get("fact", str(point.payload))
        print(f"\n[{i}] ({timestamp})")
        print(f"    {fact}")
    print()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "memory"
    client = _get_client()

    if target in ("episodic", "memory"):
        print_episodic_memory(client)
    if target in ("semantic", "memory"):
        print_semantic_memory(client)
