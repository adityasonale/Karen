"""
Document index sync against the real Qdrant server (docker compose up -d qdrant),
in a throwaway collection. A word-hash embedder stands in for MiniLM.
"""
import hashlib
import math
import uuid

import pytest
from qdrant_client import QdrantClient, models

from document_services.hybrid_retriever import HybridRetriever
from document_services.indexer import DocumentIndex, visible_access
from settings import QDRANT_URL

DIM = 16


def fake_embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in text.lower().split():
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def words(text: str) -> int:
    return len(text.split())


ROUTINE = """---
access: owner
---
# Routine

## Push day
Bench press 4 x 6 at 60 kg.

## Legs day
Back squat 4 x 6 at 80 kg.
"""


@pytest.fixture
def client():
    c = QdrantClient(url=QDRANT_URL, timeout=5)
    try:
        c.get_collections()
    except Exception:
        pytest.skip("Qdrant server isn't running")
    return c


@pytest.fixture
def collection(client):
    name = f"test_docs_{uuid.uuid4().hex[:8]}"
    yield name
    if client.collection_exists(name):
        client.delete_collection(name)


def make_index(client, collection, chunk_tokens=200, model="fake"):
    return DocumentIndex(client, collection, fake_embed, words, embed_model=model,
                         embedding_dim=DIM, chunk_tokens=chunk_tokens)


def points(client, collection) -> dict[str, dict]:
    found, _ = client.scroll(collection, limit=1000, with_payload=True)
    return {p.id: p.payload for p in found}


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    (root / "fitness").mkdir(parents=True)
    (root / "fitness" / "routine.md").write_text(ROUTINE, encoding="utf-8")
    (root / ".obsidian").mkdir()
    (root / ".obsidian" / "hidden.md").write_text("# Obsidian settings", encoding="utf-8")
    return root


def test_first_sync_indexes_and_restart_embeds_nothing(client, collection, vault):
    index = make_index(client, collection)
    first = index.sync({"vault": str(vault)})
    assert first.added == ["vault/fitness/routine.md"]
    assert first.chunks_embedded == 2
    second = index.sync({"vault": str(vault)})
    assert second.unchanged == 1 and second.chunks_embedded == 0
    assert not (second.added or second.updated or second.removed)


def test_hidden_folders_are_skipped(client, collection, vault):
    make_index(client, collection).sync({"vault": str(vault)})
    assert all(".obsidian" not in p["path"] for p in points(client, collection).values())


def test_payload_carries_path_heading_category_access(client, collection, vault):
    make_index(client, collection).sync({"vault": str(vault)})
    payloads = sorted(points(client, collection).values(), key=lambda p: p["heading_path"])
    assert [p["heading_path"] for p in payloads] == ["Routine > Legs day", "Routine > Push day"]
    assert all(p["category"] == "fitness" and p["access"] == "owner" and p["source"] == "vault"
               for p in payloads)


def test_edit_keeps_unchanged_ids_and_drops_removed_sections(client, collection, vault):
    index = make_index(client, collection)
    index.sync({"vault": str(vault)})
    before = points(client, collection)
    push_id = next(i for i, p in before.items() if p["heading_path"].endswith("Push day"))

    note = vault / "fitness" / "routine.md"
    note.write_text(ROUTINE.replace("## Legs day\nBack squat 4 x 6 at 80 kg.\n", "## Pull day\nDeadlift 3 x 5.\n")
                    .replace("60 kg", "62.5 kg"), encoding="utf-8")
    report = index.sync({"vault": str(vault)})
    after = points(client, collection)

    assert report.updated == ["vault/fitness/routine.md"]
    assert push_id in after and "62.5 kg" in after[push_id]["text"]   # same section → same id, new text
    assert sorted(p["heading_path"] for p in after.values()) == ["Routine > Pull day", "Routine > Push day"]


def test_rename_and_delete(client, collection, vault):
    index = make_index(client, collection)
    index.sync({"vault": str(vault)})
    note = vault / "fitness" / "routine.md"
    note.rename(vault / "fitness" / "plan.md")
    report = index.sync({"vault": str(vault)})
    assert report.added == ["vault/fitness/plan.md"] and report.removed == ["vault/fitness/routine.md"]
    assert {p["path"] for p in points(client, collection).values()} == {"fitness/plan.md"}

    (vault / "fitness" / "plan.md").unlink()
    report = index.sync({"vault": str(vault)})
    assert report.removed == ["vault/fitness/plan.md"]
    assert points(client, collection) == {}


def test_rebuild_gives_the_same_ids(client, collection, vault):
    index = make_index(client, collection)
    index.sync({"vault": str(vault)})
    before = set(points(client, collection))
    index.rebuild({"vault": str(vault)})
    assert set(points(client, collection)) == before


def test_changed_settings_rebuild_the_collection(client, collection, vault):
    make_index(client, collection).sync({"vault": str(vault)})
    report = make_index(client, collection, model="other-model").sync({"vault": str(vault)})
    assert report.added == ["vault/fitness/routine.md"]   # rebuilt from empty, not "unchanged"
    assert client.get_collection(collection).config.metadata["embed_model"] == "other-model"


def test_bad_access_value_falls_back_to_owner(client, collection, vault):
    (vault / "fitness" / "routine.md").write_text(ROUTINE.replace("access: owner", "access: everyone"),
                                                  encoding="utf-8")
    make_index(client, collection).sync({"vault": str(vault)})
    assert {p["access"] for p in points(client, collection).values()} == {"owner"}


def test_unreadable_file_is_reported_not_fatal(client, collection, vault):
    (vault / "fitness" / "broken.pdf").write_bytes(b"not a pdf")
    report = make_index(client, collection).sync({"vault": str(vault)})
    assert report.failed == ["vault/fitness/broken.pdf"]
    assert report.added == ["vault/fitness/routine.md"]


def test_two_sources_with_the_same_path_dont_collide(client, collection, vault, tmp_path):
    docs = tmp_path / "documents" / "fitness"
    docs.mkdir(parents=True)
    (docs / "routine.md").write_text(ROUTINE, encoding="utf-8")
    make_index(client, collection).sync({"vault": str(vault), "documents": str(tmp_path / "documents")})
    assert {p["source"] for p in points(client, collection).values()} == {"vault", "documents"}
    assert len(points(client, collection)) == 4


def test_hybrid_search_finds_the_section(client, collection, vault):
    make_index(client, collection).sync({"vault": str(vault)})
    retriever = HybridRetriever(client, fake_embed, collection, k=1, retrieval_k=5)
    docs = retriever.search("squat", visible_access("owner"))
    assert docs[0].metadata["source"] == "fitness/routine.md"
    assert docs[0].metadata["heading_path"] == "Routine > Legs day"


def test_search_only_returns_what_the_speaker_may_see(client, collection, tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    for level in ("owner", "family", "public"):
        (root / f"{level}.md").write_text(f"---\naccess: {level}\n---\n# Gym\nSquat day notes.\n",
                                          encoding="utf-8")
    (root / "unset.md").write_text("# Gym\nSquat day notes.\n", encoding="utf-8")   # no access → owner
    make_index(client, collection).sync({"vault": str(root)})
    retriever = HybridRetriever(client, fake_embed, collection, k=10, retrieval_k=10)

    def seen(relationship):
        return {d.metadata["source"] for d in retriever.search("squat", visible_access(relationship))}

    assert seen("owner") == {"owner.md", "family.md", "public.md", "unset.md"}
    assert seen("family") == {"family.md", "public.md"}
    assert seen("guest") == {"public.md"}
    assert seen(None) == {"public.md"}
    assert seen("stranger") == {"public.md"}


def test_a_note_karen_changes_is_searchable_right_away(client, collection, vault):
    from document_services.vault import Vault
    index = make_index(client, collection)
    roots = {"vault": str(vault)}
    index.sync(roots)
    notes = Vault(str(vault), on_change=lambda: index.sync(roots))   # as core/container.py wires it
    notes.append("fitness/routine.md", "Hip thrust 3 x 10 at 90 kg.", section="Legs day")
    retriever = HybridRetriever(client, fake_embed, collection, k=1, retrieval_k=5)
    top = retriever.search("hip thrust", visible_access("owner"))[0]
    assert top.metadata["heading_path"] == "Routine > Legs day" and "Hip thrust" in top.page_content
