"""Stage 15 step 1: unchanged chunks are not embedded again (re-ingest and new versions)."""

from tests.test_ingestion import FakeEmbedder
from tests.test_ingestion_e2e import build

SECTIONS = [f"## Section {i}\n\nStation {i} has {i + 2} pumps and opens at 0{i % 10}:00.\n" for i in range(12)]
DOC = ("# Stations\n\n" + "\n".join(SECTIONS)).encode()


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__(dim=64)
        self.texts = 0

    def embed(self, texts):
        self.texts += len(texts)
        return super().embed(texts)


def job_metrics(svc, doc_id):
    return svc.repos.jobs.for_document(doc_id)[-1]["metrics"]["embedding"]


def test_reingest_reuses_every_vector(tmp_path):
    emb = CountingEmbedder()
    svc = build(tmp_path, embedder=emb, chunk_size=120)
    kb = svc.create_kb("k", "")["id"]
    doc = svc.upload("s.md", DOC, kb)[0]
    svc.run_pending()
    first = job_metrics(svc, doc["id"])
    assert first["reused"] == 0 and first["embedded"] == first["chunks"] > 3
    before = emb.texts

    svc.reingest(doc["id"], force=True)
    svc.run_pending()
    again = job_metrics(svc, doc["id"])
    assert again == {**again, "chunks": first["chunks"], "embedded": 0, "reused": first["chunks"]}
    assert emb.texts == before  # the model was not called
    assert svc.vectors.count(kb) == first["chunks"]
    hits = svc.vectors.query(kb, emb, "Station 7 pumps", 3)
    assert any("Station 7 has 9 pumps" in h["text"] for h in hits)


def test_new_version_embeds_only_changed_chunks(tmp_path):
    emb = CountingEmbedder()
    svc = build(tmp_path, embedder=emb, chunk_size=120)
    kb = svc.create_kb("k", "")["id"]
    v1 = svc.upload("s.md", DOC, kb)[0]
    svc.run_pending()
    total = job_metrics(svc, v1["id"])["chunks"]

    changed = DOC.replace(b"Station 5 has 7 pumps", b"Station 5 has 8 pumps")
    v2 = svc.upload("s.md", changed, kb, replaces=v1["id"])[0]
    svc.run_pending()
    m = job_metrics(svc, v2["id"])
    assert m["chunks"] == total and 1 <= m["embedded"] < total and m["reused"] == total - m["embedded"]
    assert svc.repos.documents.get(v1["id"]) is None and svc.vectors.count(kb) == total
    hits = svc.vectors.query(kb, emb, "Station 5 pumps", 3)
    assert any("Station 5 has 8 pumps" in h["text"] for h in hits)
    assert not any("Station 5 has 7 pumps" in h["text"] for h in hits)


def test_reuse_failure_falls_back_to_embedding(tmp_path, monkeypatch):
    emb = CountingEmbedder()
    svc = build(tmp_path, embedder=emb, chunk_size=120)
    kb = svc.create_kb("k", "")["id"]
    doc = svc.upload("s.md", DOC, kb)[0]
    svc.run_pending()

    def broken(*args, **kwargs):
        raise RuntimeError("store hiccup")

    monkeypatch.setattr(svc.vectors, "vectors_by_text", broken)
    svc.reingest(doc["id"], force=True)
    svc.run_pending()
    m = job_metrics(svc, doc["id"])
    assert svc.repos.documents.get(doc["id"])["status"] == "completed"
    assert m["reused"] == 0 and m["embedded"] == m["chunks"]
