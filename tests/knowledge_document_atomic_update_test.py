# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Atomic document-update regression tests.

Re-indexing a document must never expose a retrieval gap or a mix of
old and new chunks. These tests pin the versioned shadow-write +
pointer-switch protocol implemented across:

* :mod:`agentscope.rag._knowledge` (physical version ids and the
  application-layer version filter inside ``search``);
* :class:`agentscope.app._service.IndexWorker` (shadow write, atomic
  switch, deferred GC);
* the storage backends (conditional version reservation / activation).
"""
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase

from agentscope.app._service._index_worker import IndexWorker
from agentscope.message import TextBlock
from agentscope.rag._document import Chunk
from agentscope.rag._knowledge import (
    DOC_VERSION_KEY,
    LOGICAL_DOC_ID_KEY,
    KnowledgeBase,
    physical_document_id,
    split_physical_document_id,
)
from agentscope.rag._vdb._vector_store import (
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)


def _chunk(index: int, logical: str, version: int) -> Chunk:
    """Build a version-stamped chunk without touching an embedding model."""
    return Chunk(
        content=TextBlock(text=f"v{version}-chunk{index}"),
        source="doc.md",
        chunk_index=index,
        total_chunks=99,
        metadata={
            LOGICAL_DOC_ID_KEY: logical,
            DOC_VERSION_KEY: version,
        },
    )


class PhysicalIdTest(IsolatedAsyncioTestCase):
    """Pure encoding helpers used by every backend."""

    def test_physical_id_round_trip(self) -> None:
        pid = physical_document_id("abc123", 7)
        self.assertEqual(pid, "abc123#v7")
        self.assertEqual(split_physical_document_id(pid), ("abc123", 7))

    def test_legacy_id_is_detected(self) -> None:
        # Logical ids are uuid hex — never contain the separator.
        self.assertIsNone(split_physical_document_id("plainuuidhex"))

    def test_version_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            physical_document_id("doc", 0)


class _VersionedFakeStore(VectorStoreBase):
    """In-memory store keyed by physical document id.

    Search returns every stored chunk (order shuffled by the test via
    insertion order) so the application-layer version filter, not the
    store, decides visibility — mirroring how the real backends only
    understand flat equality filters.
    """

    def __init__(self) -> None:
        self.records: dict[str, list[VectorRecord]] = {}

    async def create_collection(self, name: str, dimensions: int) -> None:
        self.records.setdefault(name, [])

    async def delete_collection(self, name: str) -> None:
        self.records.pop(name, None)

    async def has_collection(self, name: str) -> bool:
        return name in self.records

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        bucket = self.records.setdefault(collection, [])
        # Upsert on (document_id, chunk_index) like the real backends.
        for record in records:
            bucket[:] = [
                r
                for r in bucket
                if not (
                    r.document_id == record.document_id
                    and r.chunk.chunk_index == record.chunk.chunk_index
                )
            ]
            bucket.append(record)

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        del metadata_filter
        self.records[collection] = [
            r
            for r in self.records.get(collection, [])
            if r.document_id != document_id
        ]

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        del query_vector, metadata_filter
        return [
            VectorSearchResult(
                score=1.0 / (1 + r.chunk.chunk_index),
                document_id=r.document_id,
                chunk=r.chunk,
            )
            for r in self.records.get(collection, [])[:top_k]
        ]

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list:
        del collection, metadata_filter
        return []


def _offline_knowledge(store: _VersionedFakeStore) -> KnowledgeBase:
    """Construct a KnowledgeBase without triggering model loading."""
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb.name = "kb"
    kb.description = ""
    kb._embedding_model = None
    kb._model_loader = None
    kb._stored_dimensions = 8
    import asyncio

    kb._model_lock = asyncio.Lock()
    kb._vector_store = store
    kb._collection = "kb_1"
    kb._metadata_filter = None
    kb._collection_ready = True
    kb._index_submission_attempted = True
    import asyncio as _aio

    kb._collection_lock = _aio.Lock()
    return kb


class VersionRoutingSearchTest(IsolatedAsyncioTestCase):
    """The search-time version filter guarantees single-version reads."""

    async def asyncSetUp(self) -> None:
        self.store = _VersionedFakeStore()
        await self.store.create_collection("kb_1", 8)
        self.kb = _offline_knowledge(self.store)
        self.logical = "docA"
        # Seed two physical versions directly into the store.
        self._seed_version(1, 3)
        self._seed_version(2, 4)

    def _seed_version(self, version: int, count: int) -> None:
        pid = physical_document_id(self.logical, version)
        self.store.records["kb_1"].extend(
            [
                VectorRecord(
                    vector=[0.0] * 8,
                    document_id=pid,
                    chunk=_chunk(i, self.logical, version),
                )
                for i in range(count)
            ],
        )

    async def test_routing_to_v1_hides_v2(self) -> None:
        results = await self.kb.search(
            queries=["q"],
            top_k=50,
            version_routing={self.logical: 1},
        )
        self.assertTrue(results)
        # Every hit is the logical id ...
        self.assertTrue(
            all(r.document_id == self.logical for r in results),
        )
        # ... and every hit carries v1 metadata only.
        self.assertTrue(
            all(
                r.chunk.metadata[DOC_VERSION_KEY] == 1
                for r in results
            ),
        )
        self.assertEqual(
            sorted(r.chunk.chunk_index for r in results),
            [0, 1, 2],
        )

    async def test_routing_to_v2_returns_new_complete_version(self) -> None:
        results = await self.kb.search(
            queries=["q"],
            top_k=50,
            version_routing={self.logical: 2},
        )
        self.assertEqual(
            sorted(r.chunk.chunk_index for r in results),
            [0, 1, 2, 3],
        )
        self.assertTrue(
            all(
                r.chunk.metadata[DOC_VERSION_KEY] == 2
                for r in results
            ),
        )

    async def test_no_query_ever_mixes_versions(self) -> None:
        for active in (1, 2):
            results = await self.kb.search(
                queries=["q"],
                top_k=50,
                version_routing={self.logical: active},
            )
            versions = {
                r.chunk.metadata[DOC_VERSION_KEY] for r in results
            }
            self.assertEqual(versions, {active})


class _VersionStorage:
    """Minimal storage implementing the version CAS contract."""

    def __init__(self) -> None:
        self.record = SimpleNamespace(
            id="docA",
            user_id="u1",
            knowledge_base_id="kb1",
            status="pending",
            data=SimpleNamespace(
                active_version=0,
                target_version=0,
                stale_versions=[],
                chunk_count=0,
                error=None,
            ),
        )

    async def get_knowledge_document(self, *args: Any) -> Any:
        return self.record

    async def begin_knowledge_document_version(
        self,
        *,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        target_version: int,
    ) -> bool:
        del user_id, knowledge_base_id, document_id
        if self.record.data.target_version < target_version:
            self.record.data.target_version = target_version
        return True

    async def activate_knowledge_document_version(
        self,
        *,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        target_version: int,
        chunk_count: int,
    ) -> bool:
        del user_id, knowledge_base_id, document_id
        if self.record.data.target_version != target_version:
            return False
        previous = self.record.data.active_version
        self.record.data.active_version = target_version
        self.record.data.target_version = target_version
        self.record.data.chunk_count = chunk_count
        if previous and previous != target_version:
            self.record.data.stale_versions.append(previous)
        self.record.status = "ready"
        return True

    async def clear_stale_knowledge_document_versions(
        self,
        *,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        stale_versions: list[int],
    ) -> None:
        del user_id, knowledge_base_id, document_id
        removed = set(stale_versions)
        self.record.data.stale_versions = [
            v
            for v in self.record.data.stale_versions
            if v not in removed
        ]


class _VersionedKnowledge:
    """Records physical version writes/deletes instead of embedding."""

    def __init__(self) -> None:
        self.written: list[tuple[str, int]] = []
        self.deleted: list[tuple[str, int]] = []

    async def insert_document_version(
        self,
        *,
        chunks: list[Chunk],
        logical_document_id: str,
        version: int,
        document_metadata: dict | None = None,
    ) -> str:
        del chunks, document_metadata
        self.written.append((logical_document_id, version))
        return physical_document_id(logical_document_id, version)

    async def delete_document_version(
        self,
        logical_document_id: str,
        version: int,
    ) -> None:
        self.deleted.append((logical_document_id, version))

    async def ensure_collection(self) -> None:
        """Immediately ready in the fake."""


class WorkerVersionSwitchTest(IsolatedAsyncioTestCase):
    """The worker's switch/GC sequence drives the storage contract."""

    async def test_reindex_publishes_next_version_and_gcs_old_one(
        self,
    ) -> None:
        storage = _VersionStorage()
        knowledge = _VersionedKnowledge()
        worker = object.__new__(IndexWorker)
        worker._storage = storage

        # Simulate an already-published v1, then a re-index to v2.
        storage.record.data.active_version = 1
        storage.record.data.target_version = 1

        record = await storage.get_knowledge_document()
        target = IndexWorker._next_version(record)
        self.assertEqual(target, 2)
        await storage.begin_knowledge_document_version(
            user_id="u1",
            knowledge_base_id="kb1",
            document_id="docA",
            target_version=target,
        )
        await knowledge.insert_document_version(
            chunks=[_chunk(0, "docA", 2)],
            logical_document_id="docA",
            version=target,
        )
        switched = await storage.activate_knowledge_document_version(
            user_id="u1",
            knowledge_base_id="kb1",
            document_id="docA",
            target_version=target,
            chunk_count=1,
        )
        self.assertTrue(switched)
        self.assertEqual(storage.record.data.active_version, 2)
        self.assertEqual(storage.record.data.stale_versions, [1])

        await worker._garbage_collect_stale_versions(
            user_id="u1",
            knowledge_base_id="kb1",
            document_id="docA",
            knowledge_handle=knowledge,
        )
        self.assertIn(("docA", 1), knowledge.deleted)
        self.assertEqual(storage.record.data.stale_versions, [])

    async def test_failed_build_keeps_old_version_pointer(self) -> None:
        storage = _VersionStorage()
        storage.record.data.active_version = 1
        storage.record.data.target_version = 1
        record = await storage.get_knowledge_document()

        target = IndexWorker._next_version(record)
        await storage.begin_knowledge_document_version(
            user_id="u1",
            knowledge_base_id="kb1",
            document_id="docA",
            target_version=target,
        )
        # Build fails before activation: the active pointer is unmoved.
        self.assertEqual(storage.record.data.active_version, 1)
        self.assertEqual(storage.record.data.target_version, 2)
        # A retry computes the SAME target (idempotent physical id).
        record2 = await storage.get_knowledge_document()
        self.assertEqual(IndexWorker._next_version(record2), 2)

    async def test_cas_rejects_unreserved_version(self) -> None:
        storage = _VersionStorage()
        storage.record.data.active_version = 1
        storage.record.data.target_version = 2
        ok = await storage.activate_knowledge_document_version(
            user_id="u1",
            knowledge_base_id="kb1",
            document_id="docA",
            target_version=99,
            chunk_count=1,
        )
        self.assertFalse(ok)
        self.assertEqual(storage.record.data.active_version, 1)
