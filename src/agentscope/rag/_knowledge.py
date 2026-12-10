# -*- coding: utf-8 -*-
"""Runtime handle for a single knowledge base.

A :class:`KnowledgeBase` instance is the **single algorithmic source of
truth** for talking to one knowledge base: it pairs an embedding model
with a vector-store collection (optionally scoped by a payload
``metadata_filter``) and exposes the four operations a caller ever
needs — :meth:`search`, :meth:`insert_document`,
:meth:`delete_document`, :meth:`list_documents`.

The handle is *narrow on purpose* — it carries the resolved runtime
state (embedding model + vector store + scope) and delegates every
operation to the bound :class:`VectorStoreBase`.  Document parsing,
chunking, credential resolution, dimension policy validation, and
persistence of knowledge-base records all belong one layer up
(service-side :class:`KnowledgeBaseManagerBase` for hosted
deployments; the caller directly otherwise).

The backing collection is created on first use. The first document write
can start a vector index build. Search checks that the index is usable.

``metadata_filter`` is the defense-in-depth scoping mechanism for
co-locating multiple logical knowledge bases inside the same physical
collection — typically multi-tenant deployments where every record
carries a ``{"tenant_id": "..."}`` payload.  It is set once at
construction time and **always** applied: search/list/delete never escape
it, and insert forces it onto every chunk's metadata so a malicious or
buggy parser cannot rebind a record into another scope.
"""

import asyncio
from collections.abc import Awaitable, Callable

from ._document import Chunk
from ._vdb import VectorRecord, VectorSearchResult, VectorStoreBase
from .._logging import logger
from .._utils._common import _generate_id
from ..embedding import EmbeddingModelBase
from ..message import DataBlock, TextBlock
from ._vdb import DocumentSummary

_ModelLoader = Callable[[], Awaitable[EmbeddingModelBase]]

# Internal chunk-metadata keys carrying the *logical* document identity
# and its version. The underscore prefix keeps them out of the user-facing
# metadata namespace (parser-supplied keys have no prefix). The application
# layer filters retrieval on these keys so that, while a document is being
# re-indexed, each logical document exposes exactly one complete version.
LOGICAL_DOC_ID_KEY = "_logical_doc_id"
DOC_VERSION_KEY = "_doc_version"

# Separator between the logical document id and its physical version.
# ``uuid4().hex`` (the logical id space) never contains ``#``, so the
# physical id can always be split back unambiguously.
PHYSICAL_DOC_SEPARATOR = "#v"

# Retrieval widens the vector recall by this factor before the application
# layer applies version filtering, so a stale-version chunk occupying a
# top-k slot cannot crowd out a visible one. A single document holds at
# most 200 chunks on the target deployment, keeping the widened candidate
# set small and the query budget within the 500 ms requirement.
VERSION_CANDIDATE_FACTOR = 4


def physical_document_id(logical_document_id: str, version: int) -> str:
    """Return the physical vector-store id for one document version.

    Every published version of a logical document lives under its own
    physical id, which is what lets the old and the new version coexist
    during an atomic update instead of overwriting each other.

    Args:
        logical_document_id (`str`):
            The stable document id used by the API and storage.
        version (`int`):
            The positive, monotonically increasing version number.

    Returns:
        `str`:
        ``"<logical_document_id>#v<version>"``.
    """
    if version <= 0:
        raise ValueError("Document version must be a positive integer.")
    return f"{logical_document_id}{PHYSICAL_DOC_SEPARATOR}{version}"


def split_physical_document_id(
    physical_document_id: str,
) -> tuple[str, int] | None:
    """Inverse of :func:`physical_document_id`.

    Args:
        physical_document_id (`str`):
            A physical id possibly produced by
            :func:`physical_document_id`.

    Returns:
        `tuple[str, int] | None`:
            The ``(logical_id, version)`` pair, or ``None`` when the id
            is a legacy unversioned one.
    """
    logical_id, separator, suffix = physical_document_id.rpartition(
        PHYSICAL_DOC_SEPARATOR,
    )
    if not separator or not logical_id or not suffix.isdigit():
        return None
    return logical_id, int(suffix)


class KnowledgeBase:
    """Runtime handle for one knowledge base.

    Binds an embedding model and a vector-store collection together so
    callers can retrieve / insert / delete / list documents without
    repeating the wiring.  Cheap to construct (no I/O); the collection
    itself is created lazily on the first operation, so a fresh
    deployment "just works" without an explicit setup step.

    .. code-block:: python

        kb = KnowledgeBase(
            name="company-handbook",
            description="Internal HR and onboarding documents.",
            embedding_model=embedding_model,
            vector_store=vector_store,
            collection="handbook",
        )
        await kb.insert_document(chunks)
        results = await kb.search(["What is the PTO policy?"])
    """

    name: str
    """Agent-oriented knowledge base name — used by tool descriptions
    and frontend rendering."""

    description: str
    """Agent-oriented knowledge base description — what this knowledge
    base contains and when to retrieve from it."""

    def __init__(
        self,
        name: str,
        description: str,
        embedding_model: EmbeddingModelBase | None,
        vector_store: VectorStoreBase,
        collection: str,
        metadata_filter: dict | None = None,
        *,
        model_loader: _ModelLoader | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Initialize the runtime handle.

        Args:
            name (`str`):
                Agent-oriented knowledge base name.  Surfaced to the
                LLM (via tool descriptions) and to the front-end.
            description (`str`):
                Agent-oriented description.  Should answer "what is in
                this knowledge base and when should I search it?" — the
                LLM uses it to decide whether to call the search tool
                in agentic mode.
            embedding_model (`EmbeddingModelBase | None`):
                The embedding model used to embed both queries and
                inserted chunks.  Must be the same model used at
                indexing time and at retrieval time, otherwise vectors
                will not be comparable. Pass ``None`` with a loader.
            model_loader (`Callable`, optional):
                Async factory used on the first search or insertion. Its
                model must match the stored vector dimensions.
            dimensions (`int`, optional):
                Stored vector size, required with a model loader.
            vector_store (`VectorStoreBase`):
                The shared vector-store connection.  The store must
                already be entered (its own ``__aenter__`` already
                called) before any operation on this handle runs.
            collection (`str`):
                The physical collection backing this knowledge base.
                Created lazily on the first operation; see
                :meth:`ensure_collection`.
            metadata_filter (`dict | None`, optional):
                Defense-in-depth payload filter.  When set:

                - :meth:`search` and :meth:`list_documents` restrict
                  results to records whose payload matches every
                  ``key == value`` pair;
                - :meth:`insert_document` forces these keys onto every
                  inserted chunk's metadata, overriding caller-supplied
                  values, so records cannot leak into another scope.
                - :meth:`delete_document` removes only records matching
                  both the document id and every filter pair.

                ``None`` disables filtering — the default for
                deployments where every knowledge base owns its
                collection outright.
        """
        if (embedding_model is None) == (model_loader is None):
            raise ValueError("Provide one embedding model or model loader.")
        if model_loader is not None and dimensions is None:
            raise ValueError("A model loader requires stored dimensions.")
        self._stored_dimensions = (
            dimensions if model_loader is not None else None
        )
        self.name = name
        self.description = description
        self._embedding_model = embedding_model
        self._model_loader = model_loader
        self._model_lock = asyncio.Lock()
        self._vector_store = vector_store
        self._collection = collection
        self._metadata_filter = metadata_filter
        self._collection_ready = False
        self._index_submission_attempted = False
        self._collection_lock = asyncio.Lock()

    def __setstate__(
        self,
        state: dict | tuple[dict, dict],
    ) -> None:
        """Restore handles saved with or without lazy model loading."""
        # Pickle supplies a second mapping for subclasses with slots.
        attrs, slots = state if isinstance(state, tuple) else (state, {})
        self.__dict__.update(attrs)
        self.__dict__.setdefault("_index_submission_attempted", False)
        if "_model_loader" not in attrs:
            self._model_loader = None
            self._stored_dimensions = None
            self._model_lock = asyncio.Lock()
        for name, value in slots.items():
            setattr(self, name, value)

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def embedding_model(self) -> EmbeddingModelBase:
        """The supplied or previously loaded model.

        Raises:
            RuntimeError: If the lazy model has yet to be loaded.
        """
        if self._embedding_model is None:
            raise RuntimeError("Call await knowledge.get_embedding_model().")
        return self._embedding_model

    async def get_embedding_model(self) -> EmbeddingModelBase:
        """Load the model once per handle. Failed loads can be retried."""
        if self._model_loader is not None:
            async with self._model_lock:
                if self._model_loader is not None:
                    model = await self._model_loader()
                    if model.dimensions != self._stored_dimensions:
                        raise ValueError(
                            "Embedding model dimension mismatch: "
                            f"expected {self._stored_dimensions}, "
                            f"got {model.dimensions}.",
                        )
                    self._embedding_model = model
                    self._model_loader = None
        return self.embedding_model

    @property
    def vector_store(self) -> VectorStoreBase:
        """The bound vector store."""
        return self._vector_store

    @property
    def collection(self) -> str:
        """The physical collection backing this knowledge base."""
        return self._collection

    @property
    def metadata_filter(self) -> dict | None:
        """The defense-in-depth payload filter, or ``None``."""
        return self._metadata_filter

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _get_model_dimensions(self) -> int:
        """Read the model dimensions when the store needs them."""
        return self.embedding_model.dimensions

    @property
    def _dimensions(self) -> int | Callable[[], int]:
        """Use the configured size or defer reading it from the model."""
        if self._stored_dimensions is not None:
            return self._stored_dimensions
        return self._get_model_dimensions

    async def ensure_collection(self) -> None:
        """Prepare the collection and vector index for search."""
        await self._ensure_document_collection()
        await self._vector_store.ensure_search_index(
            self._collection,
            dimensions=self._dimensions,
        )

    async def _ensure_document_collection(self) -> None:
        """Prepare the backing collection for document reads and writes."""
        if self._collection_ready:
            return
        async with self._collection_lock:
            # Another caller may have initialized while we waited for I/O.
            if self._collection_ready:
                return
            await self._vector_store.ensure_document_collection(
                self._collection,
                dimensions=self._dimensions,
            )
            self._collection_ready = True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        queries: list[str | TextBlock | DataBlock],
        top_k: int = 5,
        score_threshold: float | None = None,
        version_routing: dict[str, int] | None = None,
    ) -> list[VectorSearchResult]:
        """Search the knowledge base with one or more queries.

        All queries are embedded in a single batch, then searched
        concurrently against the bound collection (with
        :attr:`metadata_filter` applied).  Hits are deduplicated by
        ``(document_id, chunk_index)`` keeping the best score,
        optionally filtered by ``score_threshold``, sorted by
        descending score, and truncated to ``top_k``.

        When ``version_routing`` maps a logical document id to its
        active version, retrieval is restricted to that exact version:
        chunks belonging to any other (stale or in-flight) version of
        the same logical document are filtered out in the application
        layer. This is the read half of the atomic document-update
        protocol — the vector store keeps several physical versions
        side by side and the routing table decides which one each
        query observes, so a re-index never exposes a mixed or empty
        document. The recall candidate set is widened by
        :data:`VERSION_CANDIDATE_FACTOR` before filtering so hidden
        versions cannot displace visible hits.

        Args:
            queries (`list[str | TextBlock | DataBlock]`):
                Query inputs.  Text may be either bare ``str`` or
                :class:`TextBlock`; :class:`DataBlock` items are
                **silently dropped** when the bound embedding model
                does not declare ``supports_multimodal`` — text-only
                models would otherwise reject them.  Callers can
                therefore pass a mixed list without per-KB filtering.
            top_k (`int`, defaults to ``5``):
                Maximum number of results returned across all queries
                (after dedup).  Must be at least ``1``.
            score_threshold (`float | None`, optional):
                Minimum :attr:`VectorSearchResult.score` for a hit to
                be retained.  The scale depends on the store's metric —
                a distance metric reports negated distances, so the
                threshold is negative there.  ``None`` disables
                filtering.
            version_routing (`dict[str, int] | None`, optional):
                Mapping of logical document id to the only version
                visible to this call. ``None`` applies no version
                filtering (standalone / legacy usage).

        Returns:
            `list[VectorSearchResult]`:
                At most ``top_k`` deduplicated hits ordered by
                descending similarity score.  Empty when there are no
                queries the bound embedding model can consume.

        Raises:
            `ValueError`:
                If ``top_k`` is not positive.
        """
        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if not queries:
            return []

        model = await self.get_embedding_model()
        if not model.supports_multimodal:
            queries = [q for q in queries if not isinstance(q, DataBlock)]
            if not queries:
                return []

        response = await model(queries)
        await self.ensure_collection()

        # Widen recall when version filtering will drop a fraction of
        # the hits. Bounded by the per-document 200-chunk scale, this
        # stays a constant-cost operation well inside the query budget.
        effective_top_k = (
            top_k * VERSION_CANDIDATE_FACTOR if version_routing else top_k
        )

        async def search_vector(
            vector: list[float],
        ) -> list[VectorSearchResult]:
            return await self._vector_store.search(
                collection=self._collection,
                query_vector=vector,
                top_k=effective_top_k,
                metadata_filter=self._metadata_filter,
            )

        with self._vector_store.prepared_search_batch(self._collection):
            tasks = [
                asyncio.create_task(search_vector(vector))
                for vector in response.embeddings
            ]
        try:
            for completed in asyncio.as_completed(tasks):
                await completed
        except BaseException as search_error:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            cleanup = asyncio.gather(*tasks, return_exceptions=True)
            cancellation = None
            # A caller may cancel again while a store is releasing resources.
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    cancellation = exc
            if cancellation is not None:
                raise cancellation from search_error
            raise

        best: dict[tuple[str, int], VectorSearchResult] = {}
        for task in tasks:
            for result in task.result():
                if (
                    score_threshold is not None
                    and result.score < score_threshold
                ):
                    continue
                logical_id, version = self._resolve_version_identity(
                    result,
                )
                if version_routing is not None:
                    # Keep only the active version of each logical
                    # document. Versions absent from the routing table
                    # (legacy unversioned chunks) are dropped when the
                    # caller opted into version control.
                    if version_routing.get(logical_id) != version:
                        continue
                    # Surface the stable logical id to callers even
                    # though the store holds a per-version physical id.
                    if result.document_id != logical_id:
                        result = result.model_copy(
                            update={"document_id": logical_id},
                        )
                # ``(document_id, chunk_index)`` is the stable identity
                # of a chunk: it survives reindex (block UUIDs do not)
                # and uniquely names "this slice of that document"
                # regardless of which query surfaced it.
                key = (logical_id, result.chunk.chunk_index)
                if key not in best or result.score > best[key].score:
                    best[key] = result

        merged = sorted(
            best.values(),
            key=lambda result: result.score,
            reverse=True,
        )
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Versioning helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_version_identity(
        result: VectorSearchResult,
    ) -> tuple[str, int]:
        """Resolve a hit to its ``(logical document id, version)``.

        Versioned chunks carry both keys in their metadata (written by
        :meth:`insert_document_version`). Legacy chunks predate the
        atomic-update protocol and have neither — they are reported as
        logical id ``result.document_id`` at version ``1`` so callers
        without a routing table keep working unchanged.

        Args:
            result (`VectorSearchResult`):
                One raw hit from the vector store.

        Returns:
            `tuple[str, int]`:
                The logical document id and its version.
        """
        metadata = result.chunk.metadata or {}
        logical_id = metadata.get(LOGICAL_DOC_ID_KEY)
        version = metadata.get(DOC_VERSION_KEY)
        if isinstance(logical_id, str) and isinstance(version, int):
            return logical_id, version
        parsed = split_physical_document_id(result.document_id)
        if parsed is not None:
            return parsed
        return result.document_id, 1

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    async def insert_document(
        self,
        chunks: list[Chunk],
        document_id: str | None = None,
        document_metadata: dict | None = None,
    ) -> str:
        """Embed and insert a list of chunks as a single source document.

        All chunks share the resolved ``document_id``;
        :meth:`delete_document` later removes them as a unit.  Each
        chunk's metadata is merged in this precedence (highest wins):

        1. :attr:`metadata_filter` keys — defense-in-depth scoping, so
           a chunk can never be inserted with a payload that escapes
           the filter (any escape would silently disappear at retrieve
           time anyway, but failing closed at insert is clearer).
        2. The chunk's pre-existing ``metadata`` — parser-supplied.
        3. ``document_metadata`` — document-level fields propagated
           down (filename, media type, upload time, ...).

        Metadata is merged into per-insertion copies; the caller's
        chunks are left unchanged.

        Args:
            chunks (`list[Chunk]`):
                The pre-chunked document content (already produced by
                a parser + chunker pipeline).  An empty list is a
                no-op.
            document_id (`str | None`, optional):
                The document identifier.  When ``None`` a fresh UUID
                hex is generated and returned so the caller can record
                it for future :meth:`delete_document` calls.
            document_metadata (`dict | None`, optional):
                Document-level metadata (filename, media type, size,
                upload time, ...).  Merged into each chunk's
                ``metadata``.

        Returns:
            `str`:
                The (possibly generated) document id.

        Raises:
            `RuntimeError`:
                If the embedding model returns a number of vectors
                that does not match the number of chunks.
        """
        if not chunks:
            return document_id or _generate_id()
        document_id = document_id or _generate_id()

        model = await self.get_embedding_model()
        await self._ensure_document_collection()

        # Precedence: metadata_filter wins (security boundary), then
        # chunk metadata, then document_metadata.  See docstring.
        chunks = [
            chunk.model_copy(
                update={
                    "metadata": {
                        **(document_metadata or {}),
                        **chunk.metadata,
                        **(self._metadata_filter or {}),
                    },
                },
            )
            for chunk in chunks
        ]

        response = await model([chunk.content for chunk in chunks])

        if len(response.embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding model returned {len(response.embeddings)} "
                f"vectors for {len(chunks)} chunks.",
            )

        records = [
            VectorRecord(
                vector=vector,
                document_id=document_id,
                chunk=chunk,
            )
            for vector, chunk in zip(response.embeddings, chunks)
        ]
        if not self._index_submission_attempted:
            self._index_submission_attempted = True
            try:
                await self._vector_store.ensure_search_index(
                    self._collection,
                    dimensions=self._dimensions,
                    wait=False,
                )
            except asyncio.CancelledError:
                self._index_submission_attempted = False
                raise
            except Exception as exc:
                self._index_submission_attempted = False
                logger.warning(
                    "Index setup for collection %s will be retried on "
                    "the next import or search: %s",
                    self._collection,
                    exc,
                )
        await self._vector_store.insert(self._collection, records)
        return document_id

    async def delete_document(self, document_id: str) -> None:
        """Remove every record for one source document within this scope.

        Records must also match :attr:`metadata_filter` when set.
        Custom vector stores must support scoped deletion; an unsupported
        filter raises an error instead of falling back to unscoped deletion.

        Args:
            document_id (`str`):
                The source document id whose records should be removed.
        """
        await self._ensure_document_collection()
        if self._metadata_filter:
            await self._vector_store.delete(
                self._collection,
                document_id,
                metadata_filter=self._metadata_filter,
            )
        else:
            # Preserve compatibility with custom stores using the original
            # delete signature when no scoping is required.
            await self._vector_store.delete(
                self._collection,
                document_id,
            )

    async def insert_document_version(
        self,
        chunks: list[Chunk],
        logical_document_id: str,
        version: int,
        document_metadata: dict | None = None,
    ) -> str:
        """Write one complete document version into a shadow physical id.

        This is the write half of the atomic document-update protocol.
        The version is stored under the *physical* id
        :func:`physical_document_id` (so it never overwrites the
        currently active version) and every chunk is stamped with its
        logical id + version, which :meth:`search` uses for application
        -layer routing. The caller flips the storage-side version
        pointer only after this returns and the search index is ready,
        making the new version atomically visible while the old one
        stays retrievable throughout the build.

        Args:
            chunks (`list[Chunk]`):
                The fully parsed and chunked new version.
            logical_document_id (`str`):
                The stable, API-visible document id.
            version (`int`):
                Positive, monotonically increasing version number.
            document_metadata (`dict | None`, optional):
                Document-level metadata merged into every chunk.

        Returns:
            `str`:
                The physical document id the version was stored under.
        """
        physical_id = physical_document_id(logical_document_id, version)
        # Stamp the version keys directly onto each chunk with the
        # HIGHEST precedence: routing correctness must not depend on
        # parser-supplied metadata, which ``insert_document`` would
        # otherwise let win over document-level metadata. Underscore
        # prefix keeps these internal keys out of the user namespace.
        stamped_chunks = [
            chunk.model_copy(
                update={
                    "metadata": {
                        **chunk.metadata,
                        LOGICAL_DOC_ID_KEY: logical_document_id,
                        DOC_VERSION_KEY: version,
                    },
                },
            )
            for chunk in chunks
        ]
        await self.insert_document(
            chunks=stamped_chunks,
            document_id=physical_id,
            document_metadata=document_metadata,
        )
        return physical_id

    async def delete_document_version(
        self,
        logical_document_id: str,
        version: int,
    ) -> None:
        """Delete one physical version without touching any other.

        Used for deferred garbage collection after the version pointer
        has moved on. Idempotent: deleting an already-collected version
        is a no-op at the vector-store level.

        Args:
            logical_document_id (`str`):
                The stable, API-visible document id.
            version (`int`):
                The physical version to remove.
        """
        physical_id = physical_document_id(logical_document_id, version)
        await self.delete_document(physical_id)

    async def list_documents(self) -> list["DocumentSummary"]:
        """List all distinct source documents in this knowledge base.

        Filtered by :attr:`metadata_filter` when set, so callers only
        ever see documents within their own scope.

        Returns:
            `list[DocumentSummary]`:
                One summary per indexed document, in unspecified order.
        """
        await self._ensure_document_collection()
        return await self._vector_store.list_documents(
            self._collection,
            metadata_filter=self._metadata_filter,
        )

    async def list_chunks(
        self,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        version: int | None = None,
    ) -> list[Chunk]:
        """List one document's chunks ordered by ``chunk_index``.

        Filtered by :attr:`metadata_filter` when set, so callers only
        ever see chunks within their own scope.

        Pass ``version`` to browse a specific physical version; the
        logical ``document_id`` is translated to its physical id. This
        keeps chunk browsing consistent with :meth:`search` during an
        atomic update — readers always see the active, complete version
        rather than whichever physical id happens to match first.

        Args:
            document_id (`str`):
                The source document whose chunks should be listed.
            offset (`int`, defaults to ``0``):
                Number of leading chunks to skip; equals the first
                returned chunk's ``chunk_index``.
            limit (`int`, defaults to ``30``):
                Maximum number of chunks to return.
            version (`int | None`, optional):
                Physical version to read. ``None`` treats
                ``document_id`` as a raw (legacy) id.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks ordered by ``chunk_index``
                ascending.

        Raises:
            `NotImplementedError`:
                If the configured vector store does not support chunk
                listing.
        """
        await self._ensure_document_collection()
        physical_id = (
            physical_document_id(document_id, version)
            if version is not None
            else document_id
        )
        return await self._vector_store.list_chunks(
            self._collection,
            physical_id,
            offset=offset,
            limit=limit,
            metadata_filter=self._metadata_filter,
        )
