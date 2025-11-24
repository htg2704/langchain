
from unittest.mock import AsyncMock, MagicMock

import chromadb
import pytest
from langchain_core.embeddings.fake import FakeEmbeddings

from langchain_chroma.vectorstores import Chroma


@pytest.mark.asyncio
async def test_async_initialization() -> None:
    """Test initialization with async client."""
    async_client = MagicMock(spec=chromadb.AsyncClientAPI)
    async_client.get_or_create_collection = AsyncMock()

    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=FakeEmbeddings(size=10),
        async_client=async_client,
    )

    assert vector_store._async_client == async_client
    assert vector_store._client is None

@pytest.mark.asyncio
async def test_async_add_texts() -> None:
    """Test async add_texts."""
    async_client = MagicMock(spec=chromadb.AsyncClientAPI)
    collection = MagicMock()
    collection.upsert = AsyncMock()
    async_client.get_or_create_collection = AsyncMock(return_value=collection)

    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=FakeEmbeddings(size=10),
        async_client=async_client,
    )

    texts = ["foo", "bar"]
    ids = await vector_store.aadd_texts(texts)

    assert len(ids) == 2
    collection.upsert.assert_called_once()

@pytest.mark.asyncio
async def test_async_similarity_search() -> None:
    """Test async similarity_search."""
    async_client = MagicMock(spec=chromadb.AsyncClientAPI)
    collection = MagicMock()
    # Mock query result
    collection.query = AsyncMock(return_value={
        "ids": [["1"]],
        "distances": [[0.1]],
        "documents": [["foo"]],
        "metadatas": [[{"bar": "baz"}]],
        "embeddings": [[0.1] * 10],
    })
    async_client.get_or_create_collection = AsyncMock(return_value=collection)

    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=FakeEmbeddings(size=10),
        async_client=async_client,
    )

    results = await vector_store.asimilarity_search("foo", k=1)

    assert len(results) == 1
    assert results[0].page_content == "foo"
    collection.query.assert_called_once()

@pytest.mark.asyncio
async def test_async_delete() -> None:
    """Test async delete."""
    async_client = MagicMock(spec=chromadb.AsyncClientAPI)
    collection = MagicMock()
    collection.delete = AsyncMock()
    async_client.get_or_create_collection = AsyncMock(return_value=collection)

    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=FakeEmbeddings(size=10),
        async_client=async_client,
    )

    await vector_store.adelete(ids=["1"])

    collection.delete.assert_called_once_with(ids=["1"])

@pytest.mark.asyncio
async def test_async_client_required_error() -> None:
    """Test error when calling async methods without async client."""
    vector_store = Chroma(
        collection_name="test_collection",
        embedding_function=FakeEmbeddings(size=10),
    )

    with pytest.raises(ValueError, match="Async client not initialized"):
        await vector_store.aadd_texts(["foo"])

@pytest.mark.asyncio
async def test_async_client_passed_as_sync_client_error() -> None:
    """Test error when passing async client to sync client parameter."""
    async_client = MagicMock(spec=chromadb.AsyncClientAPI)

    msg = (
        "You passed an async client to the `client` parameter. "
        "Please use the `async_client` parameter instead."
    )
    with pytest.raises(ValueError, match=msg):
        Chroma(
            collection_name="test_collection",
            embedding_function=FakeEmbeddings(size=10),
            client=async_client,  # type: ignore[arg-type]
        )
