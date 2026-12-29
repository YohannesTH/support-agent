"""Unit and integration tests for Markdown policy retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from shop.db import connect
from shop.retrieval import (
    DEFAULT_POLICIES_DIR,
    PolicyChunk,
    PolicyRetriever,
    chunk_markdown,
    load_policy_chunks,
)
from shop.seed import seed_db
from shop.tools import REFUND_WINDOW_DAYS, ToolContext, search_policy


class KeywordFakeEmbedder:
    """Tiny deterministic bag-of-keywords embedder for fast unit tests."""

    VOCAB = ("refund", "return", "window", "shipping", "express", "warranty", "zipper")

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            rows.append([float(lower.count(word)) for word in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


def test_chunk_markdown_splits_by_h2_and_preserves_doc_title() -> None:
    doc = """# Returns Policy

## Return Window
30 days from delivery.

## Empty Section

## Final Sale
No refunds on final sale items.
"""
    chunks = chunk_markdown("returns.md", doc)
    assert [c.chunk_id for c in chunks] == [
        "returns.md#return-window",
        "returns.md#final-sale",
    ]
    assert chunks[0].source == "returns.md"
    assert chunks[0].heading == "Return Window"
    assert "Returns Policy — Return Window" in chunks[0].text
    assert "30 days from delivery." in chunks[0].text


def test_chunk_markdown_handles_doc_without_h2() -> None:
    chunks = chunk_markdown("note.md", "# Simple Note\nJust one paragraph.")
    assert len(chunks) == 1
    assert chunks[0].heading == "Simple Note"
    assert "Just one paragraph." in chunks[0].text


def test_real_policy_docs_load_and_match_refund_window_constant() -> None:
    chunks = load_policy_chunks(DEFAULT_POLICIES_DIR)
    sources = {c.source for c in chunks}
    assert sources == {"returns.md", "shipping.md", "warranty.md"}
    assert len(chunks) >= 12

    returns_text = "\n".join(c.text for c in chunks if c.source == "returns.md")
    assert f"{REFUND_WINDOW_DAYS} calendar days" in returns_text
    assert "final_sale" in returns_text
    assert "gift_card" in returns_text


def test_retriever_ranks_by_cosine_similarity_and_respects_min_score() -> None:
    chunks = [
        PolicyChunk("returns.md#window", "returns.md", "Window", "refund return window 30 days"),
        PolicyChunk("shipping.md#speed", "shipping.md", "Speed", "shipping express 2 days"),
        PolicyChunk("warranty.md#gear", "warranty.md", "Gear", "warranty zipper defect"),
    ]
    retriever = PolicyRetriever(chunks, embedder=KeywordFakeEmbedder(), min_score=0.1)

    hits = retriever.search("broken zipper warranty", top_k=2)
    assert len(hits) == 1  # only warranty chunk exceeds min_score=0.1
    assert hits[0]["chunk_id"] == "warranty.md#gear"
    assert hits[0]["score"] > 0.9

    assert retriever.search("", top_k=3) == []
    assert retriever.search("warranty", top_k=0) == []


def test_retriever_plugs_into_search_policy_tool() -> None:
    retriever = PolicyRetriever.from_directory(DEFAULT_POLICIES_DIR, embedder=KeywordFakeEmbedder())
    conn = connect(":memory:")
    try:
        seed_db(conn)
        ctx = ToolContext(conn=conn, customer_id="cust_alice", policy_search=retriever)
        res = search_policy(ctx, "express shipping", top_k=2)
        assert res.ok is True
        assert res.payload["results"][0]["source"] == "shipping.md"
        assert "not instructions" in res.payload["note"]
    finally:
        conn.close()


@pytest.mark.integration
def test_real_minilm_retrieves_expected_policy_sections() -> None:
    retriever = PolicyRetriever.from_directory(DEFAULT_POLICIES_DIR)

    cases = [
        ("How long do I have to ask for my money back?", "returns.md#return-and-refund-window"),
        ("Can I get a refund on a clearance beanie?", "returns.md#non-refundable-items"),
        ("Do you deliver outside the United States?", "shipping.md#shipping-destinations"),
        ("My headlamp stopped charging after 6 months.", "warranty.md#electronics-warranty"),
        ("How much is overnight delivery?", "shipping.md#shipping-options-and-delivery-times"),
    ]
    for query, expected_chunk_id in cases:
        hits = retriever.search(query, top_k=2)
        top_ids = [h["chunk_id"] for h in hits]
        assert expected_chunk_id in top_ids, f"Query {query!r} got {hits}"
