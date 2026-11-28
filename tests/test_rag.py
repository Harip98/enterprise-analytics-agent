"""Retrieval update, provenance, filtering and citation behavior."""

from pathlib import Path

from analytics_agent.fixtures import KeywordEmbeddings
from analytics_agent.rag import LocalRetriever, load_chunks


def test_loader_identity_updates_and_metadata(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(
        "---\ndocument_id: revenue\nversion: 1\ndepartment: finance\n"
        "category: policy\n---\nRevenue deducts refunds."
    )
    first = load_chunks(tmp_path)
    assert len(first) == 1
    assert first[0].metadata["department"] == "finance"
    assert first[0].id == load_chunks(tmp_path)[0].id
    path.write_text(path.read_text() + " Discounts too.")
    assert first[0].id != load_chunks(tmp_path)[0].id
    retriever = LocalRetriever(load_chunks(Path("data/documents")), KeywordEmbeddings())
    result = retriever.search("revenue calculation policy", filters={"department": "finance"})
    assert any(r.metadata["document_id"] == "revenue-policy" for r in result)
    assert all(r.metadata["department"] == "finance" for r in result)


def test_unsupported_documents_reported(tmp_path):
    (tmp_path / "bad.pdf").write_text("this is not a PDF")
    import pytest

    with pytest.raises(ValueError, match="parse"):
        load_chunks(tmp_path)
