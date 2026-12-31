"""Retrieval quality on a real document: PDF -> chunks -> BM25 -> top-k.

The existing BM25 tests use tiny synthetic strings. This runs the whole
retrieval path on the Solstice annual report and measures recall: for each
document question in the eval set, does the top-k context contain the passage
that holds the answer? Offline and deterministic (no LLM involved), so a change
to chunk size, tokenizer or k that hurts retrieval fails here, not in a paid eval.
"""
import re

import pytest

import eval_harness as eh
import tools

pytestmark = pytest.mark.skipif(not eh.REPORT_PDF.exists(),
                                reason="Solstice fixture PDF not present")

DOC_CASES = [c for c in eh.CASES if c.category == "document"]


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.fixture(scope="module")
def chunks():
    with open(eh.REPORT_PDF, "rb") as f:
        return tools.chunk_text(tools.parse_pdf(f))


@pytest.fixture(autouse=True)
def _indexed(chunks):
    tools.store_in_vector_db(chunks, collection_name="uploaded_document")
    yield
    tools.clear_vector_db("uploaded_document")


def _hit(case, k):
    context = _normalise(tools.retrieve_context(case.query, k=k, collection_name="uploaded_document"))
    return any(_normalise(snippet) in context for snippet in case.evidence)


def test_pdf_parses_and_chunks_into_a_reasonable_number_of_pieces(chunks):
    assert 8 <= len(chunks) <= 60
    assert all(c.strip() for c in chunks)


def test_every_question_retrieves_its_answer_passage_at_k4():
    """k=4 is what query_uploaded_document actually uses."""
    misses = [c.id for c in DOC_CASES if not _hit(c, 4)]
    assert not misses, f"answer passage not in top-4 for: {misses}"


def test_recall_at_k2_is_still_high():
    hits = sum(_hit(c, 2) for c in DOC_CASES)
    assert hits / len(DOC_CASES) >= 0.75, f"recall@2 = {hits}/{len(DOC_CASES)}"


def test_larger_k_never_lowers_recall():
    r2 = sum(_hit(c, 2) for c in DOC_CASES)
    r4 = sum(_hit(c, 4) for c in DOC_CASES)
    assert r4 >= r2


def test_unanswerable_question_still_returns_context_not_an_error():
    ceo = next(c for c in eh.CASES if c.id == "guard_doc_ceo")
    out = tools.retrieve_context(ceo.query, k=4, collection_name="uploaded_document")
    assert out and not out.startswith("Error") and out != "No data stored yet."
