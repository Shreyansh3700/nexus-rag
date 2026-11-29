import os
import unittest

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("JWT_SECRET", "test-jwt-secret")

from src.documents.retriever import _scope_filter, cited_sources, select_final_chunks


class RetrieverTests(unittest.TestCase):
    def test_citations_only_return_sources_used_in_answer(self):
        sources = [
            {"citation": 1, "filename": "one.pdf", "page": 1, "chunk": 0},
            {"citation": 2, "filename": "two.pdf", "page": 3, "chunk": 1},
        ]

        result = cited_sources("The answer is supported by [2], not [99].", sources)

        self.assertEqual(result, [sources[1]])

    def test_citations_match_comma_separated_bracket(self):
        sources = [
            {"citation": 1, "filename": "one.pdf", "page": 1, "chunk": 0},
            {"citation": 2, "filename": "two.pdf", "page": 3, "chunk": 1},
        ]

        result = cited_sources("Supported by [1, 2].", sources)

        self.assertEqual(result, sources)

    def test_citations_match_escaped_markdown_brackets(self):
        sources = [{"citation": 1, "filename": "one.pdf", "page": 1, "chunk": 0}]

        result = cited_sources("Supported by \\[1\\].", sources)

        self.assertEqual(result, sources)

    def test_citations_match_footnote_style(self):
        sources = [{"citation": 1, "filename": "one.pdf", "page": 1, "chunk": 0}]

        result = cited_sources("Supported by [^1].", sources)

        self.assertEqual(result, sources)

    def test_falls_back_to_all_sources_when_nothing_cited(self):
        sources = [
            {"citation": 1, "filename": "one.pdf", "page": 1, "chunk": 0},
            {"citation": 2, "filename": "two.pdf", "page": 3, "chunk": 1},
        ]

        result = cited_sources("The authors are Jane Doe and John Smith.", sources)

        self.assertEqual(result, sources)

    def test_no_sources_stays_empty_when_none_retrieved(self):
        result = cited_sources("No context was used for this answer.", [])

        self.assertEqual(result, [])

    def test_scope_filter_escapes_user_controlled_values(self):
        result = _scope_filter('user"id', 'session\\id')

        self.assertEqual(
            result,
            'user_id == "user\\"id" and session_id == "session\\\\id"',
        )


def _chunk(document_id: str, filename: str, index: int) -> dict:
    return {"document_id": document_id, "filename": filename, "chunk": index, "text": "t"}


class SelectFinalChunksTests(unittest.TestCase):
    def test_cap_limits_chunks_per_document_and_keeps_rank_order(self):
        chunks = [_chunk("big", "big.pdf", i) for i in range(4)] + [
            _chunk("small", "small.docx", 0),
            _chunk("other", "other.md", 0),
        ]

        result = select_final_chunks("q", chunks, 4, max_per_document=2, version_aware=False)

        self.assertEqual(
            [(c["document_id"], c["chunk"]) for c in result],
            [("big", 0), ("big", 1), ("small", 0), ("other", 0)],
        )

    def test_cap_fills_remaining_slots_when_documents_run_out(self):
        chunks = [_chunk("only", "only.pdf", i) for i in range(5)]

        result = select_final_chunks("q", chunks, 4, max_per_document=2, version_aware=False)

        self.assertEqual([c["chunk"] for c in result], [0, 1, 2, 3])

    def test_zero_cap_is_a_plain_cut(self):
        chunks = [_chunk("a", "a.pdf", i) for i in range(5)]

        result = select_final_chunks("q", chunks, 3, max_per_document=0, version_aware=False)

        self.assertEqual([c["chunk"] for c in result], [0, 1, 2])

    def test_year_in_query_moves_other_versions_last(self):
        chunks = [
            _chunk("v25", "handbook_2025.docx", 0),
            _chunk("v24", "handbook_2024.docx", 0),
            _chunk("irs", "irs_p463.pdf", 0),
        ]

        result = select_final_chunks(
            "What was the 2024 remote policy?", chunks, 3, max_per_document=0, version_aware=True
        )

        self.assertEqual([c["document_id"] for c in result], ["v24", "irs", "v25"])

    def test_query_naming_both_years_keeps_both_versions(self):
        chunks = [
            _chunk("v25", "handbook_2025.docx", 0),
            _chunk("irs", "irs_p463.pdf", 0),
            _chunk("v24", "handbook_2024.docx", 0),
        ]

        result = select_final_chunks(
            "What changed between 2024 and 2025?", chunks, 3, max_per_document=0, version_aware=True
        )

        self.assertEqual([c["document_id"] for c in result], ["v25", "irs", "v24"])

    def test_no_year_in_query_changes_nothing(self):
        chunks = [_chunk("v25", "handbook_2025.docx", 0), _chunk("v24", "handbook_2024.docx", 0)]

        result = select_final_chunks("remote policy?", chunks, 2, max_per_document=0, version_aware=True)

        self.assertEqual([c["document_id"] for c in result], ["v25", "v24"])
