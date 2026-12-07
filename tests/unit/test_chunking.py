from __future__ import annotations

from itertools import pairwise

import pytest

from rag_service.ingestion.chunking import chunk_text, parse_markdown_sections

LOREM = (
    "Retrieval quality depends on chunk boundaries. Chunks that cut sentences in half lose "
    "meaning. Chunks that are too large dilute the embedding. A good chunker respects the "
    "structure of the document and keeps related sentences together. "
)


def test_markdown_headings_become_heading_paths() -> None:
    text = (
        "# Install\n\nIntro text.\n\n## Docker\n\nRun compose.\n\n"
        "## Local\n\nUse uv.\n\n# Usage\n\nCall it."
    )
    chunks = chunk_text(text, markdown=True)
    assert [(c.heading, c.text) for c in chunks] == [
        ("Install", "Intro text."),
        ("Install > Docker", "Run compose."),
        ("Install > Local", "Use uv."),
        ("Usage", "Call it."),
    ]
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3]


def test_headings_inside_code_fences_are_ignored() -> None:
    text = "# Setup\n\n```bash\n# not a heading\necho hi\n```\n\nAfter the code."
    [chunk] = chunk_text(text, markdown=True)
    assert chunk.heading == "Setup"
    assert "# not a heading" in chunk.text
    assert chunk.text.endswith("After the code.")


def test_closing_hashes_and_hash_in_title() -> None:
    sections = parse_markdown_sections("## Tips for C# ##\n\nbody\n\n### C#\n\nmore")
    assert [s.heading for s in sections] == ["Tips for C#", "Tips for C# > C#"]


def test_text_before_first_heading_has_no_heading() -> None:
    [first, second] = chunk_text("Preamble.\n\n# Title\n\nBody.", markdown=True)
    assert first.heading is None
    assert second.heading == "Title"


def test_plain_text_mode_does_not_parse_headings() -> None:
    [chunk] = chunk_text("# looks like a heading\n\nbut this is plain text", markdown=False)
    assert chunk.heading is None
    assert chunk.text.startswith("# looks like a heading")


def test_chunks_respect_size_and_never_split_words() -> None:
    text = LOREM * 30
    chunks = chunk_text(text, markdown=False, size=300, overlap=50)
    assert len(chunks) > 5
    words = set(text.split())
    for chunk in chunks:
        assert len(chunk.text) <= 300 + 50 + 1
        assert set(chunk.text.split()) <= words, "a word was cut in half"


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_text(LOREM * 20, markdown=False, size=400, overlap=80)
    for previous, current in pairwise(chunks):
        head = current.text[:40]
        assert head in previous.text, "next chunk should start with the tail of the previous"


def test_paragraphs_are_packed_together_up_to_size() -> None:
    paragraphs = [f"Paragraph {i} has a few words." for i in range(10)]
    chunks = chunk_text("\n\n".join(paragraphs), markdown=False, size=200, overlap=0)
    assert len(chunks) < len(paragraphs)
    assert "\n\n" in chunks[0].text


def test_unbreakable_token_is_split_at_fixed_width() -> None:
    token = "x" * 2500
    chunks = chunk_text(token, markdown=False, size=1000, overlap=0)
    assert [len(c.text) for c in chunks] == [1000, 1000, 500]


def test_chunking_is_deterministic() -> None:
    text = "# A\n\n" + LOREM * 10 + "\n\n## B\n\n" + LOREM * 5
    assert chunk_text(text, markdown=True) == chunk_text(text, markdown=True)


def test_empty_input_produces_no_chunks() -> None:
    assert chunk_text("", markdown=True) == []
    assert chunk_text("   \n\n  ", markdown=False) == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="size"):
        chunk_text("text", markdown=False, size=size, overlap=overlap)
