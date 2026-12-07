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


def shared_overlap(previous: str, current: str, overlap: int) -> str:
    """The longest start of `current` (up to `overlap` characters) that ends `previous`."""
    for length in range(min(overlap, len(current)), 0, -1):
        if previous.endswith(current[:length]):
            return current[:length]
    return ""


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_text(LOREM * 20, markdown=False, size=400, overlap=80)
    assert len(chunks) > 3
    for previous, current in pairwise(chunks):
        assert shared_overlap(previous.text, current.text, 80), "next chunk repeats no tail"


def test_overlap_starts_on_a_sentence_when_one_is_in_reach() -> None:
    # The longest LOREM sentence is 93 characters, so a 120-character window always holds a
    # sentence start; every continuation chunk should open on one (all start with a capital).
    chunks = chunk_text(LOREM * 20, markdown=False, size=400, overlap=120)
    for previous, current in pairwise(chunks):
        assert shared_overlap(previous.text, current.text, 120)
        assert current.text[0].isupper(), current.text[:40]


def test_overlap_starts_on_a_list_item() -> None:
    items = "\n".join(f"- item {i} needs a few words to fill the line" for i in range(12))
    chunks = chunk_text(items, markdown=True, size=200, overlap=70)
    assert len(chunks) > 2
    for chunk in chunks[1:]:
        assert chunk.text.startswith("- item "), chunk.text[:30]
    for chunk in chunks:
        # A list split across pieces keeps one item per line.
        assert all(line.startswith("- item ") for line in chunk.text.split("\n")), chunk.text


def test_overlap_prefers_a_sentence_to_a_wrapped_line() -> None:
    sentence = "This sentence is long enough that a hard wrap\nsplits it across two lines. "
    chunks = chunk_text(sentence * 20, markdown=True, size=300, overlap=120)
    assert len(chunks) > 3
    for chunk in chunks[1:]:
        assert chunk.text.startswith("This sentence"), chunk.text[:30]


def test_overlap_starts_on_a_line_in_code() -> None:
    code = "\n".join(f"    call_number_{i}(argument)" for i in range(30))
    chunks = chunk_text(f"```\n{code}\n```", markdown=True, size=200, overlap=60)
    assert len(chunks) > 2
    for chunk in chunks[1:]:
        assert chunk.text.startswith("call_number_"), chunk.text[:30]
        assert all(line.strip().startswith("call_number_") for line in chunk.text.split("\n")[:-1])


def test_overlap_falls_back_to_a_word_without_sentence_breaks() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, markdown=False, size=150, overlap=40)
    for previous, current in pairwise(chunks):
        tail = shared_overlap(previous.text, current.text, 40)
        assert tail.startswith("word"), "overlap should start on a whole word"
        assert previous.text[-len(tail) - 1] == " "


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
