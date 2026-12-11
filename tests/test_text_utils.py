import pytest
from app.text_utils import chunk_text


def test_chunk_overlap():
    text = "fsdofo smsomsf sd fsvs"
    chunks = chunk_text(text, chunk_size=4, chunk_overlap=2)
    # there should be more than one chunk for this input
    assert len(chunks) > 1
    # the real point of "overlap": the tail of chunk 0 should match the head of chunk 1
    assert chunks[0][-2:] == chunks[1][:2]


def test_empty_text_returns_empty_list():
    assert chunk_text("") == []


def test_overlap_greater_than_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("some text here", chunk_size=2, chunk_overlap=5)