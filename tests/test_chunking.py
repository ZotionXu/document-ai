from app.chunking import chunk_pages
from app.parsing import Page


def test_short_page_is_one_chunk():
    chunks = chunk_pages([Page(1, "Hello world.")], size=100, overlap=20)
    assert [(c.page, c.text) for c in chunks] == [(1, "Hello world.")]


def test_long_text_is_split_with_overlap_and_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages([Page(3, text)], size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page == 3 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        # the start of each chunk repeats the end of the one before
        assert b.text[:20] in a.text


def test_chunks_keep_their_page_number():
    chunks = chunk_pages([Page(1, "First page text."), Page(2, "Second page text.")])
    assert [c.page for c in chunks] == [1, 2]


def test_every_word_survives_chunking():
    words = [f"w{i}" for i in range(1000)]
    chunks = chunk_pages([Page(1, " ".join(words))], size=120, overlap=30)
    seen = set(" ".join(c.text for c in chunks).split())
    assert seen == set(words)
