from utils.text_processor import chunk_text

def test_chunk_text():
    chunks = chunk_text(
        "abcdefghijklmnopqrstuvwxyz",
        chunk_size=10,
        overlap=2
    )
    assert len(chunks) > 1
    assert all(chunks)
