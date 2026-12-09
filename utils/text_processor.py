from config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        start = end - overlap

    return chunks

def chunk_pages(pages):
    result = []

    for page in pages:
        for piece in chunk_text(page["text"]):
            result.append({
                "source": page["source"],
                "page": page["page"],
                "text": piece
            })

    return result
