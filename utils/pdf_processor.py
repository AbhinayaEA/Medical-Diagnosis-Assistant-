from pathlib import Path
from pypdf import PdfReader

def extract_pdf_pages(pdf_path):
    reader = PdfReader(str(pdf_path))
    pages = []

    for number, page in enumerate(reader.pages, 1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append({
                "source": Path(pdf_path).name,
                "page": number,
                "text": text
            })

    return pages
