"""
PDF/PPTX Loader module: extract text from a PDF (pypdf) or a PPTX (python-pptx).
"""

from typing import Optional

from pypdf import PdfReader
from typing import Iterable

try:
    from pptx import Presentation  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Presentation = None  # type: ignore


def extract_text_from_pdf(pdf_path: str) -> str:
    """Read a PDF file and return its extracted text.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        A single string containing concatenated text from all pages.
    """
    reader = PdfReader(pdf_path)
    pages_text: list[str] = []
    for page in reader.pages:
        # extract_text() can return None; coalesce to empty string
        page_text: Optional[str] = page.extract_text()
        if page_text:
            pages_text.append(page_text)
    return "\n\n".join(pages_text)


def _iter_shape_text(shapes) -> Iterable[str]:
    for shape in shapes:
        if hasattr(shape, "text") and shape.text:
            yield shape.text
        if hasattr(shape, "shapes"):
            yield from _iter_shape_text(shape.shapes)


def extract_text_from_pptx(pptx_path: str) -> str:
    """Read a PPTX file and return concatenated slide text.

    Requires python-pptx to be installed.
    """
    if Presentation is None:
        raise RuntimeError("python-pptx is not installed. Please install 'python-pptx'.")
    prs = Presentation(pptx_path)
    slide_texts: list[str] = []
    for slide in prs.slides:
        parts = list(_iter_shape_text(slide.shapes))
        if parts:
            slide_texts.append("\n".join(parts))
    return "\n\n".join(slide_texts)


