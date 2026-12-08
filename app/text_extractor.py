"""PDF, Markdown, MDX 파일에서 텍스트를 추출합니다."""

import re
from pathlib import Path

import fitz


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """파일명 확장자에 따라 텍스트를 추출합니다."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(content)
    if ext in (".md", ".mdx"):
        return _extract_markdown(content)
    raise ValueError(f"지원하지 않는 파일 형식입니다: {ext} (PDF, MD, MDX만 가능)")


def extract_text_from_files(files: list[tuple[str, bytes]]) -> str:
    """여러 파일의 텍스트를 순서대로 합칩니다."""
    parts: list[str] = []
    for filename, content in files:
        text = extract_text_from_bytes(filename, content)
        parts.append(f"--- {filename} ---\n{text}")
    return "\n\n".join(parts)


def _extract_pdf(content: bytes) -> str:
    doc = fitz.open(stream=content, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def _extract_markdown(content: bytes) -> str:
    raw = content.decode("utf-8", errors="replace")
    # MDX JSX 태그 제거 (<Component ... /> 형태)
    text = re.sub(r"<[A-Z][^>]*?/>", "", raw)
    text = re.sub(r"<[A-Z][^>]*>.*?</[A-Z][^>]*>", "", text, flags=re.DOTALL)
    # import/export 구문 제거
    text = re.sub(r"^import\s+.+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^export\s+.+$", "", text, flags=re.MULTILINE)
    return text.strip()
