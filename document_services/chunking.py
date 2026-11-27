"""
Splitting documents into chunks for the document index (document_services/indexer.py).

Markdown follows its headings: each section is its own chunk (or several, if
it's longer than max_tokens), and every chunk starts with a header line naming
where it came from, e.g. "Workout routine > Push day". That line is embedded
with the text, so a table row like "Bench press | 4 × 6–8" still says which
day it belongs to. PDF and text files have no headings: they are packed page
by page instead, headed "<title> > page 3".

Pure functions: no I/O, no models. count_tokens is the embedder's tokenizer.
"""
import re
from dataclasses import dataclass
from typing import Callable

import yaml

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    heading_path: str   # "Workout routine > Push day"; "" before the first heading, "page 3" for a PDF
    ordinal: int        # position among chunks with the same heading_path in the file
    text: str           # header line + body: what is embedded and what the model reads


def split_frontmatter(text: str) -> tuple[dict, str]:
    """YAML frontmatter (between leading --- lines) and the rest. Bad or missing YAML → {}."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            try:
                meta = yaml.safe_load("\n".join(lines[1:i])) or {}
            except yaml.YAMLError:
                meta = {}
            return (meta if isinstance(meta, dict) else {}), "\n".join(lines[i + 1:])
    return {}, text


def chunk_markdown(text: str, title: str, count_tokens: Callable[[str], int],
                   max_tokens: int) -> tuple[dict, list[Chunk]]:
    """Frontmatter and heading-aware chunks of a Markdown note."""
    meta, body = split_frontmatter(text)
    sections: list[tuple[str, list[str]]] = []   # (heading_path, body lines)
    stack: list[tuple[int, str]] = []            # (level, heading) above the current line
    current: list[str] = []
    in_fence = False

    def close():
        sections.append((" > ".join(h for _, h in stack), current))

    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            close()
            level = len(m.group(1))
            stack = [s for s in stack if s[0] < level] + [(level, m.group(2))]
            current = []
        else:
            current.append(line)
    close()

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading_path, lines in sections:
        content = "\n".join(lines).strip()
        if not content:
            continue
        header = _header(title, heading_path)
        for part in _pack(content, count_tokens, max_tokens - count_tokens(header)):
            ordinal = seen.get(heading_path, 0)
            seen[heading_path] = ordinal + 1
            chunks.append(Chunk(heading_path, ordinal, f"{header}\n{part}"))
    return meta, chunks


def chunk_pages(pages: list[str], title: str, count_tokens: Callable[[str], int],
                max_tokens: int) -> list[Chunk]:
    """Chunks of a PDF (one string per page) or a text file (one page)."""
    chunks: list[Chunk] = []
    for number, page in enumerate(pages, start=1):
        label = f"page {number}" if len(pages) > 1 else ""
        header = _header(title, label)
        for ordinal, part in enumerate(_pack(page.strip(), count_tokens, max_tokens - count_tokens(header))):
            chunks.append(Chunk(label, ordinal, f"{header}\n{part}"))
    return chunks


def _header(title: str, heading_path: str) -> str:
    """'<title> > <headings>', without the title when the headings already start with it."""
    if not heading_path:
        return title
    if heading_path.lower().startswith(title.lower()):
        return heading_path
    return f"{title} > {heading_path}"


def _pack(text: str, count_tokens: Callable[[str], int], budget: int) -> list[str]:
    """Split text into pieces of at most `budget` tokens: by paragraph, then line, then word."""
    if not text:
        return []
    if count_tokens(text) <= budget:
        return [text]
    for sep in ("\n\n", "\n", " "):
        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) > 1:
            break
    else:
        return [text]   # one unbreakable word: the embedder truncates it

    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if count_tokens(candidate) <= budget:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if count_tokens(part) <= budget:
            current = part
        else:
            pieces.extend(_pack(part, count_tokens, budget))
            current = ""
    if current:
        pieces.append(current)
    return pieces
