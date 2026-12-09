"""
Reading and changing notes in the owner's Obsidian vault (docs/rag-plan.md, step 5).

Every change goes through here, and each one:
  - stays inside the vault, in a .md file, outside hidden folders (.git, .obsidian, .karen)
  - is written atomically (temp file + rename), so Obsidian never sees half a note
  - is committed to the vault's git repo as author "Karen", so `git log --author=Karen`
    shows what she changed and any change can be reverted
  - tells the document index (on_change), so the change is searchable right away

Reads respect the note's frontmatter `access` (indexer.visible_access): a note the
speaker may not read is reported as not there, so its existence doesn't leak either.

Sections are found by heading: the full path as search_documents cites it
("Workout routine > Push day") or just the heading ("Push day"), case-insensitive.
A section's own text runs from its heading to the next heading of any level, so
editing a section never touches its subsections.

Errors are VaultError, with a message the model can act on.
"""
from __future__ import annotations   # Vault.list shadows list inside the class body

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

from document_services.chunking import _FENCE, _HEADING, split_frontmatter
from document_services.indexer import ACCESS_LEVELS
from utils.logger import get_logger

logger = get_logger(__name__)

_AUTHOR = ["-c", "user.name=Karen", "-c", "user.email=karen@localhost"]


class VaultError(Exception):
    """A request Karen can't carry out, explained for the model."""


class Vault:
    def __init__(self, root: str, on_change: Callable[[], None] | None = None):
        self.root = Path(root).resolve()
        self._on_change = on_change
        self._lock = threading.Lock()

    # ── reading ────────────────────────────────────────────────────────

    def list(self, folder: str, access: tuple[str, ...]) -> list[str]:
        """Paths of the notes under `folder` ("" = all) that `access` may read."""
        base = self._resolve_dir(folder)
        notes = []
        for path in sorted(base.rglob("*.md")):
            rel = path.relative_to(self.root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if _note_access(path.read_text(encoding="utf-8-sig")) in access:
                notes.append(rel.as_posix())
        return notes

    def read(self, path: str, access: tuple[str, ...]) -> str:
        """The whole note, frontmatter included."""
        file = self._resolve(path)
        text = file.read_text(encoding="utf-8-sig") if file.is_file() else None
        if text is None or _note_access(text) not in access:
            raise VaultError(f"There's no note at '{path}'. Use list_notes to see the notes.")
        return text

    # ── changing ───────────────────────────────────────────────────────

    def create(self, path: str, content: str) -> str:
        file = self._resolve(path)
        if file.exists():
            raise VaultError(f"'{path}' already exists. Read it and use append_to_note or update_section instead.")
        return self._write(file, content.rstrip() + "\n", f"Create {self._rel(file)}")

    def append(self, path: str, text: str, section: str | None = None) -> str:
        """Add `text` at the end of the note, or at the end of one section's own text."""
        file, lines, nl = self._load(path)
        if section:
            _, start, end = _find_section(lines, section, path)
            insert = _trim_end(lines, start + 1, end)
            lines[insert:insert] = ([""] if insert > start + 1 else []) + text.strip().splitlines()
            where = f"{self._rel(file)} ({lines[start].lstrip('#').strip()})"
        else:
            while lines and not lines[-1].strip():
                lines.pop()
            lines += [""] + text.strip().splitlines()
            where = self._rel(file)
        return self._write(file, nl.join(lines).rstrip() + nl, f"Add to {where}")

    def update_section(self, path: str, section: str, content: str) -> str:
        """Replace one section's own text; its heading and subsections stay."""
        file, lines, nl = self._load(path)
        title, start, end = _find_section(lines, section, path)
        after = [""] if end < len(lines) else []
        lines[start + 1:end] = [""] + content.strip().splitlines() + after
        return self._write(file, nl.join(lines).rstrip() + nl, f"Update {self._rel(file)} ({title})")

    # ── internals ──────────────────────────────────────────────────────

    def _resolve(self, path: str) -> Path:
        rel = Path(path.strip().split("#")[0].strip().replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise VaultError(f"'{path}' isn't a note path. Use a path inside the notes, like 'fitness/routine.md'.")
        if rel.suffix.lower() != ".md":
            raise VaultError(f"'{path}' isn't a Markdown note. Note paths end in .md.")
        if any(part.startswith(".") for part in rel.parts):
            raise VaultError(f"'{path}' is in a hidden folder Karen doesn't touch.")
        file = (self.root / rel).resolve()
        if self.root not in file.parents:
            raise VaultError(f"'{path}' is outside the notes.")
        return file

    def _resolve_dir(self, folder: str) -> Path:
        rel = Path(folder.strip().strip("/").replace("\\", "/")) if folder.strip() else Path()
        if rel.is_absolute() or ".." in rel.parts or any(p.startswith(".") for p in rel.parts):
            raise VaultError(f"'{folder}' isn't a notes folder.")
        base = (self.root / rel).resolve()
        if not base.is_dir():
            raise VaultError(f"There's no folder '{folder}'. Use list_notes with no folder to see all notes.")
        return base

    def _load(self, path: str) -> tuple[Path, list[str], str]:
        file = self._resolve(path)
        if not file.is_file():
            raise VaultError(f"There's no note at '{path}'. Use list_notes, or create_note for a new one.")
        with open(file, encoding="utf-8-sig", newline="") as f:   # newline="": see the file's own line endings
            text = f.read()
        nl = "\r\n" if "\r\n" in text else "\n"
        return file, text.splitlines(), nl

    def _rel(self, file: Path) -> str:
        return file.relative_to(self.root).as_posix()

    def _write(self, file: Path, text: str, message: str) -> str:
        with self._lock:
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_name(f".{file.name}.karen-tmp")
            tmp.write_text(text, encoding="utf-8", newline="")
            os.replace(tmp, file)
            committed = self._commit(self._rel(file), message)
        if self._on_change:
            try:
                self._on_change()
            except Exception:
                logger.exception("Couldn't reindex after changing %s", file)
        logger.info("Vault: %s%s", message, "" if committed else " (not committed)")
        return message + ("." if committed else ". (Saved, but not committed to the notes' history.)")

    def _commit(self, rel: str, message: str) -> bool:
        git = ["git", "-C", str(self.root)]
        try:
            subprocess.run(git + ["add", "--", rel], check=True, capture_output=True, timeout=30)
            done = subprocess.run(git + _AUTHOR + ["commit", "-q", "-m", message, "--", rel],
                                  capture_output=True, timeout=30)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning("Vault commit failed for %s: %s", rel, e)
            return False
        if done.returncode == 0 or b"nothing to commit" in done.stdout + done.stderr:
            return True   # (an edit that changed nothing has nothing to commit)
        logger.warning("Vault commit failed for %s: %s", rel,
                       (done.stderr or done.stdout).decode(errors="replace").strip())
        return False


def _note_access(text: str) -> str:
    meta, _ = split_frontmatter(text)
    access = meta.get("access", "owner")
    return access if access in ACCESS_LEVELS else "owner"


def _sections(lines: list[str]) -> list[tuple[str, str, int, int]]:
    """(heading path, heading, line of the heading, end of its own text) for every heading."""
    found, stack, in_fence = [], [], False
    for i, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            level = len(m.group(1))
            stack = [s for s in stack if s[0] < level] + [(level, m.group(2))]
            found.append([" > ".join(h for _, h in stack), m.group(2), i, len(lines)])
    for a, b in zip(found, found[1:]):
        a[3] = b[2]
    return [tuple(s) for s in found]


def _find_section(lines: list[str], section: str, path: str) -> tuple[str, int, int]:
    want = section.split("#")[-1].strip().lstrip("#").strip().lower()
    sections = _sections(lines)
    matches = [s for s in sections if s[0].lower() == want] or [s for s in sections if s[1].lower() == want]
    if len(matches) == 1:
        heading_path, title, start, end = matches[0]
        return title, start, end
    headings = "; ".join(s[0] for s in sections) or "none"
    if not matches:
        raise VaultError(f"'{path}' has no section '{section}'. Its sections: {headings}.")
    raise VaultError(f"'{section}' matches more than one section in '{path}'. Use the full path, one of: "
                     + "; ".join(s[0] for s in matches) + ".")


def _trim_end(lines: list[str], start: int, end: int) -> int:
    """The index just after the last non-blank line in lines[start:end] (start if all blank)."""
    while end > start and not lines[end - 1].strip():
        end -= 1
    return end
