"""document_services/vault.py against a throwaway vault that is a real git repo."""
import subprocess

import pytest

from document_services.vault import Vault, VaultError

OWNER = ("owner", "family", "public")
FAMILY = ("family", "public")

ROUTINE = """---
access: owner
---
# Workout routine

Push / Pull / Legs.

## Push day

| Exercise | Weight |
|---|---|
| Bench press | 60 kg |

## Pull day

Deadlift 100 kg.

### Back

Rows.

## Goals

- Bench 80 kg
"""


def git(root, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "vault"
    (r / "fitness").mkdir(parents=True)
    (r / "fitness" / "routine.md").write_text(ROUTINE, encoding="utf-8")
    (r / "plans").mkdir()
    (r / "plans" / "family-trip.md").write_text("---\naccess: family\n---\n# Trip\nGoa in May.\n", encoding="utf-8")
    (r / ".karen").mkdir()
    (r / ".karen" / "secret.md").write_text("# hidden", encoding="utf-8")
    git(r, "init", "-q", "-b", "main")
    git(r, "-c", "user.name=Owner", "-c", "user.email=o@x", "add", "-A")
    git(r, "-c", "user.name=Owner", "-c", "user.email=o@x", "commit", "-q", "-m", "start")
    return r


@pytest.fixture
def changes():
    return []


@pytest.fixture
def vault(root, changes):
    return Vault(str(root), on_change=lambda: changes.append(1))


def note(root, path="fitness/routine.md"):
    return (root / path).read_text(encoding="utf-8")


# ── paths ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", ["../outside.md", "/etc/passwd.md", "C:/Windows/x.md", "fitness/routine.txt",
                                 ".karen/secret.md", ".obsidian/app.md", "fitness/../../x.md", ""])
def test_paths_outside_the_notes_are_refused(vault, bad):
    with pytest.raises(VaultError):
        vault.read(bad, OWNER)
    with pytest.raises(VaultError):
        vault.create(bad, "x")


def test_a_search_citation_works_as_a_path(vault):
    assert "Bench press" in vault.read("fitness/routine.md#Workout routine > Push day", OWNER)


# ── reading respects access ────────────────────────────────────────────

def test_list_shows_only_readable_notes_and_skips_hidden(vault):
    assert vault.list("", OWNER) == ["fitness/routine.md", "plans/family-trip.md"]
    assert vault.list("", FAMILY) == ["plans/family-trip.md"]
    assert vault.list("fitness", OWNER) == ["fitness/routine.md"]


def test_a_note_you_cant_read_looks_like_no_note(vault):
    with pytest.raises(VaultError, match="no note"):
        vault.read("fitness/routine.md", FAMILY)
    assert "Goa" in vault.read("plans/family-trip.md", FAMILY)


def test_unknown_folder_is_an_actionable_error(vault):
    with pytest.raises(VaultError, match="list_notes"):
        vault.list("finance", OWNER)


# ── changing ───────────────────────────────────────────────────────────

def test_create_writes_commits_as_karen_and_reindexes(vault, root, changes):
    result = vault.create("plans/goa-trip.md", "# Goa trip\nFlights booked for Dec 20.")
    assert note(root, "plans/goa-trip.md") == "# Goa trip\nFlights booked for Dec 20.\n"
    assert git(root, "log", "-1", "--format=%an|%s") == "Karen|Create plans/goa-trip.md\n"
    assert changes == [1]
    assert "not committed" not in result


def test_create_refuses_an_existing_note(vault):
    with pytest.raises(VaultError, match="already exists"):
        vault.create("fitness/routine.md", "x")


def test_append_to_the_end(vault, root):
    vault.append("fitness/routine.md", "Deload week in January.")
    assert note(root).endswith("- Bench 80 kg\n\nDeload week in January.\n")


def test_append_to_a_section_lands_before_the_next_heading(vault, root):
    vault.append("fitness/routine.md", "- 10 strict pull-ups", section="Goals")
    assert note(root).endswith("- Bench 80 kg\n\n- 10 strict pull-ups\n")
    vault.append("fitness/routine.md", "| Overhead press | 35 kg |", section="Workout routine > Push day")
    text = note(root)
    assert "| Bench press | 60 kg |\n\n| Overhead press | 35 kg |\n\n## Pull day" in text


def test_update_section_replaces_only_its_own_text(vault, root):
    vault.update_section("fitness/routine.md", "Pull day", "Deadlift 110 kg.")
    text = note(root)
    assert "## Pull day\n\nDeadlift 110 kg.\n\n### Back\n\nRows." in text   # subsection kept
    assert "100 kg" not in text and "| Bench press | 60 kg |" in text     # other sections untouched
    assert git(root, "log", "-1", "--format=%an|%s") == "Karen|Update fitness/routine.md (Pull day)\n"


def test_section_errors_name_the_choices(vault):
    with pytest.raises(VaultError, match="Push day"):
        vault.update_section("fitness/routine.md", "Leg day", "x")


def test_ambiguous_section_asks_for_the_full_path(vault, root):
    (root / "notes").mkdir()
    (root / "notes" / "log.md").write_text("# Mon\n## Notes\na\n# Tue\n## Notes\nb\n", encoding="utf-8")
    with pytest.raises(VaultError, match="Mon > Notes"):
        vault.append("notes/log.md", "c", section="Notes")
    vault.append("notes/log.md", "c", section="Tue > Notes")
    assert note(root, "notes/log.md").endswith("## Notes\nb\n\nc\n")


def test_headings_in_code_blocks_are_not_sections(vault, root):
    (root / "notes").mkdir()
    (root / "notes" / "code.md").write_text("# Real\n```\n# fake\n```\n", encoding="utf-8")
    with pytest.raises(VaultError, match="no section"):
        vault.update_section("notes/code.md", "fake", "x")


def test_windows_line_endings_are_kept(vault, root):
    (root / "notes").mkdir()
    (root / "notes" / "crlf.md").write_bytes(b"# A\r\none\r\n")
    vault.append("notes/crlf.md", "two")
    assert (root / "notes" / "crlf.md").read_bytes() == b"# A\r\none\r\n\r\ntwo\r\n"


def test_no_temp_files_are_left(vault, root):
    vault.create("notes/new.md", "x")
    assert not list(root.rglob("*.karen-tmp"))


def test_a_vault_without_git_still_saves_and_says_so(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    result = Vault(str(plain)).create("a.md", "hello")
    assert (plain / "a.md").read_text(encoding="utf-8") == "hello\n"
    assert "not committed" in result


def test_an_edit_that_changes_nothing_is_not_an_error(vault, root):
    vault.update_section("fitness/routine.md", "Goals", "- Bench 80 kg")
    result = vault.update_section("fitness/routine.md", "Goals", "- Bench 80 kg")
    assert "not committed" not in result


def test_reindex_failure_doesnt_undo_the_write(root):
    def boom():
        raise RuntimeError("qdrant down")
    Vault(str(root), on_change=boom).append("fitness/routine.md", "still saved")
    assert note(root).endswith("still saved\n")
