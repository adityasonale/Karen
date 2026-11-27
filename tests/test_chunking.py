from document_services.chunking import chunk_markdown, chunk_pages, split_frontmatter


def words(text: str) -> int:
    return len(text.split())


NOTE = """---
type: routine
access: family
tags: [fitness]
---

# Workout routine

Push / Pull / Legs.

## Push day

| Exercise | Sets |
|---|---|
| Bench press | 4 x 6 |

## Pull day

### Back

Deadlift 3 x 5.

```
# not a heading, it's in a code block
```

## Empty

"""


def test_frontmatter_is_parsed_and_removed():
    meta, body = split_frontmatter(NOTE)
    assert meta == {"type": "routine", "access": "family", "tags": ["fitness"]}
    assert not body.lstrip().startswith("---")


def test_bad_or_missing_frontmatter_gives_empty_dict():
    assert split_frontmatter("---\n: : bad: [\n---\nbody")[0] == {}
    assert split_frontmatter("no frontmatter")[0] == {}
    assert split_frontmatter("---\njust a string\n---\nbody")[0] == {}


def test_chunks_follow_headings():
    meta, chunks = chunk_markdown(NOTE, "workout routine", words, 200)
    assert meta["access"] == "family"
    paths = [c.heading_path for c in chunks]
    assert paths == ["Workout routine", "Workout routine > Push day", "Workout routine > Pull day > Back"]
    push = chunks[1]
    # The header names where the chunk came from; the title isn't repeated when the H1 is the title.
    assert push.text.splitlines()[0] == "Workout routine > Push day"
    assert "Bench press" in push.text


def test_heading_in_code_block_is_not_a_heading():
    _, chunks = chunk_markdown(NOTE, "workout routine", words, 200)
    back = chunks[-1]
    assert "# not a heading" in back.text
    assert all("not a heading" not in c.heading_path for c in chunks)


def test_title_added_when_headings_dont_start_with_it():
    _, chunks = chunk_markdown("## Monday\nRun 5k.", "training log", words, 200)
    assert chunks[0].text.splitlines()[0] == "training log > Monday"


def test_text_before_first_heading_uses_title():
    _, chunks = chunk_markdown("Just a line.\n\n# Later\nMore.", "loose note", words, 200)
    assert chunks[0].heading_path == ""
    assert chunks[0].text.splitlines()[0] == "loose note"


def test_long_section_is_split_within_budget_with_ordinals():
    paragraphs = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(30)) for p in range(10))
    _, chunks = chunk_markdown(f"# Long\n{paragraphs}", "long", words, 50)
    assert len(chunks) > 1
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(words(c.text) <= 50 for c in chunks)
    # Nothing is lost: every word lands in some chunk.
    joined = " ".join(c.text for c in chunks)
    assert all(f"w{p}_{i}" in joined for p in range(10) for i in range(30))


def test_one_huge_paragraph_is_split_by_words():
    _, chunks = chunk_markdown("# Wall\n" + " ".join(f"x{i}" for i in range(120)), "wall", words, 40)
    assert len(chunks) >= 3
    assert all(words(c.text) <= 40 for c in chunks)


def test_pages_are_labelled_and_single_page_isnt():
    multi = chunk_pages(["first page text", "second page text"], "resume", words, 200)
    assert [c.heading_path for c in multi] == ["page 1", "page 2"]
    assert multi[1].text.splitlines()[0] == "resume > page 2"
    single = chunk_pages(["only page"], "notes", words, 200)
    assert single[0].heading_path == "" and single[0].text.splitlines()[0] == "notes"


def test_blank_pages_make_no_chunks():
    assert chunk_pages(["", "   "], "scan", words, 200) == []
