from src.utils.chunking import preserve_markdown_tables, advanced_parent_child_chunker


def test_preserve_markdown_tables():
    text = (
        "Introductory paragraph.\n\n"
        "| Header 1 | Header 2 |\n"
        "|----------|----------|\n"
        "| Value 1  | Value 2  |\n\n"
        "Concluding paragraph."
    )
    placeholder_text, tables = preserve_markdown_tables(text)

    assert len(tables) == 1
    assert "Header 1" in tables[0]
    assert "__TABLE_PLACEHOLDER_0__" in placeholder_text
    assert "Header 1" not in placeholder_text


def test_preserve_multiple_identical_tables():
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    text = f"{table}\n\nMiddle text\n\n{table}"
    placeholder_text, tables = preserve_markdown_tables(text)

    assert len(tables) == 2
    assert "__TABLE_PLACEHOLDER_0__" in placeholder_text
    assert "__TABLE_PLACEHOLDER_1__" in placeholder_text


def test_advanced_parent_child_chunker():
    text = (
        "Hoa Phat Group (HPG) revenue reached 100 VND. remains strong.\n\n"
        "Acme Inc. reported solid margins this quarter. "
        "Net profit climbed sharply across key steel segments.\n\n"
        "| Column A | Column B |\n"
        "|----------|----------|\n"
        "| Value 1  | Value 2  |"
    )
    chunks = advanced_parent_child_chunker(text, source_link="http://test.com", parent_size=120, child_size=45)

    assert len(chunks) > 1
    all_child_texts = [c["text"] for c in chunks]
    assert all(c["source"] == "http://test.com" and "parent_text" in c and "chunk_hierarchy" in c for c in chunks)
    assert any("100 VND. remains strong." in t for t in all_child_texts)
    assert any("Acme Inc. reported" in t for t in all_child_texts)
    assert any("| Column A | Column B |" in t and "| Value 1  | Value 2  |" in t for t in all_child_texts)


def test_advanced_parent_child_chunker_empty():
    assert advanced_parent_child_chunker("", source_link="http://test.com") == []
