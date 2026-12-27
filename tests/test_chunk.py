from repolens.chunk import chunk_markdown


def test_splits_on_headings_and_caps_size():
    md = "# A\nintro\n\n## B\n" + "\n\n".join(["x" * 800] * 4)
    chunks = chunk_markdown(md, "doc")
    assert [h for h, _ in chunks][0] == "A"
    assert all(len(b) <= 1700 for _, b in chunks)
    assert {h for h, _ in chunks} == {"A", "B"}


def test_headings_inside_code_fences_are_not_split_points():
    md = "# Real\nintro text\n\n```python\n# just a comment\nx = 1\n```\n\n## Next\n" + "body " * 30
    assert [h for h, _ in chunk_markdown(md, "doc")] == ["Real", "Next"]


def test_long_code_block_is_split_into_balanced_fences():
    code = "\n\n".join(f"def f{i}():\n    return {'x' * 400}" for i in range(8))
    chunks = chunk_markdown(f"# T\n```python\n{code}\n```\n", "doc")
    assert len(chunks) > 1 and all(b.count("```") % 2 == 0 and b.startswith("```python") for _, b in chunks)
    assert "".join(b for _, b in chunks).count("def f") == 8  # nothing lost
