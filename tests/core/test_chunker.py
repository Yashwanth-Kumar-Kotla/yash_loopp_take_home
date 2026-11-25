from core.rag.chunker import SourceDoc, chunk_markdown


def doc(body: str, tiers: list[str] | None = None) -> SourceDoc:
    return SourceDoc(
        slug="refunds",
        title="Refund Policy",
        doc_type="policy",
        applies_to_tiers=tiers or ["free", "pro", "enterprise"],  # type: ignore[arg-type]
        body=body,
    )


def sentences(n: int, word: str = "refund") -> str:
    return " ".join(f"Sentence {i} explains the {word} rule in plain detail for customers." for i in range(n))


def test_splits_on_h2_h3() -> None:
    body = (
        "## Pro Plan\n\nPro refunds are allowed.\n\n"
        "## Enterprise Plan\n\nEnterprise refunds are allowed.\n\n### Seats\n\nSeat add-ons too.\n\n"
        "## Free Plan\n\nNo refunds.\n"
    )
    chunks = chunk_markdown(doc(body))
    assert len(chunks) >= 3
    paths = [c.heading_path for c in chunks]
    assert "Refund Policy > Pro Plan" in paths
    assert "Refund Policy > Enterprise Plan > Seats" in paths


def test_embed_text_has_contextual_header() -> None:
    c = chunk_markdown(doc("## Pro Plan\n\nPro refunds are allowed.\n"))[0]
    assert c.embed_text.startswith("Refund Policy > Pro Plan\n\n")
    assert "Pro refunds are allowed." in c.content


def test_table_never_split() -> None:
    rows = "\n".join(f"| Row {i} | value {i} with some extra descriptive words here |" for i in range(20))
    table = "| Name | Value |\n|---|---|\n" + rows
    body = f"## Limits\n\n{sentences(25)}\n\n{table}\n\n{sentences(25)}\n"
    chunks = chunk_markdown(doc(body))
    holders = [c for c in chunks if "| Row 0 |" in c.content]
    assert len(holders) == 1
    assert "| Row 19 |" in holders[0].content


def test_numbered_list_never_split() -> None:
    steps = "\n".join(f"{i}. Step {i}: do the thing carefully and check the result." for i in range(1, 31))
    body = f"## Reset password\n\n{sentences(30)}\n\n{steps}\n\n{sentences(30)}\n"
    chunks = chunk_markdown(doc(body))
    holders = [c for c in chunks if "1. Step 1:" in c.content]
    assert len(holders) == 1
    assert "30. Step 30:" in holders[0].content


def test_long_section_respects_max() -> None:
    body = f"## Long\n\n{sentences(200)}\n"
    chunks = chunk_markdown(doc(body), max_tokens=450)
    assert len(chunks) > 1
    assert all(c.token_count <= 450 for c in chunks)


def test_overlap_present() -> None:
    body = f"## Long\n\n{sentences(200)}\n"
    chunks = chunk_markdown(doc(body), max_tokens=450, overlap=0.15)
    for a, b in zip(chunks, chunks[1:], strict=False):
        shared_sentences = [s for s in a.content.split(". ") if s and s in b.content]
        assert shared_sentences, "consecutive sub-chunks must share overlapping sentences"
        assert len(" ".join(shared_sentences)) / len(b.content) >= 0.10


def test_tier_marker_override() -> None:
    body = "## SLA\n\nGeneral SLA.\n\n## Premium support\n\n<!-- tiers: enterprise -->\nDedicated manager.\n"
    chunks = chunk_markdown(doc(body))
    premium = next(c for c in chunks if c.heading_path.endswith("Premium support"))
    general = next(c for c in chunks if c.heading_path.endswith("SLA"))
    assert premium.applies_to_tiers == ["enterprise"]
    assert general.applies_to_tiers == ["free", "pro", "enterprise"]
    assert "<!--" not in premium.content


def test_intro_before_first_heading_kept() -> None:
    chunks = chunk_markdown(doc("This policy covers refunds.\n\n## Pro\n\nPro text.\n"))
    assert chunks[0].heading_path == "Refund Policy"
    assert "This policy covers refunds." in chunks[0].content


def test_chunk_ids_stable_when_other_sections_change() -> None:
    """Fix #5: adding a section must not renumber the others (old citations must keep pointing right)."""
    before = chunk_markdown(doc("## Pro Plan\n\nPro text.\n\n## Enterprise Plan\n\nEnt text.\n"))
    after = chunk_markdown(
        doc("## New Intro\n\nHello.\n\n## Pro Plan\n\nPro text.\n\n## Enterprise Plan\n\nEnt text.\n")
    )
    ids_before = {c.heading_path: c.id for c in before}
    ids_after = {c.heading_path: c.id for c in after}
    for path, cid in ids_before.items():
        assert ids_after[path] == cid


def test_chunk_ids_readable_and_unique() -> None:
    body = f"## Pro Plan\n\n{sentences(200)}\n\n## Enterprise Plan\n\n### Seats\n\nSeat text.\n"
    chunks = chunk_markdown(doc(body))
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "refunds#pro-plan"
    assert ids[1] == "refunds#pro-plan~1"
    assert "refunds#enterprise-plan/seats" in ids


def test_duplicate_headings_get_unique_ids() -> None:
    chunks = chunk_markdown(doc("## FAQ\n\nOne.\n\n## FAQ\n\nTwo.\n"))
    assert len({c.id for c in chunks}) == 2
