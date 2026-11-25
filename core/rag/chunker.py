"""Structure-aware hierarchical chunker for support-policy markdown (spec §6.2).

1. Split at H2/H3 headings: each policy section is a self-contained rule.
2. Sections over max_tokens are split on paragraph, then sentence boundaries, with ~15% sentence overlap.
3. Tables and lists are atomic: never split, because a half table produces wrong answers.
4. Each chunk's embed_text carries a contextual header "Title > H2 > H3".
5. Tier applicability is inherited from the doc and can be overridden per section
   with a "<!-- tiers: pro,enterprise -->" marker.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import tiktoken
import yaml
from pydantic import BaseModel

from core.config.rules import TIERS, Tier

_ENC = tiktoken.get_encoding("o200k_base")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_TIER_MARKER = re.compile(r"^\s*<!--\s*tiers:\s*([a-z,\s]+)-->\s*$", re.I)
_LIST_ITEM = re.compile(r"^\s*(\d+[.)]|[-*+])\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


class SourceDoc(BaseModel):
    slug: str
    title: str
    doc_type: str
    applies_to_tiers: list[Tier]
    body: str
    version: str = "1"
    effective_date: str = "2026-01-01"


class Chunk(BaseModel):
    doc_slug: str
    ordinal: int
    anchor: str  # stable, derived from the heading path (fix #5), e.g. "enterprise-plan/seats~1"
    heading_path: str
    content: str
    embed_text: str
    token_count: int
    applies_to_tiers: list[Tier]

    @property
    def id(self) -> str:
        return f"{self.doc_slug}#{self.anchor}"


_SLUG = re.compile(r"[^a-z0-9]+")


def _slug(text: str) -> str:
    return _SLUG.sub("-", text.lower()).strip("-") or "section"


def _anchor(path: list[str], part: int, taken: set[str]) -> str:
    """Stable chunk anchor: heading path below the title, plus "~n" for the n-th split part of a section.
    Editing or adding OTHER sections never changes it, so citations in old conversations stay valid."""
    base = "/".join(_slug(p) for p in path[1:]) or "intro"
    anchor = base if part == 0 else f"{base}~{part}"
    candidate, n = anchor, 2
    while candidate in taken:  # duplicate headings in one document
        candidate, n = f"{anchor}-{n}", n + 1
    taken.add(candidate)
    return candidate


def parse_doc(path: Path | str) -> SourceDoc:
    text = Path(path).read_text()
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing frontmatter")
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm)
    return SourceDoc(
        slug=meta["slug"],
        title=meta["title"],
        doc_type=meta["doc_type"],
        applies_to_tiers=meta["applies_to_tiers"],
        body=body.strip() + "\n",
        version=str(meta.get("version", "1")),
        effective_date=str(meta["effective_date"]),
    )


@dataclass
class _Block:
    text: str
    atomic: bool  # tables and lists


@dataclass
class _Section:
    path: list[str]
    tiers: list[Tier]
    blocks: list[_Block] = field(default_factory=list)


def _blocks(lines: list[str]) -> list[_Block]:
    out: list[_Block] = []
    buf: list[str] = []
    kind = ""

    def flush() -> None:
        nonlocal buf, kind
        if buf:
            out.append(_Block("\n".join(buf).strip(), atomic=kind in ("table", "list")))
        buf, kind = [], ""

    for line in lines:
        if not line.strip():
            # A blank line ends paragraphs and tables. A list may continue after a blank line.
            if kind != "list":
                flush()
            continue
        if line.lstrip().startswith("|"):
            line_kind = "table"
        elif _LIST_ITEM.match(line) or (kind == "list" and line.startswith((" ", "\t"))):
            line_kind = "list"
        else:
            line_kind = "para"
        if line_kind != kind:
            flush()
            kind = line_kind
        buf.append(line)
    flush()
    return [b for b in out if b.text]


def _sections(doc: SourceDoc) -> list[_Section]:
    sections: list[_Section] = []
    path: list[str] = [doc.title]
    current = _Section(path=list(path), tiers=list(doc.applies_to_tiers))
    lines: list[str] = []

    def close() -> None:
        current.blocks = _blocks(lines)
        if current.blocks:
            sections.append(current)

    for line in doc.body.splitlines():
        h = _HEADING.match(line)
        if h and len(h.group(1)) in (2, 3):
            close()
            level = len(h.group(1))
            path = path[: level - 1] + [h.group(2)]  # level 2 → [title, h2]; level 3 → [title, h2, h3]
            if level == 3 and len(path) < 3:
                path = [doc.title, h.group(2)]
            current = _Section(path=list(path), tiers=list(doc.applies_to_tiers))
            lines = []
            continue
        if h and len(h.group(1)) == 1:
            continue  # H1 duplicates the title
        m = _TIER_MARKER.match(line)
        if m:
            tiers = [t.strip() for t in m.group(1).split(",") if t.strip()]
            current.tiers = [cast(Tier, t) for t in tiers if t in TIERS]
            continue
        lines.append(line)
    close()
    return sections


def _units(blocks: list[_Block], max_tokens: int) -> list[_Block]:
    """Break oversized paragraphs into sentence units; atomic blocks stay whole."""
    units: list[_Block] = []
    for b in blocks:
        if b.atomic or count_tokens(b.text) <= max_tokens // 3:
            units.append(b)
        else:
            units.extend(_Block(s, atomic=False) for s in _SENTENCE_SPLIT.split(b.text) if s.strip())
    return units


def _pack(units: list[_Block], max_tokens: int, overlap: float) -> list[str]:
    chunks: list[list[_Block]] = []
    cur: list[_Block] = []
    cur_tokens = 0
    overlap_budget = int(max_tokens * overlap)
    for u in units:
        t = count_tokens(u.text)
        if cur and cur_tokens + t > max_tokens:
            chunks.append(cur)
            # Carry trailing non-atomic units as overlap into the next chunk.
            carry: list[_Block] = []
            carry_tokens = 0
            for prev in reversed(cur):
                pt = count_tokens(prev.text)
                if prev.atomic or carry_tokens + pt > overlap_budget:
                    break
                carry.insert(0, prev)
                carry_tokens += pt
            if carry_tokens + t > max_tokens:
                carry, carry_tokens = [], 0
            cur, cur_tokens = carry, carry_tokens
        cur.append(u)
        cur_tokens += t
    if cur:
        chunks.append(cur)
    return [_join(c) for c in chunks]


def _join(units: list[_Block]) -> str:
    out = ""
    for u in units:
        if not out:
            out = u.text
        elif u.atomic or "\n" in u.text:
            out += "\n\n" + u.text
        else:
            out += ("\n\n" if out.endswith(("|", "\n")) else " ") + u.text
    return out


def chunk_markdown(doc: SourceDoc, max_tokens: int = 450, overlap: float = 0.15) -> list[Chunk]:
    chunks: list[Chunk] = []
    taken: set[str] = set()
    for section in _sections(doc):
        heading_path = " > ".join(section.path)
        whole = "\n\n".join(b.text for b in section.blocks)
        pieces = (
            [whole]
            if count_tokens(whole) <= max_tokens
            else _pack(_units(section.blocks, max_tokens), max_tokens, overlap)
        )
        for part, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    doc_slug=doc.slug,
                    ordinal=len(chunks),
                    anchor=_anchor(section.path, part, taken),
                    heading_path=heading_path,
                    content=piece,
                    embed_text=f"{heading_path}\n\n{piece}",
                    token_count=count_tokens(piece),
                    applies_to_tiers=section.tiers,
                )
            )
    return chunks
