"""Markdown-aware recursive chunking with code block preservation.

Splits on markdown headers first, then recursively splits large sections.
Never splits inside code blocks. The default target and overlap are below.
"""

import re
from dataclasses import dataclass

# Approximate tokens as words * 1.3 (conservative for technical content)
TOKENS_PER_WORD = 1.3
DEFAULT_CHUNK_TOKENS = 256   # autoresearch optimized (was 512)
DEFAULT_OVERLAP_RATIO = 0.35  # autoresearch optimized (was 0.25)

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

# Bump whenever chunk boundaries, headings or the source type (a new
# `PUBLISHED_KINDS` entry) change for an UNCHANGED file. The fingerprint cannot
# carry this (upgrading must never force a rebuild), so the index marker records
# the revision its rows were indexed under and one full rescan re-indexes the
# files whose rows differ. Revision 1 is everything before the
# fenced-heading fix; 3 re-checks the source types that a revision 2 index can
# still have wrong (2.1.0 recorded 2 whether or not healing them had worked).
CHUNKER_REVISION = 3


@dataclass
class Chunk:
    text: str
    heading: str  # nearest parent heading
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * TOKENS_PER_WORD)


def _heading_is_dropped(heading: str, patterns: list) -> bool:
    """True when `heading` matches any already-COMPILED `drop_headings`
    pattern. `re.search`, not `match`, so a pattern need not be anchored —
    the maintainer's own patterns (chunker.drop_headings in config.py)
    typically are anchored themselves."""
    return any(p.search(heading) for p in patterns)


def _find_code_blocks(text: str) -> list[tuple[int, int]]:
    """Return (start, end) char offsets of fenced code blocks.

    A line-state scan, not a pairing of fence lines: a fence opens with three
    or more backticks or tildes (indented at most three spaces) and closes only
    with the same character, at least as many times, and nothing after it but
    whitespace. So a shorter run, or the other character, inside a block is
    code, not its end. An unclosed block runs to EOF."""
    blocks = []
    open_start = None
    fence_char = ""
    fence_len = 0
    pos = 0
    for line in text.split("\n"):
        end = pos + len(line)             # the newline that ends this line, or EOF
        body = line.rstrip("\r")
        if open_start is None:
            m = FENCE_RE.match(body)
            # A backtick fence's info string cannot hold a backtick (that is inline code).
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                open_start, fence_char, fence_len = pos, m.group(1)[0], len(m.group(1))
        else:
            m = FENCE_RE.match(body)
            if (m and m.group(1)[0] == fence_char and len(m.group(1)) >= fence_len
                    and not m.group(2).strip()):
                blocks.append((open_start, end))
                open_start = None
        pos = end + 1
    if open_start is not None:
        blocks.append((open_start, len(text)))
    return blocks


def _is_inside_code_block(pos: int, code_blocks: list[tuple[int, int]]) -> bool:
    return any(start <= pos <= end for start, end in code_blocks)


def _find_headings(text: str, code_blocks: list[tuple[int, int]]) -> list[re.Match]:
    """Heading matches outside fenced code. A '#' line inside a fence is code (a
    shell comment): it must neither split the section nor name a chunk that
    `drop_headings` could then discard."""
    return [m for m in HEADING_RE.finditer(text) if not _is_inside_code_block(m.start(), code_blocks)]


def _split_respecting_code_blocks(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    code_blocks: list[tuple[int, int]],
    base_offset: int = 0,
) -> list[tuple[str, int, int]]:
    """Split text into chunks, never breaking inside code blocks.

    Returns list of (chunk_text, char_start, char_end) relative to original doc.
    """
    # The coarsest separator that occurs: paragraphs, lines, sentences, words.
    sep = next((s for s in ("\n\n", "\n", ". ", " ") if s in text), None)
    if sep is None or _estimate_tokens(text) <= max_tokens:
        return [(text, base_offset, base_offset + len(text))]

    chunks, current, current_start = [], [], base_offset
    for part in text.split(sep):
        if current and _estimate_tokens(sep.join(current + [part])) > max_tokens:
            chunk_text = sep.join(current)
            chunk_end = current_start + len(chunk_text)     # already absolute: never add base_offset again
            if not _is_inside_code_block(chunk_end, code_blocks):       # inside one, keep accumulating
                chunks.append((chunk_text, current_start, chunk_end))
                # Overlap: include last N tokens worth of text
                overlap_chars = int(overlap_tokens / TOKENS_PER_WORD * 5)  # rough char estimate
                overlap_text = chunk_text[max(0, len(chunk_text) - overlap_chars):]
                current, current_start = [overlap_text], chunk_end - len(overlap_text)
        current.append(part)
    chunk_text = sep.join(current)
    chunks.append((chunk_text, current_start, current_start + len(chunk_text)))
    return chunks


def chunk_markdown(
    text: str,
    max_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    drop_headings: list[str] | None = None,
) -> list[Chunk]:
    """Chunk markdown text respecting headers and code blocks.

    Strategy:
    1. Split on markdown headers (each section becomes a candidate chunk)
    2. If a section exceeds max_tokens, recursively split on paragraph boundaries
    3. Never split inside fenced code blocks
    4. Apply overlap between chunks

    `drop_headings`: raw regex pattern strings (chunker.drop_headings in
    config.py — corpus policy, e.g. generated run-telemetry sections, not a
    quality knob). Compiled ONCE here, never per section. A section whose
    HEADING matches any pattern is dropped entirely, before it ever becomes a
    Chunk — surviving sections keep their text/heading/order unchanged and
    are simply renumbered contiguously. Empty/None (the default) changes
    nothing.
    """
    if not text.strip():
        return []

    drop_patterns = [re.compile(p) for p in drop_headings] if drop_headings else []

    code_blocks = _find_code_blocks(text)
    overlap_tokens = int(max_tokens * overlap_ratio)

    # Find all headings and their positions
    headings = _find_headings(text, code_blocks)

    if not headings:
        # No headings — split the whole text
        raw_chunks = _split_respecting_code_blocks(
            text, max_tokens, overlap_tokens, code_blocks
        )
        return [
            Chunk(
                text=t.strip(),
                heading="(no heading)",
                chunk_index=i,
                char_start=s,
                char_end=e,
                token_count=_estimate_tokens(t),
            )
            for i, (t, s, e) in enumerate(raw_chunks)
            if t.strip()
        ]

    # Split into sections by heading
    sections = []
    for i, match in enumerate(headings):
        heading_text = match.group(2).strip()
        section_start = match.start()
        section_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        section_text = text[section_start:section_end]
        sections.append((heading_text, section_text, section_start))

    # Include any text before the first heading
    if headings[0].start() > 0:
        preamble = text[: headings[0].start()]
        if preamble.strip():
            sections.insert(0, ("(preamble)", preamble, 0))

    # Merge tiny sections (heading-only, <10 tokens) into the next section
    MIN_SECTION_TOKENS = 10
    merged_sections = []
    pending_prefix = ""
    pending_start = 0
    for i, (heading, section_text, section_start) in enumerate(sections):
        if _estimate_tokens(section_text) < MIN_SECTION_TOKENS and i + 1 < len(sections):
            if not pending_prefix:
                pending_start = section_start  # remember the FIRST tiny section's start
            pending_prefix += section_text + "\n"
            continue
        if pending_prefix:
            section_text = pending_prefix + section_text
            section_start = pending_start
            pending_prefix = ""
        merged_sections.append((heading, section_text, section_start))
    sections = merged_sections

    # Corpus-policy filter: drop whole sections whose heading matches a
    # configured pattern (generated run-telemetry, not real knowledge) before
    # any of them become chunks — dropped text never reaches hashing,
    # embedding or FTS.
    if drop_patterns:
        sections = [s for s in sections if not _heading_is_dropped(s[0], drop_patterns)]

    # Chunk each section: one that fits comes back whole
    all_chunks = []
    for heading, section_text, section_start in sections:
        for t, s, e in _split_respecting_code_blocks(
                section_text, max_tokens, overlap_tokens, code_blocks, section_start):
            if t.strip():
                all_chunks.append(
                    Chunk(
                        text=t.strip(),
                        heading=heading,
                        chunk_index=len(all_chunks),
                        char_start=s,
                        char_end=e,
                        token_count=_estimate_tokens(t),
                    )
                )
    return all_chunks
