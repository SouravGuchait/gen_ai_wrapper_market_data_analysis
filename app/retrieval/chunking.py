from dataclasses import dataclass

from app.retrieval.schemas import ChunkingConfig, ChunkMetadata, LoadedDocument, PreparedChunk

_FENCE = "```"
_MAX_HEADING_LEVEL = 6


@dataclass(frozen=True)
class _Heading:
    level: int
    title: str


@dataclass(frozen=True)
class _Fence:
    text: str
    next_index: int


@dataclass(frozen=True)
class _Section:
    heading_path: str
    units: tuple[str, ...]


@dataclass
class _ParseState:
    stack: list[tuple[int, str]]
    sections: list[_Section]
    units: list[str]
    paragraph: list[str]
    index: int


class MarkdownChunker:
    def __init__(self, config: ChunkingConfig) -> None:
        self._config: ChunkingConfig = config

    def split(self, document: LoadedDocument) -> list[PreparedChunk]:
        title = document.document_name
        prepared: list[PreparedChunk] = []
        ordinal = 0
        for section in _collect_sections(document.text):
            for body in _chunk_section(section, self._config):
                ordinal += 1
                chunk_id = f"{document.document_id}#{ordinal:04d}"
                heading_path = section.heading_path
                section_name = _section_name(heading_path, title)
                text = _format_chunk(title, heading_path, body)
                prepared.append(
                    PreparedChunk(
                        document_id=document.document_id,
                        chunk_id=chunk_id,
                        text=text,
                        metadata=ChunkMetadata(
                            document_id=document.document_id,
                            chunk_id=chunk_id,
                            document_name=title,
                            source_type=document.source_type,
                            source_path=document.source_path,
                            section=section_name,
                            heading_path=heading_path,
                            document_version=document.content_hash[:12],
                            content_hash=document.content_hash,
                            access_scope=document.access_scope,
                            updated_at=document.updated_at,
                            content=text,
                            document_type=document.document_type,
                        ),
                    )
                )
        return prepared


def _collect_sections(text: str) -> list[_Section]:
    lines = text.splitlines()
    state = _ParseState(stack=[], sections=[], units=[], paragraph=[], index=0)
    while state.index < len(lines):
        _advance(lines, state)
    _flush_paragraph(state.paragraph, state.units)
    _store_section(state.sections, state.stack, state.units)
    return state.sections


def _advance(lines: list[str], state: _ParseState) -> None:
    fence = _read_fence(lines, state.index)
    if fence is not None:
        _flush_paragraph(state.paragraph, state.units)
        state.paragraph = []
        state.units.append(fence.text)
        state.index = fence.next_index
        return
    heading = _parse_heading(lines[state.index])
    if heading is not None:
        _flush_paragraph(state.paragraph, state.units)
        state.paragraph = []
        _store_section(state.sections, state.stack, state.units)
        state.units = []
        state.stack = _update_stack(state.stack, heading)
        state.index += 1
        return
    if lines[state.index].strip() == "":
        _flush_paragraph(state.paragraph, state.units)
        state.paragraph = []
        state.index += 1
        return
    state.paragraph.append(lines[state.index])
    state.index += 1


def _chunk_section(section: _Section, config: ChunkingConfig) -> list[str]:
    packed: list[str] = []
    current = ""
    for unit in section.units:
        current = _append_unit(current, unit, config.chunk_size, packed)
    if current.strip() != "":
        packed.append(current.strip())
    return _apply_overlap(packed, config.overlap)


def _append_unit(current: str, unit: str, size: int, packed: list[str]) -> str:
    stripped = unit.strip()
    if current == "":
        return _fit_or_pack(stripped, size, packed)
    candidate = f"{current}\n\n{stripped}"
    if len(candidate) <= size:
        return candidate
    packed.append(current)
    return _fit_or_pack(stripped, size, packed)


def _fit_or_pack(text: str, size: int, packed: list[str]) -> str:
    if len(text) <= size:
        return text
    packed.extend(_split_oversized(text, size))
    return ""


def _split_oversized(text: str, size: int) -> list[str]:
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > size:
        cut = remaining.rfind("\n", 0, size)
        if cut < 1:
            cut = size
        piece = remaining[:cut].strip()
        if piece != "":
            parts.append(piece)
        remaining = remaining[cut:].lstrip()
    if remaining != "":
        parts.append(remaining)
    return parts


def _apply_overlap(bodies: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(bodies) <= 1:
        return bodies
    overlapped = [bodies[0]]
    for body in bodies[1:]:
        tail = overlapped[-1][-overlap:]
        overlapped.append(f"{tail}\n{body}")
    return overlapped


def _read_fence(lines: list[str], index: int) -> _Fence | None:
    if not lines[index].lstrip().startswith(_FENCE):
        return None
    closing = index + 1
    while closing < len(lines) and not lines[closing].lstrip().startswith(_FENCE):
        closing += 1
    end = closing + 1 if closing < len(lines) else len(lines)
    return _Fence(text="\n".join(lines[index:end]), next_index=end)


def _parse_heading(line: str) -> _Heading | None:
    stripped = line.strip()
    level = _heading_level(stripped)
    if level < 1 or level > _MAX_HEADING_LEVEL or len(stripped) <= level:
        return None
    title = stripped[level:].strip()
    if stripped[level] not in " \t" or title == "":
        return None
    return _Heading(level=level, title=title)


def _heading_level(stripped: str) -> int:
    level = 0
    for char in stripped:
        if char != "#":
            break
        level += 1
    return level


def _update_stack(stack: list[tuple[int, str]], heading: _Heading) -> list[tuple[int, str]]:
    kept = [item for item in stack if item[0] < heading.level]
    kept.append((heading.level, heading.title))
    return kept


def _store_section(
    sections: list[_Section],
    stack: list[tuple[int, str]],
    units: list[str],
) -> None:
    cleaned = tuple(unit for unit in units if unit.strip() != "")
    if len(cleaned) == 0:
        return
    sections.append(_Section(heading_path=_heading_path(stack), units=cleaned))


def _flush_paragraph(paragraph: list[str], units: list[str]) -> None:
    if len(paragraph) == 0:
        return
    units.append("\n".join(paragraph))


def _heading_path(stack: list[tuple[int, str]]) -> str:
    return " > ".join(item[1] for item in stack)


def _section_name(heading_path: str, title: str) -> str:
    if heading_path == "":
        return title
    return heading_path.split(" > ")[-1]


def _format_chunk(title: str, heading_path: str, body: str) -> str:
    header = f"# {title}"
    if heading_path != "":
        header = f"{header}\n## {heading_path}"
    return f"{header}\n\n{body}".strip()
