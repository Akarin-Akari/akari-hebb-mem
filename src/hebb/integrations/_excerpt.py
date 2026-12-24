"""Shared progressive-disclosure excerpt extraction for memory hook injection."""

from __future__ import annotations

import re

_DEFAULT_MAX_ITEM_CHARS = 2500
_DEFAULT_HEAD_PREVIEW_CHARS = 450
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]{2,}|[一-鿿]{2,6}")


def extract_progressive_excerpt(
    content: str,
    query: str = "",
    max_chars: int = _DEFAULT_MAX_ITEM_CHARS,
    head_preview_chars: int = _DEFAULT_HEAD_PREVIEW_CHARS,
) -> tuple[str, bool]:
    """Return ``(excerpt, truncated)`` using head + query-matched window for long memories.

    When ``content`` exceeds ``max_chars``, preserves a head preview and locates
    the best query-matched anchor window deeper in the body (prioritizing query
    tokens not already visible in the head preview, longest first, so specific
    anchors like ``QUANTUM_ANCHOR_7788`` are never severed).

    Args:
        content: Full memory text.
        query: Search query used to anchor the excerpt window.
        max_chars: Maximum character budget for the returned excerpt.
        head_preview_chars: Preferred length of the leading head preview.

    Returns:
        Tuple ``(excerpt, truncated)`` where ``truncated`` is ``True`` iff
        ``content`` exceeded ``max_chars``.
    """
    if len(content) <= max_chars:
        return content, False

    head_len = min(head_preview_chars, max_chars // 3)
    tail_budget = max_chars - head_len - 32
    raw_tokens = [t for t in _QUERY_TOKEN_RE.findall(query) if len(t) >= 2]
    best_pos = -1
    if raw_tokens and tail_budget > 200:
        head_lower = content[:head_len].lower()
        search_region = content[head_len:].lower()
        novel = sorted(
            (t for t in raw_tokens if t.lower() not in head_lower),
            key=len,
            reverse=True,
        )
        ordered_tokens = [*novel, *[t for t in raw_tokens if t.lower() in head_lower]]
        for tok in ordered_tokens:
            pos = search_region.find(tok.lower())
            if pos != -1:
                best_pos = head_len + pos
                break

    if best_pos == -1 or best_pos <= head_len + 100:
        cut = content.rfind("\n", head_len, max_chars)
        slice_end = cut if cut > head_len else max_chars
        return content[:slice_end].rstrip(), True

    head_cut = content.rfind("\n", 0, head_len)
    head = content[: head_cut if head_cut > head_len // 2 else head_len].rstrip()
    win_start = max(head_len, best_pos - tail_budget // 3)
    nl_start = content.find("\n", win_start, best_pos)
    if nl_start != -1:
        win_start = nl_start + 1
    win_end = min(len(content), win_start + tail_budget)
    nl_end = content.rfind("\n", best_pos, win_end)
    if nl_end > win_start + 100:
        win_end = nl_end
    snippet = content[win_start:win_end].strip()
    return f"{head}\n...\n{snippet}", True


def format_truncation_hint(total_chars: int, mem_id: str = "") -> str:
    """Format the standard progressive-disclosure footer hinting ``get_memory``."""
    id_str = f" id={mem_id}" if mem_id else ""
    return f"\n[truncated: {total_chars} chars total;{id_str} — call get_memory if full text needed]"
