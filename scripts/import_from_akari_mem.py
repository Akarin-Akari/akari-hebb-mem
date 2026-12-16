"""Export all memories from akari-mem SQLite DB and import into Hebb Mind."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

AKARI_DB = Path("/Users/akari/Developer/AI-Tools-Windows-20261103/mcp-akari-mem-mcp/akari-mem-mcp/mac-data/akari-mem.db")
EXPORT_JSON = Path("/Users/akari/Developer/AI-Tools-Windows-20261103/hebb-mind/akari_mem_export.json")
HEBB_CONFIG = Path("/Users/akari/.hebb/hebb.json")
MAX_CONTENT_LEN = 9800


def parse_tags(raw_tags: str | None, project: str | None) -> list[str]:
    tags: list[str] = []
    if project and project.strip():
        tags.append(project.strip())
    if raw_tags:
        for t in raw_tags.replace("，", ",").split(","):
            t = t.strip()
            if t and t not in tags:
                tags.append(t)
    return tags


def split_long_content(title: str, text: str) -> list[str]:
    full = f"# {title}\n\n{text}" if title.strip() else text
    if len(full) <= MAX_CONTENT_LEN:
        return [full]
    # Split text into chunks that fit with header
    chunks: list[str] = []
    header_budget = len(title) + 30
    chunk_size = MAX_CONTENT_LEN - header_budget
    parts = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    total = len(parts)
    for idx, part in enumerate(parts, start=1):
        chunks.append(f"# {title} (Part {idx}/{total})\n\n{part}")
    return chunks


def main() -> None:
    os.environ["HEBB_HOME"] = "/Users/akari/.hebb"
    os.environ["HF_HUB_CACHE"] = "/Users/akari/Developer/AI-Tools-Windows-20261103/models"
    os.environ["HF_HUB_OFFLINE"] = "1"

    # 1. Export from akari-mem
    conn = sqlite3.connect(str(AKARI_DB))
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM memories ORDER BY id ASC").fetchall()]
    conn.close()

    EXPORT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Export] Exported {len(rows)} memories to {EXPORT_JSON}", flush=True)

    # 2. Import into Hebb Mind
    from hebb import HebbMind

    t0 = time.time()
    imported_records = 0
    split_count = 0
    failed = 0

    with HebbMind(config_path=HEBB_CONFIG) as hc:
        # Check existing to prevent accidental duplicates
        _, existing_total = hc.list(limit=1)
        if existing_total > 0:
            print(f"[Warn] Hebb Mind already has {existing_total} memories. Skipping import to avoid duplicates.", flush=True)
            sys.exit(0)

        print(f"[Hebb] Initialized with embedder={hc.settings.embedding_model} ({hc.settings.embedding_dim}d)", flush=True)

        for idx, row in enumerate(rows, start=1):
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            if not title and not text:
                continue

            tags = parse_tags(row.get("tags"), row.get("project"))
            contents = split_long_content(title, text)
            if len(contents) > 1:
                split_count += 1

            for part_idx, content in enumerate(contents, start=1):
                try:
                    mem = hc.add(
                        content,
                        partition="mem_semantic",
                        importance=8.0,
                        tags=tags,
                        metadata={
                            "extra": {
                                "akari_mem_id": row["id"],
                                "original_project": row.get("project") or "",
                                "original_source": row.get("source") or "manual",
                                "original_created_at": row.get("created_at") or "",
                                "original_updated_at": row.get("updated_at") or "",
                                "part": f"{part_idx}/{len(contents)}" if len(contents) > 1 else "1/1",
                            }
                        },
                        source="akari-mem-import",
                    )
                    if tags and hc._knowledge_graph is not None:
                        hc._knowledge_graph.update_from_tags(tags, mem.id)
                    imported_records += 1
                except Exception as exc:
                    failed += 1
                    print(f"[Error] Failed row id={row['id']}: {exc}", flush=True)

            if idx % 50 == 0 or idx == len(rows):
                elapsed = time.time() - t0
                print(
                    f"[Progress] {idx}/{len(rows)} source rows -> {imported_records} hebb records "
                    f"({elapsed:.1f}s elapsed, failed={failed})",
                    flush=True,
                )

        if hc._knowledge_graph is not None:
            hc._knowledge_graph.save()
            kg_nodes = hc._knowledge_graph.graph.number_of_nodes()
            kg_edges = hc._knowledge_graph.graph.number_of_edges()
        else:
            kg_nodes, kg_edges = 0, 0

        _, final_total = hc.list(limit=1)
        elapsed = time.time() - t0
        print(
            f"[Done] Finished in {elapsed:.1f}s | Source={len(rows)} | "
            f"Hebb total={final_total} (split={split_count}, failed={failed}) | "
            f"KG nodes={kg_nodes}, edges={kg_edges}",
            flush=True,
        )


if __name__ == "__main__":
    main()
