from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import lancedb

from .documents import DocumentChunk

TABLE_NAME = "document_chunks"


class LanceVectorStore:
    def __init__(self, database_dir: Path) -> None:
        database_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(database_dir))
        self.table = self._open_table()

    def _open_table(self):
        try:
            if TABLE_NAME in self.db.table_names():
                return self.db.open_table(TABLE_NAME)
        except Exception:
            # A fresh database or a LanceDB version with a different listing API.
            try:
                return self.db.open_table(TABLE_NAME)
            except Exception:
                return None
        return None

    @property
    def is_empty(self) -> bool:
        if self.table is None:
            return True
        try:
            return len(self.table) == 0
        except Exception:
            return len(self.table.to_pandas()) == 0

    def upsert_chunks(
        self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("The number of chunks and vectors must match.")
        if not chunks:
            return

        source_id = chunks[0].source_id
        if any(chunk.source_id != source_id for chunk in chunks):
            raise ValueError("upsert_chunks accepts chunks from one source at a time.")

        rows: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            rows.append(
                {
                    "id": chunk.chunk_id,
                    "source_id": chunk.source_id,
                    "source_path": chunk.source_path,
                    "source_name": chunk.source_name,
                    "page": int(chunk.page),
                    "chunk_index": int(chunk.chunk_index),
                    "text": chunk.text,
                    "vector": [float(value) for value in vector],
                }
            )

        if self.table is None:
            self.table = self.db.create_table(TABLE_NAME, data=rows)
            return

        # Re-ingesting a file replaces its old chunks instead of duplicating them.
        self.table.delete(f"source_id = '{source_id}'")
        self.table.add(rows)

    def search(self, query_vector: Sequence[float], limit: int = 5) -> list[dict[str, Any]]:
        if self.table is None or self.is_empty:
            return []
        return self.table.search(list(query_vector)).limit(limit).to_list()

    def list_sources(self) -> list[dict[str, Any]]:
        if self.table is None or self.is_empty:
            return []
        frame = self.table.to_pandas()
        if frame.empty:
            return []
        grouped = frame.groupby(["source_id", "source_name", "source_path"], as_index=False).size()
        return grouped.to_dict(orient="records")

    def remove_source(self, source_id: str) -> int:
        if self.table is None:
            return 0
        before = len(self.table.to_pandas())
        self.table.delete(f"source_id = '{source_id}'")
        after = len(self.table.to_pandas())
        return before - after

    def clear(self) -> int:
        if self.table is None:
            return 0
        before = len(self.table.to_pandas())
        self.table.delete("id IS NOT NULL")
        return before
