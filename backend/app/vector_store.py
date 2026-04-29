from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

@dataclass
class VectorRecord:
    id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any]

class InMemoryVectorStore:
    def __init__(self):
        self.records: Dict[str, VectorRecord] = {}

    def clear(self):
        self.records.clear()

    def upsert(self, records: List[VectorRecord]):
        for record in records:
            self.records[record.id] = record

    def count(self) -> int:
        return len(self.records)

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.records:
            return []
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        scored = []
        for record in self.records.values():
            denom = query_norm * np.linalg.norm(record.embedding)
            score = 0.0 if denom == 0 else float(np.dot(query_vec, record.embedding) / denom)
            scored.append({
                'id': record.id,
                'text': record.text,
                'metadata': record.metadata,
                'score': score,
            })
        scored.sort(key=lambda row: row['score'], reverse=True)
        return scored[:top_k]
