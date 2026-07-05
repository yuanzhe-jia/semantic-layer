"""Lightweight vector store and RAG retrieval for candidate mapping rules.

Implements the Candidate Rule Retrieval stage described in the paper:
- Encodes refined telemetry conditions into dense embeddings
- Uses sentence-transformers for dense vector search
- Complements with BM25 keyword matching
- Each indexed unit is a key-value condition (not an entire event)
- Combines both scores via weighted linear fusion
- Translates retrieved conditions into SQL-like predicates
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class IndexedCondition:
    condition_id: int
    event_id: int
    event_name: str
    key: str
    value: str
    text: str
    embedding: list[float] | None = None


class BM25Ranker:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: list[str] = []
        self.doc_freq: Counter[str] = Counter()
        self.avg_doc_len: float = 0.0
        self._fitted = False

    def fit(self, documents: list[str]) -> None:
        self.documents = documents
        self.avg_doc_len = sum(len(d) for d in documents) / max(len(documents), 1)

        for doc in documents:
            tokens = self._tokenize(doc)
            self.doc_freq.update(set(tokens))

        self._fitted = True

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        return [t for t in tokens if len(t) > 1]

    def get_score(self, query: str, doc_index: int) -> float:
        if not self._fitted:
            return 0.0

        query_tokens = self._tokenize(query)
        doc = self.documents[doc_index]
        doc_tokens = self._tokenize(doc)
        doc_len = len(doc_tokens)
        tf = Counter(doc_tokens)

        score = 0.0
        N = len(self.documents)

        for token in query_tokens:
            if token not in tf:
                continue
            df = self.doc_freq.get(token, 0)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
            tf_val = tf[token]
            numerator = tf_val * (self.k1 + 1)
            denominator = tf_val + self.k1 * (1 - self.b + self.b * doc_len / max(self.avg_doc_len, 1))
            score += idf * (numerator / denominator)

        return score


class LightweightVectorStore:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self._model: Any = None
        self._conditions: list[IndexedCondition] = []
        self._embeddings: list[list[float]] = []
        self._bm25 = BM25Ranker()
        self._fitted = False

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                f"sentence-transformers/{self.embedding_model_name}"
            )
        return self._model

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def build_index(self, tracking_logs: list[dict[str, Any]]) -> None:
        conditions: list[IndexedCondition] = []
        condition_id = 0

        for log in tracking_logs:
            event_id = log.get("event_id", 0)
            event_name = log.get("event_name", "")
            tags = log.get("event_tags", {})

            for key, value in tags.items():
                if value is None or str(value).strip() == "":
                    continue
                text = f"{key}: {value}"
                conditions.append(
                    IndexedCondition(
                        condition_id=condition_id,
                        event_id=event_id,
                        event_name=event_name,
                        key=key,
                        value=str(value),
                        text=text,
                    )
                )
                condition_id += 1

        self._conditions = conditions

        if conditions:
            model = self._load_model()
            texts = [c.text for c in conditions]
            embeddings = model.encode(texts, convert_to_tensor=False, normalize_embeddings=True)
            self._embeddings = [emb.tolist() if hasattr(emb, "tolist") else list(emb) for emb in embeddings]

            self._bm25.fit(texts)
            self._fitted = True

    def search(
        self,
        query: str,
        top_k: int = 20,
        dense_weight: float = 0.7,
        bm25_weight: float = 0.3,
    ) -> list[tuple[IndexedCondition, float]]:
        if not self._fitted or not self._conditions:
            return []

        model = self._load_model()
        query_embedding = model.encode([query], convert_to_tensor=False, normalize_embeddings=True)[0]
        query_emb_list = query_embedding.tolist() if hasattr(query_embedding, "tolist") else list(query_embedding)

        dense_scores: list[float] = []
        for emb in self._embeddings:
            dense_scores.append(self._cosine_similarity(query_emb_list, emb))

        bm25_scores: list[float] = []
        for i in range(len(self._conditions)):
            bm25_scores.append(self._bm25.get_score(query, i))

        def normalize(scores: list[float]) -> list[float]:
            if not scores:
                return []
            max_s = max(scores)
            min_s = min(scores)
            if max_s == min_s:
                return [0.5] * len(scores)
            return [(s - min_s) / (max_s - min_s) for s in scores]

        norm_dense = normalize(dense_scores)
        norm_bm25 = normalize(bm25_scores)

        fused = [
            dense_weight * d + bm25_weight * b
            for d, b in zip(norm_dense, norm_bm25)
        ]

        ranked = sorted(
            enumerate(fused),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        return [(self._conditions[i], score) for i, score in ranked]


def conditions_to_sql_rules(
    conditions: list[tuple[IndexedCondition, float]],
    tracking_logs: list[dict[str, Any]],
) -> list[str]:
    event_id_to_log: dict[int, dict[str, Any]] = {
        e.get("event_id", 0): e for e in tracking_logs
    }

    event_conditions: dict[int, list[tuple[str, str]]] = {}
    for cond, _ in conditions:
        eid = cond.event_id
        if eid not in event_conditions:
            event_conditions[eid] = []
        event_conditions[eid].append((cond.key, cond.value))

    rules = []
    for eid, key_vals in event_conditions.items():
        event = event_id_to_log.get(eid)
        if not event:
            continue
        event_name = event.get("event_name", "")

        parts = [f"'eventName' = '{event_name}'"]
        for key, value in key_vals:
            op = "LIKE" if "*" in value or "%" in value else "="
            val = value.replace("*", "%")
            parts.append(f"('{key}' {op} '{val}')")

        rule = " AND ".join(parts)
        rules.append(rule)

    return rules


def retrieve_candidate_rules(
    business_feature: str,
    vector_store: LightweightVectorStore,
    tracking_logs: list[dict[str, Any]],
    top_k: int = 20,
    description: str = "",
) -> list[str]:
    query = business_feature
    if description:
        query = f"{business_feature}: {description}"

    results = vector_store.search(query, top_k=top_k)

    expanded_results = []
    seen_event_ids: set[int] = set()
    for cond, score in results:
        if cond.event_id not in seen_event_ids:
            expanded_results.append((cond, score))
            seen_event_ids.add(cond.event_id)

    return conditions_to_sql_rules(expanded_results, tracking_logs)
