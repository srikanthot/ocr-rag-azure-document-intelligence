"""Offline search over a chunks file (SEARCH_BACKEND=local).

Implements the same interface as `AzureSearchClient.hybrid_search` so the API,
tests and CI run without Azure. Ranking is BM25; `relevance` is the
IDF-weighted share of query terms present in the chunk, which plays the role
the semantic reranker score plays on Azure.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from app.clients.search_client import SearchResult
from app.config import get_settings

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
STOP = set(
    "a an the of to and or is are was were be been in on at for with that this it as by from what which who how "
    "when where do does should i we you my our can have has used use me about there any often much many".split()
)
FILTER_RE = re.compile(r"manual_name eq '([^']+)'")
FALLBACK = Path("ingestion/sample_chunks.json")


def _stem(t: str) -> str:
    """Light suffix stripping: "checked"/"check", "readings"/"reading"."""
    if not t.isalpha() or len(t) <= 4:
        return t
    for suffix in ("ing", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3 and not t.endswith("ss"):
            t = t[: -len(suffix)]
            break
    return t[:-1] if t.endswith("e") and len(t) > 4 else t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN_RE.findall((text or "").lower()) if t not in STOP]


class LocalSearchClient:
    def __init__(self, chunks_path: str | Path | None = None):
        path = Path(chunks_path or get_settings().local_chunks_path)
        if not path.exists():
            logger.warning("%s not found; using %s", path, FALLBACK)
            path = FALLBACK
        self.chunks: list[dict] = json.loads(path.read_text(encoding="utf-8"))
        self.docs = [
            tokenize(f"{c.get('section_title') or ''} {c['content']} {c.get('image_caption') or ''}")
            for c in self.chunks
        ]
        self.sets = [set(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df = Counter(t for s in self.sets for t in s)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.idf_unknown = max(self.idf.values(), default=1.0) + 1.0
        self.tf = [Counter(d) for d in self.docs]

    def _bm25(self, q: list[str], i: int, k1: float = 1.5, b: float = 0.75) -> float:
        dl = len(self.docs[i])
        score = 0.0
        for t in q:
            f = self.tf[i].get(t, 0)
            if f:
                score += self.idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return score

    def _coverage(self, q: list[str], i: int) -> float:
        w = {t: self.idf.get(t, self.idf_unknown) for t in set(q)}
        return sum(v for t, v in w.items() if t in self.sets[i]) / (sum(w.values()) or 1.0)

    def hybrid_search(
        self, query: str, top_k: Optional[int] = None, filter_expression: Optional[str] = None
    ) -> list[SearchResult]:
        k = top_k or get_settings().top_k
        q = tokenize(query)
        if not q:
            return []
        manual = None
        if filter_expression:
            m = FILTER_RE.search(filter_expression)
            manual = m.group(1) if m else None
        scored = []
        for i, c in enumerate(self.chunks):
            if manual and c["manual_name"] != manual:
                continue
            s = self._bm25(q, i)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        out = []
        for s, i in scored[:k]:
            c = self.chunks[i]
            out.append(
                SearchResult(
                    id=c["id"],
                    manual_name=c["manual_name"],
                    page=c["page"],
                    chunk_id=c["chunk_id"],
                    content=c["content"],
                    section_title=c.get("section_title"),
                    image_caption=c.get("image_caption"),
                    score=round(s, 4),
                    relevance=round(self._coverage(q, i), 4),
                )
            )
        return out

    # the other two search modes map onto the same ranking offline
    vector_search = hybrid_search
    keyword_search = hybrid_search
