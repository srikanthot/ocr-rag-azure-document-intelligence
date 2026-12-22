"""Offline answerer (LLM_PROVIDER=mock).

Reads the numbered sources from the prompt the RAG service builds and answers
with the sentences that best match the question, cited as [Source N]. It never
writes text that is not in a source, and answers "I don't know based on the
available manuals." when nothing matches, so the grounding and citation logic
behave exactly as with Azure OpenAI.
"""

from __future__ import annotations

import re

from app.clients.local_search import tokenize

SOURCE_RE = re.compile(r"\[Source (\d+): [^\]]*\]\n(.*?)(?=\n\n---\n\n\[Source |\n\nQUESTION:|\Z)", re.S)
QUESTION_RE = re.compile(r"QUESTION:\s*(.+?)\n", re.S)
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
NO_ANSWER = "I don't know based on the available manuals."


class ExtractiveChatClient:
    def chat_completion(self, messages: list[dict], temperature: float | None = None, max_tokens: int = 2000) -> str:
        prompt = messages[-1]["content"]
        qm = QUESTION_RE.search(prompt)
        question = qm.group(1).strip() if qm else prompt
        q = set(tokenize(question))
        best: list[tuple[float, int, str]] = []
        for num, body in SOURCE_RE.findall(prompt):
            for sent in SENT_RE.split(body):
                sent = sent.strip()
                toks = set(tokenize(sent))
                if len(sent) < 20 or not toks:
                    continue
                score = len(q & toks) / (len(q) or 1)
                if score > 0:
                    best.append((score, int(num), sent))
        if not best:
            return NO_ANSWER
        best.sort(key=lambda x: (-x[0], x[1]))
        top = best[0][0]
        picked = [f"{s.rstrip('.')}. [Source {n}]" for sc, n, s in best[:3] if sc >= top * 0.7]
        return " ".join(picked)

    def get_embedding(self, text: str) -> list[float]:
        raise RuntimeError("embeddings need Azure OpenAI; offline mode uses the local index instead")

    def get_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embeddings need Azure OpenAI; offline mode uses the local index instead")
