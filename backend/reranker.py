"""Log-probability reranker via OpenAI Chat Completions.

Re-scores the top-N hits from hybrid retrieval by asking the LLM to
judge each (query, chunk) pair with a single "Ja/Nein" token and
reading the log-probability of the affirmative first token as the
relevance score.  This reuses the answer-generation model instead of a
separate cross-encoder, so no extra model needs to be hosted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from backend.retriever import Hit

if TYPE_CHECKING:
    from openai.resources.chat.completions import Completions


@dataclass(frozen=True)
class RerankResult:
    hits: list[Hit]
    below_threshold: bool


_RERANK_PROMPT = (
    "Ist folgender Textabschnitt relevant für diese Frage?\n\n"
    "Frage: {query}\n\nText: {text}\n\n"
    "Antworte nur mit 'Ja' oder 'Nein'."
)

# Match affirmative/negative first tokens across tokenizers. Some emit a
# leading space-marker (▁); some split "Nein" into a "Ne" prefix token.
_JA_TOKENS = frozenset({"ja", "yes", "▁ja", "▁yes"})
_NEIN_TOKENS = frozenset({"nein", "no", "ne", "▁nein", "▁no", "▁ne"})


@dataclass
class LogProbReranker:
    """Reranker that scores hits via log-probs from a chat completion API."""

    completions: Completions
    model: str
    threshold: float = 0.3

    def rerank(self, *, query: str, hits: list[Hit], top_k: int = 5) -> RerankResult:
        if not hits:
            return RerankResult(hits=[], below_threshold=False)

        scored = sorted(
            (
                Hit(
                    chunk_id=h.chunk_id,
                    score=self._score(query, h.text),
                    text=h.text,
                    metadata=h.metadata,
                )
                for h in hits
            ),
            key=lambda h: h.score,
            reverse=True,
        )
        top_pool = scored[:top_k]

        if top_pool[0].score < self.threshold:
            return RerankResult(hits=[], below_threshold=True)

        return RerankResult(
            hits=[h for h in top_pool if h.score >= self.threshold],
            below_threshold=False,
        )

    def _score(self, query: str, text: str) -> float:
        response = self.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": _RERANK_PROMPT.format(query=query, text=text),
                }
            ],
            stream=False,
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=5,
        )
        choice = response.choices[0]
        if not choice.logprobs or not choice.logprobs.content:
            return 0.0

        # Normalize over the Ja/Nein probability mass so unrelated tokens in
        # the top-logprobs don't dilute the score.
        p_ja = 0.0
        p_nein = 0.0
        for token_lp in choice.logprobs.content[0].top_logprobs:
            tok = token_lp.token.strip().lower()
            if tok in _JA_TOKENS:
                p_ja = math.exp(token_lp.logprob)
            elif tok in _NEIN_TOKENS:
                p_nein = math.exp(token_lp.logprob)

        denom = p_ja + p_nein
        return p_ja / denom if denom > 0 else 0.0
