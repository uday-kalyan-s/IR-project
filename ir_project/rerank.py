"""Select an evidence sentence and score tweet–paper pairs locally."""

import math
import re

from .retrieval import tokenize


_SENTENCE_BREAK = re.compile(r"(?P<punct>[.!?]+)[\"'”’)\]}]*\s+|\r?\n[ \t]*\r?\n")
_ABBREVIATION = re.compile(
    r"(?<!\w)(?:dr|prof|figs?|eqs?|refs?|nos?|approx|vs|spp?|e\.g|i\.e|et\s+al)\.$",
    re.IGNORECASE,
)
_TITLE_INITIAL = re.compile(r"(?<!\w)(?:Dr|Prof)\.\s+(?:[A-Z]\.\s+)*[A-Z]\.$")
_INITIALISM = re.compile(r"(?<!\w)(?:[A-Z]\.)+$")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n")


def sentences(text: str) -> list[str]:
    """Split an abstract at punctuation and paragraph breaks."""
    result = []
    start = 0

    for boundary in _SENTENCE_BREAK.finditer(text):
        if boundary.group("punct") == "." and not _PARAGRAPH_BREAK.search(boundary[0]):
            period_end = boundary.end("punct")
            following = text[boundary.end():boundary.end() + 1]
            if _ABBREVIATION.search(text, endpos=period_end):
                continue
            if _TITLE_INITIAL.search(text, endpos=period_end):
                continue
            if following.islower() and _INITIALISM.search(text, endpos=period_end):
                continue

        sentence = text[start:boundary.end()].strip()
        if sentence:
            result.append(sentence)
        start = boundary.end()

    tail = text[start:].strip()
    if tail:
        result.append(tail)
    return result


def select_evidence(query: str, candidate_sentences: list[str], idf: dict[str, float]) -> str:
    """Return the earliest sentence with maximal IDF-weighted query overlap."""
    query_weights = {token: idf.get(token, 0.0) for token in tokenize(query)}

    def overlap(sentence: str) -> float:
        words = set(tokenize(sentence))
        return sum(weight for token, weight in query_weights.items() if token in words)

    return max(candidate_sentences, key=overlap, default="")


class PairScorer:
    """Score pairs with a one-logit cross-encoder loaded on demand."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 384,
    ):
        if batch_size < 1 or max_length < 1:
            raise ValueError("Batch size and maximum sequence length must be positive.")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return raw relevance logits in input order."""
        if not pairs:
            return []

        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(
                    "Cross-encoder reranking requires sentence-transformers and PyTorch. "
                    "Install the project's neural dependencies before running it."
                ) from error

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
                trust_remote_code=False,
            )

        logits = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=lambda values: values,
            convert_to_numpy=True,
        )
        if logits.shape == (len(pairs), 1):
            logits = logits[:, 0]
        if logits.shape != (len(pairs),):
            raise ValueError(f"Cross-encoder must return one logit per pair, got shape {logits.shape}.")

        scores = logits.tolist()
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Cross-encoder returned non-finite relevance scores.")
        return scores
