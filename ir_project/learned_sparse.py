"""SPLADE retrieval with cached document postings and lexical fusion."""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .data import Paper, Query, clean_tweet
from .project_types import RunResult
from .retrieval import BM25, fuse_rankings
from .workflow import read_json, write_json


MODEL_NAME = "naver/splade-cocondenser-ensembledistil"
MODEL_REVISION = "49cf4c7b0db5b870a401ddf5e2669993ef3699c7"
QUERY_MAX_LEN = 128
DOC_MAX_LEN = 512
DEPTH = 100
NUM_NEGATIVES = 2
NEGATIVE_DEPTH = 50
TRAINING = {
    "batch_size": 4,
    "accumulation": 4,
    "epochs": 2,
    "lr": 2e-5,
    "warmup_fraction": 0.1,
    "temperature": 0.05,
    "flops_q": 1e-4,
    "flops_d": 3e-4,
    "max_grad_norm": 1.0,
    "seed": 42,
}
RRF_SETTINGS = {
    "bm25_splade_rrf_60": ("splade_enriched", 60),
    "bm25_splade_rrf_20": ("splade_enriched", 20),
    "splade_meta_rrf_20": ("splade_text", 20),
    "splade_ft_meta_rrf_20": ("splade_ft", 20),
}
BLEND_SETTINGS = {
    "splade_meta_blend_0p6": ("splade_text", 0.6),
    "splade_meta_blend_0p5": ("splade_text", 0.5),
    "splade_ft_meta_blend_0p6": ("splade_ft", 0.6),
}
METHODS = (
    "bm25", "bm25_meta_clean", "splade_text", "splade_enriched",
    "bm25_splade_rrf_60", "bm25_splade_rrf_20", "splade_meta_rrf_20",
    "splade_meta_blend_0p6", "splade_meta_blend_0p5",
    "splade_ft", "splade_ft_meta_rrf_20", "splade_ft_meta_blend_0p6",
)
FAMILIES = {
    "bm25_splade_rrf_60": "bm25_splade_rrf",
    "bm25_splade_rrf_20": "bm25_splade_rrf",
    "splade_meta_blend_0p6": "splade_meta_blend",
    "splade_meta_blend_0p5": "splade_meta_blend",
    "splade_ft_meta_blend_0p6": "splade_ft_meta_blend",
}
SPARSE_METHODS = ("splade_text", "splade_enriched", "splade_ft")


def _texts_to_sparse_batch(model, tokenizer, texts: list[str], max_length: int, device):
    import torch

    features = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt",
    ).to(device)
    logits = model(**features).logits
    logits = logits.masked_fill(~features["attention_mask"].bool().unsqueeze(-1), 0.0)
    # The activation is monotone, so pooling first avoids a full-size float32 copy.
    pooled = logits.amax(dim=1).float().relu().log1p()
    special_ids = torch.tensor(tokenizer.all_special_ids, dtype=torch.long, device=device)
    return pooled.index_fill(1, special_ids, 0.0)


def _autocast(device):
    import torch

    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def _encode_splade(
    model, tokenizer, texts: list[str], max_length: int, device, batch_size: int,
) -> Iterator[np.ndarray]:
    import torch

    for start in range(0, len(texts), batch_size):
        with torch.inference_mode(), _autocast(device):
            feed = texts[start : start + batch_size]
            batch = _texts_to_sparse_batch(model, tokenizer, feed, max_length, device).cpu().numpy()
        yield batch


@dataclass
class SpladeIndex:
    """Term-indexed offsets into flat arrays of document IDs and weights."""

    size: int
    offsets: np.ndarray
    documents: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls, batches: Iterable[np.ndarray], size: int, vocab_size: int) -> SpladeIndex:
        term_chunks, document_chunks, weight_chunks = [], [], []
        start = 0
        for batch in batches:
            rows, terms = np.nonzero(batch > 0.0)
            term_chunks.append(terms)
            document_chunks.append((rows + start).astype(np.int32))
            weight_chunks.append(batch[rows, terms])
            start += len(batch)
        if not any(chunk.size for chunk in term_chunks):
            return cls(
                size,
                np.zeros(vocab_size + 1, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
            )
        terms = np.concatenate(term_chunks)
        order = np.argsort(terms, kind="stable")
        offsets = np.empty(vocab_size + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(np.bincount(terms, minlength=vocab_size), out=offsets[1:])
        return cls(size, offsets, np.concatenate(document_chunks)[order], np.concatenate(weight_chunks)[order])

    @classmethod
    def load(cls, path: Path, size: int, vocab_size: int) -> SpladeIndex | None:
        try:
            with np.load(path, allow_pickle=False) as cached:
                offsets = cached["offsets"]
                documents = cached["documents"]
                weights = cached["weights"]
        except (OSError, ValueError, EOFError, KeyError, BadZipFile, TypeError):
            return None
        if (
            offsets.shape != (vocab_size + 1,)
            or offsets.dtype != np.int64
            or documents.ndim != 1
            or documents.dtype != np.int32
            or weights.shape != documents.shape
            or weights.dtype != np.float32
            or offsets[0] != 0
            or offsets[-1] != len(documents)
            or np.any(offsets[1:] < offsets[:-1])
            or np.any((documents < 0) | (documents >= size))
            or np.any(~np.isfinite(weights) | (weights <= 0))
        ):
            return None
        return cls(size, offsets, documents, weights)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez(handle, offsets=self.offsets, documents=self.documents, weights=self.weights)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def scores(self, terms: np.ndarray, weights: np.ndarray) -> np.ndarray:
        scores = np.zeros(self.size, dtype=np.float32)
        for term, weight in zip(terms, weights, strict=True):
            start, end = self.offsets[term : term + 2]
            scores[self.documents[start:end]] += weight * self.weights[start:end]
        return scores

    def rank(self, terms: np.ndarray, weights: np.ndarray, depth: int) -> list[int]:
        return _top(self.scores(terms, weights), depth)


def _document_index(
    model, tokenizer, documents: list[str], cache_dir: Path, device, batch_size: int,
    checkpoint_id: str = MODEL_REVISION,
) -> SpladeIndex:
    digest = hashlib.sha256(b"splade-max-pool-postings-v1")
    for value in (MODEL_NAME, checkpoint_id, str(DOC_MAX_LEN), device.type, *documents):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    path = cache_dir / f"splade-{digest.hexdigest()}.npz"
    vocab_size = model.config.vocab_size
    cached = SpladeIndex.load(path, len(documents), vocab_size)
    if cached is not None:
        print(f"Loaded SPLADE postings for {len(documents):,} papers", flush=True)
        return cached

    print(f"Encoding {len(documents):,} papers with SPLADE", flush=True)
    batches = _encode_splade(model, tokenizer, documents, DOC_MAX_LEN, device, batch_size)
    index = SpladeIndex.build(batches, len(documents), vocab_size)
    index.save(path)
    return index


def _top(scores: np.ndarray, depth: int) -> list[int]:
    return np.argsort(-scores, kind="stable")[:depth].tolist()


def _normalize(scores: np.ndarray) -> np.ndarray:
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low) if high > low else np.zeros_like(scores)


def _blend_ranking(
    sparse_scores: np.ndarray, lexical_scores: np.ndarray,
    sparse_row: list[int], lexical_row: list[int], alpha: float,
) -> list[int]:
    candidates = np.union1d(sparse_row, lexical_row)
    scores = alpha * _normalize(sparse_scores[candidates]) + (1.0 - alpha) * _normalize(lexical_scores[candidates])
    return candidates[_top(scores, 5)].tolist()


def _load_splade(device, checkpoint: Path | None = None):
    try:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("SPLADE requires requirements-neural.txt and PyTorch.") from error

    source = MODEL_NAME if checkpoint is None else str(checkpoint)
    options = {"revision": MODEL_REVISION} if checkpoint is None else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **options)
    model = AutoModelForMaskedLM.from_pretrained(
        source, trust_remote_code=False, weights_only=True, **options,
    ).to(device)
    return model, tokenizer


def _fingerprint(payload) -> str:
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _negative_cache_path(papers: list[Paper], train: list[Query], cache_dir: Path) -> Path:
    digest = _fingerprint([
        "splade-hard-negatives-v1", MODEL_NAME, MODEL_REVISION, QUERY_MAX_LEN, DOC_MAX_LEN,
        NUM_NEGATIVES, NEGATIVE_DEPTH, [(paper.uid, paper.text, paper.enriched_text) for paper in papers],
        [(query.text, clean_tweet(query.text), query.gold) for query in train],
    ])
    return cache_dir / f"splade-negatives-{digest}.json"


def _read_hard_negatives(
    path: Path, papers: list[Paper], train: list[Query],
) -> list[list[int]] | None:
    try:
        cached = read_json(path)
    except (OSError, ValueError):
        return None
    rows = cached.get("rows") if isinstance(cached, dict) else None
    if not isinstance(rows, list) or len(rows) != len(train):
        return None
    uid_to_idx = {paper.uid: i for i, paper in enumerate(papers)}
    for query, row in zip(train, rows, strict=True):
        gold = uid_to_idx.get(query.gold)
        expected = NUM_NEGATIVES if gold is not None else 0
        if (
            not isinstance(row, list) or len(row) != expected
            or any(type(i) is not int or not 0 <= i < len(papers) or i == gold for i in row)
            or len(set(row)) != len(row)
        ):
            return None
    return rows


def _mine_hard_negatives(
    papers: list[Paper], train: list[Query], bm25_meta: BM25, splade_index: SpladeIndex,
    model, tokenizer, device, batch_size: int,
) -> list[list[int]]:
    uid_to_idx = {paper.uid: i for i, paper in enumerate(papers)}
    valid = [i for i, query in enumerate(train) if query.gold in uid_to_idx]
    texts = [clean_tweet(train[i].text) for i in valid]
    negatives: list[list[int]] = [[] for _ in train]
    print(f"Mining SPLADE and BM25 hard negatives for {len(valid):,} training tweets", flush=True)
    batches = _encode_splade(model, tokenizer, texts, QUERY_MAX_LEN, device, batch_size)
    for i, vector in enumerate(vector for batch in batches for vector in batch):
        row = valid[i]
        gold = uid_to_idx[train[row].gold]
        terms = np.flatnonzero(vector > 0.0)
        sparse = splade_index.rank(terms, vector[terms], NEGATIVE_DEPTH)
        lexical = bm25_meta.rank(texts[i], NEGATIVE_DEPTH)
        candidates = fuse_rankings([sparse, lexical], 2 * NEGATIVE_DEPTH)
        negatives[row] = [index for index in candidates if index != gold][:NUM_NEGATIVES]
    return negatives


def _checkpoint_ready(path: Path) -> bool:
    return (
        (path / "config.json").is_file()
        and (path / "tokenizer_config.json").is_file()
        and any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))
    )


def _training_loss(model, tokenizer, batch: list[tuple[str, int, list[int]]], documents: list[str], device):
    import torch

    positives = [positive for _, positive, _ in batch]
    doc_ids = positives + [negative for _, _, negatives in batch for negative in negatives]
    with _autocast(device):
        query_vectors = _texts_to_sparse_batch(model, tokenizer, [text for text, _, _ in batch], QUERY_MAX_LEN, device)
        doc_vectors = _texts_to_sparse_batch(model, tokenizer, [documents[i] for i in doc_ids], DOC_MAX_LEN, device)

    scores = (query_vectors @ doc_vectors.T) / TRAINING["temperature"]
    labels = torch.arange(len(batch), device=device)
    ids = torch.tensor(doc_ids, device=device)
    # A repeated gold paper elsewhere in the batch is a false negative for that query.
    same_paper = ids[: len(batch), None] == ids[None, :]
    # Keep every labeled positive visible even when all queries share the same gold paper.
    same_paper[labels, labels] = False
    scores = scores.masked_fill(same_paper, -torch.inf)
    flops = (
        TRAINING["flops_q"] * query_vectors.mean(dim=0).square().sum()
        + TRAINING["flops_d"] * doc_vectors.mean(dim=0).square().sum()
    )
    return torch.nn.functional.cross_entropy(scores, labels) + flops


def _fine_tune_splade(
    papers: list[Paper], train: list[Query], hard_negatives: list[list[int]], cache_dir: Path,
    device, *, allow_training: bool,
) -> Path:
    import torch
    from transformers import get_linear_schedule_with_warmup

    documents = [paper.text for paper in papers]
    digest = _fingerprint([
        "splade-finetune-v1", MODEL_NAME, MODEL_REVISION, QUERY_MAX_LEN, DOC_MAX_LEN, TRAINING, documents,
        [(query.text, clean_tweet(query.text), query.gold, [papers[i].uid for i in negatives])
         for query, negatives in zip(train, hard_negatives, strict=True)],
    ])
    target = cache_dir / f"splade_ft_{digest}"
    if _checkpoint_ready(target):
        print(f"Using fine-tuned SPLADE checkpoint {target.name}", flush=True)
        return target
    if not allow_training:
        raise RuntimeError("The fine-tuned SPLADE checkpoint is missing. Restore the dev run's cache before prediction.")

    uid_to_idx = {paper.uid: i for i, paper in enumerate(papers)}
    samples = [
        (clean_tweet(query.text), uid_to_idx[query.gold], negatives)
        for query, negatives in zip(train, hard_negatives, strict=True) if query.gold in uid_to_idx
    ]
    if not samples:
        raise ValueError("SPLADE fine-tuning requires training tweets with gold papers in the collection.")
    size, accumulation = TRAINING["batch_size"], TRAINING["accumulation"]
    steps_per_epoch = math.ceil(len(samples) / size)
    total_updates = TRAINING["epochs"] * math.ceil(steps_per_epoch / accumulation)
    rng = random.Random(TRAINING["seed"])
    torch.manual_seed(TRAINING["seed"])
    model, tokenizer = _load_splade(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["lr"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(TRAINING["warmup_fraction"] * total_updates), total_updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(TRAINING["epochs"]):
        rng.shuffle(samples)
        running_loss = 0.0
        for step in range(steps_per_epoch):
            group_start = step - step % accumulation
            group_size = min(accumulation, steps_per_epoch - group_start)
            batch = samples[step * size : (step + 1) * size]
            loss = _training_loss(model, tokenizer, batch, documents, device)
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite SPLADE training loss at epoch {epoch + 1}, batch {step + 1}.")
            running_loss += loss_value
            scaler.scale(loss / group_size).backward()
            del loss
            if step + 1 == group_start + group_size:
                previous_scale = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"SPLADE epoch {epoch + 1}/{TRAINING['epochs']} mean loss {running_loss / steps_per_epoch:.4f}", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as staging_dir:
        staging = Path(staging_dir) / "checkpoint"
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        try:
            staging.rename(target)
        except OSError:
            if not _checkpoint_ready(target):
                raise
    del scheduler, optimizer, model
    _clear_cuda(device)
    return target


def _clear_cuda(device) -> None:
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()


def _rank_sparse(
    model, tokenizer, texts: list[str], indexes: dict[str, SpladeIndex], device, batch_size: int,
    rankings: dict[str, list[list[int]]], lexical_scores: list[np.ndarray],
    blends: dict[str, tuple[str, float]],
) -> None:
    batches = _encode_splade(model, tokenizer, texts, QUERY_MAX_LEN, device, batch_size)
    for row, vector in enumerate(vector for batch in batches for vector in batch):
        terms = np.flatnonzero(vector > 0.0)
        weights = vector[terms]
        for method, index in indexes.items():
            scores = index.scores(terms, weights)
            top = _top(scores, DEPTH)
            rankings[method].append(top)
            for name, (source, alpha) in blends.items():
                if source == method:
                    rankings[name].append(_blend_ranking(
                        scores, lexical_scores[row], top, rankings["bm25_meta_clean"][row], alpha,
                    ))


def run(
    papers: list[Paper],
    queries: list[Query],
    *,
    train_queries: list[Query],
    variants: list[str] | None,
    cache_dir: Path,
    device: str | None,
    batch_size: int,
    profile: str,
) -> RunResult:
    if len(papers) < 5 or len({paper.uid for paper in papers}) != len(papers):
        raise ValueError("SPLADE requires at least five papers with unique IDs.")
    if batch_size < 1:
        raise ValueError("SPLADE batch size must be positive.")
    methods = list(METHODS if variants is None else variants)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown SPLADE variants: {', '.join(sorted(unknown))}")

    raw_queries = [query.text for query in queries]
    clean_queries = [clean_tweet(text) for text in raw_queries]
    fusion = {name: settings for name, settings in RRF_SETTINGS.items() if name in methods}
    blends = {name: settings for name, settings in BLEND_SETTINGS.items() if name in methods}
    sparse_methods = set(methods).intersection(SPARSE_METHODS)
    sparse_methods.update(source for source, _ in (*fusion.values(), *blends.values()))
    fine_tune = "splade_ft" in sparse_methods
    if fine_tune and not train_queries:
        raise ValueError("Fine-tuned SPLADE variants require the labeled training split.")

    documents = [paper.text for paper in papers]
    rankings: dict[str, list[list[int]]] = {name: [] for name in sparse_methods.union(blends)}
    if "bm25" in methods:
        baseline = BM25(documents)
        rankings["bm25"] = [baseline.rank(text, 5) for text in raw_queries]

    enriched = []
    if "bm25_meta_clean" in methods or "splade_enriched" in sparse_methods or fusion or blends or fine_tune:
        enriched = [paper.enriched_text for paper in papers]

    lexical = None
    lexical_scores: list[np.ndarray] = []
    if "bm25_meta_clean" in methods or fusion or blends or fine_tune:
        lexical = BM25(enriched)
        if blends:
            lexical_scores = [lexical.score(text) for text in clean_queries]
            rankings["bm25_meta_clean"] = [_top(scores, DEPTH) for scores in lexical_scores]
        elif "bm25_meta_clean" in methods or fusion:
            rankings["bm25_meta_clean"] = [lexical.rank(text, DEPTH) for text in clean_queries]

    if sparse_methods:
        try:
            import torch
            from packaging.version import Version
        except ImportError as error:
            raise RuntimeError("SPLADE requires requirements-neural.txt and PyTorch.") from error

        if Version(torch.__version__) < Version("2.6"):
            raise RuntimeError(
                f"The pinned SPLADE .bin checkpoint requires PyTorch 2.6 or newer. Found {torch.__version__}."
            )
        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"SPLADE running on {target} with {MODEL_NAME}", flush=True)

        hard_negatives = None
        negative_path = None
        if fine_tune:
            negative_path = _negative_cache_path(papers, train_queries, cache_dir)
            hard_negatives = _read_hard_negatives(negative_path, papers, train_queries)
            if hard_negatives is None and variants is not None:
                raise RuntimeError("The SPLADE hard-negative cache is missing. Restore the dev run's cache before prediction.")

        mine = negative_path is not None and hard_negatives is None
        zero_shot = {
            name: texts for name, texts in (("splade_text", documents), ("splade_enriched", enriched))
            if name in sparse_methods
        }
        if zero_shot or mine:
            model, tokenizer = _load_splade(target)
            model.eval()
            indexes = {
                name: _document_index(model, tokenizer, texts, cache_dir, target, batch_size)
                for name, texts in zero_shot.items()
            }
            if mine:
                text_index = indexes.get("splade_text")
                if text_index is None:
                    text_index = _document_index(model, tokenizer, documents, cache_dir, target, batch_size)
                hard_negatives = _mine_hard_negatives(
                    papers, train_queries, lexical, text_index, model, tokenizer, target, batch_size,
                )
                cache_dir.mkdir(parents=True, exist_ok=True)
                write_json(negative_path, {"rows": hard_negatives})
            if indexes:
                _rank_sparse(model, tokenizer, clean_queries, indexes, target, batch_size, rankings, lexical_scores, blends)
            del model
            _clear_cuda(target)

        if fine_tune:
            checkpoint = _fine_tune_splade(
                papers, train_queries, hard_negatives, cache_dir, target, allow_training=variants is None,
            )
            model, tokenizer = _load_splade(target, checkpoint)
            model.eval()
            index = _document_index(model, tokenizer, documents, cache_dir, target, batch_size, checkpoint.name)
            _rank_sparse(
                model, tokenizer, clean_queries, {"splade_ft": index}, target, batch_size, rankings, lexical_scores, blends,
            )
            del model
            _clear_cuda(target)

    for name, (source, k) in fusion.items():
        rankings[name] = [
            fuse_rankings([lexical_row, sparse_row], 5, k=k)
            for lexical_row, sparse_row in zip(rankings["bm25_meta_clean"], rankings[source], strict=True)
        ]

    def uids(rows: list[list[int]], depth: int) -> list[list[str]]:
        return [[papers[i].uid for i in row[:depth]] for row in rows]

    return RunResult(
        rankings={name: uids(rankings[name], 5) for name in methods},
        families={name: FAMILIES[name] for name in methods if name in FAMILIES},
        candidate_sets={
            f"{name}_top{DEPTH}": uids(rankings[name], DEPTH)
            for name in ("bm25_meta_clean", *SPARSE_METHODS)
            if name in rankings
        },
    )
