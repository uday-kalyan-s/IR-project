"""Contextualized exact lexical match (COIL) retrieval with a pretrained checkpoint.

The model class comes from the authors' repository in external/COIL/repo. Search is an
exact PyTorch version of their inverted-list scoring, so it needs neither torch-scatter
nor their Cython extension.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from .data import Paper, Query
from .project_types import RunResult
from .retrieval import BM25, fuse_rankings


_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT / "external" / "COIL" / "repo"
_DEFAULT_CHECKPOINT = _ROOT / "external" / "COIL" / "checkpoints" / "hn"
_TOKENIZER = "bert-base-uncased"
# The released passage model was trained with 16 query and 128 passage tokens. Tweets
# and title plus abstract are much longer, so both limits are raised here.
_QUERY_LENGTH = 128
_PAPER_LENGTH = 512
_DEPTH = 100
_RRF_K = 60
_METHODS = ("bm25", "coil_tok_only", "coil_cls_only", "coil_full", "bm25_coil_rrf_60")


def checkpoint_dir() -> Path:
    return Path(os.environ.get("COIL_CHECKPOINT") or _DEFAULT_CHECKPOINT)


def _checkpoint_files() -> list[Path]:
    folder = checkpoint_dir()
    files = [folder / "config.json", folder / "model.pt"]
    weights = [folder / name for name in ("model.safetensors", "pytorch_model.bin")]
    files.append(next((path for path in weights if path.is_file()), weights[-1]))
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"COIL checkpoint in {folder} is missing {', '.join(missing)}. Run python fetch_coil.py."
        )
    return files


def checkpoint_signature() -> str:
    """Hash the checkpoint so prediction cannot silently use different weights."""
    digest = hashlib.sha256()
    for path in _checkpoint_files():
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _upstream_classes():
    if not (_REPO / "modeling.py").is_file():
        raise RuntimeError(f"Missing the COIL repository in {_REPO}. See the COIL section of README.md.")
    # The upstream files import each other as top-level modules.
    sys.path.insert(0, str(_REPO))
    try:
        from arguments import ModelArguments
        from modeling import COIL
    finally:
        sys.path.remove(str(_REPO))
    return COIL, ModelArguments


def _load_model(device):
    import torch
    from transformers import AutoModel

    COIL, ModelArguments = _upstream_classes()
    _checkpoint_files()
    folder = checkpoint_dir()
    # weights_only prevents a downloaded checkpoint from executing code while loading.
    heads = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    if "tok_proj.weight" not in heads or "cls_proj.weight" not in heads:
        raise ValueError(f"model.pt lacks the COIL projection layers. Found keys: {sorted(heads)}")
    arguments = ModelArguments(
        model_name_or_path=str(folder),
        token_dim=heads["tok_proj.weight"].shape[0],
        cls_dim=heads["cls_proj.weight"].shape[0],
        token_norm_after="ln_tok.weight" in heads,
        cls_norm_after="ln_cls.weight" in heads,
        no_sep=True,
    )
    encoder, info = AutoModel.from_pretrained(folder, output_loading_info=True)
    missing = [key for key in info["missing_keys"] if not key.startswith("pooler.")]
    if missing:
        raise ValueError(f"The COIL checkpoint lacks {len(missing)} encoder weights, such as {missing[:3]}")
    model = COIL(encoder, arguments, None, None)
    expected = {key for key in model.state_dict() if not key.startswith("model.")}
    if set(heads) != expected:
        raise ValueError(f"model.pt keys {sorted(heads)} do not match the expected {sorted(expected)}")
    model.load_state_dict(heads, strict=False)
    return model.float().to(device).eval()


def _encode(model, tokenizer, texts: list[str], max_length: int, device, batch_size: int):
    """Yield token IDs, attention mask, CLS vectors, and token vectors for each batch."""
    import torch

    for start in range(0, len(texts), batch_size):
        features = tokenizer(
            texts[start : start + batch_size],
            truncation=True, max_length=max_length, padding=True, return_tensors="pt",
        ).to(device)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            cls, tokens = model.encode(**features)
        yield features["input_ids"], features["attention_mask"], cls.float(), tokens.float()


class InvertedIndex:
    """Document token vectors grouped by vocabulary ID."""

    def __init__(self, model, tokenizer, texts: list[str], device, batch_size: int) -> None:
        import torch

        ids, documents, vectors, cls_vectors = [], [], [], []
        offset = 0
        for input_ids, mask, cls, tokens in _encode(model, tokenizer, texts, _PAPER_LENGTH, device, batch_size):
            keep = mask.bool()
            keep[:, 0] = False  # CLS is matched separately.
            rows = torch.arange(offset, offset + len(input_ids), device=device).unsqueeze(1).expand_as(input_ids)
            ids.append(input_ids[keep].cpu())
            documents.append(rows[keep].cpu())
            vectors.append(tokens[keep].cpu())
            cls_vectors.append(cls)
            offset += len(input_ids)
            if offset % (batch_size * 20) == 0 or offset == len(texts):
                print(f"COIL encoded {offset:,}/{len(texts):,} papers", flush=True)

        all_ids = torch.cat(ids)
        order = torch.argsort(all_ids, stable=True)
        terms, counts = torch.unique_consecutive(all_ids[order], return_counts=True)
        ends = counts.cumsum(0)
        self.postings = {
            term: (end - count, end)
            for term, count, end in zip(terms.tolist(), counts.tolist(), ends.tolist(), strict=True)
        }
        self.documents = torch.cat(documents)[order].to(device)
        self.vectors = torch.cat(vectors)[order].to(device)
        self.cls = torch.cat(cls_vectors)
        self.size = len(texts)

    def token_scores(self, query_ids: list[int], query_vectors):
        """Sum, over query tokens, the best same-token dot product in each document."""
        scores = self.cls.new_zeros(self.size)
        for term, vector in zip(query_ids, query_vectors, strict=True):
            if term not in self.postings:
                continue
            start, end = self.postings[term]
            similarity = (self.vectors[start:end] @ vector).clamp_min(0)
            best = self.cls.new_zeros(self.size)
            best.scatter_reduce_(0, self.documents[start:end], similarity, reduce="amax")
            scores += best
        return scores


def _top(scores) -> list[int]:
    return scores.argsort(descending=True, stable=True)[:_DEPTH].tolist()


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
    methods = list(_METHODS) if variants is None else variants
    unknown = set(methods) - set(_METHODS)
    if unknown:
        raise ValueError(f"Unknown COIL variants: {', '.join(sorted(unknown))}")
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("COIL requires requirements-neural.txt to be installed.") from error

    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"COIL running on {target} with checkpoint {checkpoint_dir()}", flush=True)
    model = _load_model(target)
    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER)
    texts = [paper.text for paper in papers]
    bm25 = BM25(texts)
    index = InvertedIndex(model, tokenizer, texts, target, batch_size)

    rankings = {name: [] for name in _METHODS}
    candidates = []
    done = 0
    query_texts = [query.text for query in queries]
    for input_ids, mask, cls, tokens in _encode(model, tokenizer, query_texts, _QUERY_LENGTH, target, batch_size):
        for row, length in enumerate(mask.sum(1).tolist()):
            # Positions 1 to length - 2 leave out CLS and the final SEP.
            content = slice(1, length - 1)
            token = index.token_scores(input_ids[row, content].tolist(), tokens[row, content])
            whole = index.cls @ cls[row]
            full = _top(token + whole)
            lexical = bm25.rank(query_texts[done], _DEPTH)
            rankings["bm25"].append(lexical[:5])
            rankings["coil_tok_only"].append(_top(token)[:5])
            rankings["coil_cls_only"].append(_top(whole)[:5])
            rankings["coil_full"].append(full[:5])
            rankings["bm25_coil_rrf_60"].append(fuse_rankings([lexical, full], 5, _RRF_K))
            candidates.append(full)
            done += 1
        print(f"COIL ranked {done:,}/{len(queries):,} queries", flush=True)

    def uids(rows: list[list[int]]) -> list[list[str]]:
        return [[papers[position].uid for position in row] for row in rows]

    return RunResult(
        rankings={name: uids(rankings[name]) for name in methods},
        candidate_sets={"coil_full_top100": uids(candidates)},
    )
