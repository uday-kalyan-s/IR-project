"""Reimplementation of the Deep Retrieval system for CheckThat! 2025 Task 4b.

Sager, Kamaraj, Grewe and Stadelmann. "Deep Retrieval at CheckThat! 2025: Identifying
Scientific Papers from Implicit Social Media Mentions via Hybrid Retrieval and
Re-Ranking." CLEF 2025 working notes, https://arxiv.org/abs/2505.23250

The authors did not release code, so this follows the paper's description:

1. BM25 over lowercased text with punctuation removed, tokenized into BPE subwords.
   Top 30 papers. The paper profile drops hashtags and the small profile keeps their words.
2. Dense retrieval with INF-Retriever (last-token pooling, cosine similarity). Top 100.
   The paper profile first fine-tunes it on the training tweets with LoRA and the
   multiple negatives ranking loss, using the hyperparameters in the paper's Appendix B.
3. The union of both candidate sets, rescored from scratch by a cross-encoder. Top 5.

Profiles:
- paper: INF-Retriever-v1 (7B) fine-tuned, bge-reranker-v2-gemma. Needs a large GPU; the
  authors trained on two A100s.
- small: INF-Retriever-v1-1.5B without fine-tuning and bge-reranker-v2-m3, inputs capped
  at 1,024 tokens. Sized for a GPU with about 6 GB.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import Paper, Query
from .project_types import RunResult
from .retrieval import BM25, _cache_embeddings, _cache_path, _read_embeddings


@dataclass(frozen=True)
class Settings:
    retriever: str
    retriever_revision: str
    max_length: int
    fine_tune: bool
    reranker: str
    reranker_revision: str
    reranker_kind: str  # "cross" for a classification head, "llm" for a Yes-logit LLM reranker
    rerank_length: int
    dtype: str
    lexical_depth: int = 30
    dense_depth: int = 100


PROFILES = {
    "paper": Settings(
        retriever="infly/inf-retriever-v1",
        retriever_revision="6c5b3f3156c0a705e30608f8ef6375d965b0f18f",
        max_length=8192,
        fine_tune=True,
        reranker="BAAI/bge-reranker-v2-gemma",
        reranker_revision="1787044f8b6fb740a9de4557c3a12377f84d9e17",
        reranker_kind="llm",
        rerank_length=1024,
        dtype="bfloat16",
    ),
    "small": Settings(
        retriever="infly/inf-retriever-v1-1.5b",
        retriever_revision="476f2840b314cce3ef5a1de240012069c55687fa",
        max_length=1024,
        fine_tune=False,
        reranker="BAAI/bge-reranker-v2-m3",
        reranker_revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        reranker_kind="cross",
        rerank_length=1024,
        dtype="float16",
    ),
}
METHODS = ("bm25", "bm25_bpe", "dense", "rerank")

# Appendix B: LoRA on q and v projections of layers 20-27, r=8, alpha=32, dropout 0.1;
# AdamW at 1e-5, 20 warmup steps then cosine decay, batch 4 with 16 accumulation steps,
# gradient clipping at 1.0, two epochs.
LORA = {"r": 8, "lora_alpha": 32, "lora_dropout": 0.1, "target_modules": ["q_proj", "v_proj"],
        "layers_to_transform": list(range(20, 28))}
TRAINING = {"learning_rate": 1e-5, "warmup_steps": 20, "batch_size": 4, "accumulation": 16,
            "epochs": 2, "max_grad_norm": 1.0, "scale": 20.0, "seed": 42}

# The paper names BPE but not which vocabulary; GPT-2's is used here.
_BPE = "gpt2"
_HASHTAG = re.compile(r"#\w+")
_PUNCTUATION = re.compile(r"[^\w\s%]|_")


class SubwordBM25:
    """BM25 over BPE subwords after lexical normalization."""

    def __init__(self, texts: list[str], *, keep_hashtags: bool = True) -> None:
        from tokenizers import Tokenizer

        self.keep_hashtags = keep_hashtags
        self.tokenizer = Tokenizer.from_pretrained(_BPE)
        self.bm25 = BM25([self._terms(text) for text in texts])

    def _terms(self, text: str) -> str:
        text = text.lower()
        if not self.keep_hashtags:
            text = _HASHTAG.sub(" ", text)
        text = _PUNCTUATION.sub(" ", text)
        # Each subword ID becomes one alphanumeric term for the shared BM25 tokenizer.
        return " ".join(f"b{index}" for index in self.tokenizer.encode(text).ids)

    def rank(self, query: str, depth: int) -> list[int]:
        return self.bm25.rank(self._terms(query), depth)


def _device(device: str | None):
    import torch

    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _dtype(settings: Settings, device):
    import torch

    return getattr(torch, settings.dtype) if device.type == "cuda" else torch.float32


def _free_memory() -> None:
    """Return GPU memory after the caller has deleted its model references."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_bidirectional(encoder) -> None:
    """Let every token attend to every other token, as INF-Retriever was trained.

    The model's own code differs from the built-in Qwen2 only in using a non-causal
    attention mask, but it was written for transformers 4.x and fails to load on 5.x.
    """
    from transformers.masking_utils import create_bidirectional_mask

    if set(getattr(encoder.config, "layer_types", ["full_attention"])) != {"full_attention"}:
        raise ValueError("Expected full attention in every INF-Retriever layer")
    for module in encoder.modules():
        if hasattr(module, "is_causal"):
            module.is_causal = False
    causal_forward = encoder.forward

    def forward(input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = encoder.embed_tokens(input_ids)
        if not isinstance(attention_mask, dict):
            # A prepared mask mapping makes Qwen2 skip building its causal mask.
            attention_mask = {"full_attention": create_bidirectional_mask(
                config=encoder.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            )}
        return causal_forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)

    encoder.forward = forward


def _append_eos(tokenizer) -> None:
    """Match the model's tokenizer, which ends every input with <|endoftext|> for pooling."""
    from tokenizers.processors import TemplateProcessing

    eos, eos_id = tokenizer.eos_token, tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("The INF-Retriever tokenizer has no end-of-text token")
    if tokenizer("test")["input_ids"][-1] == eos_id:
        return
    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single=f"$A {eos}", pair=f"$A {eos} $B {eos}", special_tokens=[(eos, eos_id)],
    )
    if tokenizer("test")["input_ids"][-1] != eos_id:
        raise ValueError("Could not make the tokenizer append <|endoftext|>")


def _load_retriever(settings: Settings, device, adapter: Path | None):
    from sentence_transformers import SentenceTransformer

    # The built-in Qwen2 classes are used instead of the repository's own code, then
    # patched to behave like it. The revision is pinned.
    model = SentenceTransformer(
        settings.retriever, revision=settings.retriever_revision, trust_remote_code=False,
        device=str(device), model_kwargs={"dtype": _dtype(settings, device)},
    )
    _make_bidirectional(model[0].auto_model)
    _append_eos(model[0].tokenizer)
    model.max_seq_length = settings.max_length
    if adapter is not None:
        from peft import PeftModel

        model[0].auto_model = PeftModel.from_pretrained(model[0].auto_model, adapter).to(device)
    return model


def _features(model, texts: list[str], device) -> dict:
    module = model[0]
    tokenize = getattr(module, "tokenize", None) or getattr(module, "preprocess")
    return {key: value.to(device) for key, value in tokenize(texts).items() if hasattr(value, "to")}


def _fine_tune(settings: Settings, papers: list[Paper], train: list[Query], device, cache_dir: Path) -> Path:
    """Train LoRA adapters once and cache them for the predict stage."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    if not train:
        raise ValueError("The paper profile needs the training split")
    text_by_uid = {paper.uid: paper.text for paper in papers}
    key = hashlib.sha256(json.dumps(
        [asdict(settings), LORA, TRAINING, [(query.text, query.gold) for query in train]],
    ).encode("utf-8")).hexdigest()[:16]
    target = cache_dir / f"inf_retriever_lora_{key}"
    if (target / "adapter_config.json").is_file():
        print(f"Using fine-tuned adapter {target}", flush=True)
        return target

    model = _load_retriever(settings, device, None)
    prompt = model.prompts.get("query", "")
    transformer = model[0]
    transformer.auto_model = get_peft_model(transformer.auto_model, LoraConfig(bias="none", **LORA))
    try:
        transformer.auto_model.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    except (AttributeError, ValueError, TypeError) as error:
        print(f"Gradient checkpointing unavailable ({error}); training without it", flush=True)
    transformer.auto_model.print_trainable_parameters()

    pairs = [(prompt + query.text, text_by_uid[query.gold]) for query in train]
    size, accumulation = TRAINING["batch_size"], TRAINING["accumulation"]
    batches_per_epoch = len(pairs) // size
    total_steps = TRAINING["epochs"] * math.ceil(batches_per_epoch / accumulation)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=TRAINING["learning_rate"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, TRAINING["warmup_steps"], total_steps)
    rng = random.Random(TRAINING["seed"])
    torch.manual_seed(TRAINING["seed"])
    model.train()
    for epoch in range(TRAINING["epochs"]):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        running = 0.0
        for batch in range(batches_per_epoch):
            rows = [pairs[i] for i in order[batch * size : (batch + 1) * size]]
            queries = model(_features(model, [row[0] for row in rows], device))["sentence_embedding"]
            documents = model(_features(model, [row[1] for row in rows], device))["sentence_embedding"]
            # Multiple negatives ranking loss: other documents in the batch are negatives.
            scores = TRAINING["scale"] * queries.float() @ documents.float().T
            loss = torch.nn.functional.cross_entropy(scores, torch.arange(len(rows), device=device))
            (loss / accumulation).backward()
            running += loss.item()
            if (batch + 1) % accumulation == 0 or batch + 1 == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(parameters, TRAINING["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (batch + 1) % (accumulation * 10) == 0:
                print(f"Epoch {epoch + 1} batch {batch + 1:,}/{batches_per_epoch:,} "
                      f"loss {running / (accumulation * 10):.4f}", flush=True)
                running = 0.0

    cache_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=cache_dir, suffix=".tmp"))
    try:
        transformer.auto_model.save_pretrained(staging)
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    del model, transformer, optimizer, scheduler, parameters
    _free_memory()
    print(f"Saved fine-tuned adapter to {target}", flush=True)
    return target


def _dense(settings: Settings, papers: list[Paper], queries: list[Query], adapter: Path | None,
           device, batch_size: int, cache_dir: Path) -> list[list[int]]:
    model = _load_retriever(settings, device, adapter)
    model.eval()
    options = {"batch_size": batch_size, "convert_to_numpy": True, "normalize_embeddings": True,
               "show_progress_bar": True}
    texts = [paper.text for paper in papers]
    label = f"{settings.retriever}@{settings.retriever_revision}:{settings.max_length}:{adapter.name if adapter else 'base'}"
    path = _cache_path(cache_dir, label, "", texts)
    documents = _read_embeddings(path, len(texts))
    if documents is None:
        print(f"Encoding {len(texts):,} papers with {settings.retriever}", flush=True)
        documents = np.asarray(model.encode(texts, **options), dtype=np.float32)
        _cache_embeddings(path, documents)
    prompt = model.prompts.get("query", "")
    encoded = np.asarray(model.encode([query.text for query in queries], prompt=prompt, **options), dtype=np.float32)
    del model
    _free_memory()
    rankings = []
    for start in range(0, len(encoded), 256):
        scores = encoded[start : start + 256] @ documents.T
        rankings.extend(np.argsort(-scores, axis=1, kind="stable")[:, : settings.dense_depth].tolist())
    return rankings


class Reranker:
    def __init__(self, settings: Settings, device) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.settings, self.device = settings, device
        self.tokenizer = AutoTokenizer.from_pretrained(settings.reranker, revision=settings.reranker_revision)
        load = AutoModelForCausalLM if settings.reranker_kind == "llm" else AutoModelForSequenceClassification
        self.model = load.from_pretrained(
            settings.reranker, revision=settings.reranker_revision, dtype=_dtype(settings, device),
        ).to(device).eval()
        if settings.reranker_kind == "llm":
            # The score is read at the last position, so padding must go on the left.
            self.tokenizer.padding_side = "left"
            # Prompt format from the bge-reranker-v2-gemma model card.
            prompt = ("Given a query A and a passage B, determine whether the passage contains an answer "
                      "to the query by providing a prediction of either 'Yes' or 'No'.")
            self.prompt = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            self.separator = self.tokenizer("\n", add_special_tokens=False)["input_ids"]
            self.yes = self.tokenizer("Yes", add_special_tokens=False)["input_ids"][0]
        self.torch = torch

    def _llm_batch(self, pairs: list[tuple[str, str]]):
        tokenizer, length = self.tokenizer, self.settings.rerank_length
        items = []
        for query, passage in pairs:
            query_ids = tokenizer(f"A: {query}", add_special_tokens=False, max_length=length * 3 // 4,
                                  truncation=True)["input_ids"]
            passage_ids = tokenizer(f"B: {passage}", add_special_tokens=False, max_length=length,
                                    truncation=True)["input_ids"]
            item = tokenizer.prepare_for_model(
                [tokenizer.bos_token_id] + query_ids, self.separator + passage_ids,
                truncation="only_second", max_length=length, padding=False,
                return_attention_mask=False, return_token_type_ids=False, add_special_tokens=False,
            )
            item["input_ids"] = item["input_ids"] + self.separator + self.prompt
            item["attention_mask"] = [1] * len(item["input_ids"])
            items.append(item)
        return tokenizer.pad(items, padding=True, pad_to_multiple_of=8, return_tensors="pt")

    def score(self, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        scores = [0.0] * len(pairs)
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            batch = [pairs[i] for i in chunk]
            if self.settings.reranker_kind == "llm":
                features = self._llm_batch(batch)
            else:
                features = self.tokenizer(
                    [query for query, _ in batch], [passage for _, passage in batch],
                    truncation=True, max_length=self.settings.rerank_length, padding=True, return_tensors="pt",
                )
            features = {key: value.to(self.device) for key, value in features.items()}
            with self.torch.inference_mode():
                logits = self.model(**features, return_dict=True).logits
            values = logits[:, -1, self.yes] if self.settings.reranker_kind == "llm" else logits.view(-1)
            for index, value in zip(chunk, values.float().tolist(), strict=True):
                scores[index] = value
            if (start // batch_size) % 200 == 0:
                print(f"Reranked {start + len(chunk):,}/{len(pairs):,} pairs", flush=True)
        return scores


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
    keep_hashtags: bool | None = None,
) -> RunResult:
    if profile not in PROFILES:
        raise ValueError(f"Unknown Deep Retrieval profile {profile!r}; choose {', '.join(PROFILES)}")
    methods = list(METHODS) if variants is None else variants
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown Deep Retrieval variants: {', '.join(sorted(unknown))}")
    settings = PROFILES[profile]
    target = _device(device)
    print(f"Deep Retrieval ({profile} profile) on {target}", flush=True)
    if target.type != "cuda":
        print("Warning: no GPU selected; the dense and reranking stages will be very slow", flush=True)

    texts = [paper.text for paper in papers]
    words = BM25(texts)
    if keep_hashtags is None:
        keep_hashtags = profile == "small"
    subwords = SubwordBM25(texts, keep_hashtags=keep_hashtags)
    lexical = [subwords.rank(query.text, settings.lexical_depth) for query in queries]

    adapter = _fine_tune(settings, papers, train_queries, target, cache_dir) if settings.fine_tune else None
    dense = _dense(settings, papers, queries, adapter, target, batch_size, cache_dir)

    # Dense candidates first, as the paper favours them, then unseen BM25 candidates.
    candidates = [list(dict.fromkeys(semantic + sparse)) for semantic, sparse in zip(dense, lexical, strict=True)]
    reranked = [row[:5] for row in candidates]
    if "rerank" in methods:
        pairs = [(query.text, texts[index]) for query, row in zip(queries, candidates, strict=True) for index in row]
        print(f"Reranking {len(pairs):,} tweet-paper pairs with {settings.reranker}", flush=True)
        scorer = Reranker(settings, target)
        flat = scorer.score(pairs, batch_size)
        del scorer
        _free_memory()
        reranked, offset = [], 0
        for row in candidates:
            values = flat[offset : offset + len(row)]
            offset += len(row)
            ordered = sorted(range(len(row)), key=lambda i: -values[i])
            reranked.append([row[i] for i in ordered[:5]])

    rows = {
        "bm25": [words.rank(query.text, 5) for query in queries],
        "bm25_bpe": [row[:5] for row in lexical],
        "dense": [row[:5] for row in dense],
        "rerank": reranked,
    }

    def uids(table: list[list[int]]) -> list[list[str]]:
        return [[papers[index].uid for index in row] for row in table]

    return RunResult(
        rankings={name: uids(rows[name]) for name in methods},
        candidate_sets={
            f"bm25_bpe_top{settings.lexical_depth}": uids(lexical),
            f"dense_top{settings.dense_depth}": uids(dense),
            "rerank_pool": uids(candidates),
        },
    )


def check_retriever() -> None:
    """Compare the patched small retriever with the scores on its model card."""
    import torch

    settings = PROFILES["small"]
    model = _load_retriever(settings, _device(None), None)
    queries = ["how much protein should a female eat", "summit define"]
    documents = [
        "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per "
        "day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for "
        "a marathon. Check out the chart below to see how much protein you should be eating each day.",
        "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a "
        "mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more "
        "governments.",
    ]
    with torch.inference_mode():
        scores = 100 * model.encode(queries, prompt_name="query") @ model.encode(documents).T
    expected = np.array([[89.3609, 69.1669], [57.5195, 79.6592]])
    print("Scores:  ", np.round(scores, 2).tolist())
    print("Expected:", expected.round(2).tolist())
    gap = float(np.abs(scores - expected).max())
    print(f"Largest difference: {gap:.2f} ({'OK' if gap < 1.0 else 'MISMATCH'}; small gaps come from float16)")


if __name__ == "__main__":
    check_retriever()
