"""Central settings. Change model names and hyperparameters here only."""
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PRED_DIR = ROOT / "predictions"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"
MODEL_DIR = ROOT / "models"

SEED = 42
DENSE_BASE = "intfloat/e5-base-v2"
DENSE_FT_DIR = MODEL_DIR / "dense-ft"
CROSS_BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_FT_DIR = MODEL_DIR / "cross-ft"

TOP_K = 100          # candidates kept from each retriever
RRF_K = 60           # reciprocal rank fusion constant
RERANK_DEPTH = 30    # candidates passed to the cross-encoder


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs() -> None:
    for d in (PRED_DIR, RESULTS_DIR, CACHE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
