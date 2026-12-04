"""Loading the collection, tweet splits and mined triples.

The gold test file is deliberately NOT in SPLIT_FILES: only the scorer reads it.
"""
import json
from dataclasses import dataclass

import pandas as pd

from src.config import DATA_DIR

SPLIT_FILES = {
    "train": "subtask4b_query_tweets_train.tsv",
    "dev": "subtask4b_query_tweets_dev.tsv",
    "test": "subtask4b_query_tweets_test.tsv",
}


@dataclass
class Collection:
    cord_ids: list   # index i -> cord_uid
    texts: list      # index i -> "title. abstract"


def load_collection() -> Collection:
    col = pd.read_pickle(DATA_DIR / "subtask4b_collection_data.pkl")
    assert col["cord_uid"].is_unique, "duplicate cord_uid in collection"
    col = col.reset_index(drop=True)
    title = col["title"].fillna("").astype(str).str.strip()
    abstract = col["abstract"].fillna("").astype(str).str.strip()
    text = (title + ". " + abstract).str.strip()
    return Collection(cord_ids=col["cord_uid"].astype(str).tolist(), texts=text.tolist())


def load_queries(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / SPLIT_FILES[split], sep="\t", dtype=str, keep_default_na=False)
    assert df["post_id"].is_unique, f"duplicate post_id in {split}"
    return df


def load_triples(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
