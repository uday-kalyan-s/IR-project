import ast
import csv
from dataclasses import dataclass
from pathlib import Path


COLLECTION = "subtask4b_collection_data.pkl"
TRAIN = "subtask4b_query_tweets_train.tsv"
DEV = "subtask4b_query_tweets_dev.tsv"
TEST = "subtask4b_query_tweets_test.tsv"
GOLD = "subtask4b_query_tweets_test_gold.tsv"


@dataclass(frozen=True)
class Paper:
    uid: str
    title: str
    abstract: str

    @property
    def text(self) -> str:
        return "\n".join(part for part in (self.title, self.abstract) if part)


@dataclass(frozen=True)
class Query:
    post_id: str
    text: str
    gold: str | None = None


def read_papers(path: Path) -> list[Paper]:
    import pandas as pd

    # The official distribution serializes a pandas DataFrame.
    frame = pd.read_pickle(path)
    columns = ["cord_uid", "title", "abstract"]
    if not isinstance(frame, pd.DataFrame) or not set(columns) <= set(frame.columns):
        raise ValueError(f"{path.name} must contain a DataFrame with {', '.join(columns)}")
    papers = []
    seen = set()
    for uid, title, abstract in frame[columns].itertuples(index=False, name=None):
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Empty or duplicate cord_uid in {path.name}: {uid!r}")
        seen.add(uid)
        papers.append(Paper(uid, title if isinstance(title, str) else "", abstract if isinstance(abstract, str) else ""))
    if len(papers) < 5:
        raise ValueError("At least five distinct papers are required")
    return papers


def read_queries(path: Path, *, labeled: bool) -> list[Query]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        expected = {"post_id", "tweet_text"}
        if labeled:
            expected.add("cord_uid")
        if not expected <= fields:
            raise ValueError(f"{path.name} requires columns {', '.join(sorted(expected))}")
        if not labeled and "cord_uid" in fields:
            raise ValueError("Prediction requires the unlabeled test TSV")
        queries = []
        seen = set()
        for row in reader:
            post_id = row["post_id"]
            gold = row["cord_uid"] if labeled else None
            if not post_id or post_id in seen or row["tweet_text"] is None or (labeled and not gold):
                raise ValueError(f"Incomplete or duplicate query in {path.name} at line {reader.line_num}")
            seen.add(post_id)
            queries.append(Query(post_id, row["tweet_text"], gold))
    if not queries:
        raise ValueError(f"{path.name} contains no queries")
    return queries


def write_predictions(path: Path, queries: list[Query], rankings: list[list[str]]) -> None:
    rows = list(zip(queries, rankings, strict=True))
    if any(len(ranking) != 5 or len(set(ranking)) != 5 for _, ranking in rows):
        raise ValueError("Each prediction must contain five distinct paper IDs")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["post_id", "preds"])
        writer.writerows((query.post_id, repr(ranking)) for query, ranking in rows)
    temporary.replace(path)


def read_predictions(path: Path) -> dict[str, list[str]]:
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"post_id", "preds"} <= set(reader.fieldnames or []):
            raise ValueError(f"Expected post_id and preds in {path.name}")
        for row in reader:
            post_id = row["post_id"]
            if not post_id or post_id in predictions:
                raise ValueError(f"Invalid post_id in {path.name} at line {reader.line_num}")
            ranking = ast.literal_eval(row["preds"])
            if not isinstance(ranking, list) or not all(isinstance(uid, str) for uid in ranking):
                raise ValueError(f"Expected a list of paper IDs in {path.name} at line {reader.line_num}")
            predictions[post_id] = ranking
    return predictions
