import ast
import csv
import re
from dataclasses import dataclass
from pathlib import Path


COLLECTION = "subtask4b_collection_data.pkl"
TRAIN = "subtask4b_query_tweets_train.tsv"
DEV = "subtask4b_query_tweets_dev.tsv"
TEST = "subtask4b_query_tweets_test.tsv"
GOLD = "subtask4b_query_tweets_test_gold.tsv"

_TWEET_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_TWEET_MENTION = re.compile(r"@\w+")
_RETWEET_PREFIX = re.compile(r"^\s*RT(?:\s+|:\s*|$)(?:@\w+:\s*)?", re.IGNORECASE)


@dataclass(frozen=True)
class Paper:
    uid: str
    title: str
    abstract: str
    authors: str = ""
    journal: str = ""
    publish_time: str = ""

    @property
    def text(self) -> str:
        return "\n".join(part for part in (self.title, self.abstract) if part)

    @property
    def metadata_text(self) -> str:
        fields = (
            ("Journal", self.journal),
            ("Published", self.publish_time),
            ("Authors", self.authors),
        )
        return " | ".join(f"{label}: {value}" for label, value in fields if value)

    @property
    def enriched_text(self) -> str:
        return "\n".join(part for part in (self.title, self.metadata_text, self.abstract) if part)


@dataclass(frozen=True)
class Query:
    post_id: str
    text: str
    gold: str | None = None


def clean_tweet(text: str) -> str:
    """Remove tweet boilerplate while preserving the words in hashtags."""
    text = _RETWEET_PREFIX.sub("", text)
    text = _TWEET_URL.sub(" ", text)
    text = _TWEET_MENTION.sub(" ", text)
    return " ".join(text.replace("#", " ").split())


def _clean_field(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "; ".join(filter(None, map(_clean_field, value)))

    import pandas as pd

    if pd.api.types.is_scalar(value) and pd.isna(value):
        return ""
    return str(value).strip()


def read_papers(path: Path) -> list[Paper]:
    import pandas as pd

    # The official distribution serializes a pandas DataFrame.
    frame = pd.read_pickle(path)
    columns = ["cord_uid", "title", "abstract"]
    if not isinstance(frame, pd.DataFrame) or not set(columns) <= set(frame.columns):
        raise ValueError(f"{path.name} must contain a DataFrame with {', '.join(columns)}")
    selected = frame.reindex(columns=[*columns, "authors", "journal", "publish_time"])
    papers = []
    seen = set()
    for uid, title, abstract, authors, journal, publish_time in selected.itertuples(index=False, name=None):
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Empty or duplicate cord_uid in {path.name}: {uid!r}")
        seen.add(uid)
        papers.append(
            Paper(
                uid=uid,
                title=title if isinstance(title, str) else "",
                abstract=abstract if isinstance(abstract, str) else "",
                authors=_clean_field(authors),
                journal=_clean_field(journal),
                publish_time=_clean_field(publish_time),
            )
        )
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
            text = row["tweet_text"]
            gold = row["cord_uid"] if labeled else None
            if not _valid_id(post_id) or post_id in seen or text is None or (labeled and not _valid_id(gold)):
                raise ValueError(f"Incomplete or duplicate query in {path.name} at line {reader.line_num}")
            seen.add(post_id)
            queries.append(Query(post_id, text, gold))
    if not queries:
        raise ValueError(f"{path.name} contains no queries")
    return queries


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_ranking(ranking: object) -> bool:
    return (
        isinstance(ranking, list)
        and len(ranking) == 5
        and all(_valid_id(uid) for uid in ranking)
        and len(set(ranking)) == 5
    )


def write_predictions(path: Path, queries: list[Query], rankings: list[list[str]]) -> None:
    rows = list(zip(queries, rankings, strict=True))
    seen = set()
    for query, ranking in rows:
        if not _valid_id(query.post_id) or query.post_id in seen:
            raise ValueError(f"Invalid or duplicate post_id for {path.name}: {query.post_id!r}")
        if not _valid_ranking(ranking):
            raise ValueError(f"Each prediction must contain five distinct paper IDs in {path.name}")
        seen.add(query.post_id)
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
            if not _valid_id(post_id) or post_id in predictions:
                raise ValueError(f"Invalid post_id in {path.name} at line {reader.line_num}")
            message = f"Expected five distinct paper IDs in {path.name} at line {reader.line_num}"
            try:
                ranking = ast.literal_eval(row["preds"])
            except (SyntaxError, ValueError) as error:
                raise ValueError(message) from error
            if not _valid_ranking(ranking):
                raise ValueError(message)
            predictions[post_id] = ranking
    return predictions
