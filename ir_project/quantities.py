"""A soft reranking feature for quantities stated in similar contexts."""

from dataclasses import dataclass
from math import isclose, isfinite
import re


_SMALL_NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
_TENS = dict(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(),
    range(20, 100, 10),
))
_ON_EACH_SIDE = 100
_CONTEXT_TERMS = 6

_DURATION_UNITS = {
    **dict.fromkeys(("seconds", "second", "secs", "sec"), 1),
    **dict.fromkeys(("minutes", "minute", "mins", "min"), 60),
    **dict.fromkeys(("hours", "hour", "hrs", "hr", "h"), 3600),
    **dict.fromkeys(("days", "day"), 86400),
    **dict.fromkeys(("weeks", "week", "wks", "wk"), 604800),
    # Use fixed 30-day months and 365-day years for duration matching.
    **dict.fromkeys(("months", "month", "mos", "mo"), 2592000),
    **dict.fromkeys(("years", "year", "yrs", "yr"), 31536000),
}
_PERCENT_UNITS = ("%", "percent", "per cent", "pct")
_PEOPLE_UNITS = (
    "participants", "participant", "subjects", "subject", "patients", "patient",
    "respondents", "respondent", "volunteers", "volunteer",
)
_SMALL = "|".join(_SMALL_NUMBERS)
_DECADES = "|".join(_TENS)
_ONES = "|".join(list(_SMALL_NUMBERS)[1:10])
_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_DIGITS = rf"(?:{_INTEGER}(?:\.[0-9]+)?|\.[0-9]+)"
_NUMBER = rf"(?:[+−-]?{_DIGITS}|(?:{_DECADES})(?:[\s\-‑]+(?:{_ONES}))?|{_SMALL})"
_UNITS = "|".join(sorted((*_DURATION_UNITS, *_PERCENT_UNITS, *_PEOPLE_UNITS),
                         key=len, reverse=True))
_QUANTITY_PATTERN = re.compile(
    rf"(?<![\w./\-‐‑‒–—])(?:n\s*=\s*(?P<sample>{_INTEGER})(?![\w]|[.,][0-9])|"
    rf"(?P<number>{_NUMBER})(?:\s*[-‐‑]\s*|\s*)(?P<unit>{_UNITS})(?!\w))",
    re.IGNORECASE,
)
_RANGE_BOUND = rf"{_NUMBER}(?:\s*(?:{_UNITS}))?"
_RANGE_BEFORE = re.compile(rf"(?<!\w){_RANGE_BOUND}\s*(?:[-‒–—]|to\b)\s*$", re.I)
_RANGE_AFTER = re.compile(rf"^\s*(?:[-‒–—]|to\b)\s*{_NUMBER}(?!\w)", re.I)
_BETWEEN = re.compile(rf"\bbetween\s+{_RANGE_BOUND}\s+and\s*$", re.I)
_BETWEEN_START = re.compile(r"\bbetween\s*$", re.I)
_BETWEEN_END = re.compile(rf"^\s+and\s+{_NUMBER}(?!\w)", re.I)
_CONFIDENCE_INTERVAL = re.compile(r"^\s*(?:ci\b|confidence intervals?\b)", re.I)
_CLAUSE_BREAK = re.compile(r"[;!?\n]|\.(?=\s|$)|,(?=\s)|\b(?:whereas|while|but|versus)\b", re.I)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

_CONTEXT_STOP = frozenset("""
    about above across after all also among and another any are around as at before been
    between both by can compared comparison could data did difference during each either end
    estimate for found from had has have how in into is it its less level may more near nearly
    new none noted number observed of on one only or other our over per proportion rate report
    reported research researchers result results said see several showed shows since some study
    studies than that the their them then there these they this those through time to trial
    trials under until up upon use used using very was were what when where who which will with
    within would you according approximately analysis adjusted total treatment group placebo
    cohort sample adult clinical participants subjects patients outcomes outcome covid sars
    coronavirus assess risk relative absolute drug effect include included includes enrolled enrollment
    totaled totalled comprise comprised involving involved
    """.split()) | _DURATION_UNITS.keys() | set(_PERCENT_UNITS) | set(_PEOPLE_UNITS)
_CONTEXT_STOP = _CONTEXT_STOP | _SMALL_NUMBERS.keys() | _TENS.keys()

_OUTCOME_GROUPS = {
    "mortality": "death deaths died fatality fatalities",
    "infection": "infections infect infected",
    "transmission": "transmit transmitted",
    "hospitalization": "hospitalisation hospitalized hospitalised hospitalizations hospitalisations",
    "efficacy": "effectiveness effective",
    "recovery": "recover recovered recovering",
    "symptom": "symptoms symptomatic",
    "fever": "fevers febrile",
    "cough": "coughs coughing",
    "survival": "survived",
}
_OUTCOMES = {
    alias: outcome
    for outcome, words in _OUTCOME_GROUPS.items()
    for alias in (outcome, *words.split())
}
_CHANGE_GROUPS = {
    "up": "increase increased increases higher rise rises rose raised growing grew",
    "down": "decrease decreased decreases reduce reduced reduction lower lowered drops dropped decline "
            "declined fell fall falling",
    "onset": "onset began started developed emerged appeared",
    "resolution": "resolved cleared disappeared ended subsided",
}
_CHANGES = {word: change for change, words in _CHANGE_GROUPS.items() for word in words.split()}


@dataclass(frozen=True, slots=True)
class Quantity:
    """Duration values use seconds and percentage values use percentage points."""

    kind: str
    value: float
    raw: str
    terms: tuple[str, ...]
    outcome: str | None
    direction: str | None


def _number(text: str) -> float:
    text = text.lower().replace(",", "").replace("−", "-")
    if text[0].isalpha():
        return float(sum(
            _SMALL_NUMBERS.get(word, _TENS.get(word, 0))
            for word in re.split(r"[\s\-‑]+", text)
        ))
    return float(text)


def _value_and_kind(match: re.Match[str]) -> tuple[float, str]:
    sample = match["sample"]
    if sample is not None:
        return _number(sample), "sample_size"
    unit = match["unit"].lower()
    value = _number(match["number"])
    if unit in _DURATION_UNITS:
        return value * _DURATION_UNITS[unit], "duration"
    if unit in _PERCENT_UNITS:
        return value, "percent"
    return value, "sample_size"


def _context(left: str, right: str) -> tuple[tuple[str, ...], str | None, str | None]:
    left = _CLAUSE_BREAK.split(left)[-1]
    right = _CLAUSE_BREAK.split(right, maxsplit=1)[0]
    nearby = [(len(left) - word.end(), word.group().lower()) for word in _WORD.finditer(left)]
    nearby.extend((word.start(), word.group().lower()) for word in _WORD.finditer(right))

    terms = []
    outcome = None
    direction = None
    for _, word in sorted(nearby, key=lambda item: item[0]):
        if word in _CHANGES:
            if direction is None:
                direction = _CHANGES[word]
            continue
        if len(word) < 3 or word in _CONTEXT_STOP:
            continue
        if word in _OUTCOMES and outcome is None:
            outcome = _OUTCOMES[word]
        term = _OUTCOMES.get(word, word)
        if term.endswith("s") and len(term) > 4 and not term.endswith(("ss", "us", "is", "tes")):
            term = term.removesuffix("s")
        if term not in terms:
            terms.append(term)
        if len(terms) >= _CONTEXT_TERMS:
            break
    return tuple(terms), outcome, direction


def extract_quantities(text: str) -> tuple[Quantity, ...]:
    """Extract standalone percentages, durations and explicit sample sizes."""
    matches = list(_QUANTITY_PATTERN.finditer(text))
    quantities = []
    for index, match in enumerate(matches):
        value, kind = _value_and_kind(match)
        if not isfinite(value) or (kind != "percent" and value < 0):
            continue
        if kind == "sample_size" and (value < 1 or not value.is_integer()):
            continue
        before = text[max(0, match.start() - _ON_EACH_SIDE):match.start()]
        after = text[match.end():match.end() + _ON_EACH_SIDE]
        if _RANGE_BEFORE.search(before) or _RANGE_AFTER.match(after) or _BETWEEN.search(before):
            continue
        if _BETWEEN_START.search(before) and _BETWEEN_END.match(after):
            continue
        if kind == "percent" and _CONFIDENCE_INTERVAL.match(after):
            continue

        left_limit = matches[index - 1].end() if index else 0
        right_limit = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        left = text[max(left_limit, match.start() - _ON_EACH_SIDE):match.start()]
        right = text[match.end():min(right_limit, match.end() + _ON_EACH_SIDE)]
        terms, outcome, direction = _context(left, right)
        quantities.append(Quantity(kind, value, match.group(), terms, outcome, direction))
    return tuple(quantities)


def _pair_score(query: Quantity, evidence: Quantity) -> float:
    if query.kind != evidence.kind or not isclose(query.value, evidence.value, rel_tol=1e-9):
        return 0.0
    if query.direction and evidence.direction and query.direction != evidence.direction:
        return 0.0
    if query.outcome and evidence.outcome:
        return float(query.outcome == evidence.outcome)

    shared = set(query.terms).intersection(evidence.terms)
    if not shared:
        return 0.0
    if query.terms[0] == evidence.terms[0]:
        return 1.0
    if len(shared) > 1:
        return len(shared) / min(len(query.terms), len(evidence.terms))
    return 0.0


def match_quantities(query: tuple[Quantity, ...], evidence: tuple[Quantity, ...]) -> float:
    """Average contextual matches over query quantities, pairing each item at most once."""
    if not query or not evidence:
        return 0.0

    pairs = []
    for query_index, query_quantity in enumerate(query):
        for evidence_index, evidence_quantity in enumerate(evidence):
            score = _pair_score(query_quantity, evidence_quantity)
            if score > 0:
                pairs.append((score, query_index, evidence_index))

    matched_queries = set()
    matched_evidence = set()
    total = 0.0
    for score, query_index, evidence_index in sorted(pairs, reverse=True):
        if query_index in matched_queries or evidence_index in matched_evidence:
            continue
        matched_queries.add(query_index)
        matched_evidence.add(evidence_index)
        total += score
    return total / len(query)


def quantity_match_score(query: str, evidence: str) -> float:
    """Return a bonus in [0, 1] for locally aligned quantitative evidence."""
    return match_quantities(extract_quantities(query), extract_quantities(evidence))
