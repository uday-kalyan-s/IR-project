"""Create an offline fixture for exercising development and final scoring."""

import csv
from pathlib import Path

from .data import COLLECTION, DEV, GOLD, TEST, TRAIN


PAPERS = (
    ("p001", "Antiviral response in cell culture", "The treatment suppressed viral replication after 48 hours in cell culture."),
    ("p002", "Early antiviral screening", "The treatment suppressed viral replication after 24 hours in cell culture."),
    ("p003", "School exposure and ventilation", "New classroom ventilation reduced airborne particle counts by 40 percent."),
    ("p004", "Ventilation and school exposure", "New classroom ventilation reduced airborne particle counts by 20 percent."),
    ("p005", "Trial of home blood pressure monitoring", "The study enrolled 1,200 participants. Home monitoring improved blood pressure control."),
    ("p006", "Blood pressure monitoring pilot", "The study enrolled 120 participants. Home monitoring improved blood pressure control."),
    ("p007", "Urban heat and shade trees", "Overhead shade reduced afternoon sidewalk temperature in city parks."),
    ("p008", "Measuring coastal erosion", "Storm waves displaced sediment from exposed beaches in winter."),
    ("p009", "Plasma treatment in hospitals", "Convalescent plasma did not reduce the length of hospital stays."),
    ("p010", "Screening donors for convalescent plasma", "A study measured antibody levels in samples from recovered donors."),
    ("p011", "Pollinator diversity across orchards", "Native wildflowers supported bee diversity in orchard margins."),
    ("p012", "Sleep timing in adolescents", "Later school start times increased sleep duration among teenagers."),
)
TRAINING = (
    ("cell culture response suppressed viral replication after 48 hours", "p001"),
    ("antiviral screening measured suppression after 24 hours", "p002"),
    ("airborne particle counts dropped 40 percent in the school ventilation study", "p003"),
    ("classroom exposure fell 20 percent after updated ventilation", "p004"),
    ("trial with 1,200 participants used home monitoring of blood pressure", "p005"),
    ("120 participants in the blood pressure monitoring pilot", "p006"),
    ("trees lowered sidewalk temperatures in city parks", "p007"),
    ("storm waves changed winter beach sediment", "p008"),
    ("convalescent plasma did not shorten time in hospital", "p009"),
    ("antibodies from recovered plasma donors were measured", "p010"),
    ("native wildflowers help orchard bees", "p011"),
    ("later school starts gave adolescents more sleep", "p012"),
)
DEVELOPMENT = (
    ("treatment suppressed viral replication after two days in cell culture", "p001"),
    ("airborne particle counts fell by 20% with new classroom ventilation", "p004"),
    ("home monitoring improved blood pressure control in 1,200 participants", "p005"),
    ("hospital stay length did not change on convalescent plasma", "p009"),
    ("urban parks with shade trees had cooler sidewalks", "p007"),
    ("adolescent sleep duration rose with later school start times", "p012"),
)
HELD_OUT = (
    ("one day of treatment suppressed viral replication in cell culture", "p002"),
    ("airborne particle counts declined by 40% after adding classroom ventilation", "p003"),
    ("how did home blood pressure monitoring work in the pilot of 120 participants", "p006"),
    ("beach sediment shifted during winter storms", "p008"),
    ("orchard bee diversity increased with native wildflowers", "p011"),
    ("screening antibody levels in recovered donors", "p010"),
)


def write_split(folder: Path, filename: str, rows: tuple, prefix: str, *, labeled: bool = True) -> None:
    with (folder / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["post_id", "tweet_text", "cord_uid"] if labeled else ["post_id", "tweet_text"])
        for index, (text, uid) in enumerate(rows, 1):
            fields = [f"{prefix}-{index}", text]
            writer.writerow([*fields, uid] if labeled else fields)


def make_fixture(folder: Path) -> None:
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(PAPERS, columns=["cord_uid", "title", "abstract"]).to_pickle(folder / COLLECTION)
    write_split(folder, TRAIN, TRAINING, "train")
    write_split(folder, DEV, DEVELOPMENT, "dev")
    write_split(folder, TEST, HELD_OUT, "test", labeled=False)
    write_split(folder, GOLD, HELD_OUT, "test")
