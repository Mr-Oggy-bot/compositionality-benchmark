"""Controlled vocabulary for the benchmark (Section 5.2, ambiguity controls).

Rules applied when choosing words:
  * only COCO classes (detectable by GroundingDINO, checkable on COCO val);
  * no object whose name is a colour word (e.g. "orange");
  * no objects that come in sets (skis, scissors) and no clothing (person, tie);
  * plurals are hand-written, never generated;
  * eight hue-separated colours; gray, brown and pink are excluded;
  * development vocabulary is disjoint from test vocabulary (N5).
"""
from __future__ import annotations

COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "white", "black")

PLURALS = {
    # test vocabulary
    "apple": "apples", "backpack": "backpacks", "banana": "bananas", "bird": "birds",
    "book": "books", "bottle": "bottles", "bowl": "bowls", "broccoli": "broccoli",
    "car": "cars", "carrot": "carrots", "cat": "cats", "chair": "chairs", "clock": "clocks",
    "couch": "couches", "cow": "cows", "cup": "cups", "dog": "dogs", "donut": "donuts",
    "elephant": "elephants", "horse": "horses", "laptop": "laptops",
    "motorcycle": "motorcycles", "sheep": "sheep", "suitcase": "suitcases",
    "teddy bear": "teddy bears", "umbrella": "umbrellas", "vase": "vases",
    "wine glass": "wine glasses", "zebra": "zebras",
    # development vocabulary
    "bicycle": "bicycles", "bus": "buses", "truck": "trucks", "giraffe": "giraffes",
    "kite": "kites", "cake": "cakes", "toothbrush": "toothbrushes",
    "potted plant": "potted plants", "boat": "boats", "bear": "bears", "bench": "benches",
    "fire hydrant": "fire hydrants", "train": "trains", "toilet": "toilets",
    "keyboard": "keyboards",
}

# ---------------------------------------------------------------- counting
COUNT_OBJECTS = (
    "apple", "backpack", "bird", "book", "bottle", "bowl", "car", "cat", "chair", "clock",
    "cow", "cup", "dog", "donut", "elephant", "horse", "laptop", "motorcycle", "sheep",
    "suitcase", "teddy bear", "umbrella", "vase", "wine glass", "zebra",
)
COUNTS = (2, 3, 4, 5)

# ---------------------------------------------------------------- colour binding
# Neutral set: artefacts with no canonical colour.
NEUTRAL_ARTEFACTS = (
    "car", "cup", "chair", "umbrella", "vase", "suitcase", "bowl", "book", "backpack", "couch",
)
# Prior-conflict set: object -> (natural colour, atypical colours cycled over its 5 pairs).
# Atypical colours avoid hues that also occur naturally (green bananas, black sheep...).
PRIOR_OBJECTS = {
    "banana": ("yellow", ("blue", "purple", "red", "white", "blue")),
    "broccoli": ("green", ("blue", "red", "yellow", "white", "orange")),
    "carrot": ("orange", ("blue", "green", "white", "black", "purple")),
    "apple": ("red", ("blue", "purple", "white", "black", "blue")),
    "sheep": ("white", ("blue", "red", "green", "purple", "yellow")),
}

# ---------------------------------------------------------------- spatial
SPATIAL_PAIRS = (
    ("dog", "cat"), ("car", "motorcycle"), ("cup", "bottle"), ("horse", "cow"),
    ("book", "laptop"), ("bird", "clock"), ("chair", "couch"), ("apple", "banana"),
    ("vase", "bowl"), ("sheep", "elephant"), ("teddy bear", "backpack"),
    ("umbrella", "suitcase"), ("donut", "wine glass"), ("cat", "chair"), ("dog", "car"),
    ("bird", "bowl"), ("clock", "vase"), ("laptop", "cup"), ("horse", "sheep"),
    ("zebra", "elephant"), ("teddy bear", "book"), ("bottle", "apple"),
    ("motorcycle", "dog"), ("backpack", "umbrella"), ("cow", "bird"),
)
RELATIONS = ("left of", "right of", "above", "below")
MIRROR_RELATION = {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}

# ---------------------------------------------------------------- development (disjoint)
DEV_COUNT = (
    ("bicycle", 2), ("bus", 3), ("truck", 4), ("giraffe", 5), ("kite", 2),
    ("cake", 3), ("toothbrush", 4), ("potted plant", 5), ("boat", 2), ("bear", 3),
)
DEV_COLOUR_NEUTRAL = (
    (("bus", "red"), ("bench", "blue")),
    (("kite", "yellow"), ("toothbrush", "purple")),
    (("truck", "green"), ("boat", "white")),
    (("train", "black"), ("toilet", "orange")),
)
DEV_COLOUR_PRIOR = ((("fire hydrant", "red"), ("keyboard", "blue")),)
DEV_SPATIAL = (
    ("bicycle", "bench", ("left of", "right of", "above", "below")),
    ("giraffe", "truck", ("left of", "right of", "above", "below")),
    ("kite", "boat", ("above", "left of")),
)


def article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def with_article(phrase: str) -> str:
    return f"{article(phrase)} {phrase}"


def test_vocabulary() -> set[str]:
    words = set(COUNT_OBJECTS) | set(NEUTRAL_ARTEFACTS) | set(PRIOR_OBJECTS)
    for a, b in SPATIAL_PAIRS:
        words |= {a, b}
    return words


def dev_vocabulary() -> set[str]:
    words = {o for o, _ in DEV_COUNT}
    for pair in DEV_COLOUR_NEUTRAL + DEV_COLOUR_PRIOR:
        words |= {pair[0][0], pair[1][0]}
    for a, b, _ in DEV_SPATIAL:
        words |= {a, b}
    return words
