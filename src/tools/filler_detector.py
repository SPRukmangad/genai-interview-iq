import re

FILLER_WORDS = [
    "um",
    "uh",
    "like",
    "basically",
    "actually",
    "you know",
]


def detect_filler_words(text: str) -> dict:
    """
    Detect common filler words in an answer.
    """

    text = text.lower()

    detected = {}

    for filler in FILLER_WORDS:
        pattern = r"\b" + re.escape(filler) + r"\b"
        count = len(re.findall(pattern, text))

        if count > 0:
            detected[filler] = count

    return {
        "filler_words": detected,
        "total_fillers": sum(detected.values()),
    }
