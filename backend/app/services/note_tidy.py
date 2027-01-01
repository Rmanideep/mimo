"""Tidy the copy of a note that is sent for extraction.

The saved recording is tidied only for spacing and a few known slips.
Names and unique words stay as spoken.
"""

import re

# Only slips that are unmistakably the same word. A system dictionary
# turned "inches" into "inched", so ordinary words are not guessed.
_TYPOS = {
    "recieve": "receive",
    "seperate": "separate",
    "occured": "occurred",
    "untill": "until",
    "becuase": "because",
    "tommorow": "tomorrow",
    "definately": "definitely",
    "wich": "which",
}


def _fix_token(token: str, protected: set[str]) -> str:
    if not token.isalpha():
        return token
    lower = token.lower()
    if lower in protected or token[:1].isupper():
        return token
    return _TYPOS.get(lower, token)


def _format(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\bi\b", "I", cleaned)
    return cleaned.strip()


def save_tidied_note(source, tidied: str) -> None:
    """Keep the stored episode verbatim. Tidying is extractor-only."""
    del source, tidied
    return


def tidy_for_extraction(text: str, protected_names: list[str] | None = None) -> str:
    """Return a cleaner copy for the extractor. The stored note is left as it is."""
    if not text or not text.strip():
        return text
    protected = {name.strip().lower() for name in (protected_names or []) if name and name.strip()}
    for name in list(protected):
        protected.update(part for part in re.findall(r"[a-z']+", name) if len(part) >= 3)
    formatted = _format(text)

    def replace(match: re.Match[str]) -> str:
        return _fix_token(match.group(0), protected)

    return re.sub(r"[A-Za-z']+", replace, formatted)
