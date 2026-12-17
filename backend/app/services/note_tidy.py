"""Tidy the copy of a note that is sent for extraction.

The saved recording is not rewritten. Names and short or unique words stay
as spoken. Only a clear one-letter slip in an ordinary word is repaired,
along with spacing.
"""

from pathlib import Path
import re

_WORDS: set[str] | None = None
_DICT_PATH = Path("/usr/share/dict/words")


def _dictionary() -> set[str]:
    global _WORDS
    if _WORDS is not None:
        return _WORDS
    words: set[str] = set()
    if _DICT_PATH.exists():
        for line in _DICT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            word = line.strip().lower()
            if word.isalpha() and len(word) >= 5:
                words.add(word)
    _WORDS = words
    return words


def _edits(word: str) -> tuple[set[str], set[str]]:
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {left + right[1:] for left, right in splits if right}
    transposes = {left + right[1] + right[0] + right[2:] for left, right in splits if len(right) > 1}
    replaces = {left + char + right[1:] for left, right in splits if right for char in letters}
    inserts = {left + char + right for left, right in splits for char in letters}
    return transposes, deletes | transposes | replaces | inserts


def _fix_token(token: str, protected: set[str], words: set[str]) -> str:
    if not token.isalpha() or len(token) < 6:
        return token
    lower = token.lower()
    if lower in protected or lower in words:
        return token
    # A capital letter inside the note is a name or a unique word.
    if token[:1].isupper() and not token.isupper():
        return token
    transposes, edits = _edits(lower)
    swapped = [item for item in transposes if item in words]
    if len(swapped) == 1:
        return swapped[0]
    hits = [item for item in edits if item in words]
    if len(hits) != 1:
        return token
    return hits[0]


def _format(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\bi\b", "I", cleaned)
    return cleaned.strip()


def save_tidied_note(source, tidied: str) -> None:
    """Write the neat copy back onto the vault note. Names and unique words are unchanged."""
    neat = (tidied or "").strip()
    if not neat:
        return
    if source.source_type == "voice" and (source.transcript_text or "").strip():
        if neat != source.transcript_text.strip():
            source.transcript_text = neat
        return
    if (source.raw_text or "").strip():
        if neat != source.raw_text.strip():
            source.raw_text = neat
        return
    if source.source_type == "voice":
        source.transcript_text = neat
    else:
        source.raw_text = neat


def tidy_for_extraction(text: str, protected_names: list[str] | None = None) -> str:
    """Return a cleaner copy for the extractor. The stored note is left as it is."""
    if not text or not text.strip():
        return text
    protected = {name.strip().lower() for name in (protected_names or []) if name and name.strip()}
    for name in list(protected):
        protected.update(part for part in re.findall(r"[a-z']+", name) if len(part) >= 3)
    words = _dictionary()
    formatted = _format(text)

    def replace(match: re.Match[str]) -> str:
        return _fix_token(match.group(0), protected, words)

    return re.sub(r"[A-Za-z']+", replace, formatted)
