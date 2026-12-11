"""Abbreviation-aware sentence segmentation (System Specification Section 7, Stage A).

System Specification Section 7 requires whole-sentence decomposition using an abbreviation-aware splitter,
explicitly warning that a naive splitter breaks on clinical abbreviations like "Dr.", "cm.",
"gr.". This is a small, dependency-free, rule-based splitter (no NLTK/spaCy model download,
consistent with this phase's "do not download any real data" constraint, which extends to not
reaching out to the network for NLP resources either) implementing the standard heuristic: a
period is a sentence boundary only if it is not part of a known abbreviation or a decimal number,
and is followed by whitespace and then an uppercase letter (or end of text). '!' and '?' are
treated as unconditional boundaries when followed by whitespace/uppercase/end, since they are
not used in these abbreviations.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, List

# Abbreviations commonly seen in pathology/clinical reports (System Specification Section 7 explicitly
# names "Dr.", "cm.", "gr." as examples that a naive splitter gets wrong). Matched
# case-insensitively against the token immediately preceding a period.
DEFAULT_ABBREVIATIONS: FrozenSet[str] = frozenset(
    {
        # titles
        "dr", "mr", "mrs", "ms", "prof", "st",
        # measurement units common in gross/microscopic descriptions
        "cm", "mm", "gr", "gm", "kg", "mg", "ml", "cc", "hpf",
        # general clinical/report shorthand
        "vs", "etc", "eg", "ie", "fig", "figs", "no", "approx", "wt",
        "spec", "pt", "pts", "hx", "dx", "yrs", "yr", "mo", "mos",
        # months
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
)

_SENTENCE_ENDERS = {".", "!", "?"}


def _preceding_token(text: str, punct_index: int, span_start: int) -> str:
    j = punct_index
    while j > span_start and not text[j - 1].isspace():
        j -= 1
    return text[j:punct_index]


def split_sentences(text: str, extra_abbreviations: Iterable[str] = ()) -> List[str]:
    """Split `text` into whole sentences, respecting clinical abbreviations and decimal numbers."""
    abbreviations = DEFAULT_ABBREVIATIONS | {a.strip(".").lower() for a in extra_abbreviations}

    text = text.strip()
    if not text:
        return []

    n = len(text)
    sentences: List[str] = []
    span_start = 0
    i = 0

    while i < n:
        ch = text[i]
        if ch not in _SENTENCE_ENDERS:
            i += 1
            continue

        prev_char = text[i - 1] if i > 0 else ""
        next_char = text[i + 1] if i + 1 < n else ""

        if ch == "." and prev_char.isdigit() and next_char.isdigit():
            # decimal number, e.g. "2.5 cm" -- never a boundary
            i += 1
            continue

        token = _preceding_token(text, i, span_start)
        is_known_abbreviation = ch == "." and (
            token.lower() in abbreviations or (len(token) == 1 and token.isalpha())
        )

        k = i + 1
        while k < n and text[k].isspace():
            k += 1
        boundary_follows = k >= n or text[k].isupper() or text[k] in "\"'“("

        if boundary_follows and not is_known_abbreviation:
            sentences.append(text[span_start : i + 1].strip())
            span_start = k
            i = k
            continue

        i += 1

    remainder = text[span_start:].strip()
    if remainder:
        sentences.append(remainder)

    return [s for s in sentences if s]
