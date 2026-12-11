"""Report parsing and clinical text cleaning (System Specification Section 7, Stage A).

Cleaning is deliberately conservative: normalize whitespace/encoding artifacts only, never
rewrite or paraphrase content, matching System Specification Section 6's caution that altering clinical text
risks altering diagnostic meaning. Section splitting is a structural, header-driven split, not
semantic extraction -- Section 7 is explicit that v1 uses whole-sentence decomposition, NOT
LLM-extracted atomic findings.
"""

from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict

# ALL-CAPS header line, e.g. "MICROSCOPIC DESCRIPTION:" optionally followed by content on the
# same line. Real TCGA-Reports text commonly uses this convention for GROSS/MICROSCOPIC/DIAGNOSIS
# sections.
_HEADER_RE = re.compile(r"(?m)^[ \t]*([A-Z][A-Z0-9 /&\-]{1,60}):[ \t]*(.*)$")


def clean_report_text(raw: str) -> str:
    """Normalize a raw (possibly OCR'd) report: unicode normalization, line-ending and
    whitespace normalization, stripped control characters. Does not alter wording."""
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ch.isprintable())
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_report_sections(text: str) -> "OrderedDict[str, str]":
    """Best-effort split into named sections keyed by ALL-CAPS 'HEADER:' lines.

    Falls back to a single 'BODY' section when no headers are found -- real TCGA-Reports entries
    vary in how consistently they're templated, and an unheadered report is still valid input to
    Stage A's sentence-segmentation step (see sentence_segmentation.py), just as one section.
    """
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        body = text.strip()
        return OrderedDict([("BODY", body)]) if body else OrderedDict()

    sections: "OrderedDict[str, str]" = OrderedDict()

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections["PREAMBLE"] = preamble

    for i, match in enumerate(matches):
        header = match.group(1).strip()
        same_line_content = match.group(2)
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        trailing_content = text[match.end() : next_start]
        content = (same_line_content + "\n" + trailing_content).strip()

        if header in sections:
            sections[header] = (sections[header] + "\n" + content).strip()
        else:
            sections[header] = content

    return sections
