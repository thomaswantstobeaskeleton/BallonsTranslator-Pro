"""Read-only chapter QA snapshot. Page and block indices always refer to the editor."""
from __future__ import annotations

import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import TextIO

from .translation_qa_profiles import build_translation_qa_report


@dataclass(frozen=True)
class ReviewBlock:
    source: str
    translation: str
    issues: tuple[str, ...]
    original: tuple[float, ...]
    result: tuple[float, ...]


def _region(block, result=False):
    # Source detections are xyxy, while user-positioned text stores x, y, w, h.
    edited = getattr(block, "_bounding_rect", None) if result else None
    if edited is not None and len(edited) == 4:
        x, y, w, h = map(float, edited)
        return x, y, x + w, y + h
    box = getattr(block, "xyxy", None)
    if box is not None and len(box) == 4:
        return tuple(map(float, box))
    return (0, 0, 0, 0)


def _cell(text):
    # A spreadsheet must never execute dialogue or file names as formulas.
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


class ChapterReview:
    def __init__(self, pages, glossary=None, profile="dialogue"):
        self.names = list(pages)
        self.blocks = []
        self.flagged = []
        self.counts = []
        for page, name in enumerate(self.names):
            blocks = pages[name] or []
            report = build_translation_qa_report(blocks, glossary, profile=profile)
            rows = []
            start = len(self.flagged)
            for index, (block, row) in enumerate(zip(blocks, report["rows"])):
                if row["issues"]:
                    self.flagged.append((page, index))
                rows.append(ReviewBlock(row["source"], row["translation"], tuple(row["issues"]),
                                        _region(block), _region(block, result=True)))
            self.blocks.append(rows)
            self.counts.append(len(self.flagged) - start)

    def adjacent(self, page, block, forward=True):
        if not self.flagged:
            return None
        current = (page, block)
        if forward:
            return self.flagged[bisect_right(self.flagged, current) % len(self.flagged)]
        return self.flagged[bisect_left(self.flagged, current) - 1]

    def write_report(self, file: TextIO):
        writer = csv.writer(file)
        writer.writerow(["Page", "File", "Block", "Source", "Translation", "Issues"])
        for page, rows in enumerate(self.blocks):
            for index, row in enumerate(rows):
                writer.writerow([page + 1, _cell(self.names[page]), index + 1,
                                 _cell(row.source), _cell(row.translation), " | ".join(row.issues)])
