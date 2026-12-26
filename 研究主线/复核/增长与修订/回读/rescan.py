#!/usr/bin/env python3
"""Offline rescan of GDP release JSON files and quotations."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


BASE_DIR = Path(__file__).resolve().parent
WORD_RE = re.compile(r"[A-Za-z]{4,}")
OFFSET_RE = re.compile(r"\boffset\b", re.IGNORECASE)
UPWARD_RE = re.compile(r"\bupward\b", re.IGNORECASE)
DOWNWARD_RE = re.compile(r"\bdownward\b", re.IGNORECASE)
PARTLY_OFFSET_RE = re.compile(r"\bpartly\s+offset\s+by\b", re.IGNORECASE)
GOODS_RE = re.compile(r"\bgoods\b", re.IGNORECASE)
SERVICES_RE = re.compile(r"\bservices\b", re.IGNORECASE)
SCOPE_RE = re.compile(
    r"\b(?:within\s+(?:consumer spending|imports|exports)|"
    r"revision\s+to\s+(?:consumer spending|imports|exports))\b",
    re.IGNORECASE,
)


def is_ascii_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def is_upper_ascii(ch: str) -> bool:
    return "A" <= ch <= "Z"


def protected_period(text: str, pos: int) -> bool:
    """Return True when a period must not end a sentence."""
    # Decimal points, such as 1.4 or 3.0, are never sentence ends.
    if (
        0 < pos < len(text) - 1
        and text[pos - 1].isdigit()
        and text[pos + 1].isdigit()
    ):
        return True

    # Protect the final period of U.S. even when followed by a capitalised word.
    if pos >= 3 and text[pos - 3 : pos + 1].lower() == "u.s.":
        return True

    return False


def add_span(
    spans: List[Tuple[int, int, str]], text: str, start: int, end: int
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end, text[start:end]))


def split_sentences(text: str) -> List[Tuple[int, int, str]]:
    """Split at a full stop plus space(s) plus a capital, or at the end.

    Periods in decimals and in U.S. are protected from sentence splitting.
    """
    spans: List[Tuple[int, int, str]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "." and not protected_period(text, i):
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            if j > i + 1 and j < n and is_upper_ascii(text[j]):
                add_span(spans, text, start, i + 1)
                start = j
                i = j
                continue
        i += 1
    if start < n:
        add_span(spans, text, start, n)
    return spans


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ordered = sorted((start, end) for start, end in intervals if start < end)
    merged: List[Tuple[int, int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
    return merged


def all_letters_covered(
    text: str,
    start: int,
    end: int,
    merged: Sequence[Tuple[int, int]],
) -> bool:
    """Whether every ASCII letter in text[start:end] is inside merged ranges."""
    found_letter = False
    interval_index = 0
    for pos in range(start, end):
        if not is_ascii_letter(text[pos]):
            continue
        found_letter = True
        while (
            interval_index < len(merged)
            and merged[interval_index][1] <= pos
        ):
            interval_index += 1
        if not (
            interval_index < len(merged)
            and merged[interval_index][0] <= pos < merged[interval_index][1]
        ):
            return False
    return found_letter


def word_set(text: str) -> set[str]:
    return {match.group(0).lower() for match in WORD_RE.finditer(text)}


def is_shaped(sentence: str) -> int:
    conditions = (
        bool(UPWARD_RE.search(sentence)),
        bool(DOWNWARD_RE.search(sentence)),
        bool(PARTLY_OFFSET_RE.search(sentence)),
        bool(GOODS_RE.search(sentence) and SERVICES_RE.search(sentence)),
    )
    return 1 if all(conditions) else 0


def has_scope(sentence: str) -> int:
    return 1 if SCOPE_RE.search(sentence) else 0


def unique_paragraph_order(
    candidates: Sequence[Dict[str, Any]],
    key: Any,
) -> List[int]:
    ordered = sorted(enumerate(candidates), key=lambda item: (key(item[1]), item[0]))
    result: List[int] = []
    seen: set[int] = set()
    for _, candidate in ordered:
        p = candidate["p"]
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def rescan() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    anomalies: List[Dict[str, Any]] = []
    quotes_path = BASE_DIR / "quotes.json"
    quotes = json.loads(quotes_path.read_text(encoding="utf-8"))

    season_files = sorted(
        path.stem
        for path in BASE_DIR.glob("????Q?.json")
        if path.is_file() and re.fullmatch(r"\d{4}Q[1-4]", path.stem)
    )
    expected_seasons = [
        "2024Q1",
        "2024Q2",
        "2024Q3",
        "2024Q4",
        "2025Q1",
        "2025Q2",
    ]
    if season_files != expected_seasons:
        anomalies.append(
            {
                "kind": "season_files",
                "expected": expected_seasons,
                "found": season_files,
            }
        )

    output: Dict[str, Any] = {}
    counts: Dict[str, int] = {}

    for season in season_files:
        doc_path = BASE_DIR / f"{season}.json"
        doc = json.loads(doc_path.read_text(encoding="utf-8"))
        if not isinstance(doc, list):
            anomalies.append({"kind": "document_not_list", "season": season})
            doc = []

        paragraphs: Dict[int, str] = {}
        paragraph_nodes: List[Tuple[int, str]] = []
        for node_index, node in enumerate(doc):
            if not isinstance(node, dict):
                anomalies.append(
                    {
                        "kind": "document_node_not_object",
                        "season": season,
                        "node_index": node_index,
                    }
                )
                continue
            p = node.get("id")
            text = node.get("text")
            if not isinstance(p, int) or isinstance(p, bool):
                anomalies.append(
                    {
                        "kind": "paragraph_id_not_integer",
                        "season": season,
                        "node_index": node_index,
                        "id": p,
                    }
                )
                continue
            if not isinstance(text, str):
                anomalies.append(
                    {
                        "kind": "paragraph_text_not_string",
                        "season": season,
                        "p": p,
                    }
                )
                continue
            if p in paragraphs:
                anomalies.append(
                    {"kind": "duplicate_paragraph_id", "season": season, "p": p}
                )
                continue
            paragraphs[p] = text
            paragraph_nodes.append((p, text))

        season_quotes = quotes.get(season)
        if not isinstance(season_quotes, dict):
            anomalies.append({"kind": "missing_season_quotes", "season": season})
            season_quotes = {}

        addr = season_quotes.get("addr", {})
        if not isinstance(addr, dict):
            anomalies.append({"kind": "addr_not_object", "season": season})
            addr = {}

        intervals_by_p: Dict[int, List[Tuple[int, int]]] = {}
        quoted_words: set[str] = set()
        entry_count = 0
        multi_range_entries = 0
        addr_entry_total = 0

        for key, entries in addr.items():
            if not isinstance(entries, list):
                anomalies.append(
                    {
                        "kind": "addr_entries_not_list",
                        "season": season,
                        "key": key,
                    }
                )
                continue
            addr_entry_total += len(entries)
            for entry_index, entry in enumerate(entries):
                entry_count += 1
                if not isinstance(entry, list) or len(entry) != 3:
                    anomalies.append(
                        {
                            "kind": "malformed_quote_entry",
                            "season": season,
                            "key": key,
                            "entry_index": entry_index,
                        }
                    )
                    continue
                p, ranges, original = entry
                if not isinstance(p, int) or isinstance(p, bool):
                    anomalies.append(
                        {
                            "kind": "quote_paragraph_not_integer",
                            "season": season,
                            "key": key,
                            "entry_index": entry_index,
                            "p": p,
                        }
                    )
                    continue
                if not isinstance(original, str):
                    anomalies.append(
                        {
                            "kind": "quote_text_not_string",
                            "season": season,
                            "key": key,
                            "entry_index": entry_index,
                            "p": p,
                        }
                    )
                    original = ""
                else:
                    quoted_words.update(word_set(original))
                if not isinstance(ranges, list):
                    anomalies.append(
                        {
                            "kind": "quote_ranges_not_list",
                            "season": season,
                            "key": key,
                            "entry_index": entry_index,
                            "p": p,
                        }
                    )
                    continue
                if len(ranges) > 1:
                    multi_range_entries += 1

                parsed_ranges: List[Tuple[int, int]] = []
                for range_index, item in enumerate(ranges):
                    if (
                        not isinstance(item, list)
                        or len(item) != 2
                        or not all(
                            isinstance(value, int) and not isinstance(value, bool)
                            for value in item
                        )
                    ):
                        anomalies.append(
                            {
                                "kind": "malformed_quote_range",
                                "season": season,
                                "key": key,
                                "entry_index": entry_index,
                                "p": p,
                                "range_index": range_index,
                                "range": item,
                            }
                        )
                        continue
                    start, end = item
                    parsed_ranges.append((start, end))

                if p not in paragraphs:
                    anomalies.append(
                        {
                            "kind": "quote_paragraph_missing",
                            "season": season,
                            "key": key,
                            "entry_index": entry_index,
                            "p": p,
                        }
                    )
                    continue

                paragraph_text = paragraphs[p]
                paragraph_len = len(paragraph_text)
                for start, end in parsed_ranges:
                    if start < 0 or end > paragraph_len or start > end:
                        anomalies.append(
                            {
                                "kind": "quote_range_out_of_bounds",
                                "season": season,
                                "key": key,
                                "entry_index": entry_index,
                                "p": p,
                                "start": start,
                                "end": end,
                                "paragraph_length": paragraph_len,
                            }
                        )
                    clamped_start = max(0, min(start, paragraph_len))
                    clamped_end = max(clamped_start, min(end, paragraph_len))
                    if clamped_start < clamped_end:
                        intervals_by_p.setdefault(p, []).append(
                            (clamped_start, clamped_end)
                        )
                    if (
                        isinstance(original, str)
                        and start >= 0
                        and end <= paragraph_len
                        and start <= end
                        and paragraph_text[start:end] != original
                    ):
                        anomalies.append(
                            {
                                "kind": "quote_slice_mismatch",
                                "season": season,
                                "key": key,
                                "entry_index": entry_index,
                                "p": p,
                                "start": start,
                                "end": end,
                                "quote_text": original,
                                "slice_text": paragraph_text[start:end],
                            }
                        )

        declared_count = season_quotes.get("count")
        if declared_count is not None and declared_count != entry_count:
            anomalies.append(
                {
                    "kind": "quote_count_mismatch",
                    "season": season,
                    "declared": declared_count,
                    "actual": entry_count,
                }
            )
        declared_multi = season_quotes.get("multi")
        if declared_multi is not None and declared_multi != multi_range_entries:
            anomalies.append(
                {
                    "kind": "quote_multi_mismatch",
                    "season": season,
                    "declared": declared_multi,
                    "actual": multi_range_entries,
                }
            )
        declared_n = season_quotes.get("n")
        if declared_n is not None and declared_n != len(addr):
            anomalies.append(
                {
                    "kind": "quote_n_mismatch",
                    "season": season,
                    "declared": declared_n,
                    "actual": len(addr),
                }
            )

        merged_by_p = {
            p: merge_intervals(intervals)
            for p, intervals in intervals_by_p.items()
        }
        if not addr and paragraphs:
            # Keep explicit track of any address metadata inconsistency.
            anomalies.append(
                {
                    "kind": "empty_addr",
                    "season": season,
                    "address_entry_total": addr_entry_total,
                }
            )

        candidates: List[Dict[str, Any]] = []
        for p, paragraph_text in paragraph_nodes:
            merged = merged_by_p.get(p, [])
            for start, end, sentence in split_sentences(paragraph_text):
                if not OFFSET_RE.search(sentence):
                    continue
                if all_letters_covered(paragraph_text, start, end, merged):
                    continue
                sentence_words = word_set(sentence)
                candidates.append(
                    {
                        "p": p,
                        "start": start,
                        "end": end,
                        "s": sentence,
                        "shared": len(sentence_words & quoted_words),
                        "shaped": is_shaped(sentence),
                        "scope": has_scope(sentence),
                    }
                )

        first_order = unique_paragraph_order(candidates, lambda c: 0)
        share_order = unique_paragraph_order(candidates, lambda c: -c["shared"])
        shape_order = unique_paragraph_order(
            candidates,
            lambda c: (-c["shaped"], -c["scope"], -c["shared"]),
        )

        output[season] = {
            "candidates": candidates,
            "first": first_order,
            "share": share_order,
            "shape": shape_order,
        }
        counts[season] = len(candidates)

    summary = {
        "files": ["rescan.py", "rescan.json"],
        "candidate_counts": counts,
        "anomalies": anomalies,
    }
    return output, summary


def self_test() -> None:
    text = "The U.S. GDP rose 1.5 percent. Next sentence. End"
    assert [s for _, _, s in split_sentences(text)] == [
        "The U.S. GDP rose 1.5 percent.",
        "Next sentence.",
        "End",
    ]
    title = "Title U.S. Bureau report. Done."
    assert [s for _, _, s in split_sentences(title)] == [
        "Title U.S. Bureau report.",
        "Done.",
    ]

    coverage_text = "Alpha offset beta. Gamma."
    merged = merge_intervals([(0, 17), (17, 17)])
    assert all_letters_covered(coverage_text, 0, 17, merged)
    assert not all_letters_covered(coverage_text, 0, 20, merged)

    shaped_sentence = (
        "The upward revision to services was partly offset by "
        "a downward revision to goods."
    )
    assert is_shaped(shaped_sentence) == 1
    assert has_scope("Within imports, the revision was small.") == 1
    assert has_scope("A revision to consumer spending was noted.") == 1
    assert has_scope("A revision to services was noted.") == 0
    assert has_scope("Within goods, the revision was small.") == 0

    ranking_candidates = [
        {"p": 2, "shared": 3, "shaped": 0, "scope": 1},
        {"p": 4, "shared": 5, "shaped": 0, "scope": 0},
        {"p": 2, "shared": 1, "shaped": 0, "scope": 1},
        {"p": 7, "shared": 5, "shaped": 1, "scope": 0},
    ]
    assert unique_paragraph_order(ranking_candidates, lambda c: 0) == [2, 4, 7]
    assert unique_paragraph_order(
        ranking_candidates, lambda c: -c["shared"]
    ) == [4, 7, 2]
    assert unique_paragraph_order(
        ranking_candidates,
        lambda c: (-c["shaped"], -c["scope"], -c["shared"]),
    ) == [7, 2, 4]


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        self_test()
        print("self-test: ok")
        return

    output, summary = rescan()
    output_path = BASE_DIR / "rescan.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
