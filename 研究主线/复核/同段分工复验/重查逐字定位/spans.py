#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute all literal quote/marker and caption occurrences into spans.json."""

import json
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
READERS_PATH = BASE_DIR / "readers.json"
SUBMISSIONS_PATH = BASE_DIR / "submissions.json"
OUTPUT_PATH = BASE_DIR / "spans.json"
REF = "[REF]"
EXPECTED_ARTICLES = 33
EXPECTED_ITEMS = 637


def find_all(text, needle):
    """Return all start offsets of needle in text, including overlapping ones."""
    if not isinstance(text, str) or not isinstance(needle, str):
        return []
    if needle == "":
        return list(range(len(text) + 1))
    positions = []
    start = 0
    while True:
        position = text.find(needle, start)
        if position < 0:
            break
        positions.append(position)
        start = position + 1
    return positions


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def main():
    anomalies = []
    readers = load_json(READERS_PATH)
    submissions = load_json(SUBMISSIONS_PATH)

    if not isinstance(readers, dict):
        raise TypeError("readers.json top-level value is not an object")
    if not isinstance(submissions, dict):
        raise TypeError("submissions.json top-level value is not an object")

    output = {}

    # Preserve the article order of readers.json, then account for any
    # article keys that exist only in submissions.json.
    article_ids = list(readers.keys())
    for article_id in submissions.keys():
        if article_id not in readers:
            anomalies.append("article only in submissions: %s" % article_id)
            article_ids.append(article_id)

    for article_id in article_ids:
        article = readers.get(article_id)
        if article is None:
            paragraphs = []
            captions = []
        elif not isinstance(article, dict):
            anomalies.append("reader article is not an object: %s" % article_id)
            paragraphs = []
            captions = []
        else:
            raw_paragraphs = article.get("p", [])
            raw_captions = article.get("f", [])
            if not isinstance(raw_paragraphs, list):
                anomalies.append("reader p is not a list: %s" % article_id)
                raw_paragraphs = []
            if not isinstance(raw_captions, list):
                anomalies.append("reader f is not a list: %s" % article_id)
                raw_captions = []
            paragraphs = raw_paragraphs
            captions = raw_captions

        paragraph_markers = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            if not isinstance(paragraph, str):
                anomalies.append(
                    "paragraph is not a string: %s p[%d]"
                    % (article_id, paragraph_index)
                )
                paragraph_markers.append([])
            else:
                paragraph_markers.append(find_all(paragraph, REF))

        items = submissions.get(article_id, [])
        if not isinstance(items, list):
            anomalies.append("submissions value is not a list: %s" % article_id)
            items = []
        elif article_id not in submissions:
            anomalies.append("article missing in submissions: %s" % article_id)

        article_spans = []
        for submission_index, submission in enumerate(items):
            if not isinstance(submission, dict):
                anomalies.append(
                    "submission is not an object: %s[%d]"
                    % (article_id, submission_index)
                )
                article_spans.append({"q": [], "c": []})
                continue

            quote = submission.get("quote")
            caption = submission.get("caption")
            if not isinstance(quote, str):
                anomalies.append(
                    "quote is not a string: %s[%d]" % (article_id, submission_index)
                )
                quote = None
            if not isinstance(caption, str):
                anomalies.append(
                    "caption is not a string: %s[%d]"
                    % (article_id, submission_index)
                )
                caption = None

            q_spans = []
            if quote is not None:
                quote_length = len(quote)
                for paragraph_index, paragraph in enumerate(paragraphs):
                    if not isinstance(paragraph, str):
                        continue
                    marker_positions = paragraph_markers[paragraph_index]
                    for quote_start in find_all(paragraph, quote):
                        quote_end = quote_start + quote_length
                        for marker_index, marker_start in enumerate(marker_positions):
                            if (
                                marker_start >= quote_start
                                and marker_start + len(REF) <= quote_end
                            ):
                                q_spans.append(
                                    [paragraph_index, marker_index, quote_start]
                                )

            c_spans = []
            if caption is not None:
                for caption_index, candidate in enumerate(captions):
                    if not isinstance(candidate, str):
                        if caption_index < len(captions):
                            anomalies.append(
                                "caption entry is not a string: %s f[%d]"
                                % (article_id, caption_index)
                            )
                        continue
                    for caption_start in find_all(candidate, caption):
                        c_spans.append([caption_index, caption_start])

            q_spans.sort()
            c_spans.sort()
            article_spans.append({"q": q_spans, "c": c_spans})

        output[article_id] = article_spans

    # Validate expected coverage without adding or removing any items.
    if len(output) != EXPECTED_ARTICLES:
        anomalies.append(
            "article count %d != expected %d" % (len(output), EXPECTED_ARTICLES)
        )
    total_items = sum(len(value) for value in output.values())
    if total_items != EXPECTED_ITEMS:
        anomalies.append(
            "item count %d != expected %d" % (total_items, EXPECTED_ITEMS)
        )

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=1)
        handle.write("\n")

    print(
        json.dumps(
            {
                "articles": len(output),
                "items": total_items,
                "anomalies": anomalies,
            },
            ensure_ascii=False,
        )
    )
    return 1 if anomalies else 0


if __name__ == "__main__":
    sys.exit(main())
