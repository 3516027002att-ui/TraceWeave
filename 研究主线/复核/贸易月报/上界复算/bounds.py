#!/usr/bin/env python3
"""Enumerate offset witnesses for M, R, and U in the required ranges."""

import json


OFFSET_QUARTERS = (-2, -1, 0, 1, 2)
OFFSET_VALUES = {-2: -0.5, -1: -0.25, 0: 0, 1: 0.25, 2: 0.5}
MODES = ("upper", "point", "either", "sign")
OPS = ("M", "R", "U")


def matches(mode, value4):
    if mode == "upper":
        return 0 < value4 < 400
    if mode == "point":
        return 200 <= value4 <= 600
    if mode == "either":
        return 0 < value4 <= 600
    if mode == "sign":
        return value4 > 0
    raise ValueError(f"unknown mode: {mode}")


def scaled_values(a, b, c, direction, oa, ob, oc):
    return {
        "M": direction * ((c - b) * 4 + oc - ob),
        "R": direction * ((b - a) * 4 + ob - oa),
        "U": direction * ((c - a) * 4 + oc - oa),
    }


def record_witnesses(abc, direction):
    a, b, c = abc
    triples = [
        (oa, ob, oc)
        for oa in OFFSET_QUARTERS
        for ob in OFFSET_QUARTERS
        for oc in OFFSET_QUARTERS
    ]
    triples.sort(key=lambda t: (abs(t[0]) + abs(t[1]) + abs(t[2]), t))

    found = {}
    for oa, ob, oc in triples:
        values = scaled_values(a, b, c, direction, oa, ob, oc)
        for op in OPS:
            for mode in MODES:
                key = (mode, op)
                if key not in found and matches(mode, values[op]):
                    found[key] = (oa, ob, oc)

    result = {mode: {} for mode in MODES}
    for mode in MODES:
        for op in OPS:
            triple = found.get((mode, op))
            if triple is not None:
                result[mode][op] = [OFFSET_VALUES[q] for q in triple]
    return result


def parse_records(raw):
    if not isinstance(raw, list):
        raise ValueError("input root must be an array")

    records = []
    seen_tags = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"item {index} must be an object")

        tag = item.get("tag")
        if not isinstance(tag, str):
            raise ValueError(f"item {index} has invalid tag")
        if tag in seen_tags:
            raise ValueError(f"duplicate tag: {tag}")
        seen_tags.add(tag)

        abc = item.get("abc")
        if (
            not isinstance(abc, list)
            or len(abc) != 3
            or any(isinstance(x, bool) or not isinstance(x, int) for x in abc)
        ):
            raise ValueError(f"item {index} has invalid abc")

        direction = item.get("dir")
        if isinstance(direction, bool) or direction not in (1, -1):
            raise ValueError(f"item {index} has invalid dir")

        kind = item.get("kind")
        if kind not in ("M", "R"):
            raise ValueError(f"item {index} has invalid kind")

        records.append((tag, abc, direction))
    return records


def main():
    with open("input.json", "r", encoding="utf-8") as infile:
        raw = json.load(infile)

    records = parse_records(raw)
    output = {}
    for tag, abc, direction in records:
        output[tag] = record_witnesses(abc, direction)

    with open("bounds.json", "w", encoding="utf-8") as outfile:
        json.dump(output, outfile, ensure_ascii=False, indent=2)
        outfile.write("\n")


if __name__ == "__main__":
    main()
