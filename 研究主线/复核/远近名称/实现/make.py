#!/usr/bin/env python3
"""Build cases.json from groups.json and inputs.json without touching inputs."""

from pathlib import Path
import argparse
import hashlib
import json

HERE = Path(__file__).resolve().parent
GROUPHASH = "43d69fe600eba20a565245ba3c8ba279c1d7f4947b08af244acb5dd9e4453654"
INHASH = "e0eae363b0f08e9645cd1909f4e031b37183fd12c7f88585bb6737cb597977ba"
MONTHS = [f"2024-{m:02d}" for m in range(7, 13)] + [
    f"2025-{m:02d}" for m in range(1, 7)
]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def layout(text):
    parts = text.split("\n")
    starts = []
    off = 0
    for part in parts:
        starts.append(off)
        off += len(part) + 1
    assert off - 1 == len(text)
    return parts, starts


def spans_of(record, parts, starts):
    spans = {}
    for paragraph, start, end in record["spans"]:
        assert isinstance(paragraph, int) and isinstance(start, int) and isinstance(end, int)
        assert paragraph not in spans
        assert 0 <= paragraph < len(parts)
        assert starts[paragraph] <= start < end <= starts[paragraph] + len(parts[paragraph])
        spans[paragraph] = (start, end)
    return spans


def build():
    assert sha(HERE / "groups.json") == GROUPHASH
    assert sha(HERE / "inputs.json") == INHASH
    groups = json.loads((HERE / "groups.json").read_bytes())
    inputs = json.loads((HERE / "inputs.json").read_bytes())

    classes = groups["classes"]
    assert len(classes) == 4 and all(isinstance(name, str) for name in classes)
    baseline_names = list(classes) + ["Category"]

    reverse = {}
    for key, value in groups["index"].items():
        assert isinstance(key, str) and len(value) == 2
        month, version = value
        assert version in ("A", "B", "C")
        assert key in inputs
        versions = reverse.setdefault(month, {})
        assert version not in versions
        versions[version] = key

    prepared = {}
    for month in MONTHS:
        assert month in groups["months"] and month in reverse
        versions = reverse[month]
        assert set(versions) == {"A", "B", "C"}
        for version in "ABC":
            record = inputs[versions[version]]
            parts, starts = layout(record["text"])
            prepared[(month, version)] = (
                record["text"],
                parts,
                starts,
                spans_of(record, parts, starts),
            )

    batches = {}
    number = 0
    for month in MONTHS:
        month_data = groups["months"][month]
        _, a_parts, a_starts, a_spans = prepared[(month, "A")]
        for version in "ABC":
            _, v_parts, _, _ = prepared[(month, version)]
            assert len(v_parts) == len(a_parts)
            records = []
            for group in month_data["groups"]:
                p = group["parent"]["id"]
                first = group["children"][0]
                q = first["id"]
                assert isinstance(p, int) and isinstance(q, int)
                assert q == p + 1 and 0 <= p < q < len(a_parts)
                assert p in a_spans and q in a_spans

                parent_start, parent_end = a_spans[p]
                child_start, child_end = a_spans[q]
                parent_local_start = parent_start - a_starts[p]
                parent_local_end = parent_end - a_starts[p]
                child_local_start = child_start - a_starts[q]
                child_local_end = child_end - a_starts[q]
                parent_name = group["parent"]["name"]
                child_name = first["name"]
                assert 0 <= parent_local_start < parent_local_end <= len(a_parts[p])
                assert a_parts[p][parent_local_start:parent_local_end] == parent_name
                assert child_local_start == 0
                assert 0 < child_local_end <= len(a_parts[q])
                assert a_parts[q][:child_local_end] == child_name

                local_names = list(baseline_names)
                if parent_name not in local_names:
                    local_names.append(parent_name)
                prefix_parts = v_parts[:p] + a_parts[p : q + 1]
                for local_name in local_names:
                    parts = list(prefix_parts)
                    parent_para = a_parts[p]
                    parts[p] = (
                        parent_para[:parent_local_start]
                        + local_name
                        + parent_para[parent_local_end:]
                    )
                    text = "\n".join(parts)
                    name_start = sum(len(part) + 1 for part in parts[:q])
                    name_end = name_start + child_local_end
                    assert text[name_start:name_end] == child_name
                    records.append(
                        [month, p, version, local_name, text, name_start, name_end]
                    )
            batches[f"{number:03d}"] = records
            number += 1

    isolated = []
    for month in MONTHS:
        _, a_parts, a_starts, a_spans = prepared[(month, "A")]
        month_data = groups["months"][month]
        for group in month_data["groups"]:
            p = group["parent"]["id"]
            first = group["children"][0]
            q = first["id"]
            assert isinstance(p, int) and isinstance(q, int)
            assert q == p + 1 and 0 <= p < q < len(a_parts)
            assert q in a_spans
            child_start, child_end = a_spans[q]
            child_local_start = child_start - a_starts[q]
            child_local_end = child_end - a_starts[q]
            child_name = first["name"]
            assert child_local_start == 0
            assert 0 < child_local_end <= len(a_parts[q])
            assert a_parts[q][:child_local_end] == child_name
            text = "\n" + a_parts[q]
            name_start = 1
            name_end = 1 + child_local_end
            assert text[name_start:name_end] == child_name
            isolated.append([month, p, "I", "", text, name_start, name_end])
    batches[f"{number:03d}"] = isolated
    number += 1
    assert number == 37 and list(batches) == [f"{i:03d}" for i in range(37)]
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    cases = build()
    path = HERE / "cases.json"
    if args.create and not path.exists():
        data = json.dumps(
            cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf8")
        with path.open("xb") as stream:
            stream.write(data)
            stream.write(b"\n")
        action = "created"
    else:
        existing = json.loads(path.read_bytes())
        assert existing == cases, "cases.json differs from rebuilt cases"
        action = "verified"
    total = sum(len(records) for records in cases.values())
    print(action, "batches", len(cases), "records", total)


if __name__ == "__main__":
    main()
