#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import ctypes
import json
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKER = "[REF]"
MIN_AVAILABLE_MIB = 1700.0


def available_memory_mib():
    """Return available physical memory in MiB on Windows, else None."""
    if os.name != "nt":
        return None
    try:
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        if not ok:
            return None
        return status.ullAvailPhys / (1024.0 * 1024.0)
    except Exception:
        return None


def reject(message):
    raise ValueError(message)


def is_index(value):
    return isinstance(value, int) and not isinstance(value, bool)


def find_all_starts(text, needle):
    """All exact, possibly overlapping starts; empty needle has zero hits."""
    if not needle:
        return []
    starts = []
    start = 0
    while True:
        found = text.find(needle, start)
        if found < 0:
            break
        starts.append(found)
        start = found + 1
    return starts


def load_json(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    available = available_memory_mib()
    if available is not None and available < MIN_AVAILABLE_MIB:
        raise SystemExit("available memory below 1700 MiB; stop")

    pack = load_json("pack.json")
    if not isinstance(pack, dict):
        reject("pack.json root must be an object")

    proof = {}
    total = 0

    for article_name, article in pack.items():
        if not isinstance(article_name, str) or not article_name:
            reject("invalid article name")
        if not isinstance(article, dict):
            reject("article %r must be an object" % (article_name,))
        paragraphs = article.get("p")
        explanations = article.get("f")
        if not isinstance(paragraphs, list):
            reject("article %r: p must be a list" % (article_name,))
        if not isinstance(explanations, list):
            reject("article %r: f must be a list" % (article_name,))
        if not all(isinstance(text, str) for text in paragraphs):
            reject("article %r: paragraph is not a string" % (article_name,))
        if not all(isinstance(text, str) for text in explanations):
            reject("article %r: explanation is not a string" % (article_name,))

        marker_positions = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            positions = find_all_starts(paragraph, MARKER)
            if not positions:
                reject(
                    "article %r paragraph %d has no %s"
                    % (article_name, paragraph_index, MARKER)
                )
            marker_positions.append(positions)

        proposals = load_json(article_name + ".json")
        if not isinstance(proposals, list):
            reject("article %r proposals must be a list" % (article_name,))

        seen = set()
        records = []
        for item_index, item in enumerate(proposals):
            if not isinstance(item, dict):
                reject(
                    "article %r proposal %d is not an object"
                    % (article_name, item_index)
                )
            for key in ("p", "i", "f", "quote", "caption", "use"):
                if key not in item:
                    reject(
                        "article %r proposal %d missing %s"
                        % (article_name, item_index, key)
                    )

            p = item["p"]
            i = item["i"]
            f = item["f"]
            if not is_index(p) or not is_index(i) or not is_index(f):
                reject(
                    "article %r proposal %d: non-integer index"
                    % (article_name, item_index)
                )
            if p < 0 or i < 0 or f < 0:
                reject(
                    "article %r proposal %d: negative index"
                    % (article_name, item_index)
                )
            if p >= len(paragraphs) or f >= len(explanations):
                reject(
                    "article %r proposal %d: index out of range"
                    % (article_name, item_index)
                )
            if i >= len(marker_positions[p]):
                reject(
                    "article %r proposal %d: marker index out of range"
                    % (article_name, item_index)
                )

            pair = (p, i)
            if pair in seen:
                reject(
                    "article %r proposal %d: duplicate p/i %r"
                    % (article_name, item_index, pair)
                )
            seen.add(pair)

            quote = item["quote"]
            caption = item["caption"]
            use = item["use"]
            if not isinstance(quote, str):
                reject(
                    "article %r proposal %d: quote is not a string"
                    % (article_name, item_index)
                )
            if not isinstance(caption, str):
                reject(
                    "article %r proposal %d: caption is not a string"
                    % (article_name, item_index)
                )
            if not isinstance(use, str):
                reject(
                    "article %r proposal %d: use is not a string"
                    % (article_name, item_index)
                )
            records.append((p, i, f, quote, caption))

        expected = {
            (p_index, i_index)
            for p_index, positions in enumerate(marker_positions)
            for i_index in range(len(positions))
        }
        missing = expected - seen
        if missing:
            reject(
                "article %r missing proposal(s): %r"
                % (article_name, sorted(missing))
            )

        records.sort(key=lambda record: (record[0], record[1]))

        article_proof = []
        for p, i, f, quote, caption in records:
            paragraph = paragraphs[p]
            explanation = explanations[f]
            pos = marker_positions[p][i]

            q_all = find_all_starts(paragraph, quote)
            qlen = len(quote)
            if qlen == 0:
                q_hit = []
            else:
                marker_end = pos + len(MARKER)
                q_hit = [
                    start
                    for start in q_all
                    if start <= pos and start + qlen >= marker_end
                ]

            c_all = find_all_starts(explanation, caption)
            clen = len(caption)

            n_p = len(marker_positions[p])
            n_q = quote.count(MARKER)
            strict = (
                1 <= qlen <= 180
                and 1 <= clen <= 180
                and len(q_hit) > 0
                and len(c_all) > 0
            )

            article_proof.append(
                {
                    "p": p,
                    "i": i,
                    "f": f,
                    "pos": pos,
                    "q_all": q_all,
                    "q_hit": q_hit,
                    "c_all": c_all,
                    "strict": strict,
                    "n_p": n_p,
                    "n_q": n_q,
                    "qlen": qlen,
                    "clen": clen,
                }
            )

        proof[article_name] = article_proof
        total += len(article_proof)

    output_path = os.path.join(BASE_DIR, "proof.json")
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(proof, handle, ensure_ascii=False, indent=1)
        handle.write("\n")

    print("proof.json %d" % total)


if __name__ == "__main__":
    main()
