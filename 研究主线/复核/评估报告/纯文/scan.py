import json
import re
import time
from bisect import bisect_left

PAREN_RE = re.compile(r"\(([A-Za-z]+(?: [A-Za-z]+){0,2})\)")
ASCII_LOWER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def ascii_lower(text):
    return text.translate(ASCII_LOWER)


def build_trie(vocab):
    root = {}
    for phrase in vocab:
        node = root
        for ch in phrase:
            child = node.get(ch)
            if child is None:
                child = {}
                node[ch] = child
            node = child
        node[None] = True
    return root


def global_spans(text, trie):
    if not trie:
        return []
    low = ascii_lower(text)
    n = len(low)
    candidates = []
    for i in range(n):
        ch = low[i]
        if ch < "a" or ch > "z":
            continue
        if i > 0:
            prev = low[i - 1]
            if "a" <= prev <= "z":
                continue
        node = trie
        j = i
        while j < n:
            nxt = node.get(low[j])
            if nxt is None:
                break
            node = nxt
            j += 1
            if None in node:
                if j == n or not ("a" <= low[j] <= "z"):
                    candidates.append((i, j))
    if not candidates:
        return []
    candidates.sort(key=lambda se: (-(se[1] - se[0]), se[0]))
    starts = []
    ends = []
    taken = []
    for s, e in candidates:
        idx = bisect_left(starts, s)
        overlap = False
        if idx > 0 and ends[idx - 1] > s:
            overlap = True
        if not overlap and idx < len(starts) and starts[idx] < e:
            overlap = True
        if overlap:
            continue
        starts.insert(idx, s)
        ends.insert(idx, e)
        taken.append((s, e))
    taken.sort()
    return taken


def fragment_addresses(text, phrase_start):
    if phrase_start > 0 and text[phrase_start - 1] == "(":
        stop = phrase_start - 1
    else:
        stop = phrase_start

    punct = -1
    for i in range(stop - 1, -1, -1):
        ch = text[i]
        if ch == ".":
            if (
                i > 0
                and i + 1 < len(text)
                and "0" <= text[i - 1] <= "9"
                and "0" <= text[i + 1] <= "9"
            ):
                continue
            punct = i
            break
        if ch == "?" or ch == "!" or ch == ";":
            punct = i
            break

    raw_start = punct + 1 if punct >= 0 else 0
    left = raw_start
    right = stop
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if left >= right:
        return stop, stop
    return left, right


def learn_and_scan(data, learn_key, scan_key):
    group_paras = {}
    group_prefixes = {}
    group_texts = {}

    for key, text in data.items():
        if not learn_key(key):
            continue
        for match in PAREN_RE.finditer(text):
            inner = match.group(1)
            low = inner.lower()
            space = low.rfind(" ")
            if space >= 0:
                last = low[space + 1 :]
                prefix = low[:space]
            else:
                last = low
                prefix = ""
            paras = group_paras.get(last)
            if paras is None:
                paras = set()
                group_paras[last] = paras
                group_prefixes[last] = set()
                group_texts[last] = set()
            paras.add(key)
            if prefix:
                group_prefixes[last].add(prefix)
            group_texts[last].add(low)

    vocab_set = set()
    for last, paras in group_paras.items():
        if len(paras) >= 3 and len(group_prefixes[last]) >= 2:
            vocab_set.update(group_texts[last])
    vocab = sorted(vocab_set)
    trie = build_trie(vocab)

    order = {key: index for index, key in enumerate(data)}
    allparen_rows = []
    kept_rows = []
    global_rows = []

    for key, text in data.items():
        if not scan_key(key):
            continue
        for match in PAREN_RE.finditer(text):
            inner = match.group(1)
            low = inner.lower()
            start, end = match.span(1)
            frag_start, frag_end = fragment_addresses(text, start)
            row = [key, start, end, inner, frag_start, frag_end]
            allparen_rows.append(row)
            if low in vocab_set:
                kept_rows.append(row)

        for start, end in global_spans(text, trie):
            frag_start, frag_end = fragment_addresses(text, start)
            global_rows.append(
                [key, start, end, text[start:end], frag_start, frag_end]
            )

    allparen_rows.sort(key=lambda row: (order[row[0]], row[1]))
    kept_rows.sort(key=lambda row: (order[row[0]], row[1]))
    global_rows.sort(key=lambda row: (order[row[0]], row[1]))

    return {
        "vocab": vocab,
        "allparen": allparen_rows,
        "kept": kept_rows,
        "global": global_rows,
    }


def main():
    started = time.perf_counter()
    with open("plain.json", "r", encoding="utf-8") as source:
        data = json.load(source)

    result = {
        "all": learn_and_scan(data, lambda key: True, lambda key: True),
        "transfer": learn_and_scan(
            data,
            lambda key: key.startswith("A."),
            lambda key: key.startswith(("B.", "C.")),
        ),
    }

    with open("found.json", "x", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, separators=(",", ":"))
    elapsed = time.perf_counter() - started

    summary = {
        "lines": {
            round_name: {
                field: len(values)
                for field, values in round_data.items()
            }
            for round_name, round_data in result.items()
        },
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
