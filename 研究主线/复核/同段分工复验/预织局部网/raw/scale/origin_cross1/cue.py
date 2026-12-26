# cue.py
import re
import json
import hashlib

MATCH_RE = re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')


def analyze_observation(text, text_len, matches, obs):
    assert isinstance(obs, dict)
    assert "ids" in obs and "offsets" in obs
    ids = obs["ids"]
    offsets = obs["offsets"]
    assert isinstance(ids, list)
    assert isinstance(offsets, list)
    n = len(offsets)
    assert len(ids) == n
    for i in range(n):
        assert type(ids[i]) is int
        pair = offsets[i]
        assert isinstance(pair, (list, tuple))
        assert len(pair) == 2
        s = pair[0]
        e = pair[1]
        assert type(s) is int and type(e) is int
        assert 0 <= s <= e <= text_len

    ordered = True
    prev_start = -1
    for pair in offsets:
        s = pair[0]
        if s < prev_start:
            ordered = False
        prev_start = s
    order = range(n) if ordered else sorted(
        range(n), key=lambda i: offsets[i][0]
    )

    active = {}
    rows = []
    base = 0

    for ms, me in matches:
        while base < n and offsets[order[base]][1] <= ms:
            base += 1

        pos = base
        first = -1
        last = -1
        targets = []
        sources = []

        while pos < n:
            k = order[pos]
            pair = offsets[k]
            s = pair[0]
            if s >= me:
                break
            e = pair[1]
            if s < e and ms < e:
                if first == -1 or k < first:
                    first = k
                if k > last:
                    last = k
                if s >= ms and e <= me:
                    tok = text[s:e]
                    if tok.isascii() and tok.isdigit():
                        sources.append((s, k, ids[k]))
                        if k > 0:
                            targets.append((k, s))
            pos += 1

        if not ordered and len(targets) > 1:
            targets.sort()

        if first != -1:
            for t, ts in targets:
                prefix = text[ms:ts]
                cand = []
                ent = active.get(prefix)
                if ent is not None:
                    for lt, ss, ci, cid in ent:
                        if lt < first:
                            assert not cand or cand[-1][0] < ss
                            cand.append([ss, ci, cid])
                rows.append([ms, t, cand])

        if last != -1:
            for s, k, cid in sources:
                prefix = text[ms:s]
                entry = (last, ms, k, cid)
                lst = active.get(prefix)
                if lst is None:
                    active[prefix] = [entry]
                else:
                    lst.append(entry)

    canonical = json.dumps(rows, separators=(',', ':')).encode('ascii')
    triples = 0
    for row in rows:
        triples += len(row[2])

    return [len(rows), triples, hashlib.sha256(canonical).hexdigest()]


def main():
    results = []

    for j in range(158):
        with open(f"u{j}.txt", "r", encoding="utf-8", newline="") as f:
            text = f.read()
        text_len = len(text)
        matches = [(m.start(), m.end()) for m in MATCH_RE.finditer(text)]

        for m in range(4):
            with open(f"o{4 * j + m}.json", "r", encoding="utf-8") as f:
                obs = json.load(f)
            results.append(
                analyze_observation(text, text_len, matches, obs)
            )

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(results, f, separators=(',', ':'))


if __name__ == "__main__":
    main()
