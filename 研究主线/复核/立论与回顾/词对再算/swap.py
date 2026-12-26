import json
import re
import sys
from collections import defaultdict, deque


PAIRS = [
    ("true", "false"),
    ("more", "less"),
    ("first", "second"),
    ("greater", "smaller"),
    ("former", "latter"),
    ("majority", "minority"),
    ("right", "wrong"),
    ("permitted", "forbidden"),
    ("cause", "effect"),
    ("can", "cannot"),
    ("all", "none"),
    ("either", "neither"),
    ("same", "different"),
    ("always", "never"),
    ("possible", "impossible"),
    ("higher", "lower"),
    ("better", "worse"),
    ("public", "private"),
]

WORD_RE = re.compile(r"\b[a-z]+\b")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

WORD_TO_PAIR = {}
for _pid, (_a, _b) in enumerate(PAIRS):
    WORD_TO_PAIR[_a] = (_pid, 0)
    WORD_TO_PAIR[_b] = (_pid, 1)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def max_matching_cover(edges):
    if not edges:
        return [], []

    adj = defaultdict(list)
    left_set = set()
    right_set = set()
    for idx, e in enumerate(edges):
        seg = e[0]
        u = (seg, e[2])
        v = (seg, e[3])
        adj[u].append((v, idx))
        left_set.add(u)
        right_set.add(v)

    left_nodes = sorted(left_set)
    for u in left_nodes:
        adj[u].sort(key=lambda x: (x[0], x[1]))

    pair_u = {u: None for u in left_nodes}
    pair_v = {v: None for v in right_set}
    inf = 10**18
    dist = {}

    def bfs():
        q = deque()
        for u in left_nodes:
            if pair_u[u] is None:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = inf
        d_nil = inf
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= d_nil:
                continue
            for v, _ei in adj[u]:
                pu = pair_v[v]
                if pu is None:
                    d_nil = du + 1
                else:
                    pu0 = pu[0]
                    if dist[pu0] == inf:
                        dist[pu0] = du + 1
                        q.append(pu0)
        return d_nil

    def dfs(u, d_nil):
        du = dist[u]
        for v, ei in adj[u]:
            pu = pair_v[v]
            if pu is None:
                if du + 1 == d_nil:
                    pair_u[u] = (v, ei)
                    pair_v[v] = (u, ei)
                    return True
            elif dist[pu[0]] == du + 1:
                if dfs(pu[0], d_nil):
                    pair_u[u] = (v, ei)
                    pair_v[v] = (u, ei)
                    return True
        dist[u] = inf
        return False

    while True:
        d_nil = bfs()
        if d_nil == inf:
            break
        for u in left_nodes:
            if pair_u[u] is None:
                dfs(u, d_nil)

    matching = sorted(pair_u[u][1] for u in left_nodes if pair_u[u] is not None)

    matched_edge = {
        u: pair_u[u][1] for u in left_nodes if pair_u[u] is not None
    }
    z_left = set()
    z_right = set()
    q = deque()
    for u in left_nodes:
        if pair_u[u] is None:
            z_left.add(u)
            q.append(u)

    while q:
        u = q.popleft()
        me = matched_edge.get(u)
        for v, ei in adj[u]:
            if ei == me:
                continue
            if v not in z_right:
                z_right.add(v)
                mv = pair_v[v]
                if mv is not None:
                    u2 = mv[0]
                    if u2 not in z_left:
                        z_left.add(u2)
                        q.append(u2)

    cover = []
    for u in left_nodes:
        if u not in z_left:
            cover.append([u[0], u[1]])
    for v in z_right:
        cover.append([v[0], v[1]])
    cover.sort()

    if len(matching) != len(cover):
        raise RuntimeError("matching and cover sizes differ")

    used_vertices = set()
    for ei in matching:
        e = edges[ei]
        u = (e[0], e[2])
        v = (e[0], e[3])
        if u in used_vertices or v in used_vertices:
            raise RuntimeError("matching uses a repeated endpoint")
        used_vertices.add(u)
        used_vertices.add(v)

    cover_set = {(x[0], x[1]) for x in cover}
    for e in edges:
        u = (e[0], e[2])
        v = (e[0], e[3])
        if u not in cover_set and v not in cover_set:
            raise RuntimeError("cover does not cover every edge")

    return matching, cover


def build_article(text_raw, prop_raw):
    text = {str(k): v for k, v in text_raw.items()}
    quotes_by_seg = {k: [] for k in text}

    steps = prop_raw.get("steps")
    if not isinstance(steps, list):
        raise ValueError("steps is not a list")

    for step in steps:
        evidence = step.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError("evidence is not a list")
        for item in evidence:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("evidence item is not [p, q]")
            p_raw, q = item
            seg = str(p_raw)
            if seg not in text:
                raise ValueError("evidence refers to unknown segment")
            if not isinstance(q, str) or q == "":
                raise ValueError("evidence quote is empty or not a string")
            s = text[seg]
            pos = s.find(q)
            if pos < 0:
                raise ValueError("evidence quote not found")
            if s.find(q, pos + 1) >= 0:
                raise ValueError("evidence quote is not unique")
            quotes_by_seg[seg].append((pos, pos + len(q)))

    for seg, s in text.items():
        if not quotes_by_seg[seg]:
            raise ValueError("segment has no evidence quote")

    edges = []

    for seg_key, s in text.items():
        seg_id = int(seg_key)
        quotes = quotes_by_seg[seg_key]

        sentence_intervals = []
        start = 0
        for m in SENT_RE.finditer(s):
            sentence_intervals.append((start, m.start()))
            start = m.end()
        sentence_intervals.append((start, len(s)))

        retained_sentences = []
        for sa, sb in sentence_intervals:
            for qa, qb in quotes:
                if qa < sb and sa < qb:
                    retained_sentences.append((sa, sb))
                    break

        occ = {w: [] for pair in PAIRS for w in pair}
        for m in WORD_RE.finditer(s):
            w = m.group()
            if w not in WORD_TO_PAIR:
                continue
            a = m.start()
            b = m.end()
            blocked = False
            for qa, qb in quotes:
                if a < qb and qa < b:
                    blocked = True
                    break
            if not blocked:
                occ[w].append((a, b))

        for pid, (w1, w2) in enumerate(PAIRS):
            occ1 = occ[w1]
            occ2 = occ[w2]
            if not occ1 or not occ2:
                continue
            equal_len = len(w1) == len(w2)

            for s1, e1 in occ1:
                for s2, e2 in occ2:
                    if s1 < s2:
                        lo, lo_end, hi, hi_end = s1, e1, s2, e2
                    else:
                        lo, lo_end, hi, hi_end = s2, e2, s1, e1

                    t = None
                    if not equal_len:
                        needs_check = False
                        for qa, qb in quotes:
                            if qa >= lo_end and qb <= hi:
                                needs_check = True
                                break
                        if needs_check:
                            if s1 < s2:
                                t = s[:s1] + w2 + s[e1:s2] + w1 + s[e2:]
                            else:
                                t = s[:s2] + w1 + s[e2:s1] + w2 + s[e1:]
                            ok = True
                            for qa, qb in quotes:
                                if s[qa:qb] != t[qa:qb]:
                                    ok = False
                                    break
                            if not ok:
                                continue

                    if t is None:
                        if s1 < s2:
                            t = s[:s1] + w2 + s[e1:s2] + w1 + s[e2:]
                        else:
                            t = s[:s2] + w1 + s[e2:s1] + w2 + s[e1:]

                    x = lo
                    while x < hi_end and s[x] == t[x]:
                        x += 1
                    if x >= hi_end:
                        raise RuntimeError("swap did not change the text")
                    dmin = x

                    y = hi_end - 1
                    while y >= lo and s[y] == t[y]:
                        y -= 1
                    dmax = y

                    k_val = None
                    for qa, qb in quotes:
                        left_k = None
                        right_k = None

                        if dmin < qa:
                            z = dmax if dmax < qa - 1 else qa - 1
                            while z >= dmin and s[z] == t[z]:
                                z -= 1
                            if z >= dmin:
                                left_k = qa - z

                        if dmax >= qb:
                            z = dmin if dmin > qb else qb
                            while z <= dmax and s[z] == t[z]:
                                z += 1
                            if z <= dmax:
                                right_k = z - qb + 1

                        if left_k is None:
                            qk = right_k
                        elif right_k is None:
                            qk = left_k
                        else:
                            qk = left_k if left_k < right_k else right_k

                        if qk is not None:
                            if k_val is None or qk < k_val:
                                k_val = qk

                    if k_val is None:
                        raise RuntimeError("no finite expansion distance")

                    survive = 1
                    for sa, sb in retained_sentences:
                        if s[sa:sb] != t[sa:sb]:
                            survive = 0
                            break

                    edges.append(
                        (seg_id, pid, s1, s2, k_val, survive)
                    )

    edges.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))
    matching, cover = max_matching_cover(edges)
    return {
        "edges": [list(e) for e in edges],
        "matching": matching,
        "cover": cover,
    }


def main():
    text_first = load_json("first.json")
    text_second = load_json("second.json")
    prop_first = load_json("first_prop.json")
    prop_second = load_json("second_prop.json")

    result = {
        "first": build_article(text_first, prop_first),
        "second": build_article(text_second, prop_second),
    }

    with open("swap.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))

    for name in ("first", "second"):
        part = result[name]
        print(
            name,
            "edges=" + str(len(part["edges"])),
            "matching=" + str(len(part["matching"])),
            "cover=" + str(len(part["cover"])),
        )


if __name__ == "__main__":
    sys.setrecursionlimit(1000000)
    main()
