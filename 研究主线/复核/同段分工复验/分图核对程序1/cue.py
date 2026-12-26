from pathlib import Path
import json
import re
import csv

CUE_RE = re.compile(r'([0-9]+)(?:([A-Za-z])|\(([A-Za-z])\))')


def parse_label(label):
    refs = []
    mask = 0
    for match in CUE_RE.finditer(label):
        if match.group(2) is not None:
            letter = match.group(2).upper()
            pos = match.start(2)
        else:
            letter = match.group(3).upper()
            pos = match.start(3)
        refs.append([int(match.group(1)), letter, pos])
        mask |= 1 << (ord(letter) - 65)
    return refs, mask


def main():
    docs = []
    pars = []
    rids = []
    risks = []
    labels = []

    with Path("marks.tsv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            g = int(row["global"])
            if g != len(docs):
                raise ValueError("global index out of order")
            label = row["label"].strip()
            if not label:
                raise ValueError("empty label")
            risk = int(row["risk"])
            if risk not in (0, 1):
                raise ValueError("invalid risk")
            docs.append(row["doc"])
            pars.append(int(row["p"]))
            rids.append(row["rid"])
            risks.append(risk)
            labels.append(label)

    n = len(docs)

    with Path("sims.json").open("r", encoding="utf-8") as handle:
        sims = json.load(handle)

    sim_sites = sims["sites"]
    if len(sim_sites) != n:
        raise ValueError("sims length mismatch")

    token_lists = []
    cut_ok = []
    for i in range(n):
        entry = sim_sites[i][0]
        token_lists.append(tuple(entry[0]))
        cut_ok.append(bool(entry[2]))

    site_rows = []
    masks = []
    for label in labels:
        refs, mask = parse_label(label)
        site_rows.append(refs)
        masks.append(mask)

    def build_scope(indices, require_tokens):
        groups = {}
        for i in indices:
            if require_tokens:
                key = (docs[i], rids[i], token_lists[i])
            else:
                key = (docs[i], rids[i])
            groups.setdefault(key, []).append(i)

        edges = []
        forks = []
        triangles = []
        extra = []

        parent = list(range(n))
        rank = [0] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra = find(a)
            rb = find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1

        for ids in groups.values():
            m = len(ids)
            local_masks = [masks[i] for i in ids]
            local_pars = [pars[i] for i in ids]
            adj = [0] * m
            has_letter = [0] * 26

            for a in range(m):
                ma = local_masks[a]
                if ma:
                    cm = ma
                    abit = 1 << a
                    while cm:
                        low = cm & -cm
                        has_letter[low.bit_length() - 1] |= abit
                        cm ^= low

            for a in range(m):
                i = ids[a]
                ma = local_masks[a]
                pa = local_pars[a]
                for b in range(a + 1, m):
                    j = ids[b]
                    if local_pars[b] == pa:
                        continue
                    mb = local_masks[b]
                    if ma == 0 or mb == 0:
                        state = 0
                    else:
                        inter = ma & mb
                        if inter == 0:
                            state = 3
                        elif ma == mb:
                            state = 1
                        else:
                            state = 2
                    edges.append([i, j, state])
                    if state == 1 or state == 2:
                        union(i, j)
                        adj[a] |= 1 << b
                        adj[b] |= 1 << a

            for a in range(m):
                ma = local_masks[a]
                if ma == 0:
                    continue
                pa = local_pars[a]
                ia = ids[a]
                for c in range(a + 1, m):
                    if local_pars[c] == pa:
                        continue
                    mc = local_masks[c]
                    if mc == 0 or (ma & mc) != 0:
                        continue
                    bits = adj[a] & adj[c]
                    jc = ids[c]
                    while bits:
                        low = bits & -bits
                        b = low.bit_length() - 1
                        bits ^= low
                        forks.append([ia, ids[b], jc])

            for a in range(m):
                if local_masks[a] == 0:
                    continue
                bbits = adj[a] >> (a + 1)
                while bbits:
                    lowb = bbits & -bbits
                    b = a + 1 + (lowb.bit_length() - 1)
                    bbits ^= lowb
                    common = local_masks[a] & local_masks[b]
                    forbid = 0
                    cm = common
                    while cm:
                        lowc = cm & -cm
                        forbid |= has_letter[lowc.bit_length() - 1]
                        cm ^= lowc
                    cand = (adj[a] & adj[b]) & ~forbid
                    cand >>= b + 1
                    while cand:
                        lowk = cand & -cand
                        k = b + 1 + (lowk.bit_length() - 1)
                        cand ^= lowk
                        triangles.append([ids[a], ids[b], ids[k]])

        for i, j, state in edges:
            if state == 3 and find(i) == find(j):
                extra.append([i, j])

        edges.sort()
        forks.sort()
        triangles.sort()
        extra.sort()

        return {
            "edges": edges,
            "forks": forks,
            "triangles": triangles,
            "extra": extra,
        }

    all_indices = list(range(n))
    clear_indices = [i for i in all_indices if risks[i] == 0]
    same_indices = [i for i in all_indices if risks[i] == 0 and cut_ok[i]]

    output = {
        "sites": site_rows,
        "all": build_scope(all_indices, False),
        "clear": build_scope(clear_indices, False),
        "same": build_scope(same_indices, True),
    }

    with Path("cues.json").open("x", encoding="utf-8") as handle:
        json.dump(output, handle, allow_nan=False)


if __name__ == "__main__":
    main()
