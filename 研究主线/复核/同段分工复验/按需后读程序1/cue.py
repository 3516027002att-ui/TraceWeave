import json
import re
import tokenizers

MARK_RE = re.compile(r"\[REF\]")
CUT_STEPS = (0, 1, 4, 16, 64)
EXPECTED_SITES = 637


class Site:
    __slots__ = ("doc", "p", "m", "ids", "b", "L", "cuts")

    def __init__(self, doc, p, m, ids, b, L, cuts):
        self.doc = doc
        self.p = p
        self.m = m
        self.ids = ids
        self.b = b
        self.L = L
        self.cuts = cuts


def offsets_use_bytes(tokenizer):
    probe = "a\u00e9a"
    encoding = tokenizer.encode(probe, add_special_tokens=False)
    if not encoding.offsets:
        return False
    return max(end for _, end in encoding.offsets) > len(probe)


def mark_spans(text, byte_offsets):
    spans = []
    if byte_offsets:
        for match in MARK_RE.finditer(text):
            spans.append((
                len(text[:match.start()].encode("utf-8")),
                len(text[:match.end()].encode("utf-8")),
            ))
    else:
        for match in MARK_RE.finditer(text):
            spans.append((match.start(), match.end()))
    return spans


def mark_token_bounds(offsets, spans):
    n = len(offsets)
    firsts = []
    lasts = []
    cursor = 0

    for ms, me in spans:
        i = cursor
        while i < n and offsets[i][1] <= ms:
            i += 1
        cursor = i

        first = -1
        last = -1
        j = i
        while j < n and offsets[j][0] < me:
            ts, te = offsets[j]
            if te > ms:
                if first == -1:
                    first = j
                last = j
            j += 1

        if first == -1:
            raise ValueError("literal [REF] mark has no intersecting token")
        firsts.append(first)
        lasts.append(last)

    return firsts, lasts


def validate(pack, rows, docs):
    if len(rows) != EXPECTED_SITES:
        raise ValueError("expected %d rows, got %d" % (EXPECTED_SITES, len(rows)))

    if len(docs) != len(pack):
        raise ValueError("docs stats count mismatch")
    if list(docs.keys()) != list(pack.keys()):
        raise ValueError("docs stats key order mismatch")

    for doc, stats in docs.items():
        if len(stats) != 3:
            raise ValueError("bad doc stats shape")
        if type(stats[0]) is not int or type(stats[1]) is not int:
            raise ValueError("token sums must be integers")
        if stats[0] < 0 or stats[1] < 0:
            raise ValueError("token sums must be nonnegative")

        policies = stats[2]
        if len(policies) != 5:
            raise ValueError("bad policy stats length")
        for policy_row in policies:
            if len(policy_row) != 4:
                raise ValueError("bad policy stats row")
            for value in policy_row:
                if type(value) is not int or value < 0:
                    raise ValueError("policy stat must be nonnegative integer")

    row_index = 0
    for doc, data in pack.items():
        for p, text in enumerate(data["p"]):
            m_count = len(MARK_RE.findall(text))
            if m_count == 0:
                raise ValueError("paragraph has no [REF] mark")

            for m in range(m_count):
                if row_index >= len(rows):
                    raise ValueError("not enough rows")

                row = rows[row_index]
                if len(row) != 7:
                    raise ValueError("bad row shape")

                rdoc, rp, rm, b, L, cuts, chosen = row
                if rdoc != doc or rp != p or rm != m:
                    raise ValueError("row order mismatch")
                if type(rp) is not int or type(rm) is not int:
                    raise ValueError("row indices must be integers")

                if type(b) is not int or type(L) is not int:
                    raise ValueError("b and L must be integers")
                if b < 0 or L < 0 or b > L:
                    raise ValueError("invalid b/L")

                if len(cuts) != 6 or any(type(x) is not int for x in cuts):
                    raise ValueError("bad cuts")
                if cuts[0] != b or cuts[-1] != L:
                    raise ValueError("cut endpoints mismatch")
                if any(cuts[k] > cuts[k + 1] for k in range(5)):
                    raise ValueError("cuts not nondecreasing")
                if any(x < b or x > L for x in cuts):
                    raise ValueError("cut out of bounds")

                if len(chosen) != 5 or any(type(x) is not int for x in chosen):
                    raise ValueError("bad chosen_j list")
                if chosen[0] != 0 or chosen[1] != 3 or chosen[2] not in (0, 3) or chosen[4] != 5:
                    raise ValueError("bad fixed policy choice")
                if not (0 <= chosen[3] <= 3):
                    raise ValueError("bad policy 3 choice")

                row_index += 1

    if row_index != len(rows):
        raise ValueError("extra rows")


def build(tokenizer):
    with open("pack.json", "r", encoding="utf-8") as f:
        pack = json.load(f)

    byte_offsets = offsets_use_bytes(tokenizer)
    rows = []
    docs = {}

    for doc, data in pack.items():
        paragraphs = data["p"]
        captions = data["f"]

        sites = []
        sum_p_tokens = 0

        for p, text in enumerate(paragraphs):
            encoding = tokenizer.encode(text, add_special_tokens=False)
            ids = encoding.ids
            offsets = encoding.offsets
            sum_p_tokens += len(ids)

            spans = mark_spans(text, byte_offsets)
            if not spans:
                raise ValueError("paragraph has no [REF] mark")

            firsts, lasts = mark_token_bounds(offsets, spans)
            token_count = len(ids)

            for m in range(len(spans)):
                b = lasts[m] + 1
                L = firsts[m + 1] if m + 1 < len(firsts) else token_count
                if b > L:
                    raise ValueError("site b exceeds L")

                cuts = [min(b + k, L) for k in CUT_STEPS]
                cuts.append(L)
                sites.append(Site(doc, p, m, ids, b, L, cuts))

        sum_f_tokens = 0
        for caption in captions:
            encoding = tokenizer.encode(caption, add_special_tokens=False)
            sum_f_tokens += len(encoding.ids)

        n_sites = len(sites)
        chosen_by_policy = [[0] * n_sites for _ in range(5)]

        if n_sites:
            init_keys = [tuple(s.ids[:s.b]) for s in sites]
            init_counts = {}
            for key in init_keys:
                init_counts[key] = init_counts.get(key, 0) + 1

            chosen0 = chosen_by_policy[0]
            chosen1 = chosen_by_policy[1]
            chosen2 = chosen_by_policy[2]
            chosen4 = chosen_by_policy[4]

            for i in range(n_sites):
                chosen0[i] = 0
                chosen1[i] = 3
                chosen2[i] = 3 if init_counts[init_keys[i]] > 1 else 0
                chosen4[i] = 5

            chosen3 = [3] * n_sites

            for j in range(3):
                keys = [None] * n_sites
                counts = {}

                for i, site in enumerate(sites):
                    if j == 0:
                        current = init_keys[i]
                    else:
                        current = tuple(site.ids[:site.cuts[j]])
                    key = (init_keys[i], current)
                    keys[i] = key
                    counts[key] = counts.get(key, 0) + 1

                for i in range(n_sites):
                    if chosen3[i] == 3 and counts[keys[i]] == 1:
                        chosen3[i] = j

            chosen_by_policy[3] = chosen3

        for i, site in enumerate(sites):
            chosen_js = [chosen_by_policy[policy][i] for policy in range(5)]
            rows.append([
                site.doc,
                site.p,
                site.m,
                site.b,
                site.L,
                site.cuts,
                chosen_js,
            ])

        policy_stats = []

        for policy in range(5):
            chosen_cuts = [
                sites[i].cuts[chosen_by_policy[policy][i]]
                for i in range(n_sites)
            ]

            independent = sum(chosen_cuts)

            paragraph_max = [0] * len(paragraphs)
            extra = 0
            for i, site in enumerate(sites):
                chosen_cut = chosen_cuts[i]
                if chosen_cut > paragraph_max[site.p]:
                    paragraph_max[site.p] = chosen_cut
                extra += chosen_cut - site.b

            shared = sum(paragraph_max)

            sequences = [
                tuple(sites[i].ids[:chosen_cuts[i]])
                for i in range(n_sites)
            ]
            sequences.sort()

            trie_nodes = 0
            previous = ()
            for sequence in sequences:
                limit = len(sequence) if len(sequence) < len(previous) else len(previous)
                lcp = 0
                while lcp < limit and sequence[lcp] == previous[lcp]:
                    lcp += 1
                trie_nodes += len(sequence) - lcp
                previous = sequence

            policy_stats.append([independent, shared, trie_nodes, extra])

        docs[doc] = [sum_p_tokens, sum_f_tokens, policy_stats]

    validate(pack, rows, docs)

    return {"sites": rows, "docs": docs}


def main():
    tokenizer = tokenizers.Tokenizer.from_file("tokenizer.json")
    tokenizer.no_truncation()
    tokenizer.no_padding()

    result = build(tokenizer)

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
