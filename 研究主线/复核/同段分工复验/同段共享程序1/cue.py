import json
import collections


def main():
    with open("plan.json", "r", encoding="utf-8") as fh:
        plan = json.load(fh)

    sites = plan["sites"]

    doc_order = []
    doc_indices = {}
    para_groups = collections.OrderedDict()
    doc_para_groups = {}

    for idx, row in enumerate(sites):
        doc = row[0]
        p = row[1]
        cuts = row[5]
        chosen = row[6]

        if len(cuts) < 6 or len(chosen) < 4:
            raise ValueError("invalid cuts or chosen length")

        for k in range(4):
            ci = chosen[k]
            if not (0 <= ci < 6):
                raise ValueError("chosen index out of range")

        if doc not in doc_indices:
            doc_order.append(doc)
            doc_indices[doc] = []
            doc_para_groups[doc] = []
        doc_indices[doc].append(idx)

        key = (doc, p)
        if key not in para_groups:
            para_groups[key] = []
            doc_para_groups[doc].append(para_groups[key])
        para_groups[key].append(idx)

    final_indices = set()
    non_final_counts = {doc: 0 for doc in doc_order}

    for key, idxs in para_groups.items():
        final_indices.add(idxs[-1])
        non_final_counts[key[0]] += len(idxs) - 1
        for a in range(len(idxs) - 1):
            cur = sites[idxs[a]]
            nxt = sites[idxs[a + 1]]
            if cur[4] > nxt[3]:
                raise ValueError("non-final L exceeds next b")

    for h in range(4):
        for idx, row in enumerate(sites):
            if idx in final_indices:
                continue
            cuts = row[5]
            base_ep = cuts[row[6][h]]
            ep3 = cuts[3]
            ep5 = cuts[5]
            if base_ep > ep3 or ep3 > ep5:
                raise ValueError("endpoint change decreases")

    def build_variant(h, t):
        picks = []
        for idx, row in enumerate(sites):
            if t is None or idx in final_indices:
                picks.append(row[6][h])
            else:
                picks.append(t)

        bydoc = {}
        for doc in doc_order:
            total_endpoint = 0
            extended = 0
            extra = 0

            for idx in doc_indices[doc]:
                row = sites[idx]
                cuts = row[5]
                ep = cuts[picks[idx]]
                base_ep = cuts[row[6][h]]
                total_endpoint += ep
                if ep > base_ep:
                    extended += 1
                    extra += ep - base_ep

            max_sum = 0
            for idxs in doc_para_groups[doc]:
                pmax = sites[idxs[0]][5][picks[idxs[0]]]
                for i in idxs[1:]:
                    ep = sites[i][5][picks[i]]
                    if ep > pmax:
                        pmax = ep
                max_sum += pmax

            bydoc[doc] = [
                non_final_counts[doc],
                total_endpoint,
                max_sum,
                extended,
                extra,
            ]

        return picks, bydoc

    result = []
    for h in range(4):
        variants = []
        for t in (None, 3, 5):
            picks, bydoc = build_variant(h, t)
            variants.append((t, picks, bydoc))

        for doc in doc_order:
            expected = variants[0][2][doc][2]
            for t, picks, bydoc in variants[1:]:
                if bydoc[doc][2] != expected:
                    raise ValueError("paragraph-max sum is not invariant across t")

        for t, picks, bydoc in variants:
            result.append([h, t, picks, bydoc])

    with open("cues.json", "x", encoding="utf-8") as fh:
        json.dump(result, fh, allow_nan=False)


if __name__ == "__main__":
    main()
