import json


def make_answer(diffs, h):
    appended_lists = [[]] + [[x] for x in range(-3, 6)] + [[11, -7]]
    bits = []
    for extra in appended_lists:
        items = list(diffs) + list(extra)
        ok = 1
        for idx in range(len(items)):
            remaining = items[:idx] + items[idx + 1:]
            if sum(remaining) < h:
                ok = 0
                break
        bits.append(str(ok))
    return "".join(bits)


def build_field_maps(data):
    maps = {"full": {}, "pair": {}, "short": {}}
    for row in data:
        if len(row) != 24:
            raise ValueError("each input row must contain 24 integers")
        diffs = [row[4 * i + 2] - 2 * row[4 * i] for i in range(6)]
        pair_base = []
        for i in range(6):
            pair_base.append(row[4 * i])
            pair_base.append(row[4 * i + 2])
        short_base = [max(diffs)]

        for h in (0, 1):
            answer = make_answer(diffs, h)
            field_values = {
                "full": list(row) + [h],
                "pair": pair_base + [h],
                "short": short_base + [h],
            }
            for kind, field in field_values.items():
                key = tuple(field)
                old = maps[kind].get(key)
                if old is not None and old != answer:
                    raise RuntimeError(
                        "different answers for the same %s field: %r -> %s and %s"
                        % (kind, key, old, answer)
                    )
                maps[kind][key] = answer
    return maps


def make_column_bits(fields):
    d = len(fields[0])
    n = len(fields)
    column_bits = []
    for p in range(d):
        bits = {}
        for i in range(n):
            value = fields[i][p]
            bits[value] = bits.get(value, 0) | (1 << i)
        column_bits.append(bits)
    return column_bits


def component_min_indices(fields, targets):
    n = len(fields)
    if n == 0:
        return []
    d = len(fields[0])
    all_mask = (1 << n) - 1

    target_masks = {}
    for i, target in enumerate(targets):
        target_masks[target] = target_masks.get(target, 0) | (1 << i)

    if len(target_masks) == 1:
        return [0] * n

    bad_masks = [all_mask ^ target_masks[targets[i]] for i in range(n)]
    column_bits = make_column_bits(fields)
    row_column_bits = [
        [column_bits[p][fields[i][p]] for p in range(d)]
        for i in range(n)
    ]

    parent = list(range(n))
    size = [1] * n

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
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    for i in range(n):
        fi = fields[i]
        ti = targets[i]
        bad = bad_masks[i]
        i_bits = row_column_bits[i]
        for j in range(i + 1, n):
            if targets[j] != ti:
                continue
            cand = bad
            fj = fields[j]
            for p in range(d):
                if fi[p] == fj[p]:
                    cand &= i_bits[p]
                    if cand == 0:
                        break
            if cand == 0:
                union(i, j)

    component_min = {}
    for i in range(n):
        root = find(i)
        if root not in component_min or i < component_min[root]:
            component_min[root] = i
    return [component_min[find(i)] for i in range(n)]


def minimal_guarantee_groups(fields, targets, column_bits, target_masks, all_mask):
    n = len(fields)
    d = len(fields[0])
    bad_masks = [all_mask ^ target_masks[targets[i]] for i in range(n)]
    result = []

    subset_masks = list(range(1 << d))
    subset_masks.sort(key=lambda m: (bin(m).count("1"), m))

    for i in range(n):
        row = fields[i]
        bad = bad_masks[i]
        guaranteed = {}
        for mask in subset_masks:
            cand = bad
            for p in range(d):
                if (mask >> p) & 1:
                    cand &= column_bits[p][row[p]]
                    if cand == 0:
                        break
            guaranteed[mask] = (cand == 0)

        chosen_masks = []
        for mask in subset_masks:
            if not guaranteed[mask]:
                continue
            if any((old & mask) == old for old in chosen_masks):
                continue
            chosen_masks.append(mask)

        groups = []
        for mask in chosen_masks:
            groups.append([p for p in range(d) if (mask >> p) & 1])
        groups.sort()
        result.append(groups)
    return result


def main():
    with open("data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    maps = build_field_maps(data)
    output = {}

    for kind in ("full", "pair", "short"):
        field_map = maps[kind]
        fields = [list(key) for key in sorted(field_map.keys())]
        answers = [field_map[tuple(field)] for field in fields]
        n = len(fields)

        target_lists = [
            [ans[:1] for ans in answers],
            [ans[:10] for ans in answers],
            [ans for ans in answers],
        ]
        min_arrays = [component_min_indices(fields, tgt) for tgt in target_lists]

        if kind == "short":
            column_bits = make_column_bits(fields)
            all_mask = (1 << n) - 1
            minimal_arrays = []
            for tgt in target_lists:
                target_masks = {}
                for i, target in enumerate(tgt):
                    target_masks[target] = target_masks.get(target, 0) | (1 << i)
                minimal_arrays.append(
                    minimal_guarantee_groups(
                        fields, tgt, column_bits, target_masks, all_mask
                    )
                )

        entries = []
        for i in range(n):
            mins = [min_arrays[t][i] for t in range(3)]
            if kind == "short":
                extreme = [minimal_arrays[t][i] for t in range(3)]
            else:
                extreme = None
            entries.append([fields[i], answers[i], mins, extreme])
        output[kind] = entries

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
