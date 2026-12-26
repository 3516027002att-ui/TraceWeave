import itertools
import json
import gc
import tokenizers

PAIR_DATA = (
    ("income inequality", "tourism development"),
    ("income distribution", "globalization"),
)
TOKENIZER_NAMES = ("qwen", "dec", "bloom", "smol")
TASK_NAMES = ("first", "second", "both")


def load_pack_source():
    try:
        with open("pack.json", "r", encoding="utf-8") as handle:
            pack = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read valid UTF-8 JSON from pack.json: {exc}") from exc
    if not isinstance(pack, dict):
        raise ValueError("pack.json root must be a JSON object")
    w17 = pack.get("w17")
    if not isinstance(w17, dict):
        raise ValueError("pack.json must contain a JSON object at key 'w17'")
    p = w17.get("p")
    if not isinstance(p, list) or len(p) <= 9:
        raise ValueError("pack.json w17.p must be a list with index 9")
    src = p[9]
    if not isinstance(src, str):
        raise ValueError("pack.json w17.p[9] must be a string")
    return src


def make_pair_variants(a, b):
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b or a == b:
        raise ValueError("Pair operands must be distinct non-empty strings")
    return (
        (f"from {a} to {b}", ("from", a, "to", b)),
        (f"from {b} to {a}", ("from", b, "to", a)),
        (f"to {b} from {a}", ("to", b, "from", a)),
        (f"to {a} from {b}", ("to", a, "from", b)),
    )


def replace_two_once(text, old1, new1, old2, new2):
    pos1 = text.find(old1)
    pos2 = text.find(old2)
    if pos1 < 0 or pos2 < 0:
        raise ValueError("A variant-0 substring is missing from src")
    end1 = pos1 + len(old1)
    end2 = pos2 + len(old2)
    if pos1 > pos2:
        pos1, end1, new1, pos2, end2, new2 = pos2, end2, new2, pos1, end1, new1
    if end1 > pos2:
        raise ValueError("The two variant-0 substrings overlap in src")
    return text[:pos1] + new1 + text[end1:pos2] + new2 + text[end2:]


def make_documents(src):
    pair_infos = [make_pair_variants(a, b) for a, b in PAIR_DATA]
    variants = [[info[i][0] for i in range(4)] for info in pair_infos]
    slots = [[list(info[i][1]) for i in range(4)] for info in pair_infos]

    old1 = variants[0][0]
    old2 = variants[1][0]
    if old1 == old2:
        raise ValueError("Variant-0 substrings for the two pairs must differ")

    count1 = src.count(old1)
    count2 = src.count(old2)
    if count1 != 1:
        raise ValueError(
            f"Pair 1 variant-0 substring must occur exactly once in src; found {count1}"
        )
    if count2 != 1:
        raise ValueError(
            f"Pair 2 variant-0 substring must occur exactly once in src; found {count2}"
        )

    pos1 = src.find(old1)
    pos2 = src.find(old2)
    if not (pos1 + len(old1) <= pos2 or pos2 + len(old2) <= pos1):
        raise ValueError("The pair variant-0 substrings overlap in src")

    docs = []
    slot_rows = []
    labels_by_task = {"first": [], "second": [], "both": []}

    for i, j in itertools.product(range(4), range(4)):
        docs.append(
            replace_two_once(
                src, old1, variants[0][i], old2, variants[1][j]
            )
        )
        slot_rows.append(slots[0][i] + slots[1][j])
        y1 = i % 2
        y2 = j % 2
        labels_by_task["first"].append(y1)
        labels_by_task["second"].append(y2)
        labels_by_task["both"].append((y1, y2))

    if len(set(docs)) != 16:
        raise ValueError("Constructed 16 strings are not all distinct")
    if len(slot_rows) != 16 or any(len(row) != 8 for row in slot_rows):
        raise ValueError("Pseudo-tokenizer slots must have 8 entries per row")

    return docs, slot_rows, labels_by_task


def tokenize_documents(file_name, docs):
    tokenizer = None
    try:
        try:
            tokenizer = tokenizers.Tokenizer.from_file(file_name)
        except Exception as exc:
            raise ValueError(
                f"Unable to load tokenizer JSON {file_name}: {exc}"
            ) from exc

        try:
            tokenizer.no_padding()
            tokenizer.no_truncation()
        except Exception as exc:
            raise ValueError(
                f"Unable to configure tokenizer {file_name}: {exc}"
            ) from exc

        lengths = []
        encoded_rows = []
        for doc in docs:
            try:
                encoding = tokenizer.encode(doc, add_special_tokens=False)
                ids = list(encoding.ids)
            except Exception as exc:
                raise ValueError(
                    f"Tokenizer {file_name} failed to encode a document: {exc}"
                ) from exc
            if any((not isinstance(token_id, int)) or isinstance(token_id, bool) for token_id in ids):
                raise ValueError(
                    f"Tokenizer {file_name} returned a non-integer token id"
                )
            lengths.append(len(ids))
            encoded_rows.append(ids)

        max_len = max(lengths) if lengths else 0
        padded_rows = [
            ids + [-1] * (max_len - len(ids)) for ids in encoded_rows
        ]
        return lengths, padded_rows
    finally:
        tokenizer = None
        gc.collect()


def reduce_masks(masks):
    unique_masks = set(masks)
    if not unique_masks:
        return []
    ordered = sorted(unique_masks, key=lambda mask: (mask.bit_count(), mask))
    minimal = []
    for mask in ordered:
        redundant = False
        for kept in minimal:
            if (kept & mask) == kept:
                redundant = True
                break
        if not redundant:
            minimal.append(mask)
    return minimal


def minimal_covers(candidates):
    if not candidates:
        return set()
    ordered = sorted(candidates, key=lambda mask: (mask.bit_count(), mask))
    kept = []
    kept_set = set()
    for mask in ordered:
        if mask == 0:
            return {0}
        if 0 in kept_set:
            continue
        bit_count = mask.bit_count()
        redundant = False
        if bit_count <= 16 and (1 << bit_count) <= len(kept):
            sub = (mask - 1) & mask
            while sub:
                if sub in kept_set:
                    redundant = True
                    break
                sub = (sub - 1) & mask
        else:
            for kept_mask in kept:
                if (kept_mask & mask) == kept_mask:
                    redundant = True
                    break
        if not redundant:
            kept.append(mask)
            kept_set.add(mask)
    return kept_set


def solve_hitting_sets(edges, vary):
    edge_list = reduce_masks(edges)
    covers = {0}

    for edge in edge_list:
        edge_bits = []
        remaining = edge
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            edge_bits.append(bit)

        next_covers = set()
        for cover in covers:
            if cover & edge:
                next_covers.add(cover)
            else:
                for bit in edge_bits:
                    next_covers.add(cover | bit)

        covers = minimal_covers(next_covers)
        if not covers:
            break

    result = []
    for mask in covers:
        indices = []
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            indices.append(vary[bit.bit_length() - 1])
        indices.sort()
        result.append(indices)

    result.sort(key=lambda values: (len(values), values))
    return result


def build_representation(lengths, rows, labels_by_task):
    if len(lengths) != 16 or len(rows) != 16:
        raise ValueError("Representation must have 16 rows")

    max_length = max(lengths) if lengths else 0
    width = max((len(row) for row in rows), default=0)
    if width != max_length:
        raise ValueError("Representation width does not match maximum recorded length")
    if any(len(row) != width for row in rows):
        raise ValueError("Representation rows must be padded to a common width")

    vary = []
    for idx in range(width):
        first_value = rows[0][idx]
        for r in range(1, 16):
            if rows[r][idx] != first_value:
                vary.append(idx)
                break

    values = [[row[idx] for idx in vary] for row in rows]
    vary_count = len(vary)

    pair_masks = [[0] * 16 for _ in range(16)]
    for a in range(16):
        row_a = values[a]
        for b in range(a + 1, 16):
            row_b = values[b]
            mask = 0
            for k in range(vary_count):
                if row_a[k] != row_b[k]:
                    mask |= 1 << k
            pair_masks[a][b] = mask

    result = {
        "lengths": list(lengths),
        "vary": vary,
        "values": values,
    }

    for task_name in TASK_NAMES:
        labels = labels_by_task[task_name]
        if len(labels) != 16:
            raise ValueError("Task labels must have 16 entries")

        global_edges = []
        for a in range(16):
            for b in range(a + 1, 16):
                if labels[a] != labels[b]:
                    global_edges.append(pair_masks[a][b])
        global_family = solve_hitting_sets(global_edges, vary)

        local_families = []
        for r in range(16):
            local_edges = []
            for q in range(16):
                if q == r or labels[q] == labels[r]:
                    continue
                if r < q:
                    local_edges.append(pair_masks[r][q])
                else:
                    local_edges.append(pair_masks[q][r])
            local_families.append(solve_hitting_sets(local_edges, vary))

        result[task_name] = {
            "global": global_family,
            "local": local_families,
        }

    return result


def main():
    src = load_pack_source()
    docs, slot_rows, labels_by_task = make_documents(src)

    output = {}
    for tokenizer_name in TOKENIZER_NAMES:
        lengths, padded_rows = tokenize_documents(
            tokenizer_name + ".json", docs
        )
        output[tokenizer_name] = build_representation(
            lengths, padded_rows, labels_by_task
        )

    slot_lengths = [len(row) for row in slot_rows]
    output["slots"] = build_representation(
        slot_lengths, slot_rows, labels_by_task
    )

    try:
        handle = open("cues.json", "x", encoding="utf-8")
    except FileExistsError as exc:
        raise ValueError("cues.json already exists; refusing to overwrite") from exc

    with handle:
        json.dump(output, handle, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
