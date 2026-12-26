from pathlib import Path
import json
import math


def fail(message):
    raise ValueError(message)


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    cwd = Path.cwd()
    old = load_json(cwd / "old.json")
    sims = load_json(cwd / "sims.json")

    n = 637
    if not isinstance(old, list) or len(old) != n:
        fail("old.json must have exactly 637 records")

    docs = []
    paragraphs = []
    for record in old:
        if not isinstance(record, dict):
            fail("invalid old.json record")
        doc = record["doc"]
        p = record["p"]
        if not isinstance(doc, str) or not isinstance(p, int) or isinstance(p, bool):
            fail("invalid doc or p")
        docs.append(doc)
        paragraphs.append(p)

    if not isinstance(sims, dict):
        fail("invalid sims.json")
    sites = sims["sites"]
    pair_records = sims["pairs"]
    if not isinstance(sites, list) or len(sites) != n:
        fail("sites count mismatch")
    if not isinstance(pair_records, list):
        fail("pairs must be a list")

    token_lists = []
    last_tokens = []
    prefix_ok = []
    for site in sites:
        if not isinstance(site, list) or len(site) != 2:
            fail("invalid site record")
        descriptor = site[0]
        if not isinstance(descriptor, list) or len(descriptor) != 3:
            fail("invalid site descriptor")
        tokens, last_token, prefix = descriptor
        if not isinstance(tokens, list):
            fail("invalid markerTokenIdList")
        if not isinstance(last_token, int) or isinstance(last_token, bool):
            fail("invalid lastTokenIndexWithinParagraph")
        token_lists.append(tokens)
        last_tokens.append(last_token)
        prefix_ok.append(prefix)

    pair_scores = {}
    for record in pair_records:
        if not isinstance(record, list) or len(record) != 4:
            fail("invalid pair record")
        i = record[0]
        j = record[1]
        s = record[2]
        if (
            not isinstance(i, int)
            or isinstance(i, bool)
            or not isinstance(j, int)
            or isinstance(j, bool)
            or i < 0
            or j <= i
            or j >= n
        ):
            fail("invalid pair indices")
        key = (i, j)
        if key in pair_scores:
            fail("duplicate pair")
        if s is None:
            pair_scores[key] = None
        else:
            if not isinstance(s, list) or len(s) != 4:
                fail("invalid pair score list")
            values = []
            for value in s:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    fail("non-finite pair score")
                values.append(value)
            pair_scores[key] = tuple(values)

    allowed = []
    adjacency = [[[] for _ in range(7)] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if docs[i] != docs[j] or token_lists[i] != token_lists[j]:
                continue
            s = pair_scores.get((i, j))
            if s is None:
                fail("missing required pair")
            if paragraphs[i] == paragraphs[j]:
                continue
            if not prefix_ok[i] or not prefix_ok[j]:
                continue
            scores = (
                s[0],
                s[1],
                s[2],
                s[3],
                -abs(paragraphs[i] - paragraphs[j]),
                -abs(i - j),
                -abs(last_tokens[i] - last_tokens[j]),
            )
            allowed.append((i, j, scores))
            for method, score in enumerate(scores):
                adjacency[i][method].append((score, j))
                adjacency[j][method].append((score, i))

    del pair_scores

    neighbors = []
    for i in range(n):
        row = []
        for method in range(7):
            entries = adjacency[i][method]
            entries.sort(key=lambda item: (-item[0], item[1]))
            row.append([k for _, k in entries])
        neighbors.append(row)

    blocks = []
    mutual = [[] for _ in range(7)]
    eps = 1e-8
    for i, j, scores in allowed:
        per_method = []
        for method in range(7):
            threshold = scores[method] - eps
            left = []
            for score, k in adjacency[i][method]:
                if score < threshold:
                    break
                if k != j:
                    left.append(k)
            left.sort()
            right = []
            for score, k in adjacency[j][method]:
                if score < threshold:
                    break
                if k != i:
                    right.append(k)
            right.sort()
            per_method.append([left, right])
            if not left and not right:
                mutual[method].append([i, j])
        blocks.append([i, j, per_method])

    if len(neighbors) != n or any(len(row) != 7 for row in neighbors):
        fail("neighbors shape mismatch")
    if len(blocks) != len(allowed):
        fail("blocks count mismatch")
    if len(mutual) != 7:
        fail("mutual count mismatch")
    for index, block in enumerate(blocks):
        if len(block) != 3 or len(block[2]) != 7:
            fail("block shape mismatch")
        if index and (
            blocks[index - 1][0] > block[0]
            or (blocks[index - 1][0] == block[0] and blocks[index - 1][1] >= block[1])
        ):
            fail("blocks order mismatch")
    for method in range(7):
        total = 0
        for i in range(n):
            total += len(neighbors[i][method])
        if total != 2 * len(allowed):
            fail("neighbor count mismatch")
        current = mutual[method]
        for index in range(len(current) - 1):
            if current[index] >= current[index + 1]:
                fail("mutual order mismatch")

    result = {
        "neighbors": neighbors,
        "blocks": blocks,
        "mutual": mutual,
    }
    with (cwd / "cues.json").open("w", encoding="utf-8") as handle:
        json.dump(
            result,
            handle,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
