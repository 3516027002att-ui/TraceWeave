import json
from tokenizers import Tokenizer

SITE_COUNT = 637


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fail(message):
    raise ValueError(message)


def main():
    pack = read_json("pack.json")
    plan = read_json("plan.json")
    votes = read_json("votes.json")
    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()

    if not isinstance(plan, dict) or "sites" not in plan:
        fail("plan.json missing sites")
    sites = plan["sites"]
    if not isinstance(sites, list) or len(sites) != SITE_COUNT:
        fail("plan sites length mismatch")
    if not isinstance(votes, list) or len(votes) != SITE_COUNT:
        fail("votes length mismatch")

    token_cache = {}
    records = []

    for i in range(SITE_COUNT):
        site = sites[i]
        if not isinstance(site, (list, tuple)) or len(site) != 7:
            fail("site row length mismatch")

        doc = site[0]
        p = site[1]
        cuts = site[5]

        if not isinstance(cuts, (list, tuple)) or len(cuts) != 6:
            fail("cuts length mismatch")
        for cut in cuts:
            if type(cut) is not int or cut < 0:
                fail("invalid cut length")

        expected_ends = sorted(set(cuts[:4]))

        vrow = votes[i]
        if not isinstance(vrow, (list, tuple)) or len(vrow) != 2:
            fail("votes row length mismatch")

        ends_raw = vrow[0]
        methods_raw = vrow[1]

        if not isinstance(ends_raw, (list, tuple)):
            fail("ends invalid")
        for endpoint in ends_raw:
            if type(endpoint) is not int or endpoint < 0:
                fail("invalid endpoint")
        if list(ends_raw) != expected_ends:
            fail("ends do not match cuts")
        if len(expected_ends) == 0:
            fail("empty endpoints")

        ends = tuple(ends_raw)

        if not isinstance(methods_raw, (list, tuple)) or len(methods_raw) != 3:
            fail("methods length mismatch")

        if not isinstance(pack, dict) or doc not in pack:
            fail("missing document")
        doc_pack = pack[doc]
        if not isinstance(doc_pack, dict) or "p" not in doc_pack:
            fail("missing paragraphs")
        paragraphs = doc_pack["p"]

        if isinstance(paragraphs, list):
            if type(p) is not int or p < 0 or p >= len(paragraphs):
                fail("paragraph index invalid")
            text = paragraphs[p]
        elif isinstance(paragraphs, dict):
            if p not in paragraphs:
                fail("paragraph key missing")
            text = paragraphs[p]
        else:
            fail("paragraphs invalid")

        if not isinstance(text, str):
            fail("paragraph is not a string")

        cache_key = (doc, p)
        tokens = token_cache.get(cache_key)
        if tokens is None:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            tokens = tuple(ids)
            token_cache[cache_key] = tokens

        if ends[-1] > len(tokens):
            fail("largest endpoint exceeds token count")

        methods = []
        for method_raw in methods_raw:
            if not isinstance(method_raw, (list, tuple)) or len(method_raw) != 3:
                fail("method entry length mismatch")

            tops_raw = method_raw[0]
            if not isinstance(tops_raw, (list, tuple)) or len(tops_raw) != len(ends):
                fail("tops length mismatch")

            tops = []
            for top in tops_raw:
                if not isinstance(top, (list, tuple)):
                    fail("top entry invalid")
                tops.append(tuple(top))

            pair_raw = method_raw[1]
            triple_raw = method_raw[2]

            if not isinstance(pair_raw, (list, tuple)) or len(pair_raw) != 3:
                fail("pair length mismatch")
            if not isinstance(triple_raw, (list, tuple)) or len(triple_raw) != 3:
                fail("triple length mismatch")

            s_pair = pair_raw[0]
            s_triple = triple_raw[0]

            if type(s_pair) is not int or s_pair < 0 or s_pair >= len(ends):
                fail("pair decision index invalid")
            if type(s_triple) is not int or s_triple < 0 or s_triple >= len(ends):
                fail("triple decision index invalid")

            methods.append((tuple(tops), s_pair, s_triple))

        records.append((doc, p, ends, tuple(methods)))

    del pack, plan, sites, votes, tokenizer

    output = []

    for method_index in range(3):
        for rule_position in (1, 2):
            groups = [{}, {}, {}, {}, {}]
            assignments = [None] * SITE_COUNT

            for i, record in enumerate(records):
                doc, p, ends, methods = record
                method = methods[method_index]
                tops = method[0]
                s = method[rule_position]

                if s == len(ends) - 1:
                    continue

                tokens = token_cache[(doc, p)]
                tops_prefix = tops[:s + 1]
                ends_prefix = ends[:s + 1]
                token_current = tokens[:ends[s]]
                token_final = tokens[:ends[-1]]

                keys = (
                    (doc,),
                    (doc, tops_prefix),
                    (doc, tops_prefix, ends_prefix),
                    (doc, tops_prefix, ends_prefix, token_current),
                    (doc, tops_prefix, ends_prefix, token_final),
                )

                result = []
                for level, key in enumerate(keys):
                    first = groups[level].get(key)
                    if first is None:
                        groups[level][key] = i
                        first = i
                    result.append(first)

                assignments[i] = result

            output.append(assignments)

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(output, f, allow_nan=False)


main()
