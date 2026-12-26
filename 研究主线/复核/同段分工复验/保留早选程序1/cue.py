import json

EPS = 1e-8
SITE_COUNT = 637
READ_COUNT = 6
METHOD_COUNT = 3
INF = float("inf")


def fail(message):
    raise ValueError(message)


def is_number(value):
    if type(value) is int:
        return True
    return type(value) is float and value == value and value != INF and value != -INF


def validate_scores(array, candidate_count):
    if not isinstance(array, list):
        fail("score array must be a list")
    if len(array) != candidate_count:
        fail("score arrays must have equal lengths")
    for value in array:
        if not is_number(value):
            fail("score must be a finite number")


def validate_tops(tops, endpoint_count, scores, candidate_count):
    if not isinstance(tops, list):
        fail("tops must be a list")
    if len(tops) != endpoint_count:
        fail("tops length must match ends length")
    for top in tops:
        if not isinstance(top, list):
            fail("each top must be a list")
        for index in top:
            if type(index) is not int or index < 0 or index >= candidate_count:
                fail("top index out of range")
    maximum = max(scores)
    final_top = tops[-1]
    final_set = set(final_top)
    near_maximum_count = 0
    for index, value in enumerate(scores):
        if maximum - value <= EPS:
            near_maximum_count += 1
            if index not in final_set:
                fail("final top is missing a maximum column")
    if len(final_top) != near_maximum_count:
        fail("final top contains extra or duplicate columns")


def singleton_union(tops, positions):
    columns = set()
    for position in positions:
        top = tops[position]
        if len(top) == 1:
            columns.add(top[0])
    return sorted(columns)


def validate_early_index(s, tops):
    if type(s) is not int or s < 0 or s >= len(tops):
        fail("early decision index out of range")


def make_variant(header, scores, ordered_scores):
    k = len(header)
    if k == 0:
        return [[], [], []]
    t = ordered_scores[k - 1]
    lower = [index for index, value in enumerate(scores) if value > t + EPS]
    upper = [index for index, value in enumerate(scores) if value >= t - EPS]
    if len(upper) == k:
        lower = upper
    if len(lower) > k or len(upper) < k:
        fail("candidate bounds do not bracket k")
    return [header, lower, upper]


def process_method(method, ends, scores, candidate_count):
    if not isinstance(method, list) or len(method) != 3:
        fail("method must have length 3")
    tops, pair, triple = method
    if not isinstance(pair, list) or len(pair) != 3:
        fail("pair must have length 3")
    if not isinstance(triple, list) or len(triple) != 3:
        fail("triple must have length 3")
    validate_tops(tops, len(ends), scores, candidate_count)
    pair_s = pair[0]
    triple_s = triple[0]
    validate_early_index(pair_s, tops)
    validate_early_index(triple_s, tops)
    final_index = len(tops) - 1
    pair_header = singleton_union(tops, (pair_s, final_index))
    triple_header = singleton_union(tops, (triple_s, final_index))
    all_header = singleton_union(tops, range(len(tops)))
    ordered_scores = None
    if pair_header or triple_header or all_header:
        ordered_scores = sorted(scores, reverse=True)
    pair_variant = make_variant(pair_header, scores, ordered_scores)
    triple_variant = make_variant(triple_header, scores, ordered_scores)
    all_variant = make_variant(all_header, scores, ordered_scores)
    return [pair_variant, triple_variant, all_variant]


def process_site(score_row, vote_row):
    if not isinstance(score_row, list) or len(score_row) != 6:
        fail("score row must have length 6")
    if not isinstance(vote_row, list) or len(vote_row) != 2:
        fail("vote row must have length 2")
    reads = score_row[5]
    if not isinstance(reads, list) or len(reads) != READ_COUNT:
        fail("reads must have length 6")
    read = reads[3]
    if not isinstance(read, list) or len(read) != 5:
        fail("reads[3] must have length 5")
    ends, methods = vote_row
    if not isinstance(ends, list) or len(ends) == 0:
        fail("ends must be a nonempty list")
    if len(set(ends)) != len(ends):
        fail("ends must be distinct")
    if not isinstance(methods, list) or len(methods) != METHOD_COUNT:
        fail("methods must have length 3")
    if read[0] != ends[-1]:
        fail("read endpoint does not match final vote endpoint")
    score_arrays = read[3:6]
    first = score_arrays[0]
    if not isinstance(first, list) or len(first) == 0:
        fail("score arrays must be nonempty lists")
    candidate_count = len(first)
    for array in score_arrays:
        validate_scores(array, candidate_count)
    site_result = []
    for method_index in range(METHOD_COUNT):
        site_result.append(
            process_method(
                methods[method_index],
                ends,
                score_arrays[method_index],
                candidate_count,
            )
        )
    return site_result


def main():
    with open("scores.json", "r", encoding="utf-8") as handle:
        scores = json.load(handle)
    with open("votes.json", "r", encoding="utf-8") as handle:
        votes = json.load(handle)
    if not isinstance(scores, list) or len(scores) != SITE_COUNT:
        fail("scores must contain 637 rows")
    if not isinstance(votes, list) or len(votes) != SITE_COUNT:
        fail("votes must contain 637 rows")
    result = []
    for index in range(SITE_COUNT):
        result.append(process_site(scores[index], votes[index]))
        scores[index] = None
        votes[index] = None
    del scores, votes
    with open("cues.json", "x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False)


if __name__ == "__main__":
    main()
