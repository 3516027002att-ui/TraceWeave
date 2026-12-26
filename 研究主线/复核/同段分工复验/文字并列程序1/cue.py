import json
import math

_EPS = 1e-8


def _is_finite_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    if isinstance(x, float):
        return math.isfinite(x)
    return True


def _check_score_array(arr):
    if not isinstance(arr, list) or len(arr) < 2:
        raise ValueError("invalid score array")
    for x in arr:
        if not _is_finite_number(x):
            raise ValueError("invalid score value")


def _max_two(values, eligible):
    p = eligible[0]
    m = values[p]
    for k in range(1, len(eligible)):
        idx = eligible[k]
        v = values[idx]
        if v > m:
            p = idx
            m = v
    m2 = None
    for idx in eligible:
        if idx == p:
            continue
        v = values[idx]
        if m2 is None or v > m2:
            m2 = v
    return p, m, m2


def _at_least(values, eligible, base):
    try:
        cutoff = base - _EPS
    except OverflowError:
        cutoff = base
    return [idx for idx in eligible if values[idx] >= cutoff]


def _loo_info(values, eligible):
    p, m, m2 = _max_two(values, eligible)
    w_m = _at_least(values, eligible, m)
    if m2 is None or m2 == m:
        w_m2 = w_m
    else:
        w_m2 = _at_least(values, eligible, m2)
    return p, w_m, w_m2


def _loo_pick(info, removed):
    p, w_m, w_m2 = info
    base = w_m2 if removed == p else w_m
    return [idx for idx in base if idx != removed]


def _process_row(word, local, grams, tailgrams, h0, h12):
    all_indices = list(range(len(word)))
    score_arrays = (local, grams, tailgrams, h0, h12)

    word_info = _loo_info(word, all_indices)
    first_picks = word_info[1]
    word_second_winners = word_info[2]

    score_all_info = []
    score_first_info = []
    score_second_info = []
    for arr in score_arrays:
        score_all_info.append(_loo_info(arr, all_indices))
        score_first_info.append(_loo_info(arr, first_picks))
        score_second_info.append(_loo_info(arr, word_second_winners))

    branches = []
    for i in first_picks:
        a = _loo_pick(word_info, i)
        pairs = []
        if len(a) == 1:
            for _ in range(5):
                pairs.append([a[:], a[:]])
        else:
            tight_infos = score_second_info if i == word_info[0] else score_first_info
            for k in range(5):
                tight = _loo_pick(tight_infos[k], i)
                loose = _loo_pick(score_all_info[k], i)
                pairs.append([tight, loose])
        branches.append([i, a, pairs])
    return branches


def main():
    with open("scores.json", "r", encoding="utf-8") as f:
        scores_rows = json.load(f)
    with open("text.json", "r", encoding="utf-8") as f:
        text_rows = json.load(f)

    if not isinstance(scores_rows, list) or not isinstance(text_rows, list):
        raise ValueError("invalid input")
    if len(scores_rows) != 637 or len(text_rows) != 637:
        raise ValueError("invalid row count")

    output = []
    for s, t in zip(scores_rows, text_rows):
        if not isinstance(s, list) or len(s) != 6:
            raise ValueError("invalid scores row")
        if not isinstance(t, list) or len(t) != 10:
            raise ValueError("invalid text row")

        for k in range(5):
            if s[k] != t[k]:
                raise ValueError("mismatched row fields")

        reads = s[5]
        if not isinstance(reads, list) or len(reads) != 6:
            raise ValueError("invalid reads")
        read = reads[3]
        if not isinstance(read, list) or len(read) != 6:
            raise ValueError("invalid read")

        b = s[3]
        length = s[4]
        if not _is_finite_number(b) or not _is_finite_number(length):
            raise ValueError("invalid bounds")

        expected_e = min(b + 16, length)
        e_score = read[0]
        e_text = t[5]
        if not _is_finite_number(e_score) or not _is_finite_number(e_text):
            raise ValueError("invalid e")
        if e_score != expected_e or e_text != expected_e:
            raise ValueError("invalid e value")

        score_word = read[5]
        text_word = t[6]
        if score_word != text_word:
            raise ValueError("word arrays differ")
        _check_score_array(score_word)
        _check_score_array(text_word)

        word = text_word
        local = t[7]
        grams = t[8]
        tailgrams = t[9]
        h0 = read[3]
        h12 = read[4]

        _check_score_array(local)
        _check_score_array(grams)
        _check_score_array(tailgrams)
        _check_score_array(h0)
        _check_score_array(h12)

        n = len(word)
        if (len(local) != n or len(grams) != n or len(tailgrams) != n
                or len(h0) != n or len(h12) != n):
            raise ValueError("score array length mismatch")

        output.append(_process_row(word, local, grams, tailgrams, h0, h12))

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(output, f, allow_nan=False)


if __name__ == "__main__":
    main()
