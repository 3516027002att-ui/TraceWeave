import json
import math
import os

BITS = {"o": 8, "i": 4, "n": 2, "a": 1}
J_ORDER = [
    "",
    "i",
    "n",
    "a",
    "in",
    "ia",
    "na",
    "ina",
    "o",
    "oi",
    "on",
    "oa",
    "oin",
    "oia",
    "ona",
    "oina",
]


def _reject_constant(value):
    raise ValueError("non-finite number not allowed: " + value)


def _parse_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number not allowed: " + value)
    return number


J_SUBSETS = {}
for _j in J_ORDER:
    _jmask = 0
    for _ch in _j:
        _jmask |= BITS[_ch]
    _subsets = []
    for _kmask in range(16):
        if (_kmask & ~_jmask) == 0:
            _sign = -1 if (bin(_kmask & 7).count("1") & 1) else 1
            _subsets.append((_kmask, _sign))
    J_SUBSETS[_j] = _subsets


def _load_prob(path):
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(
            fp,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
        )
    return data["prob"]


def _summarize_row(prob_row):
    month = prob_row[0]
    parent = prob_row[1]
    rows = prob_row[2]
    tables = [
        [[0.0, 0.0] for _ in range(16)],
        [[0.0, 0.0] for _ in range(16)],
    ]
    for record in rows:
        o = record[0]
        i = record[1]
        f = record[2]
        n = record[3]
        a = record[4]
        first_score = record[5]
        two_score = record[6]
        if not math.isfinite(first_score) or not math.isfinite(two_score):
            raise ValueError("NaN or Infinity score is not allowed")
        state = (o << 3) | (i << 2) | (n << 1) | a
        tables[f][state][0] = first_score
        tables[f][state][1] = two_score

    min_values = {}
    pass_counts = {}
    for f in (0, 1):
        table = tables[f]
        for state in range(16):
            original_sign = -1 if (bin(state & 7).count("1") & 1) else 1
            for j in J_ORDER:
                subsets = J_SUBSETS[j]
                total_first = 0
                total_two = 0
                for flip_mask, flip_sign in subsets:
                    cell = table[state ^ flip_mask]
                    total_first += flip_sign * cell[0]
                    total_two += flip_sign * cell[1]
                denominator = len(subsets)
                margin_first = original_sign * (total_first / denominator)
                margin_two = original_sign * (total_two / denominator)
                for score_index, margin in ((0, margin_first), (1, margin_two)):
                    key = (f, score_index, j)
                    if key in min_values:
                        if margin < min_values[key]:
                            min_values[key] = margin
                        if margin > 1e-8:
                            pass_counts[key] += 1
                    else:
                        min_values[key] = margin
                        pass_counts[key] = 1 if margin > 1e-8 else 0

    summary = []
    for f in (0, 1):
        for score_index in (0, 1):
            for j in J_ORDER:
                key = (f, score_index, j)
                summary.append(
                    [
                        f,
                        score_index,
                        j,
                        min_values[key],
                        pass_counts[key],
                    ]
                )
    return [month, parent, summary]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "merged.json")
    if os.path.exists(output_path):
        raise FileExistsError("merged.json already exists")
    models = [
        ("dec", "dec.json"),
        ("qwen", "qwen.json"),
        ("bloom", "bloom.json"),
        ("smol", "smol.json"),
    ]
    merged = {}
    for short_name, filename in models:
        prob = _load_prob(os.path.join(base_dir, filename))
        merged[short_name] = [_summarize_row(row) for row in prob]
    payload = json.dumps(
        merged,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    with open(output_path, "x", encoding="utf-8") as fp:
        fp.write(payload)
        fp.write("\n")


if __name__ == "__main__":
    main()
