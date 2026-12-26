import json
import math
from fractions import Fraction
from itertools import combinations

MODELS = ("qwen", "dec", "bloom", "smol")
LAYERS = ("0", "12")
CUTS = ("169", "181", "186", "193", "210")
Q2_CUTS = frozenset(("186", "193", "210"))
GROUPINGS = ("0000", "0101", "0011", "0110", "0123")
EPS = Fraction(1, 1000000)
ROBUST_EPS = Fraction(4, 1000000)
MICRO = 1000000


def _reject_constant(value):
    raise ValueError("Non-finite JSON constant: " + str(value))


def _as_fraction(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError(where + ": expected a finite number")
    result = Fraction(value)
    if result.denominator == 0:
        raise ValueError(where + ": non-finite number")
    return result


def _validate_score_matrix(matrix, where):
    if not isinstance(matrix, list) or len(matrix) != 16:
        raise ValueError(where + ": expected 16 rows")
    rows = []
    for r, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError("%s[%d]: expected 8 columns" % (where, r))
        parsed = []
        for c, value in enumerate(row):
            parsed.append(_as_fraction(value, "%s[%d][%d]" % (where, r, c)))
        rows.append(tuple(parsed))
    return tuple(rows)


def _validate_scores(obj):
    if not isinstance(obj, dict):
        raise ValueError("scores.json: top-level value must be an object")
    tables = {}
    for model in MODELS:
        if model not in obj:
            raise ValueError("scores.json: missing model " + model)
        model_obj = obj[model]
        if not isinstance(model_obj, dict):
            raise ValueError("scores.json[%s]: expected an object" % model)
        layer_tables = {}
        for layer in LAYERS:
            if layer not in model_obj:
                raise ValueError("scores.json[%s]: missing layer %s" % (model, layer))
            layer_obj = model_obj[layer]
            if not isinstance(layer_obj, dict):
                raise ValueError("scores.json[%s][%s]: expected an object" % (model, layer))
            cut_tables = {}
            for cut in CUTS:
                if cut not in layer_obj:
                    raise ValueError("scores.json[%s][%s]: missing cut %s" % (model, layer, cut))
                cut_tables[cut] = _validate_score_matrix(
                    layer_obj[cut], "scores[%s][%s][%s]" % (model, layer, cut)
                )
            layer_tables[layer] = cut_tables
        tables[model] = layer_tables
    return tables


def _validate_token_entry(entry, where):
    if not isinstance(entry, dict):
        raise ValueError(where + ": expected an object")
    if "vary" not in entry or "values" not in entry:
        raise ValueError(where + ": missing vary or values")
    vary = entry["vary"]
    if not isinstance(vary, list):
        raise ValueError(where + ".vary: expected a list")
    addresses = []
    for k, address in enumerate(vary):
        if isinstance(address, bool) or not isinstance(address, int):
            raise ValueError("%s.vary[%d]: expected an integer address" % (where, k))
        if address < 0:
            raise ValueError("%s.vary[%d]: negative address" % (where, k))
        if k > 0 and address <= vary[k - 1]:
            raise ValueError(where + ".vary: addresses must be strictly ascending")
        addresses.append(address)
    values = entry["values"]
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError(where + ".values: expected 16 rows")
    rows = []
    width = len(addresses)
    for r, row in enumerate(values):
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("%s.values[%d]: expected %d columns" % (where, r, width))
        parsed = []
        for c, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise ValueError("%s.values[%d][%d]: expected int or str" % (where, r, c))
            parsed.append(value)
        rows.append(tuple(parsed))
    return tuple(addresses), tuple(rows)


def _validate_tokens(obj):
    if not isinstance(obj, dict):
        raise ValueError("tokens.json: top-level value must be an object")
    result = {}
    for name in MODELS + ("slots",):
        if name not in obj:
            raise ValueError("tokens.json: missing " + name)
        result[name] = _validate_token_entry(obj[name], "tokens[%s]" % name)
    return result


def _classify_columns(vary, rows, q, where):
    j_columns = []
    for col_idx, address in enumerate(vary):
        grid = []
        for i in range(4):
            line = []
            for j in range(4):
                row_idx = 4 * i + j if q == 1 else 4 * j + i
                line.append(rows[row_idx][col_idx])
            grid.append(line)

        j_only = True
        for j in range(4):
            base = grid[0][j]
            for i in range(1, 4):
                if grid[i][j] != base:
                    j_only = False
                    break
            if not j_only:
                break
        if j_only and len({grid[0][j] for j in range(4)}) == 1:
            j_only = False

        i_only = True
        for i in range(4):
            base = grid[i][0]
            for j in range(1, 4):
                if grid[i][j] != base:
                    i_only = False
                    break
            if not i_only:
                break
        if i_only and len({grid[i][0] for i in range(4)}) == 1:
            i_only = False

        if j_only:
            j_columns.append((address, col_idx))
        elif not i_only:
            raise ValueError("%s: column at address %d is not one-clause variable" % (where, address))
    return tuple(j_columns)


def _parse_grouping(labels):
    groups = {}
    for j, label in enumerate(labels):
        groups.setdefault(label, []).append(j)
    return tuple(groups.values())


PARAM_GROUPS = tuple(_parse_grouping(labels) for labels in GROUPINGS)


def _build_g(matrix, q):
    g = [[None for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            row_idx = 4 * i + j if q == 1 else 4 * j + i
            row = matrix[row_idx]
            if q == 1:
                s0, s1, s2, s3 = row[0], row[1], row[2], row[3]
            else:
                s0, s1, s2, s3 = row[4], row[5], row[6], row[7]
            g[i][j] = (s0 - s1 + s2 - s3) / 2
    return g


def _gap_for_groups(g, groups):
    best = None
    for group in groups:
        min_positive_label = min(g[i][j] for i in (0, 2) for j in group)
        max_negative_label = max(g[i][j] for i in (1, 3) for j in group)
        value = min_positive_label - max_negative_label
        if best is None or value < best:
            best = value
    return best


def _projected_groups(subset, rows, q):
    groups = {}
    for j in range(4):
        row_idx = j if q == 1 else 4 * j
        row = rows[row_idx]
        key = tuple(row[col_idx] for _, col_idx in subset)
        groups.setdefault(key, []).append(j)
    return tuple(groups.values())


def _micro_float(value):
    try:
        result = float(value * MICRO)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Non-finite micro value") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite micro value")
    return result


def _task_statistics(g):
    correct = 0
    zero = 0
    flips = []
    for i in range(4):
        label = 1 if i in (0, 2) else -1
        for j in range(4):
            value = g[i][j]
            if label * value > EPS:
                correct += 1
            if abs(value) <= EPS:
                zero += 1
    for i in range(4):
        for j, k in ((0, 2), (1, 3)):
            left = g[i][j]
            right = g[i][k]
            if (left > EPS and right < -EPS) or (left < -EPS and right > EPS):
                flips.append([i, j, k])
    flips.sort()
    gaps = []
    for groups in PARAM_GROUPS:
        gap = _gap_for_groups(g, groups)
        gaps.append(_micro_float(gap))
    return correct, zero, flips, gaps


def _minimal_families(eligible, rows, q, g):
    n = len(eligible)
    passing_strict = []
    passing_robust = []
    for size in range(n + 1):
        for positions in combinations(range(n), size):
            subset = tuple(eligible[pos] for pos in positions)
            groups = _projected_groups(subset, rows, q)
            gap = _gap_for_groups(g, groups)
            if gap > 0:
                passing_strict.append(positions)
            if gap > ROBUST_EPS:
                passing_robust.append(positions)

    def minimize(passing):
        result = []
        for candidate in passing:
            candidate_set = set(candidate)
            minimal = True
            for other in passing:
                if len(other) < len(candidate) and all(pos in candidate_set for pos in other):
                    minimal = False
                    break
            if minimal:
                result.append([eligible[pos][0] for pos in candidate])
        result.sort(key=lambda item: (len(item), item))
        return result

    return {
        "strict": minimize(passing_strict),
        "robust": minimize(passing_robust),
    }


def main():
    with open("scores.json", "r", encoding="utf-8") as f:
        raw_scores = json.load(f, parse_float=Fraction, parse_constant=_reject_constant)
    with open("tokens.json", "r", encoding="utf-8") as f:
        raw_tokens = json.load(f, parse_constant=_reject_constant)

    score_tables = _validate_scores(raw_scores)
    token_tables = _validate_tokens(raw_tokens)

    slots_vary, slots_rows = token_tables["slots"]
    slots_columns = {
        1: _classify_columns(slots_vary, slots_rows, 1, "tokens[slots]"),
        2: _classify_columns(slots_vary, slots_rows, 2, "tokens[slots]"),
    }

    result = {}
    for model in MODELS:
        ids_vary, ids_rows = token_tables[model]
        ids_columns = {
            1: _classify_columns(ids_vary, ids_rows, 1, "tokens[%s]" % model),
            2: _classify_columns(ids_vary, ids_rows, 2, "tokens[%s]" % model),
        }

        for layer in LAYERS:
            for cut in CUTS:
                cut_value = int(cut)
                qs = (1, 2) if cut in Q2_CUTS else (1,)
                for q in qs:
                    g = _build_g(score_tables[model][layer][cut], q)
                    correct, zero, flips, gaps = _task_statistics(g)

                    ids_eligible = tuple(
                        (address, col_idx)
                        for address, col_idx in ids_columns[q]
                        if address < cut_value
                    )
                    slots_eligible = tuple(
                        (address, col_idx)
                        for address, col_idx in slots_columns[q]
                        if address < cut_value
                    )

                    ids_families = _minimal_families(ids_eligible, ids_rows, q, g)
                    slots_families = _minimal_families(slots_eligible, slots_rows, q, g)

                    key = "%s/%s/%s/%d" % (model, layer, cut, q)
                    result[key] = {
                        "correct": correct,
                        "zero": zero,
                        "flip": flips,
                        "gaps": gaps,
                        "ids": ids_families,
                        "slots": slots_families,
                    }

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
