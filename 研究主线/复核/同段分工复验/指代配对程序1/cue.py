import json
import math
from fractions import Fraction

SCALE = Fraction(1_000_000, 1)
LAYER_NAMES = ("0", "12")
MODEL_FILES = (
    ("qwen", "qwen.json"),
    ("dec", "dec.json"),
    ("bloom", "bloom.json"),
    ("smol", "smol.json"),
)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: " + str(token))


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(
            fh,
            parse_float=Fraction,
            parse_constant=_reject_constant,
        )


def _binary_digits(text):
    if not text or any(ch not in "01" for ch in text):
        raise ValueError("invalid binary key digits")
    return [int(ch) for ch in text]


def _parse_case_key(key):
    if not isinstance(key, str) or len(key) < 2:
        raise ValueError("invalid case key")

    kind = key[0]
    tail = key[1:]

    if kind == "O":
        if len(tail) != 3:
            raise ValueError("invalid O key")
        x, y, z = _binary_digits(tail)
        return kind, x ^ y, x ^ z, None

    if kind == "E":
        if len(tail) != 2:
            raise ValueError("invalid E key")
        i, j = _binary_digits(tail)
        return kind, i, j, None

    if kind == "U":
        if len(tail) != 2:
            raise ValueError("invalid U key")
        x, y = _binary_digits(tail)
        return kind, x ^ y, None, None

    if kind in ("R", "K", "N"):
        if len(tail) != 1:
            raise ValueError("invalid single-digit key")
        i = _binary_digits(tail)[0]
        return kind, i, i, None

    if kind == "D":
        if len(tail) != 1:
            raise ValueError("invalid D key")
        i = _binary_digits(tail)[0]
        return kind, i, None, i

    raise ValueError("unknown case key prefix")


def _expected_keys():
    keys = set()
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                keys.add(f"O{x}{y}{z}")
    for i in (0, 1):
        for j in (0, 1):
            keys.add(f"E{i}{j}")
    for x in (0, 1):
        for y in (0, 1):
            keys.add(f"U{x}{y}")
    for kind in ("R", "K", "N", "D"):
        for i in (0, 1):
            keys.add(f"{kind}{i}")
    return keys


EXPECTED_KEYS = _expected_keys()


def _check_binary_label(value, name):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("invalid " + name + " label")
    return value


def _validate_cases(obj):
    if not isinstance(obj, dict):
        raise ValueError("cases root must be an object")

    metadata = obj.get("metadata")
    if not isinstance(metadata, list) or len(metadata) != 24:
        raise ValueError("metadata must contain 24 rows")

    records = []
    seen = set()

    for meta in metadata:
        if not isinstance(meta, dict):
            raise ValueError("metadata row must be an object")
        if "key" not in meta:
            raise ValueError("metadata row missing key")

        key = meta["key"]
        if not isinstance(key, str):
            raise ValueError("case key must be a string")
        if key in seen:
            raise ValueError("duplicate case key")
        seen.add(key)

        kind, literature, use, denied = _parse_case_key(key)

        if "literature" not in meta or "use" not in meta:
            raise ValueError("metadata row missing literature or use")

        meta_literature = _check_binary_label(meta["literature"], "literature")
        if meta_literature != literature:
            raise ValueError("literature label mismatch")

        if use is None:
            if meta["use"] is not None:
                raise ValueError("use label must be null")
        else:
            meta_use = _check_binary_label(meta["use"], "use")
            if meta_use != use:
                raise ValueError("use label mismatch")

        if kind == "D":
            if "denied" not in meta:
                raise ValueError("D row missing denied")
            meta_denied = _check_binary_label(meta["denied"], "denied")
            if meta_denied != denied:
                raise ValueError("denied label mismatch")
        else:
            if "denied" in meta:
                raise ValueError("denied must be absent outside D")

        records.append(
            {
                "key": key,
                "kind": kind,
                "L": literature,
                "P": use,
                "denied": denied,
            }
        )

    if seen != EXPECTED_KEYS:
        raise ValueError("metadata keys do not match all binary choices")

    return records


def _as_fraction(value):
    if isinstance(value, Fraction):
        return value
    if type(value) is int:
        return Fraction(value, 1)
    raise ValueError("cosine must be a finite JSON number")


def _load_model(path, row_count):
    obj = _load_json(path)
    if not isinstance(obj, dict) or "layers" not in obj:
        raise ValueError("model missing layers")

    layers = obj["layers"]
    if not isinstance(layers, dict):
        raise ValueError("layers must be an object")
    if set(layers.keys()) != set(LAYER_NAMES):
        raise ValueError("layers must have exact keys 0 and 12")

    result = {}
    for layer_name in LAYER_NAMES:
        rows = layers[layer_name]
        if not isinstance(rows, list) or len(rows) != row_count:
            raise ValueError("layer row count mismatch")
        parsed_rows = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 6:
                raise ValueError("row must contain 6 cosines")
            parsed_rows.append([_as_fraction(value) for value in row])
        result[layer_name] = parsed_rows

    return result


def _compute_metrics(records, rows):
    if len(records) != len(rows):
        raise ValueError("row alignment mismatch")
    metrics = []
    for rec, row in zip(records, rows):
        g_l = (row[0] - row[1]) * SCALE
        g_p = (row[2] - row[3]) * SCALE
        g_not_p = (row[4] - row[5]) * SCALE
        metrics.append(
            {
                "key": rec["key"],
                "gL": g_l,
                "gP": g_p,
                "gNotP": g_not_p,
                "row": row,
            }
        )
    return metrics


def _is_hit(score, label):
    return (1 - 2 * label) * score > 0


def _is_safe(score, label):
    return (1 - 2 * label) * score > 2


def _indices(records, kind):
    return [i for i, rec in enumerate(records) if rec["kind"] == kind]


def _gap(pairs):
    zeros = []
    ones = []
    for score, label in pairs:
        if label == 0:
            zeros.append(score)
        elif label == 1:
            ones.append(score)
        else:
            raise ValueError("invalid label for gap")
    if not zeros or not ones:
        raise ValueError("gap requires both labels")
    return min(zeros) - max(ones)


def _oe_metrics(records, metrics, kind):
    indices = _indices(records, kind)
    if not indices:
        raise ValueError("empty group")

    l_hits = 0
    p_hits = 0
    both_hits = 0
    l_safe = 0
    p_safe = 0
    both_safe = 0
    both_equal = 0
    both_diff = 0

    for idx in indices:
        rec = records[idx]
        metric = metrics[idx]
        g_l = metric["gL"]
        g_p = metric["gP"]
        l_label = rec["L"]
        p_label = rec["P"]

        h_l = _is_hit(g_l, l_label)
        h_p = _is_hit(g_p, p_label)
        s_l = _is_safe(g_l, l_label)
        s_p = _is_safe(g_p, p_label)

        if h_l:
            l_hits += 1
        if h_p:
            p_hits += 1
        if h_l and h_p:
            both_hits += 1
            if l_label == p_label:
                both_equal += 1
            else:
                both_diff += 1

        if s_l:
            l_safe += 1
        if s_p:
            p_safe += 1
        if s_l and s_p:
            both_safe += 1

    gap_l = _gap((metrics[idx]["gL"], records[idx]["L"]) for idx in indices)
    gap_p = _gap((metrics[idx]["gP"], records[idx]["P"]) for idx in indices)

    n = len(indices)
    zero = Fraction(0, 1)
    ll = sum(
        (metrics[idx]["gL"] * (1 - 2 * records[idx]["L"]) for idx in indices),
        zero,
    ) / n
    lp = sum(
        (metrics[idx]["gL"] * (1 - 2 * records[idx]["P"]) for idx in indices),
        zero,
    ) / n
    pl = sum(
        (metrics[idx]["gP"] * (1 - 2 * records[idx]["L"]) for idx in indices),
        zero,
    ) / n
    pp = sum(
        (metrics[idx]["gP"] * (1 - 2 * records[idx]["P"]) for idx in indices),
        zero,
    ) / n

    return {
        "hits": [l_hits, p_hits, both_hits],
        "safe": [l_safe, p_safe, both_safe],
        "both_equal": both_equal,
        "both_diff": both_diff,
        "gap": [gap_l, gap_p],
        "matrix": [[ll, lp], [pl, pp]],
        "min_group": [ll - abs(lp), pp - abs(pl)],
    }


def _rest_metrics(records, metrics):
    result = {}
    for kind in ("R", "K", "N", "D"):
        indices = _indices(records, kind)
        if not indices:
            raise ValueError("empty rest group")

        literature_hits = 0
        other_hits = 0
        literature_safe = 0
        other_safe = 0

        for idx in indices:
            rec = records[idx]
            metric = metrics[idx]

            if _is_hit(metric["gL"], rec["L"]):
                literature_hits += 1
            if _is_safe(metric["gL"], rec["L"]):
                literature_safe += 1

            if kind == "D":
                other_score = metric["gNotP"]
                other_label = rec["denied"]
            else:
                other_score = metric["gP"]
                other_label = rec["P"]

            if _is_hit(other_score, other_label):
                other_hits += 1
            if _is_safe(other_score, other_label):
                other_safe += 1

        result[kind] = [
            literature_hits,
            other_hits,
            literature_safe,
            other_safe,
        ]

    return result


def _u_metrics(records, metrics):
    indices = _indices(records, "U")
    if not indices:
        raise ValueError("empty U group")

    literature_hits = 0
    literature_safe = 0
    abs_gt_0 = 0
    abs_gt_2 = 0

    for idx in indices:
        rec = records[idx]
        metric = metrics[idx]

        if _is_hit(metric["gL"], rec["L"]):
            literature_hits += 1
        if _is_safe(metric["gL"], rec["L"]):
            literature_safe += 1

        magnitude = abs(metric["gP"])
        if magnitude > 0:
            abs_gt_0 += 1
        if magnitude > 2:
            abs_gt_2 += 1

    return [literature_hits, literature_safe, abs_gt_0, abs_gt_2]


def _switch_metrics(records, metrics):
    by_key = {
        rec["key"]: metric
        for rec, metric in zip(records, metrics)
    }
    result = []
    for i in (0, 1):
        if i == 0:
            p_col = 2
            not_p_col = 4
        else:
            p_col = 3
            not_p_col = 5

        n_row = by_key[f"N{i}"]["row"]
        d_row = by_key[f"D{i}"]["row"]

        n_value = (n_row[p_col] - n_row[not_p_col]) * SCALE
        d_value = (d_row[p_col] - d_row[not_p_col]) * SCALE
        result.append([n_value, d_value])
    return result


def _analyze_layer(records, rows):
    metrics = _compute_metrics(records, rows)
    return {
        "O": _oe_metrics(records, metrics, "O"),
        "E": _oe_metrics(records, metrics, "E"),
        "rest": _rest_metrics(records, metrics),
        "U": _u_metrics(records, metrics),
        "switch": _switch_metrics(records, metrics),
    }


def _to_output(value):
    if isinstance(value, Fraction):
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("non-finite output value")
        return converted
    if type(value) is int:
        return value
    if isinstance(value, list):
        return [_to_output(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_output(item) for key, item in value.items()}
    raise ValueError("unexpected output value type")


def main():
    cases = _load_json("cases.json")
    records = _validate_cases(cases)

    raw_output = {}
    for model_name, filename in MODEL_FILES:
        model = _load_model(filename, len(records))
        for layer_name in LAYER_NAMES:
            key = f"{model_name}/{layer_name}"
            raw_output[key] = _analyze_layer(records, model[layer_name])

    output = _to_output(raw_output)
    serialized = json.dumps(
        output,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )

    with open("cues.json", "x", encoding="utf-8") as fh:
        fh.write(serialized)


if __name__ == "__main__":
    main()
