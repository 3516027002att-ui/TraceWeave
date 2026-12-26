import json
import math
import numpy as np


def _validate_index_list(indices, rows):
    if not isinstance(indices, list) or len(indices) < 3:
        raise ValueError("invalid index list")
    for idx in indices:
        if type(idx) is not int:
            raise ValueError("index must be an integer")
        if idx < 0:
            raise ValueError("index must be non-negative")
        if rows is not None and idx >= rows:
            raise ValueError("index out of bounds")


def _validate_input(data):
    if not isinstance(data, list) or len(data) != 4:
        raise ValueError("in.json must contain 4 objects")
    for obj in data:
        if not isinstance(obj, dict):
            raise ValueError("each entry must be an object")
        if "a" not in obj or "b" not in obj or "n" not in obj:
            raise ValueError("missing required key")

        a = obj["a"]
        if not isinstance(a, list) or len(a) != 4:
            raise ValueError("invalid a")
        for pair in a:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid a pair")
            for indices in pair:
                _validate_index_list(indices, None)

        b = obj["b"]
        if not isinstance(b, list) or len(b) != 4:
            raise ValueError("invalid b")
        for indices in b:
            _validate_index_list(indices, None)

        n = obj["n"]
        if not isinstance(n, list) or len(n) != 4:
            raise ValueError("invalid n")
        for pair in n:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid n pair")
            if not all(type(value) is int for value in pair):
                raise ValueError("invalid n value")
            if not (
                (pair[0] == 0 and pair[1] == 1)
                or (pair[0] == 1 and pair[1] == 0)
            ):
                raise ValueError("invalid n pair value")


def _validate_model_indices(item, rows):
    for pair in item["a"]:
        for indices in pair:
            _validate_index_list(indices, rows)
    for indices in item["b"]:
        _validate_index_list(indices, rows)


def _load_matrix(npz, name):
    if name not in npz.files:
        raise ValueError("missing matrix")
    raw = npz[name]
    try:
        matrix = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid matrix dtype") from exc
    del raw
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("empty matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("non-finite matrix")
    return matrix


def _cosine(x, y):
    norm_x = math.sqrt(float(np.dot(x, x)))
    norm_y = math.sqrt(float(np.dot(y, y)))
    if norm_x == 0.0 or norm_y == 0.0:
        raise ValueError("zero norm")
    if not (math.isfinite(norm_x) and math.isfinite(norm_y)):
        raise ValueError("non-finite norm")
    value = float(np.dot(x, y)) / (norm_x * norm_y)
    if not math.isfinite(value):
        raise ValueError("non-finite cosine")
    return value


def _cosine_matrix(passage_vectors, template_vectors):
    c = np.empty((2, 4), dtype=np.float64)
    for p in range(2):
        for t in range(4):
            c[p, t] = _cosine(passage_vectors[p], template_vectors[t])
    return c


def _build_c_matrices(passages, templates):
    c_matrices = []

    passage_means = [np.mean(seq, axis=0) for seq in passages]
    template_means = [np.mean(seq, axis=0) for seq in templates]
    c_matrices.append(_cosine_matrix(passage_means, template_means))

    passage_first = [np.mean(seq[:3], axis=0) for seq in passages]
    template_first = [np.mean(seq[:3], axis=0) for seq in templates]
    c_matrices.append(_cosine_matrix(passage_first, template_first))

    passage_last_three = [np.mean(seq[-3:], axis=0) for seq in passages]
    template_last_three = [np.mean(seq[-3:], axis=0) for seq in templates]
    c_matrices.append(_cosine_matrix(passage_last_three, template_last_three))

    passage_last = [seq[-1] for seq in passages]
    template_last = [seq[-1] for seq in templates]
    c_matrices.append(_cosine_matrix(passage_last, template_last))

    c_aligned = np.empty((2, 4), dtype=np.float64)
    for p in range(2):
        for t in range(4):
            total = 0.0
            for pos in range(3):
                total += _cosine(passages[p][pos], templates[t][pos])
            c_aligned[p, t] = total / 3.0
    c_matrices.append(c_aligned)

    for c in c_matrices:
        if c.shape != (2, 4):
            raise ValueError("invalid similarity matrix shape")
    return c_matrices


def _example_entries(passages, templates, n_pair):
    c_matrices = _build_c_matrices(passages, templates)
    n0 = n_pair[0]
    entries = []

    for c in c_matrices:
        free = [0.0, 0.0]
        explicit = [0.0, 0.0]
        for r in (0, 1):
            j = r
            k = 3 - r
            s0 = float(c[0, j] + c[1, k])
            s1 = float(c[1, j] + c[0, k])
            free[r] = max(s0, s1)
            explicit[r] = s0 if n0 == r else s1

        value0 = float(free[0] - free[1])
        value1 = float(explicit[0] - explicit[1])
        if not math.isfinite(value0) or not math.isfinite(value1):
            raise ValueError("non-finite result")
        entries.append([value0, value1])

    return entries


def _validate_output(result):
    if not isinstance(result, list) or len(result) != 4:
        raise ValueError("invalid output shape")
    for model_levels in result:
        if not isinstance(model_levels, list) or len(model_levels) != 2:
            raise ValueError("invalid output shape")
        for examples in model_levels:
            if not isinstance(examples, list) or len(examples) != 4:
                raise ValueError("invalid output shape")
            for methods in examples:
                if not isinstance(methods, list) or len(methods) != 5:
                    raise ValueError("invalid output shape")
                for entry in methods:
                    if not isinstance(entry, list) or len(entry) != 2:
                        raise ValueError("invalid output shape")
                    for value in entry:
                        if not isinstance(value, float) or not math.isfinite(value):
                            raise ValueError("non-finite output")


def main():
    with open("in.json", "r", encoding="utf-8") as infile:
        data = json.load(infile)

    _validate_input(data)

    result = []
    for model_index in range(4):
        item = data[model_index]
        model_output = []

        with np.load(
            "v" + str(model_index) + ".npz",
            allow_pickle=False,
        ) as npz:
            for level_name in ("h0", "h12"):
                matrix = _load_matrix(npz, level_name)
                _validate_model_indices(item, matrix.shape[0])
                level_output = []

                for example_index in range(4):
                    passage_pair = item["a"][example_index]
                    passages = [
                        matrix[passage_pair[0]],
                        matrix[passage_pair[1]],
                    ]
                    templates = [
                        matrix[item["b"][t]]
                        for t in range(4)
                    ]
                    level_output.append(
                        _example_entries(
                            passages,
                            templates,
                            item["n"][example_index],
                        )
                    )

                model_output.append(level_output)

        result.append(model_output)

    _validate_output(result)

    with open("cues.json", "x", encoding="utf-8") as outfile:
        json.dump(result, outfile, allow_nan=False)


if __name__ == "__main__":
    main()
