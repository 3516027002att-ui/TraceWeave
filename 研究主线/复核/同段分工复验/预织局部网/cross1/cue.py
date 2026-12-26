import json
import math
import numpy as np

LAYERS = (0, 4, 8, 12)
ATTENTION_LAYERS = (4, 8, 12)
N_PATHS = 56
N_CANDIDATES = 6

OUTPUT_KEYS = (
    "mean0", "last0", "max0",
    "mean4", "last4", "max4", "change4", "mass4", "density4",
    "mean8", "last8", "max8", "change8", "mass8", "density8",
    "mean12", "last12", "max12", "change12", "mass12", "density12",
)


def _vector_norm(vector):
    norm = math.sqrt(float(np.dot(vector, vector)))
    if norm == 0.0:
        raise ValueError("zero norm")
    return norm


def _cosine(a, b):
    norm_a = _vector_norm(a)
    norm_b = _vector_norm(b)
    return float(np.dot(a, b) / (norm_a * norm_b))


def _mean_vector(rows):
    if rows.shape[0] == 0:
        raise ValueError("empty span")
    return np.mean(rows, axis=0, dtype=np.float64)


def _normalized_rows(rows):
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError("empty span")
    norms = np.sqrt(np.sum(rows * rows, axis=1, dtype=np.float64))
    if np.any(norms == 0.0):
        raise ValueError("zero norm")
    return rows / norms[:, None]


def _max_row_cosine(query_normalized, candidate_rows):
    if query_normalized.shape[0] == 0 or candidate_rows.shape[0] == 0:
        raise ValueError("empty span")
    candidate_normalized = _normalized_rows(candidate_rows)
    cosines = query_normalized @ candidate_normalized.T
    return float(np.mean(np.max(cosines, axis=1)))


def _attention_metrics(
    q_query,
    k_path,
    q_positions,
    candidate_positions,
    candidate_counts,
    model_index,
):
    q_count = q_query.shape[0]
    if q_count != len(q_positions) or q_count == 0:
        raise ValueError("invalid query span")
    if len(candidate_positions) != N_CANDIDATES:
        raise ValueError("invalid candidate span count")
    if len(candidate_counts) != N_CANDIDATES:
        raise ValueError("invalid candidate count")

    q_heads = q_query.shape[1]
    k_heads = k_path.shape[1]
    dim = q_query.shape[2]
    if q_heads <= 0 or k_heads <= 0 or dim <= 0:
        raise ValueError("invalid attention shapes")
    if k_path.shape[2] != dim:
        raise ValueError("attention dimension mismatch")
    if q_heads % k_heads != 0:
        raise ValueError("invalid head grouping")

    group_size = q_heads // k_heads
    if group_size <= 0:
        raise ValueError("invalid head grouping")

    path_len = k_path.shape[0]
    if path_len <= 0:
        raise ValueError("empty path")

    q_pos = np.asarray(q_positions, dtype=np.int64)
    if np.any(q_pos < 0) or np.any(q_pos >= path_len):
        raise ValueError("invalid query path position")

    counts = np.asarray(candidate_counts, dtype=np.float64)
    if np.any(counts <= 0.0):
        raise ValueError("invalid candidate count")

    sqrt_dim = math.sqrt(float(dim))
    positions = np.arange(path_len, dtype=np.float64)

    candidate_mask = np.zeros((N_CANDIDATES, path_len), dtype=np.float64)
    for candidate_index in range(N_CANDIDATES):
        for position in candidate_positions[candidate_index]:
            if 0 <= position < path_len:
                candidate_mask[candidate_index, position] = 1.0

    if model_index == 2:
        alpha_all = np.power(
            2.0,
            -(np.arange(q_heads, dtype=np.float64) + 1.0) / 2.0,
        )
    else:
        alpha_all = None

    accumulated = np.zeros(N_CANDIDATES, dtype=np.float64)
    chunk_size = 64

    for start_row in range(0, q_count, chunk_size):
        end_row = min(start_row + chunk_size, q_count)
        q_chunk = q_query[start_row:end_row]
        q_pos_chunk = q_pos[start_row:end_row]
        eligible = positions[None, :] <= q_pos_chunk[:, None]

        for key_head in range(k_heads):
            head_start = key_head * group_size
            head_end = head_start + group_size

            scores = (
                q_chunk[:, head_start:head_end, :]
                @ k_path[:, key_head, :].T
            )
            scores /= sqrt_dim

            if alpha_all is not None:
                scores += (
                    alpha_all[head_start:head_end][None, :, None]
                    * positions[None, None, :]
                )

            scores = np.where(eligible[:, None, :], scores, -np.inf)

            row_max = np.max(scores, axis=2, keepdims=True)
            scores -= row_max
            np.exp(scores, out=scores)
            scores /= np.sum(scores, axis=2, keepdims=True)

            probabilities = scores.reshape(
                (end_row - start_row) * group_size,
                path_len,
            )
            contributions = probabilities @ candidate_mask.T
            accumulated += np.sum(contributions, axis=0)

    mass = accumulated / float(q_count * q_heads)
    densities = mass / counts
    return mass, densities


def main():
    outputs = []

    for model_index in range(4):
        with open(f"r{model_index}.json", "r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        paths_json = metadata["paths"]
        slots_json = metadata["slots"]
        if len(paths_json) != N_PATHS or len(slots_json) != N_PATHS:
            raise ValueError("unexpected path count")

        path_ids_list = []
        candidate_rows_list = []
        query_rows_list = []
        candidate_positions_list = []
        query_positions_list = []

        for path_index in range(N_PATHS):
            path_ids = [int(value) for value in paths_json[path_index]]
            if len(set(path_ids)) != len(path_ids):
                raise ValueError("duplicate row id in path")

            position_by_row = {
                row_id: position for position, row_id in enumerate(path_ids)
            }

            spans_json = slots_json[path_index]
            if len(spans_json) != 7:
                raise ValueError("unexpected span count")

            spans = [
                [int(value) for value in span]
                for span in spans_json
            ]
            candidate_rows = spans[:N_CANDIDATES]
            query_rows = spans[N_CANDIDATES]

            if not query_rows:
                raise ValueError("empty query span")
            for rows in candidate_rows:
                if not rows:
                    raise ValueError("empty candidate span")

            candidate_positions = [
                [position_by_row[row_id] for row_id in rows]
                for rows in candidate_rows
            ]
            query_positions = [
                position_by_row[row_id] for row_id in query_rows
            ]

            path_ids_list.append(path_ids)
            candidate_rows_list.append(candidate_rows)
            query_rows_list.append(query_rows)
            candidate_positions_list.append(candidate_positions)
            query_positions_list.append(query_positions)

        result = {
            key: np.full(
                (N_PATHS, N_CANDIDATES),
                np.nan,
                dtype=np.float64,
            )
            for key in OUTPUT_KEYS
        }

        with np.load(
            f"v{model_index}.npz",
            allow_pickle=False,
        ) as data:
            previous_query_means = None
            previous_candidate_means = None
            current_query_means = None
            current_candidate_means = None

            for layer in LAYERS:
                h_layer = data[f"h{layer}"]
                current_query_means = [None] * N_PATHS
                current_candidate_means = [None] * N_PATHS

                for path_index in range(N_PATHS):
                    query_rows = query_rows_list[path_index]
                    query_vectors = np.asarray(
                        h_layer[query_rows],
                        dtype=np.float64,
                    )
                    query_mean = _mean_vector(query_vectors)
                    query_last = np.asarray(
                        h_layer[query_rows[-1]],
                        dtype=np.float64,
                    )
                    query_normalized = _normalized_rows(query_vectors)

                    candidate_rows_for_path = candidate_rows_list[path_index]
                    candidate_means_for_path = []

                    for candidate_index in range(N_CANDIDATES):
                        selected_rows = candidate_rows_for_path[candidate_index]
                        candidate_vectors = np.asarray(
                            h_layer[selected_rows],
                            dtype=np.float64,
                        )
                        candidate_mean = _mean_vector(candidate_vectors)
                        candidate_means_for_path.append(candidate_mean)

                        result[f"mean{layer}"][path_index, candidate_index] = _cosine(
                            query_mean,
                            candidate_mean,
                        )

                        candidate_last = np.asarray(
                            h_layer[selected_rows[-1]],
                            dtype=np.float64,
                        )
                        result[f"last{layer}"][path_index, candidate_index] = _cosine(
                            query_last,
                            candidate_last,
                        )

                        result[f"max{layer}"][path_index, candidate_index] = _max_row_cosine(
                            query_normalized,
                            candidate_vectors,
                        )

                        if layer > 0:
                            query_change = query_mean - previous_query_means[path_index]
                            candidate_change = (
                                candidate_mean
                                - previous_candidate_means[path_index][candidate_index]
                            )
                            result[f"change{layer}"][path_index, candidate_index] = _cosine(
                                query_change,
                                candidate_change,
                            )

                    current_query_means[path_index] = query_mean
                    current_candidate_means[path_index] = candidate_means_for_path

                previous_query_means = current_query_means
                previous_candidate_means = current_candidate_means
                del h_layer

            del (
                previous_query_means,
                previous_candidate_means,
                current_query_means,
                current_candidate_means,
            )

            for layer in ATTENTION_LAYERS:
                q_layer = data[f"q{layer}"]
                k_layer = data[f"k{layer}"]

                for path_index in range(N_PATHS):
                    path_ids = path_ids_list[path_index]
                    query_positions = query_positions_list[path_index]
                    max_query_position = max(query_positions)

                    key_rows = path_ids[: max_query_position + 1]
                    k_path = np.asarray(
                        k_layer[key_rows],
                        dtype=np.float64,
                    )

                    query_row_ids = [
                        path_ids[position] for position in query_positions
                    ]
                    q_query = np.asarray(
                        q_layer[query_row_ids],
                        dtype=np.float64,
                    )

                    candidate_counts = [
                        len(candidate_rows_list[path_index][candidate_index])
                        for candidate_index in range(N_CANDIDATES)
                    ]

                    mass, density = _attention_metrics(
                        q_query,
                        k_path,
                        query_positions,
                        candidate_positions_list[path_index],
                        candidate_counts,
                        model_index,
                    )

                    for candidate_index in range(N_CANDIDATES):
                        result[f"mass{layer}"][path_index, candidate_index] = mass[
                            candidate_index
                        ]
                        result[f"density{layer}"][path_index, candidate_index] = density[
                            candidate_index
                        ]

                del q_layer, k_layer

        output_dict = {}
        for key in OUTPUT_KEYS:
            array = result[key]
            if array.shape != (N_PATHS, N_CANDIDATES):
                raise ValueError("invalid output shape")
            if not np.all(np.isfinite(array)):
                raise ValueError("non-finite output")
            output_dict[key] = array.tolist()

        if len(output_dict) != 21:
            raise ValueError("invalid output key count")

        outputs.append(output_dict)

    if len(outputs) != 4:
        raise ValueError("invalid output count")

    with open("cues.json", "x", encoding="utf-8") as handle:
        json.dump(
            outputs,
            handle,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
