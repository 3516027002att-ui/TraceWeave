import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import json
import sys

import numpy as np


EPS = 1e-8
BASE_KEYS = ("Sym", "BM", "Chr", "Mini", "qwen0", "qwen12")
REF_KEYS = ("T", "Tqwen0", "Tqwen12")
SCOPES = ("global", "para", "row")
METHODS = ("T", "Tqwen0", "Tqwen12")
BATCHES = (
    ("old", "old.json", "old.npz", 8, 132),
    ("new", "new.json", "new.npz", 33, 637),
)
OUTPUT_NPZ = "scope.npz"
OUTPUT_STATS = "stats.json"


class DataError(RuntimeError):
    pass


def empty_batch_stats():
    return {
        "articles": 0,
        "total_segments": 0,
        "total_rows": 0,
        "tables": 0,
        "global_max_error": 0.0,
        "exception": None,
    }


def load_metadata(batch, path, expected_articles, expected_rows):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
    except Exception as exc:
        raise DataError(
            f"{batch}: 无法读取 {path}: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(doc, dict) or not doc:
        raise DataError(f"{batch}: {path} 顶层结构无效")

    if len(doc) != expected_articles:
        raise DataError(
            f"{batch}: 篇数错误，实际 {len(doc)}，期望 {expected_articles}"
        )

    articles = {}
    total_rows = 0
    total_segments = 0
    for article, entry in doc.items():
        if not isinstance(entry, dict) or "slots" not in entry:
            raise DataError(f"{batch}/{article}: 缺少 slots")
        slot_list = entry["slots"]
        if not isinstance(slot_list, list) or not slot_list:
            raise DataError(f"{batch}/{article}: slots 为空或类型错误")

        p_values = []
        for row_index, slot in enumerate(slot_list):
            if not isinstance(slot, dict) or "p" not in slot:
                raise DataError(
                    f"{batch}/{article}: 第 {row_index} 行缺少 p"
                )
            p = slot["p"]
            if isinstance(p, bool) or not isinstance(p, int) or p < 0:
                raise DataError(
                    f"{batch}/{article}: 第 {row_index} 行 p 无效"
                )
            p_values.append(p)

        unique_p = sorted(set(p_values))
        if unique_p[0] != 0:
            raise DataError(f"{batch}/{article}: 段号未从 0 开始")
        for left, right in zip(unique_p, unique_p[1:]):
            if right != left + 1:
                raise DataError(
                    f"{batch}/{article}: 段号不连续或存在空段"
                )

        p_array = np.asarray(p_values, dtype=np.int64)
        articles[article] = {
            "p": p_array,
            "segment_rows": [
                np.flatnonzero(p_array == seg)
                for seg in range(len(unique_p))
            ],
        }
        total_rows += p_array.size
        total_segments += len(unique_p)

    if total_rows != expected_rows:
        raise DataError(
            f"{batch}: 行数错误，实际 {total_rows}，期望 {expected_rows}"
        )

    return articles, total_rows, total_segments


def load_arrays(batch, path, articles):
    try:
        loaded = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise DataError(
            f"{batch}: 无法读取 {path}: {type(exc).__name__}: {exc}"
        ) from exc

    data = {}
    try:
        with loaded as scores:
            available = set(scores.files)
            for article, info in articles.items():
                expected_rows = info["p"].size
                matrices = {}
                columns = None

                for key in BASE_KEYS + REF_KEYS:
                    name = f"{article}_b_{key}"
                    if name not in available:
                        raise DataError(f"缺少输入数组 {name}")
                    try:
                        matrix = np.asarray(scores[name], dtype=np.float64)
                    except Exception as exc:
                        raise DataError(
                            f"{name}: 无法读取: {type(exc).__name__}: {exc}"
                        ) from exc

                    if matrix.ndim != 2:
                        raise DataError(f"{name}: 不是二维表")
                    if matrix.shape[0] != expected_rows:
                        raise DataError(
                            f"{name}: 行数与 slots 不一致，"
                            f"实际 {matrix.shape[0]}，期望 {expected_rows}"
                        )
                    if matrix.shape[1] <= 0:
                        raise DataError(f"{name}: 空列")
                    if not np.all(np.isfinite(matrix)):
                        raise DataError(f"{name}: 含非有限值")

                    if key in BASE_KEYS:
                        if columns is None:
                            columns = matrix.shape[1]
                        elif matrix.shape[1] != columns:
                            raise DataError(
                                f"{name}: 列数与同篇其他原分数表不一致"
                            )
                        zero_rows = np.flatnonzero(
                            np.all(matrix == 0.0, axis=1)
                        )
                        if zero_rows.size:
                            raise DataError(
                                f"{name}: 第 {int(zero_rows[0])} 行为全零原分数行"
                            )
                    else:
                        if columns is None or matrix.shape[1] != columns:
                            raise DataError(f"{name}: 形状不一致")

                    matrices[key] = matrix

                data[article] = matrices
    except DataError:
        raise
    except Exception as exc:
        raise DataError(
            f"{batch}: 读取 {path} 失败: {type(exc).__name__}: {exc}"
        ) from exc

    return data


def vote_matrix(values):
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    sorted_flat = np.sort(flat)
    thresholds = flat - np.float64(EPS)
    less_count = np.searchsorted(sorted_flat, thresholds, side="left")
    ranks = sorted_flat.size - less_count
    votes = 1.0 / (12.0 + ranks)
    return votes.reshape(values.shape)


def scope_votes(matrix, segment_rows):
    global_votes = vote_matrix(matrix)

    para_votes = np.empty_like(matrix, dtype=np.float64)
    for rows in segment_rows:
        para_votes[rows, :] = vote_matrix(matrix[rows, :])

    row_votes = np.empty_like(matrix, dtype=np.float64)
    for row_index in range(matrix.shape[0]):
        row_votes[row_index, :] = vote_matrix(matrix[row_index, :])

    return {
        "global": global_votes,
        "para": para_votes,
        "row": row_votes,
    }


def fuse_article(batch, article, matrices, segment_rows):
    votes = {}
    for key in BASE_KEYS:
        votes[key] = scope_votes(matrices[key], segment_rows)

    fused = {scope: {} for scope in SCOPES}
    for scope in SCOPES:
        fused_t = (
            (
                (votes["Sym"][scope] + votes["BM"][scope])
                + votes["Chr"][scope]
            )
            + votes["Mini"][scope]
        )
        fused[scope]["T"] = fused_t
        fused[scope]["Tqwen0"] = fused_t + votes["qwen0"][scope]
        fused[scope]["Tqwen12"] = fused_t + votes["qwen12"][scope]

    expected_shape = matrices["Sym"].shape
    for scope in SCOPES:
        for method in METHODS:
            matrix = fused[scope][method]
            if matrix.shape != expected_shape:
                raise DataError(
                    f"{batch}/{article}/{scope}/{method}: 输出形状错误"
                )
            if not np.all(np.isfinite(matrix)):
                raise DataError(
                    f"{batch}/{article}/{scope}/{method}: 含非有限值"
                )

    article_max_error = 0.0
    for method in METHODS:
        fused_global = fused["global"][method]
        reference = matrices[method]
        if fused_global.shape != reference.shape:
            raise DataError(
                f"{batch}/{article}/global/{method}: 无法复原形状"
            )
        errors = np.abs(fused_global - reference)
        if not np.all(np.isfinite(errors)):
            raise DataError(
                f"{batch}/{article}/global/{method}: 含非有限误差"
            )
        cell_error = float(np.max(errors))
        if not cell_error < 1e-12:
            raise DataError(
                f"{batch}/{article}/global/{method}: "
                f"无法复原，最大误差 {cell_error}"
            )
        if cell_error > article_max_error:
            article_max_error = cell_error

    return fused, article_max_error


def main():
    report = {batch: empty_batch_stats() for batch, *_ in BATCHES}
    outputs = {}
    try:
        for (
            batch,
            json_path,
            npz_path,
            expected_articles,
            expected_rows,
        ) in BATCHES:
            articles, total_rows, total_segments = load_metadata(
                batch,
                json_path,
                expected_articles,
                expected_rows,
            )
            data = load_arrays(batch, npz_path, articles)

            batch_max_error = 0.0
            table_count = 0
            for article, info in articles.items():
                fused, article_max_error = fuse_article(
                    batch,
                    article,
                    data[article],
                    info["segment_rows"],
                )
                if article_max_error > batch_max_error:
                    batch_max_error = article_max_error

                for scope in SCOPES:
                    for method in METHODS:
                        key = f"{batch}_{article}_{scope}_{method}"
                        if key in outputs:
                            raise DataError(f"输出键重复: {key}")
                        outputs[key] = fused[scope][method]
                        table_count += 1

            expected_tables = (
                len(articles) * len(SCOPES) * len(METHODS)
            )
            if table_count != expected_tables:
                raise DataError(
                    f"{batch}: 表数错误，实际 {table_count}，"
                    f"期望 {expected_tables}"
                )

            report[batch] = {
                "articles": len(articles),
                "total_segments": total_segments,
                "total_rows": total_rows,
                "tables": table_count,
                "global_max_error": float(batch_max_error),
                "exception": None,
            }

        expected_outputs = sum(
            expected_articles * len(SCOPES) * len(METHODS)
            for (
                _batch,
                _json_path,
                _npz_path,
                expected_articles,
                _expected_rows,
            ) in BATCHES
        )
        if len(outputs) != expected_outputs:
            raise DataError(
                f"总表数错误，实际 {len(outputs)}，期望 {expected_outputs}"
            )

        np.savez(OUTPUT_NPZ, **outputs)
        with open(
            OUTPUT_STATS, "w", encoding="utf-8", newline=""
        ) as handle:
            json.dump(
                report,
                handle,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            handle.write("\n")

        print(
            json.dumps(
                {"exit_code": 0, **report},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        for batch in report:
            report[batch]["exception"] = message
        try:
            with open(
                OUTPUT_STATS, "w", encoding="utf-8", newline=""
            ) as handle:
                json.dump(
                    report,
                    handle,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2,
                )
                handle.write("\n")
        except Exception:
            pass
        print(
            json.dumps(
                {"exit_code": 1, **report, "exception": message},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
