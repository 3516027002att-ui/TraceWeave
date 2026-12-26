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


SLOTS_PATH = "slots.json"
SCORES_PATH = "scores.npz"
OUTPUT_PATH = "changes.json"
BASE_KEYS = ("Sym", "BM", "Chr", "Mini", "qwen0", "qwen12")
REF_KEYS = ("T", "Tqwen0", "Tqwen12")
EPS = 1e-8


class DataError(RuntimeError):
    pass


def validate_matrix(matrix, label):
    if matrix.ndim != 2:
        raise DataError(f"{label}: 不是二维表")
    if matrix.shape[0] <= 0 or matrix.shape[1] <= 0:
        raise DataError(f"{label}: 空表或空行")
    if not np.all(np.isfinite(matrix)):
        raise DataError(f"{label}: 含非有限值")
    if np.any(np.all(matrix == 0, axis=1)):
        raise DataError(f"{label}: 双侧窗口空行")


def vote_table(base, duplicate_rows, label):
    if duplicate_rows.size:
        duplicate_block = base[duplicate_rows, :]
        if duplicate_block.shape[0] != duplicate_rows.size:
            raise DataError(f"{label}: 复制行无法复原")
        full = np.concatenate((base, duplicate_block), axis=0)
    else:
        full = base

    validate_matrix(full, f"{label}: 全表")

    sorted_full = np.sort(full.reshape(-1))
    thresholds = base.reshape(-1) - np.float64(EPS)
    less_count = np.searchsorted(sorted_full, thresholds, side="left")
    ranks = sorted_full.size - less_count
    votes = 1.0 / (12.0 + ranks)
    return votes.reshape(base.shape)


def fuse_tables(base_tables, duplicate_rows, article):
    votes = {}
    for key in BASE_KEYS:
        votes[key] = vote_table(
            base_tables[key], duplicate_rows, f"{article}/{key}"
        )

    fused_t = (
        ((votes["Sym"] + votes["BM"]) + votes["Chr"]) + votes["Mini"]
    )
    fused_t_qwen0 = fused_t + votes["qwen0"]
    fused_t_qwen12 = fused_t + votes["qwen12"]
    return (fused_t, fused_t_qwen0, fused_t_qwen12)


def load_slots():
    with open(SLOTS_PATH, "r", encoding="utf-8") as handle:
        slots_doc = json.load(handle)

    if not isinstance(slots_doc, dict) or not slots_doc:
        raise DataError("slots.json: 顶层结构无效")

    articles = {}
    for article, entry in slots_doc.items():
        if not isinstance(entry, dict) or "slots" not in entry:
            raise DataError(f"{article}: 缺少 slots")
        slot_list = entry["slots"]
        if not isinstance(slot_list, list) or not slot_list:
            raise DataError(f"{article}: slots 为空")

        p_values = []
        for row_index, slot in enumerate(slot_list):
            if not isinstance(slot, dict) or "p" not in slot:
                raise DataError(f"{article}: 第 {row_index} 行缺少 p")
            p = slot["p"]
            if isinstance(p, bool) or not isinstance(p, int) or p < 0:
                raise DataError(f"{article}: 第 {row_index} 行 p 无效")
            p_values.append(p)

        segment_values = sorted(set(p_values))
        expected_values = list(range(segment_values[-1] + 1))
        if segment_values != expected_values:
            raise DataError(f"{article}: 段号不连续或存在空段")
        for segment in expected_values:
            if not any(p == segment for p in p_values):
                raise DataError(f"{article}: 段 {segment} 无标记行")

        articles[article] = {
            "p": np.asarray(p_values, dtype=np.int64),
            "segments": expected_values,
        }

    return articles


def main():
    articles_count = 0
    total_segments = 0
    max_original_error = None

    try:
        slots = load_slots()
        articles_count = len(slots)
        total_segments = sum(
            len(info["segments"]) for info in slots.values()
        )

        changes = {}
        with np.load(SCORES_PATH, allow_pickle=False) as scores:
            for article, info in slots.items():
                p_values = info["p"]
                segments = info["segments"]
                expected_rows = p_values.size

                base_tables = {}
                for key in BASE_KEYS:
                    array_name = f"{article}_b_{key}"
                    if array_name not in scores.files:
                        raise DataError(f"缺少输入数组 {array_name}")
                    matrix = np.asarray(scores[array_name], dtype=np.float64)
                    validate_matrix(matrix, array_name)
                    if matrix.shape[0] != expected_rows:
                        raise DataError(
                            f"{array_name}: 行数与 slots 不一致"
                        )
                    base_tables[key] = matrix

                columns = base_tables["Sym"].shape[1]
                for key in BASE_KEYS:
                    if base_tables[key].shape != (expected_rows, columns):
                        raise DataError(f"{article}: 六张原分数形状不一致")

                reference_tables = {}
                for key in REF_KEYS:
                    array_name = f"{article}_b_{key}"
                    if array_name not in scores.files:
                        raise DataError(f"缺少输入数组 {array_name}")
                    reference = np.asarray(
                        scores[array_name], dtype=np.float64
                    )
                    if reference.shape != (expected_rows, columns):
                        raise DataError(f"{array_name}: 形状不一致")
                    if not np.all(np.isfinite(reference)):
                        raise DataError(f"{array_name}: 含非有限值")
                    reference_tables[key] = reference

                empty_rows = np.empty(0, dtype=np.int64)
                original_fused = fuse_tables(base_tables, empty_rows, article)

                article_max_error = 0.0
                for fused, reference, key in zip(
                    original_fused,
                    (
                        reference_tables["T"],
                        reference_tables["Tqwen0"],
                        reference_tables["Tqwen12"],
                    ),
                    REF_KEYS,
                ):
                    if fused.shape != reference.shape:
                        raise DataError(f"{article}/{key}: 无法复原形状")
                    errors = np.abs(fused - reference)
                    if not np.all(np.isfinite(errors)):
                        raise DataError(f"{article}/{key}: 无法复原")
                    cell_error = float(np.max(errors))
                    if not cell_error < 1e-12:
                        raise DataError(
                            f"{article}/{key}: 无法复原，最大误差 {cell_error}"
                        )
                    if cell_error > article_max_error:
                        article_max_error = cell_error

                if max_original_error is None:
                    max_original_error = article_max_error
                elif article_max_error > max_original_error:
                    max_original_error = article_max_error

                scenarios = {
                    "-1": [table.tolist() for table in original_fused]
                }

                for segment in segments:
                    duplicate_rows = np.flatnonzero(p_values == segment)
                    if duplicate_rows.size == 0:
                        raise DataError(
                            f"{article}: 段 {segment} 的复制行为空"
                        )
                    duplicated_fused = fuse_tables(
                        base_tables, duplicate_rows, f"{article}/段{segment}"
                    )
                    scenarios[str(segment)] = [
                        table.tolist() for table in duplicated_fused
                    ]

                expected_scenario_keys = {"-1"} | {
                    str(segment) for segment in segments
                }
                if set(scenarios.keys()) != expected_scenario_keys:
                    raise DataError(f"{article}: 场景键不完整")
                for scenario_key, tables in scenarios.items():
                    if len(tables) != 3:
                        raise DataError(
                            f"{article}/{scenario_key}: 融合表数量错误"
                        )
                    for table in tables:
                        if len(table) != expected_rows:
                            raise DataError(
                                f"{article}/{scenario_key}: 输出行数错误"
                            )
                        if any(len(row) != columns for row in table):
                            raise DataError(
                                f"{article}/{scenario_key}: 输出列数错误"
                            )

                changes[article] = scenarios

        expected_articles = set(slots.keys())
        if set(changes.keys()) != expected_articles:
            raise DataError("输出篇号不完整")
        if len(changes) != articles_count:
            raise DataError("输出篇数不一致")

        with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as handle:
            json.dump(
                changes,
                handle,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )

        report = {
            "exit_code": 0,
            "articles": articles_count,
            "total_segments": total_segments,
            "max_original_error": (
                0.0 if max_original_error is None else max_original_error
            ),
            "exception": None,
        }
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
        return 0
    except Exception as exc:
        report = {
            "exit_code": 1,
            "articles": articles_count,
            "total_segments": total_segments,
            "max_original_error": max_original_error,
            "exception": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    sys.exit(main())
