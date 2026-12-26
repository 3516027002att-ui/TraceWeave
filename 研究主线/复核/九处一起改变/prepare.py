#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare obs.json and details.json from meta.json, params.npz and model files."""

import os
import sys
import json
import math
import zipfile
from contextlib import ExitStack
from pathlib import Path

# Must be set before importing numpy to keep all native linear algebra single-threaded.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import numpy as np
import psutil

try:
    import resource as _resource
except Exception:
    _resource = None

np.seterr(divide="raise", over="raise", invalid="raise", under="ignore")

MODELS = ("dec", "qwen", "bloom", "smol")
LAST_LAYER = {"dec": "24", "qwen": "24", "bloom": "24", "smol": "32"}
TOTAL_ROWS = 55
Z_COLS = 9
REFS_TOTAL = 81
REFS_SKIP = 9
TOL_ERROR = 5e-4
TOL_SUM = 1e-11
PEAK_LIMIT = 480 * 1024 * 1024
AVAIL_MIN = 1700 * 1024 * 1024
MEM_HEADROOM = 8 * 1024 * 1024

_PROC = psutil.Process()
_peak_rss = 0


def _get_peak_bytes():
    global _peak_rss
    mi = _PROC.memory_info()
    rss = int(mi.rss)
    peak_wset = getattr(mi, "peak_wset", None)
    if peak_wset is None:
        peak_wset = rss
    else:
        peak_wset = int(peak_wset)
    _peak_rss = max(_peak_rss, rss, peak_wset)
    if _resource is not None:
        try:
            ru = int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
            if sys.platform == "darwin":
                ru_bytes = ru
            else:
                ru_bytes = ru * 1024
            _peak_rss = max(_peak_rss, ru_bytes)
        except Exception:
            pass
    return _peak_rss


def check_memory():
    try:
        avail = int(psutil.virtual_memory().available)
    except Exception as exc:
        raise RuntimeError(f"读取物理内存信息失败: {exc}") from exc
    if avail < AVAIL_MIN:
        raise RuntimeError(
            f"可用物理内存不足: {avail / (1024 * 1024):.1f} MiB < 1700 MiB"
        )
    peak = _get_peak_bytes()
    if peak > PEAK_LIMIT:
        raise MemoryError(
            f"进程峰值内存超限: {peak / (1024 * 1024):.1f} MiB > 480 MiB"
        )


def ensure_headroom(extra_bytes):
    check_memory()
    peak = _get_peak_bytes()
    extra = int(extra_bytes)
    if peak + extra + MEM_HEADROOM > PEAK_LIMIT:
        raise MemoryError(
            f"预计进程峰值内存超限: 当前峰值 {peak / (1024 * 1024):.1f} MiB + "
            f"预计新增 {extra / (1024 * 1024):.1f} MiB > 480 MiB"
        )


def _reject_json_constant(token):
    raise ValueError(f"非法JSON常量: {token}")


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f, parse_constant=_reject_json_constant)
    except Exception as exc:
        raise RuntimeError(f"读取JSON失败 {path}: {exc}") from exc


def _check_json_finite(value, where):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        try:
            fv = float(value)
        except Exception as exc:
            raise RuntimeError(f"{where} 含无法转换的数值: {value!r}") from exc
        if not math.isfinite(fv):
            raise RuntimeError(f"{where} 含非有限数值: {value!r}")
    elif isinstance(value, list):
        for item in value:
            _check_json_finite(item, where)
    elif isinstance(value, dict):
        for item in value.values():
            _check_json_finite(item, where)


def _load_meta(path="meta.json"):
    obj = _load_json(path)
    if not isinstance(obj, dict):
        raise RuntimeError("meta.json 顶层必须为对象")
    if "z" not in obj:
        raise RuntimeError("meta.json 缺少 z")
    if "files" not in obj:
        raise RuntimeError("meta.json 缺少 files")
    z = obj["z"]
    if not isinstance(z, list) or len(z) != TOTAL_ROWS:
        raise RuntimeError("meta.json 的 z 必须为55行列表")
    for i, row in enumerate(z):
        if not isinstance(row, list) or len(row) != Z_COLS:
            raise RuntimeError(f"meta.json 的 z 第{i}行必须为9列列表")
    _check_json_finite(z, "meta.json 的 z")
    files = obj["files"]
    if not isinstance(files, list) or len(files) != TOTAL_ROWS:
        raise RuntimeError("meta.json 的 files 必须为55项列表")
    for i, item in enumerate(files):
        if not isinstance(item, list):
            raise RuntimeError(f"meta.json 的 files 第{i}项必须为列表")
        if len(item) not in (1, 2):
            raise RuntimeError(
                f"meta.json 的 files 第{i}项长度必须为1或2，实际{len(item)}"
            )
        for j, pref in enumerate(item):
            if not isinstance(pref, str) or not pref:
                raise RuntimeError(
                    f"meta.json 的 files 第{i}项第{j}个前缀必须为非空字符串"
                )
    return z, files


def _model_paths(prefix, model):
    p = Path(prefix)
    if p.is_absolute():
        raise RuntimeError(f"文件前缀必须为相对路径: {prefix!r}")
    parts = p.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise RuntimeError(f"非法文件前缀: {prefix!r}")
    name = p.name
    if name in ("", ".", ".."):
        raise RuntimeError(f"非法文件前缀: {prefix!r}")
    parent = p.parent
    json_path = parent / model / (name + ".json")
    npz_path = parent / model / (name + ".npz")
    return str(json_path), str(npz_path)


def _parse_model_json(path, where):
    obj = _load_json(path)
    if not isinstance(obj, dict):
        raise RuntimeError(f"{where}: JSON顶层必须为对象")
    for key in ("lp", "ids", "obs", "refs"):
        if key not in obj:
            raise RuntimeError(f"{where}: JSON缺少字段 {key}")

    lp_raw = obj["lp"]
    if not isinstance(lp_raw, list) or len(lp_raw) == 0:
        raise RuntimeError(f"{where}: lp 必须为非空列表")
    lp = np.empty(len(lp_raw), dtype=np.float64)
    for idx, val in enumerate(lp_raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise RuntimeError(f"{where}: lp[{idx}] 不是数值")
        try:
            fval = float(val)
        except Exception as exc:
            raise RuntimeError(f"{where}: lp[{idx}] 转换失败: {exc}") from exc
        if not math.isfinite(fval):
            raise RuntimeError(f"{where}: lp[{idx}] 非有限数值")
        lp[idx] = fval

    ids_raw = obj["ids"]
    obs_raw = obj["obs"]
    if not isinstance(ids_raw, list) or not isinstance(obs_raw, list):
        raise RuntimeError(f"{where}: ids/obs 必须为列表")
    if len(ids_raw) != len(lp_raw) or len(obs_raw) != len(lp_raw):
        raise RuntimeError(f"{where}: lp/ids/obs 长度不一致")
    ids = []
    for idx, val in enumerate(ids_raw):
        if isinstance(val, bool) or not isinstance(val, int):
            raise RuntimeError(f"{where}: ids[{idx}] 不是整数")
        ids.append(val)
    obs = []
    for idx, val in enumerate(obs_raw):
        if isinstance(val, bool) or not isinstance(val, int):
            raise RuntimeError(f"{where}: obs[{idx}] 不是整数")
        obs.append(val)

    refs_raw = obj["refs"]
    if not isinstance(refs_raw, list) or len(refs_raw) != REFS_TOTAL:
        raise RuntimeError(f"{where}: refs 必须为{REFS_TOTAL}项列表")
    refs_ab = []
    n = len(lp_raw)
    for ridx, item in enumerate(refs_raw):
        if not isinstance(item, list) or len(item) < 2:
            raise RuntimeError(f"{where}: refs[{ridx}] 必须为至少2项列表")
        a = item[-2]
        b = item[-1]
        if (
            isinstance(a, bool)
            or not isinstance(a, int)
            or isinstance(b, bool)
            or not isinstance(b, int)
        ):
            raise RuntimeError(f"{where}: refs[{ridx}] 末两项必须为整数")
        if not (0 <= a <= b <= n):
            raise RuntimeError(
                f"{where}: refs[{ridx}] 边界非法: [{a},{b})，总长度{n}"
            )
        refs_ab.append((a, b))

    return {
        "lp": lp,
        "ids": ids,
        "obs": obs,
        "refs_raw": refs_raw,
        "refs_ab": refs_ab,
        "n": n,
    }


def _compare_json_data(d1, d2, where):
    if d1["n"] != d2["n"]:
        raise RuntimeError(f"{where}: 重复行 lp 长度不一致")
    if not np.array_equal(d1["lp"], d2["lp"]):
        raise RuntimeError(f"{where}: 重复行 lp 不一致")
    if d1["ids"] != d2["ids"]:
        raise RuntimeError(f"{where}: 重复行 ids 不一致")
    if d1["obs"] != d2["obs"]:
        raise RuntimeError(f"{where}: 重复行 obs 不一致")
    if d1["refs_raw"] != d2["refs_raw"]:
        raise RuntimeError(f"{where}: 重复行 refs 不一致")


def _validate_candidates(data, pair_low, pair_high, where):
    lp = data["lp"]
    ids = data["ids"]
    obs = data["obs"]
    refs = data["refs_ab"]

    spans = {}
    for w in (0, 1):
        for q in range(9):
            for u in range(4):
                idx = REFS_SKIP + w * 36 + q * 4 + u
                spans[(w, q, u)] = refs[idx]

    candidates = []
    for w in (0, 1):
        for q in range(9):
            low = spans[(w, q, 1)]
            mid = spans[(w, q, 2)]
            high = spans[(w, q, 3)]
            l_low = low[1] - low[0]
            l_mid = mid[1] - mid[0]
            l_high = high[1] - high[0]
            if l_low < 2:
                raise RuntimeError(
                    f"{where}: {w}:{q} u=1候选长度不足2: {l_low}"
                )
            if l_mid != l_low or l_high != l_low:
                raise RuntimeError(
                    f"{where}: {w}:{q} 三个候选长度不相同: {l_low},{l_mid},{l_high}"
                )
            length = l_low
            for t in range(length - 1):
                i1 = low[0] + t
                i2 = mid[0] + t
                i3 = high[0] + t
                if ids[i1] != ids[i2] or ids[i1] != ids[i3]:
                    raise RuntimeError(
                        f"{where}: {w}:{q} 除末位外 ids 在位置{t}不一致"
                    )
                if obs[i1] != obs[i2] or obs[i1] != obs[i3]:
                    raise RuntimeError(
                        f"{where}: {w}:{q} 除末位外 obs 在位置{t}不一致"
                    )
                if lp[i1] != lp[i2] or lp[i1] != lp[i3]:
                    raise RuntimeError(
                        f"{where}: {w}:{q} 除末位外 lp 在位置{t}不一致"
                    )

            if ids[low[1] - 1] != pair_low:
                raise RuntimeError(
                    f"{where}: {w}:{q} u=1末词号{ids[low[1] - 1]}不等于pair低{pair_low}"
                )
            if ids[high[1] - 1] != pair_high:
                raise RuntimeError(
                    f"{where}: {w}:{q} u=3末词号{ids[high[1] - 1]}不等于pair高{pair_high}"
                )

            low_sum = math.fsum(float(x) for x in lp[low[0] : low[1]])
            high_sum = math.fsum(float(x) for x in lp[high[0] : high[1]])
            s = high_sum - low_sum
            last_diff = float(lp[high[1] - 1]) - float(lp[low[1] - 1])
            if not (math.isfinite(s) and math.isfinite(last_diff)):
                raise RuntimeError(f"{where}: {w}:{q} lp差非有限")
            if abs(s - last_diff) > TOL_SUM:
                raise RuntimeError(
                    f"{where}: {w}:{q} lp整项差与末词差相差"
                    f"{abs(s - last_diff):.3e}超过1e-11"
                )

            candidates.append(
                {
                    "w": w,
                    "q": q,
                    "L": length,
                    "low": low,
                    "mid": mid,
                    "high": high,
                    "s": float(s),
                }
            )

    if len(candidates) != 18:
        raise RuntimeError(f"{where}: 候选数量异常 {len(candidates)}")
    return candidates


def _open_npz(path, where):
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f"{where}: 读取npz失败 {path}: {exc}") from exc
    if not hasattr(z, "files"):
        try:
            z.close()
        except Exception:
            pass
        raise RuntimeError(f"{where}: {path} 不是npz文件")
    return z


def _validate_layer_keys(keys, path, layer_key, where):
    if not keys:
        raise RuntimeError(f"{where}: npz无层矩阵 {path}")
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"{where}: npz键重复 {path}")
    for key in keys:
        if not isinstance(key, str) or not key.isdigit():
            raise RuntimeError(f"{where}: npz键不是字符串层号: {key!r} ({path})")
    if layer_key not in keys:
        raise RuntimeError(f"{where}: npz缺少最后残差块层 {layer_key} ({path})")


def _npz_member_sizes(path, where):
    try:
        with zipfile.ZipFile(path, "r") as zf:
            sizes = {}
            for info in zf.infolist():
                if info.filename.endswith(".npy"):
                    sizes[info.filename[:-4]] = int(info.file_size)
            return sizes
    except Exception as exc:
        raise RuntimeError(f"{where}: 读取npz目录失败 {path}: {exc}") from exc


def _load_npz_array(z, key, path, sizes, where):
    size = sizes.get(key)
    if size is not None:
        ensure_headroom(size)
    else:
        check_memory()
    try:
        arr = z[key]
    except Exception as exc:
        raise RuntimeError(f"{where}: 读取npz层 {key} 失败 {path}: {exc}") from exc
    if not isinstance(arr, np.ndarray):
        raise RuntimeError(f"{where}: npz层 {key} 不是数组 ({path})")
    if arr.dtype == np.float64:
        arr64 = arr
    else:
        ensure_headroom(arr.nbytes)
        try:
            arr64 = np.asarray(arr, dtype=np.float64)
        except Exception as exc:
            raise RuntimeError(
                f"{where}: npz层 {key} 转float64失败 ({path}): {exc}"
            ) from exc
        del arr
    check_memory()
    try:
        finite = bool(np.isfinite(arr64).all())
    except Exception as exc:
        raise RuntimeError(
            f"{where}: npz层 {key} 有限性检查失败 ({path}): {exc}"
        ) from exc
    if not finite:
        raise RuntimeError(f"{where}: npz层 {key} 含NaN或Inf ({path})")
    return arr64


def _process_npz(npz_paths, layer_key, expected_len, d, candidates, where):
    if len(npz_paths) not in (1, 2):
        raise RuntimeError(f"{where}: 内部npz路径数量错误")

    with ExitStack() as stack:
        zs = []
        keys_list = []
        sizes_list = []
        paths = []
        for path in npz_paths:
            z = _open_npz(path, where)
            stack.callback(z.close)
            keys = list(z.files)
            _validate_layer_keys(keys, path, layer_key, where)
            sizes = _npz_member_sizes(path, where)
            zs.append(z)
            keys_list.append(keys)
            sizes_list.append(sizes)
            paths.append(path)

        duplicate = len(zs) == 2
        if duplicate:
            if set(keys_list[0]) != set(keys_list[1]):
                raise RuntimeError(f"{where}: 重复行npz层键不一致")
            keys_iter = sorted(keys_list[0], key=lambda k: int(k))
        else:
            keys_iter = [layer_key]

        h_map = {}
        for key in keys_iter:
            if not duplicate and key != layer_key:
                continue

            arr1 = _load_npz_array(zs[0], key, paths[0], sizes_list[0], where)
            if arr1.ndim != 2:
                raise RuntimeError(
                    f"{where}: 层{key}矩阵不是2维 ({paths[0]})"
                )
            if arr1.shape[0] != expected_len:
                raise RuntimeError(
                    f"{where}: 层{key}矩阵行数{arr1.shape[0]}不等于总长度"
                    f"{expected_len} ({paths[0]})"
                )
            if arr1.shape[1] != d:
                raise RuntimeError(
                    f"{where}: 层{key}矩阵列数{arr1.shape[1]}不等于参数维度"
                    f"{d} ({paths[0]})"
                )

            if duplicate:
                arr2 = _load_npz_array(zs[1], key, paths[1], sizes_list[1], where)
                try:
                    if arr2.ndim != 2 or arr2.shape != arr1.shape:
                        raise RuntimeError(
                            f"{where}: 重复行层{key}矩阵形状不一致"
                        )
                    if not np.array_equal(arr1, arr2):
                        raise RuntimeError(
                            f"{where}: 重复行层{key}矩阵不相同"
                        )
                finally:
                    del arr2

            if key == layer_key:
                for cand in candidates:
                    low = cand["low"]
                    mid = cand["mid"]
                    high = cand["high"]
                    length = cand["L"]
                    for t in range(length - 1):
                        r1 = low[0] + t
                        r2 = mid[0] + t
                        r3 = high[0] + t
                        if not np.array_equal(
                            arr1[r1], arr1[r2]
                        ) or not np.array_equal(arr1[r1], arr1[r3]):
                            raise RuntimeError(
                                f"{where}: {cand['w']}:{cand['q']} "
                                f"最后一个残差块向量在位置{t}不一致"
                            )
                for cand in candidates:
                    row = cand["low"][1] - 2
                    if row < 0 or row >= expected_len:
                        raise RuntimeError(
                            f"{where}: {cand['w']}:{cand['q']} h行号越界 {row}"
                        )
                    h_map[(cand["w"], cand["q"])] = arr1[row].copy()
            del arr1

        if len(h_map) != 18:
            raise RuntimeError(f"{where}: h向量数量异常 {len(h_map)}")
        return h_map


def _param_vector(arr, name):
    if not isinstance(arr, np.ndarray) or arr.ndim != 1:
        raise RuntimeError(f"params {name} 必须为1维向量")
    if arr.size == 0:
        raise RuntimeError(f"params {name} 长度不能为0")
    if not np.issubdtype(arr.dtype, np.floating):
        raise RuntimeError(f"params {name} 必须为浮点向量")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise RuntimeError(f"params {name} 含NaN或Inf")
    return out


def _load_params(path="params.npz"):
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f"读取params.npz失败: {exc}") from exc
    if not hasattr(z, "files"):
        raise RuntimeError("params.npz 不是npz文件")
    params = {}
    try:
        for k in MODELS:
            for suffix in ("delta", "weight", "bias", "eps", "pair"):
                name = f"{k}_{suffix}"
                if name not in z.files:
                    raise RuntimeError(f"params.npz 缺少键 {name}")

            delta = _param_vector(z[f"{k}_delta"], f"{k}_delta")
            weight = _param_vector(z[f"{k}_weight"], f"{k}_weight")
            bias = _param_vector(z[f"{k}_bias"], f"{k}_bias")
            if not (delta.shape == weight.shape == bias.shape):
                raise RuntimeError(
                    f"params {k} 的 delta/weight/bias 长度不一致"
                )

            eps_arr = z[f"{k}_eps"]
            if not isinstance(eps_arr, np.ndarray) or eps_arr.ndim != 0:
                raise RuntimeError(f"params {k}_eps 必须为0维标量")
            if not np.issubdtype(eps_arr.dtype, np.floating):
                raise RuntimeError(f"params {k}_eps 必须为浮点标量")
            eps = float(eps_arr)
            if not math.isfinite(eps):
                raise RuntimeError(f"params {k}_eps 非有限")

            pair_arr = z[f"{k}_pair"]
            if (
                not isinstance(pair_arr, np.ndarray)
                or pair_arr.ndim != 1
                or pair_arr.shape[0] != 2
            ):
                raise RuntimeError(f"params {k}_pair 必须为长度2向量")
            if not np.issubdtype(pair_arr.dtype, np.integer):
                raise RuntimeError(f"params {k}_pair 必须为整数向量")
            pair_low = int(pair_arr[0])
            pair_high = int(pair_arr[1])

            b0 = float(np.dot(bias, delta))
            if not math.isfinite(b0):
                raise RuntimeError(f"params {k} b0非有限")

            params[k] = {
                "delta": delta,
                "weight": weight,
                "bias": bias,
                "eps": eps,
                "low": pair_low,
                "high": pair_high,
                "d": int(delta.shape[0]),
                "b0": b0,
            }
    finally:
        try:
            z.close()
        except Exception:
            pass
    return params


def _write_outputs(obs_text, details_text):
    names = ("obs.json", "details.json")
    for name in names:
        if os.path.lexists(name):
            raise RuntimeError(f"输出文件已存在，拒绝覆盖: {name}")

    created = []
    f_obs = None
    f_det = None
    try:
        f_obs = open("obs.json", "x", encoding="utf-8", newline="\n")
        created.append("obs.json")
        f_det = open("details.json", "x", encoding="utf-8", newline="\n")
        created.append("details.json")
        f_obs.write(obs_text)
        f_obs.write("\n")
        f_det.write(details_text)
        f_det.write("\n")
        f_obs.flush()
        f_det.flush()
    except Exception:
        for f in (f_obs, f_det):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
        for name in created:
            try:
                if os.path.lexists(name):
                    pass  # retain partial output
            except Exception:
                pass
        raise
    else:
        f_obs.close()
        f_det.close()


def main():
    check_memory()
    meta_z, files = _load_meta("meta.json")
    check_memory()
    params = _load_params("params.npz")
    check_memory()

    results = {}
    b0_map = {}
    for k in MODELS:
        b0_map[k] = params[k]["b0"]
        results[k] = {}
        for w in (0, 1):
            results[k][w] = {}
            for q in range(9):
                results[k][w][q] = {
                    "p": [None] * TOTAL_ROWS,
                    "t": [None] * TOTAL_ROWS,
                    "s": [None] * TOTAL_ROWS,
                    "error": [None] * TOTAL_ROWS,
                }

    for k in MODELS:
        pk = params[k]
        layer_key = LAST_LAYER[k]
        for i in range(TOTAL_ROWS):
            check_memory()
            prefixes = files[i]
            json_paths = []
            npz_paths = []
            for pref in prefixes:
                jp, npz = _model_paths(pref, k)
                json_paths.append(jp)
                npz_paths.append(npz)
            where = f"模型{k} 行{i} 前缀{prefixes}"

            d1 = _parse_model_json(json_paths[0], where)
            if len(prefixes) == 2:
                d2 = _parse_model_json(
                    json_paths[1], where + f" 重复前缀{prefixes[1]}"
                )
                _compare_json_data(d1, d2, where)

            if len(npz_paths) == 2 and npz_paths[0] == npz_paths[1]:
                npz_paths_use = [npz_paths[0]]
            else:
                npz_paths_use = list(npz_paths)

            candidates = _validate_candidates(
                d1, pk["low"], pk["high"], where
            )
            check_memory()
            h_map = _process_npz(
                npz_paths_use, layer_key, d1["n"], pk["d"], candidates, where
            )

            for cand in candidates:
                w = cand["w"]
                q = cand["q"]
                h = h_map[(w, q)]
                if k == "bloom":
                    h = h - float(np.mean(h))
                mean_sq = float(np.mean(h * h))
                val = mean_sq + pk["eps"]
                if not (math.isfinite(val) and val >= 0.0):
                    raise RuntimeError(
                        f"{where} {k}:{w}:{q} mean(h*h)+eps非法: {val!r}"
                    )
                t = math.sqrt(val)
                if not (math.isfinite(t) and t > 0.0):
                    raise RuntimeError(
                        f"{where} {k}:{w}:{q} t非法: {t!r}"
                    )
                p = float(np.dot(h * pk["weight"], pk["delta"]))
                if not math.isfinite(p):
                    raise RuntimeError(f"{where} {k}:{w}:{q} p非有限")
                err = p / t + pk["b0"] - cand["s"]
                if not math.isfinite(err):
                    raise RuntimeError(f"{where} {k}:{w}:{q} error非有限")
                if not (abs(err) <= TOL_ERROR):
                    raise RuntimeError(
                        f"{where} {k}:{w}:{q} 误差超限: "
                        f"abs({err:.12g}) > {TOL_ERROR}"
                    )
                cell = results[k][w][q]
                cell["p"][i] = p
                cell["t"][i] = t
                cell["s"][i] = cand["s"]
                cell["error"][i] = err
            check_memory()

    scores = {}
    details = {}
    for k in MODELS:
        b0 = b0_map[k]
        for w in (0, 1):
            for q in range(9):
                cell = results[k][w][q]
                for field in ("p", "t", "s", "error"):
                    if any(v is None for v in cell[field]):
                        raise RuntimeError(
                            f"内部结果缺失: {k}:{w}:{q} {field}"
                        )
                t_original = cell["t"][0]
                if not (math.isfinite(t_original) and t_original > 0.0):
                    raise RuntimeError(
                        f"t_original非法: {k}:{w}:{q} {t_original!r}"
                    )
                raw_list = [float(v) for v in cell["s"]]
                linear_list = []
                for i in range(TOTAL_ROWS):
                    lin = float(cell["p"][i]) / t_original + b0
                    if not math.isfinite(lin):
                        raise RuntimeError(
                            f"linear读数非有限: {k}:{w}:{q} 行{i}"
                        )
                    linear_list.append(lin)
                base = f"{k}:{w}:{q}"
                scores[base + ":raw"] = raw_list
                scores[base + ":linear"] = linear_list
                details[base] = {
                    "b0": float(b0),
                    "p": [float(v) for v in cell["p"]],
                    "t": [float(v) for v in cell["t"]],
                    "error": [float(v) for v in cell["error"]],
                }

    if len(scores) != 144:
        raise RuntimeError(f"内部scores数量异常: {len(scores)}")
    if len(details) != 72:
        raise RuntimeError(f"内部details数量异常: {len(details)}")

    obs_obj = {"z": meta_z, "scores": scores}
    obs_text = json.dumps(
        obs_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    details_text = json.dumps(
        details, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    _write_outputs(obs_text, details_text)
    print(f"完成: {TOTAL_ROWS}行, {len(scores)}项读数, {len(details)}组详情")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
