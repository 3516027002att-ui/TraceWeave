#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import math
import os
import re
import sys

try:
    import numpy as np
    import psutil
except Exception as exc:
    print(f"错误: 依赖导入失败: {exc}", file=sys.stderr)
    sys.exit(1)

try:
    _PROCESS = psutil.Process()
except Exception as exc:
    print(f"错误: 无法获取当前进程信息: {exc}", file=sys.stderr)
    sys.exit(1)

MIN_AVAILABLE_BYTES = 2100 * 1024 * 1024
MAX_WORKING_SET_BYTES = 550 * 1024 * 1024
TRAIN_MONTHS = frozenset(("2025-01", "2025-02", "2025-03"))
CAPITAL = "Capital goods"
CONSUMER = "Consumer goods"
MONTH_RE = re.compile(r"^[0-9]{4}-(?:0[1-9]|1[0-2])$")
BATCH_RE = re.compile(r"^[0-9]{3}$")
ALL_TAGS = frozenset(
    (o, i, j, t, s, u)
    for o in (0, 1)
    for i in (0, 1)
    for j in (0, 1)
    for t in (0, 1)
    for s in range(5)
    for u in (0, 1)
)


class AnalyzeError(Exception):
    pass


def check_resources():
    try:
        vm = psutil.virtual_memory()
        mi = _PROCESS.memory_info()
    except Exception as exc:
        raise AnalyzeError(f"资源检查失败: {exc}") from exc
    if vm.available < MIN_AVAILABLE_BYTES:
        raise AnalyzeError(
            f"系统可用内存低于2100MiB: {vm.available} 字节"
        )
    working_set = getattr(mi, "wset", None)
    if working_set is None:
        working_set = mi.rss
    if working_set > MAX_WORKING_SET_BYTES:
        raise AnalyzeError(
            f"进程工作集超过550MiB: {working_set} 字节"
        )


def _reject_constant(value):
    raise ValueError(f"JSON包含非标准常量: {value}")


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f, parse_constant=_reject_constant)
    except FileNotFoundError as exc:
        raise AnalyzeError(f"文件不存在: {path}") from exc
    except AnalyzeError:
        raise
    except Exception as exc:
        raise AnalyzeError(f"读取JSON失败 {path}: {exc}") from exc


def load_row_table(path):
    obj = load_json(path)
    if not isinstance(obj, dict):
        raise AnalyzeError(f"{path} 顶层必须为对象")
    if not obj:
        raise AnalyzeError(f"{path} 未包含批次")
    result = {}
    for batch, rows in obj.items():
        if not isinstance(batch, str) or not BATCH_RE.fullmatch(batch):
            raise AnalyzeError(f"{path} 批号必须为三位数字字符串: {batch!r}")
        if not isinstance(rows, list):
            raise AnalyzeError(f"{path} 批 {batch} 的行集合必须为数组")
        clean_rows = []
        for idx, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != 7:
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行必须为7元素数组"
                )
            month, parent, tag, p, text, start, end = row
            if not isinstance(month, str) or not MONTH_RE.fullmatch(month):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行月份非法: {month!r}"
                )
            if isinstance(parent, bool) or not isinstance(parent, (int, str)):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行父段号非法"
                )
            if not isinstance(tag, str):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行tag必须为字符串"
                )
            if not isinstance(p, str):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行p必须为字符串"
                )
            if not isinstance(text, str):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行text必须为字符串"
                )
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or isinstance(end, bool)
                or not isinstance(end, int)
            ):
                raise AnalyzeError(
                    f"{path} 批 {batch} 第 {idx} 行start/end必须为整数"
                )
            clean_rows.append(row)
        result[batch] = clean_rows
    return result


def load_batch_meta(path, n_rows):
    obj = load_json(path)
    if not isinstance(obj, dict):
        raise AnalyzeError(f"{path} 顶层必须为对象")
    if "layers" not in obj or "refs" not in obj:
        raise AnalyzeError(f"{path} 缺少 layers 或 refs")
    layers = obj["layers"]
    refs = obj["refs"]
    if not isinstance(layers, list) or not layers:
        raise AnalyzeError(f"{path} layers 必须为非空整数数组")
    seen_layers = set()
    for layer in layers:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise AnalyzeError(f"{path} layers 含非整数项: {layer!r}")
        if layer in seen_layers:
            raise AnalyzeError(f"{path} layers 含重复层号: {layer}")
        seen_layers.add(layer)
    if not isinstance(refs, list):
        raise AnalyzeError(f"{path} refs 必须为数组")
    if len(refs) != n_rows:
        raise AnalyzeError(
            f"{path} refs 数量 {len(refs)} 与输入行数 {n_rows} 不一致"
        )
    for idx, ref in enumerate(refs):
        if not isinstance(ref, list) or len(ref) != 4:
            raise AnalyzeError(
                f"{path} refs 第 {idx} 项必须为 [l,w,a,b]"
            )
        a = ref[2]
        b = ref[3]
        if (
            isinstance(a, bool)
            or not isinstance(a, int)
            or isinstance(b, bool)
            or not isinstance(b, int)
        ):
            raise AnalyzeError(
                f"{path} refs 第 {idx} 项 a,b 必须为整数"
            )
        if a < 0 or b <= a:
            raise AnalyzeError(
                f"{path} refs 第 {idx} 项索引区间非法: [{a}:{b}]"
            )
    return {"layers": list(layers), "refs": refs}


def require_npz_layers(path, layer_strings):
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
    except FileNotFoundError as exc:
        raise AnalyzeError(f"文件不存在: {path}") from exc
    except AnalyzeError:
        raise
    except Exception as exc:
        raise AnalyzeError(f"读取NPZ失败 {path}: {exc}") from exc
    missing = [layer for layer in layer_strings if layer not in keys]
    if missing:
        raise AnalyzeError(f"{path} 缺少层号索引: {missing}")


def extract_vector(arr, a, b, expected_dim, context):
    if not isinstance(arr, np.ndarray):
        raise AnalyzeError(f"{context}: 层数据不是数组")
    if arr.ndim != 2:
        raise AnalyzeError(
            f"{context}: 层数组必须为二维，实际为 {arr.ndim} 维"
        )
    n_rows = int(arr.shape[0])
    if a < 0 or b > n_rows or a >= b:
        raise AnalyzeError(
            f"{context}: 索引 [{a}:{b}] 越界，层数组行数为 {n_rows}"
        )
    try:
        block = np.asarray(arr[a:b], dtype=np.float64)
    except Exception as exc:
        raise AnalyzeError(f"{context}: 转 float64 失败: {exc}") from exc
    if block.size == 0:
        raise AnalyzeError(f"{context}: 索引 [{a}:{b}] 得到空切片")
    vec = block.mean(axis=0)
    if vec.ndim != 1 or vec.shape[0] == 0:
        raise AnalyzeError(f"{context}: 平均后向量形状非法")
    if expected_dim is not None and vec.shape[0] != expected_dim:
        raise AnalyzeError(
            f"{context}: 向量维度 {vec.shape[0]} 与期望 {expected_dim} 不一致"
        )
    if not np.isfinite(vec).all():
        raise AnalyzeError(f"{context}: 向量含非有限值")
    return vec


def norm_vec(vec, context):
    try:
        value = float(np.linalg.norm(vec))
    except Exception as exc:
        raise AnalyzeError(f"{context}: 计算范数失败: {exc}") from exc
    if not math.isfinite(value):
        raise AnalyzeError(f"{context}: 范数非有限")
    return value


def cosine_with_norms(a, na, b, nb):
    if na == 0.0 or nb == 0.0:
        return 0.0
    denom = na * nb
    if denom == 0.0:
        return 0.0
    value = float(np.dot(a, b) / denom)
    if not math.isfinite(value):
        raise AnalyzeError("余弦结果非有限")
    return value


def get_tag_vector(arr, tag_ref, tag, expected_dim, context):
    if tag not in tag_ref:
        raise AnalyzeError(f"{context}: 缺少 tag {tag}")
    a, b = tag_ref[tag]
    return extract_vector(arr, a, b, expected_dim, f"{context} tag {tag}")


def compute_block(arr, tag_ref, o, t, s, u, expected_dim, context):
    x00 = get_tag_vector(
        arr, tag_ref, (o, 0, 0, t, s, u), expected_dim, context
    )
    x01 = get_tag_vector(
        arr, tag_ref, (o, 0, 1, t, s, u), expected_dim, context
    )
    x10 = get_tag_vector(
        arr, tag_ref, (o, 1, 0, t, s, u), expected_dim, context
    )
    x11 = get_tag_vector(
        arr, tag_ref, (o, 1, 1, t, s, u), expected_dim, context
    )
    d = x01 - x10
    A = (x00 + x01 - x10 - x11) / 2.0
    B = (x00 + x10 - x01 - x11) / 2.0
    if not (
        np.isfinite(d).all()
        and np.isfinite(A).all()
        and np.isfinite(B).all()
    ):
        raise AnalyzeError(f"{context}: 计算 d/A/B 出现非有限值")
    return d, A, B


def build_fresh_index(rows, refs, context):
    if not rows:
        raise AnalyzeError(f"{context}: 空批次")
    month0 = rows[0][0]
    parent0 = rows[0][1]
    tag_ref = {}
    for idx, row in enumerate(rows):
        month, parent, tag, p, text, start, end = row
        if month != month0 or parent != parent0:
            raise AnalyzeError(
                f"{context}: 同一批的月份或父段号不一致"
            )
        if len(tag) != 6 or not all(ch in "0123456789" for ch in tag):
            raise AnalyzeError(f"{context}: 第 {idx} 行tag非六位数字字符")
        o = int(tag[0])
        i = int(tag[1])
        j = int(tag[2])
        t = int(tag[3])
        s = int(tag[4])
        u = int(tag[5])
        if (
            o not in (0, 1)
            or i not in (0, 1)
            or j not in (0, 1)
            or t not in (0, 1)
            or s not in range(5)
            or u not in (0, 1)
        ):
            raise AnalyzeError(
                f"{context}: 第 {idx} 行tag范围非法: {tag!r}"
            )
        key = (o, i, j, t, s, u)
        if key in tag_ref:
            raise AnalyzeError(f"{context}: tag 重复: {tag!r}")
        a, b = refs[idx][2], refs[idx][3]
        tag_ref[key] = (a, b)
    if set(tag_ref.keys()) != ALL_TAGS:
        missing = sorted(ALL_TAGS - set(tag_ref.keys()))
        raise AnalyzeError(
            f"{context}: tag组合不完整，缺失示例 {missing[:3]}"
        )
    return tag_ref, month0, parent0


def collect_old_selected(old_data, old_meta):
    selected = {}
    cap_count = 0
    cons_count = 0
    for batch in sorted(old_data.keys()):
        rows = old_data[batch]
        refs = old_meta[batch]["refs"]
        entries = []
        for idx, row in enumerate(rows):
            month, parent, tag, p, text, start, end = row
            if month[:4] != "2024":
                continue
            if tag != "B":
                continue
            if p != CAPITAL and p != CONSUMER:
                continue
            a = refs[idx][2]
            b = refs[idx][3]
            entries.append((parent, p, a, b))
            if p == CAPITAL:
                cap_count += 1
            else:
                cons_count += 1
        if entries:
            selected[batch] = entries
    if cap_count == 0 or cons_count == 0:
        raise AnalyzeError(
            "old.json筛选后 Capital goods 或 Consumer goods 为空"
        )
    return selected


def prepare_model(model, old_data, fresh_data):
    old_keys = sorted(old_data.keys())
    fresh_keys = sorted(fresh_data.keys())
    old_meta = {}
    old_layer_set = None
    for batch in old_keys:
        path = f"old/{model}/{batch}.json"
        meta = load_batch_meta(path, len(old_data[batch]))
        old_meta[batch] = meta
        cur_set = set(meta["layers"])
        if old_layer_set is None:
            old_layer_set = cur_set
        elif cur_set != old_layer_set:
            raise AnalyzeError(f"模型 {model} old 各批 layers 不一致")
    fresh_meta = {}
    fresh_layer_set = None
    fresh_layer_order = None
    for batch in fresh_keys:
        path = f"new/{model}/{batch}.json"
        meta = load_batch_meta(path, len(fresh_data[batch]))
        context = f"{path} 批 {batch}"
        tag_ref, month, parent = build_fresh_index(
            fresh_data[batch], meta["refs"], context
        )
        meta["tag_ref"] = tag_ref
        meta["month"] = month
        meta["parent"] = parent
        fresh_meta[batch] = meta
        cur_set = set(meta["layers"])
        if fresh_layer_set is None:
            fresh_layer_set = cur_set
            fresh_layer_order = list(meta["layers"])
        elif cur_set != fresh_layer_set:
            raise AnalyzeError(f"模型 {model} new 各批 layers 不一致")
    if old_layer_set != fresh_layer_set:
        raise AnalyzeError(f"模型 {model} old 与 new 的 layers 不一致")
    layer_strings = [str(layer) for layer in fresh_layer_order]
    for batch in old_keys:
        require_npz_layers(f"old/{model}/{batch}.npz", layer_strings)
    for batch in fresh_keys:
        require_npz_layers(f"new/{model}/{batch}.npz", layer_strings)
    selected = collect_old_selected(old_data, old_meta)
    return {
        "old_keys": old_keys,
        "fresh_keys": fresh_keys,
        "old_meta": old_meta,
        "fresh_meta": fresh_meta,
        "layer_order": fresh_layer_order,
        "selected": selected,
    }


def compute_external_direction(model, layer_str, old_keys, selected):
    groups = {}
    dim = None
    for batch in old_keys:
        entries = selected.get(batch)
        if not entries:
            continue
        path = f"old/{model}/{batch}.npz"
        check_resources()
        try:
            with np.load(path, allow_pickle=False) as z:
                if layer_str not in z.files:
                    raise AnalyzeError(
                        f"{path} 缺少层号索引: {layer_str}"
                    )
                arr = z[layer_str]
                check_resources()
                context = f"{path} 层 {layer_str} 批 {batch}"
                for parent, p, a, b in entries:
                    vec = extract_vector(arr, a, b, dim, context)
                    if dim is None:
                        dim = int(vec.shape[0])
                    groups.setdefault((batch, parent, p), []).append(vec)
                del arr
            check_resources()
        except AnalyzeError:
            raise
        except Exception as exc:
            raise AnalyzeError(
                f"处理 {path} 层 {layer_str} 失败: {exc}"
            ) from exc
    if dim is None:
        raise AnalyzeError(f"模型 {model} 层 {layer_str} 无 old 向量")
    by_p = {CAPITAL: [], CONSUMER: []}
    for (batch, parent, p), vecs in groups.items():
        title_mean = np.stack(vecs, axis=0).mean(axis=0)
        if not np.isfinite(title_mean).all():
            raise AnalyzeError(
                f"模型 {model} 层 {layer_str} 标题均值非有限"
            )
        by_p[p].append(title_mean)
    if not by_p[CAPITAL] or not by_p[CONSUMER]:
        raise AnalyzeError(
            f"模型 {model} 层 {layer_str} 筛选类别为空"
        )
    cap_mean = np.stack(by_p[CAPITAL], axis=0).mean(axis=0)
    cons_mean = np.stack(by_p[CONSUMER], axis=0).mean(axis=0)
    v = cap_mean - cons_mean
    if not np.isfinite(v).all():
        raise AnalyzeError(f"模型 {model} 层 {layer_str} 外部方向非有限")
    return v, dim


def train_directions(model, layer_str, fresh_keys, fresh_meta, dim):
    training = [
        batch
        for batch in fresh_keys
        if fresh_meta[batch]["month"] in TRAIN_MONTHS
    ]
    if not training:
        raise AnalyzeError(
            f"模型 {model} 层 {layer_str} 没有 2025-01..03 训练批"
        )
    sum_all = {}
    cnt_all = {}
    sum_o = {}
    cnt_o = {}
    for batch in training:
        check_resources()
        meta = fresh_meta[batch]
        tag_ref = meta["tag_ref"]
        path = f"new/{model}/{batch}.npz"
        try:
            with np.load(path, allow_pickle=False) as z:
                if layer_str not in z.files:
                    raise AnalyzeError(
                        f"{path} 缺少层号索引: {layer_str}"
                    )
                arr = z[layer_str]
                check_resources()
                context = f"{path} 层 {layer_str} 批 {batch}"
                for o in (0, 1):
                    for t in (0, 1):
                        for u in (0, 1):
                            d0, _, _ = compute_block(
                                arr, tag_ref, o, t, 0, u, dim, context
                            )
                            d1, _, _ = compute_block(
                                arr, tag_ref, o, t, 1, u, dim, context
                            )
                            delta = d0 - d1
                            if not np.isfinite(delta).all():
                                raise AnalyzeError(
                                    f"{context}: 训练差值非有限"
                                )
                            key_all = (t, u)
                            key_o = (o, t, u)
                            if key_all in sum_all:
                                sum_all[key_all] += delta
                                cnt_all[key_all] += 1
                            else:
                                sum_all[key_all] = delta.copy()
                                cnt_all[key_all] = 1
                            if key_o in sum_o:
                                sum_o[key_o] += delta
                                cnt_o[key_o] += 1
                            else:
                                sum_o[key_o] = delta.copy()
                                cnt_o[key_o] = 1
                del arr
            check_resources()
        except AnalyzeError:
            raise
        except Exception as exc:
            raise AnalyzeError(
                f"处理 {path} 层 {layer_str} 失败: {exc}"
            ) from exc
    w_all = {}
    for t in (0, 1):
        for u in (0, 1):
            key = (t, u)
            count = cnt_all.get(key, 0)
            if count <= 0:
                raise AnalyzeError(
                    f"模型 {model} 层 {layer_str} t={t},u={u} 训练样本为空"
                )
            vec = sum_all[key] / float(count)
            if not np.isfinite(vec).all():
                raise AnalyzeError(
                    f"模型 {model} 层 {layer_str} w_all 非有限"
                )
            w_all[key] = vec
    w_o = {}
    for o in (0, 1):
        for t in (0, 1):
            for u in (0, 1):
                key = (o, t, u)
                count = cnt_o.get(key, 0)
                if count <= 0:
                    raise AnalyzeError(
                        f"模型 {model} 层 {layer_str} o={o},t={t},u={u} 训练样本为空"
                    )
                vec = sum_o[key] / float(count)
                if not np.isfinite(vec).all():
                    raise AnalyzeError(
                        f"模型 {model} 层 {layer_str} w_o 非有限"
                    )
                w_o[key] = vec
    return w_all, w_o


def score_one_batch(
    arr,
    tag_ref,
    v,
    norm_v,
    w_all,
    w_all_norms,
    w_o,
    w_o_norms,
    dim,
    context,
):
    d_cache = {}
    nd_cache = {}
    na_cache = {}
    nb_cache = {}
    for o in (0, 1):
        for t in (0, 1):
            for u in (0, 1):
                for s in range(5):
                    d, A, B = compute_block(
                        arr, tag_ref, o, t, s, u, dim, context
                    )
                    nd = norm_vec(d, context)
                    na = norm_vec(A, context)
                    nb = norm_vec(B, context)
                    key = (o, t, u, s)
                    d_cache[key] = d
                    nd_cache[key] = nd
                    na_cache[key] = na
                    nb_cache[key] = nb
    pair_cos = {}
    for o in (0, 1):
        for t in (0, 1):
            for u in (0, 1):
                k0 = (o, t, u, 0)
                k1 = (o, t, u, 1)
                k2 = (o, t, u, 2)
                k3 = (o, t, u, 3)
                c01 = cosine_with_norms(
                    d_cache[k0],
                    nd_cache[k0],
                    d_cache[k1],
                    nd_cache[k1],
                )
                c23 = cosine_with_norms(
                    d_cache[k2],
                    nd_cache[k2],
                    d_cache[k3],
                    nd_cache[k3],
                )
                pair_cos[(o, t, u)] = (c01, c23)
    blocks = []
    for o in (0, 1):
        for t in (0, 1):
            for u in (0, 1):
                wa = w_all[(t, u)]
                nwa = w_all_norms[(t, u)]
                wo = w_o[(o, t, u)]
                nwo = w_o_norms[(o, t, u)]
                c01, c23 = pair_cos[(o, t, u)]
                for s in range(5):
                    key = (o, t, u, s)
                    d = d_cache[key]
                    nd = nd_cache[key]
                    na = na_cache[key]
                    nb = nb_cache[key]
                    c_v = cosine_with_norms(d, nd, v, norm_v)
                    c_wa = cosine_with_norms(d, nd, wa, nwa)
                    c_wo = cosine_with_norms(d, nd, wo, nwo)
                    if s in (0, 1):
                        last_cos = c01
                    elif s in (2, 3):
                        last_cos = c23
                    else:
                        last_cos = 0.0
                    denom = na + nb
                    if denom == 0.0:
                        ratio = 0.0
                    else:
                        ratio = (na - nb) / denom
                    if not math.isfinite(ratio):
                        raise AnalyzeError(f"{context}: 范数比值非有限")
                    blocks.append(
                        [
                            o,
                            t,
                            u,
                            s,
                            float(c_v),
                            float(ratio),
                            float(c_wa),
                            float(c_wo),
                            float(last_cos),
                            float(nd),
                            float(na),
                            float(nb),
                            float(nwa),
                            float(nwo),
                        ]
                    )
    return blocks


def analyze_model(model, prepared):
    old_keys = prepared["old_keys"]
    fresh_keys = prepared["fresh_keys"]
    fresh_meta = prepared["fresh_meta"]
    selected = prepared["selected"]
    layer_order = prepared["layer_order"]
    result = {}
    for layer in layer_order:
        check_resources()
        layer_str = str(layer)
        v, dim = compute_external_direction(
            model, layer_str, old_keys, selected
        )
        norm_v = norm_vec(v, f"模型 {model} 层 {layer_str} v")
        w_all, w_o = train_directions(
            model, layer_str, fresh_keys, fresh_meta, dim
        )
        w_all_norms = {}
        for t in (0, 1):
            for u in (0, 1):
                w_all_norms[(t, u)] = norm_vec(
                    w_all[(t, u)],
                    f"模型 {model} 层 {layer_str} w_all",
                )
        w_o_norms = {}
        for o in (0, 1):
            for t in (0, 1):
                for u in (0, 1):
                    w_o_norms[(o, t, u)] = norm_vec(
                        w_o[(o, t, u)],
                        f"模型 {model} 层 {layer_str} w_o",
                    )
        batch_arrays = []
        for batch in fresh_keys:
            check_resources()
            meta = fresh_meta[batch]
            path = f"new/{model}/{batch}.npz"
            try:
                with np.load(path, allow_pickle=False) as z:
                    if layer_str not in z.files:
                        raise AnalyzeError(
                            f"{path} 缺少层号索引: {layer_str}"
                        )
                    arr = z[layer_str]
                    check_resources()
                    context = f"{path} 层 {layer_str} 批 {batch}"
                    blocks = score_one_batch(
                        arr,
                        meta["tag_ref"],
                        v,
                        norm_v,
                        w_all,
                        w_all_norms,
                        w_o,
                        w_o_norms,
                        dim,
                        context,
                    )
                    del arr
                check_resources()
            except AnalyzeError:
                raise
            except Exception as exc:
                raise AnalyzeError(
                    f"处理 {path} 层 {layer_str} 失败: {exc}"
                ) from exc
            batch_arrays.append(
                [meta["month"], meta["parent"], blocks]
            )
        result[layer_str] = batch_arrays
    return result


def main(argv):
    if len(argv) < 2:
        raise AnalyzeError(
            "用法: python -B -X utf8 analyze.py <模型简称> [<模型简称> ...]"
        )
    models = argv[1:]
    seen_models = set()
    targets = []
    for model in models:
        if not isinstance(model, str) or not model:
            raise AnalyzeError("模型简称不能为空")
        if model in (".", "..") or any(
            ch in model for ch in '/\\:*?"<>|'
        ):
            raise AnalyzeError(f"非法模型简称: {model!r}")
        if model in seen_models:
            raise AnalyzeError(f"模型简称重复: {model}")
        seen_models.add(model)
        targets.append(f"{model}.json")
    for target in targets:
        if os.path.exists(target):
            raise AnalyzeError(f"输出文件已存在，拒绝覆盖: {target}")
    check_resources()
    old_data = load_row_table("old.json")
    fresh_data = load_row_table("fresh.json")
    for model in models:
        check_resources()
        prepared = prepare_model(model, old_data, fresh_data)
        result = analyze_model(model, prepared)
        try:
            text = json.dumps(
                result,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (ValueError, TypeError) as exc:
            raise AnalyzeError(
                f"模型 {model} 序列化输出失败: {exc}"
            ) from exc
        target = f"{model}.json"
        try:
            with open(target, "x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        except FileExistsError as exc:
            raise AnalyzeError(
                f"输出文件已存在，拒绝覆盖: {target}"
            ) from exc
        except Exception as exc:
            raise AnalyzeError(
                f"写入输出文件失败 {target}: {exc}"
            ) from exc
        check_resources()
    return 0


if __name__ == "__main__":
    try:
        exit_code = main(sys.argv)
    except AnalyzeError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
    except MemoryError:
        print("错误: 内存不足", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"错误: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(exit_code)
