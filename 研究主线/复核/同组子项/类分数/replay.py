import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_k] = "1"

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
GROUPS_PATH = BASE / "groups.json"
EXEC_DIR = BASE / "执行"
OUTPUT_PATH = BASE / "similarities.json"

MODELS = ("dec", "qwen", "bloom", "smol")
VERSIONS = ("A", "B", "C")
EXAMPLE_MONTHS = ("2024-04", "2024-05")
WORD_RE = re.compile(r"[a-z0-9]+")


def word_tokens(text):
    return WORD_RE.findall(text.lower())


def char_trigrams(text):
    s = text.lower()
    return [s[i : i + 3] for i in range(len(s) - 2)]


def build_tf_matrix(docs, tokenizer):
    counters = []
    vocab = set()
    for doc in docs:
        c = Counter(tokenizer(doc))
        counters.append(c)
        vocab.update(c.keys())
    vocab = sorted(vocab)
    index = {tok: i for i, tok in enumerate(vocab)}
    X = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for row, counts in enumerate(counters):
        for tok, n in counts.items():
            X[row, index[tok]] += np.float64(n)
    return X


def center_and_unitize(X, mean):
    centered = X - mean
    norms = np.sqrt(np.sum(centered * centered, axis=1, dtype=np.float64))
    U = np.zeros_like(centered, dtype=np.float64)
    nonzero = norms > 0.0
    if np.any(nonzero):
        U[nonzero] = centered[nonzero] / norms[nonzero, None]
    return U


def score_against_prototypes(U, proto_U, proto_by_class):
    n = U.shape[0]
    n_classes = len(proto_by_class)
    means = np.zeros((n, n_classes), dtype=np.float64)
    maxs = np.zeros((n, n_classes), dtype=np.float64)
    for c, idxs in enumerate(proto_by_class):
        if not idxs:
            raise RuntimeError(f"类别缺少范例: {c}")
        protos = proto_U[idxs]
        sims = U @ protos.T
        means[:, c] = sims.mean(axis=1, dtype=np.float64)
        maxs[:, c] = sims.max(axis=1)
    return means.tolist(), maxs.tolist()


def cosine_counters(a, b):
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for key, va in a.items():
        vb = b.get(key)
        if vb is not None:
            dot += float(va) * float(vb)
    na = math.sqrt(sum(float(v) * float(v) for v in a.values()))
    nb = math.sqrt(sum(float(v) * float(v) for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def main():
    with open(GROUPS_PATH, "r", encoding="utf-8") as f:
        groups = json.load(f)

    classes = list(groups["classes"])
    class_pos = {name: i for i, name in enumerate(classes)}
    month_keys = sorted(groups["months"].keys())

    rows = []
    child_names = []
    parent_names = []
    month_row_indices = {}

    for month in month_keys:
        row_indices = []
        for group in groups["months"][month]["groups"]:
            pname = group["parent"]["name"]
            for child in group["children"]:
                row_indices.append(len(rows))
                rows.append([month, int(child["id"])])
                child_names.append(child["name"])
                parent_names.append(pname)
        month_row_indices[month] = row_indices

    n_rows = len(rows)
    example_idx = [
        i for i, (month, _cid) in enumerate(rows) if month in EXAMPLE_MONTHS
    ]
    proto_by_class = [
        [i for i in example_idx if parent_names[i] == cname] for cname in classes
    ]
    for cname, idxs in zip(classes, proto_by_class):
        if not idxs:
            raise RuntimeError(f"四五月范例中没有类别: {cname}")

    scores = {}

    # 文字词频分数
    X_word = build_tf_matrix(child_names, word_tokens)
    word_mean_vec = X_word[example_idx].mean(axis=0, dtype=np.float64)
    U_word = center_and_unitize(X_word, word_mean_vec)
    word_mean, word_max = score_against_prototypes(
        U_word, U_word, proto_by_class
    )
    scores["word.mean"] = word_mean
    scores["word.max"] = word_max

    # 字符三元组词频分数
    X_tri = build_tf_matrix(child_names, char_trigrams)
    tri_mean_vec = X_tri[example_idx].mean(axis=0, dtype=np.float64)
    U_tri = center_and_unitize(X_tri, tri_mean_vec)
    tri_mean, tri_max = score_against_prototypes(U_tri, U_tri, proto_by_class)
    scores["tri.mean"] = tri_mean
    scores["tri.max"] = tri_max

    # 父名（四个类名）与子项的词计数普通余弦
    label_counters = [
        Counter(word_tokens(cname)) for cname in classes
    ]
    child_counters = [Counter(word_tokens(name)) for name in child_names]
    overlap = []
    for cc in child_counters:
        overlap.append(
            [cosine_counters(cc, lc) for lc in label_counters]
        )
    scores["overlap"] = overlap

    # 精确同名（忽略大小写）在范例中的各类占比
    proto_name_counts = {}
    for i in example_idx:
        cname = parent_names[i]
        if cname not in class_pos:
            continue
        key = child_names[i].lower()
        arr = proto_name_counts.get(key)
        if arr is None:
            arr = np.zeros(len(classes), dtype=np.float64)
            proto_name_counts[key] = arr
        arr[class_pos[cname]] += 1.0
    exact = []
    for name in child_names:
        arr = proto_name_counts.get(name.lower())
        if arr is None:
            exact.append([0.0] * len(classes))
        else:
            total = float(arr.sum())
            if total == 0.0:
                exact.append([0.0] * len(classes))
            else:
                exact.append((arr / total).tolist())
    scores["exact"] = exact

    # 先确认四模型各 45 份齐全
    index = groups["index"]
    if len(index) != 45:
        raise RuntimeError(f"index 条目数异常: {len(index)}")
    for model in MODELS:
        model_dir = EXEC_DIR / model
        for gname in index.keys():
            json_path = model_dir / f"{gname}.json"
            npz_path = model_dir / f"{gname}.npz"
            if not json_path.is_file() or not npz_path.is_file():
                raise RuntimeError(
                    f"缺少模型输入文件: {model}/{gname}"
                )

    nll_out = {}

    for model in MODELS:
        model_dir = EXEC_DIR / model
        item_vecs = {ver: {} for ver in VERSIONS}
        nll_arr = {
            ver: np.zeros(n_rows, dtype=np.float64) for ver in VERSIONS
        }
        assigned = {
            ver: np.zeros(n_rows, dtype=np.int64) for ver in VERSIONS
        }
        hidden_dim = None
        model_layers = None

        for gname, (month, ver) in index.items():
            if ver not in VERSIONS:
                raise RuntimeError(f"未知版本: {gname} {ver}")
            month_idxs = month_row_indices.get(month)
            if month_idxs is None:
                raise RuntimeError(f"未知月份: {gname} {month}")

            json_path = model_dir / f"{gname}.json"
            npz_path = model_dir / f"{gname}.npz"
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            obs = meta["obs"]
            lp = np.asarray(meta["lp"], dtype=np.float64)
            if len(obs) != len(lp):
                raise RuntimeError(
                    f"obs/lp 长度不一致: {model}/{gname}"
                )
            refs = {int(r[0]): r for r in meta["refs"]}
            layers = [int(x) for x in meta["layers"]]
            if model_layers is None:
                model_layers = layers
            elif layers != model_layers:
                raise RuntimeError(
                    f"layers 不一致: {model}/{gname}"
                )

            selections = []
            for gi in month_idxs:
                cid = int(rows[gi][1])
                ref = refs.get(cid)
                if ref is None:
                    raise RuntimeError(
                        f"缺少子项 ref: {model}/{gname} id={cid}"
                    )
                left = int(ref[3])
                right = int(ref[4])
                sel = [
                    k
                    for k, obs_row in enumerate(obs)
                    if left <= int(obs_row) < right
                ]
                if not sel:
                    raise RuntimeError(
                        f"子项 token 范围为空: {model}/{gname} id={cid}"
                    )
                selections.append((gi, sel))
                nll_arr[ver][gi] = -float(lp[sel].mean())
                assigned[ver][gi] += 1

            with np.load(npz_path) as npz:
                for layer in layers:
                    layer_key = str(layer)
                    if layer_key not in npz.files:
                        raise RuntimeError(
                            f"npz 缺少 layer {layer_key}: {model}/{gname}"
                        )
                    arr = npz[layer_key]
                    if arr.ndim != 2 or arr.shape[0] != len(obs):
                        raise RuntimeError(
                            f"npz 形状异常: {model}/{gname} layer={layer} "
                            f"shape={arr.shape} obs={len(obs)}"
                        )
                    if hidden_dim is None:
                        hidden_dim = int(arr.shape[1])
                    elif arr.shape[1] != hidden_dim:
                        raise RuntimeError(
                            f"hidden 维度不一致: {model}/{gname}"
                        )
                    if layer not in item_vecs[ver]:
                        item_vecs[ver][layer] = np.zeros(
                            (n_rows, hidden_dim), dtype=np.float64
                        )
                    store = item_vecs[ver][layer]
                    for gi, sel in selections:
                        store[gi] = arr[sel].mean(
                            axis=0, dtype=np.float64
                        )

        for ver in VERSIONS:
            if not np.all(assigned[ver] == 1):
                raise RuntimeError(
                    f"版本 {model}.{ver} 存在未覆盖或重复子项"
                )

        for layer in model_layers:
            for ver in VERSIONS:
                if layer not in item_vecs[ver]:
                    raise RuntimeError(
                        f"缺少向量层: {model}.{ver}.{layer}"
                    )

            B = item_vecs["B"][layer]
            B_mean = B[example_idx].mean(axis=0, dtype=np.float64)
            U_B = center_and_unitize(B, B_mean)

            for ver in VERSIONS:
                X = item_vecs[ver][layer]
                U = U_B if ver == "B" else center_and_unitize(X, B_mean)
                mean_s, max_s = score_against_prototypes(
                    U, U_B, proto_by_class
                )
                scores[f"{model}.{ver}.{layer}.mean"] = mean_s
                scores[f"{model}.{ver}.{layer}.max"] = max_s

        for ver in VERSIONS:
            nll_out[f"{model}.{ver}"] = nll_arr[ver].tolist()

    for key, values in scores.items():
        if len(values) != n_rows:
            raise RuntimeError(f"scores 长度异常: {key}")
        for row in values:
            if len(row) != len(classes):
                raise RuntimeError(f"scores 维度异常: {key}")
        if not np.isfinite(
            np.asarray(values, dtype=np.float64)
        ).all():
            raise RuntimeError(f"scores 存在非有限值: {key}")
    for key, values in nll_out.items():
        if len(values) != n_rows:
            raise RuntimeError(f"nll 长度异常: {key}")
        if not np.isfinite(
            np.asarray(values, dtype=np.float64)
        ).all():
            raise RuntimeError(f"nll 存在非有限值: {key}")

    result = {
        "rows": rows,
        "labels": classes,
        "scores": scores,
        "nll": nll_out,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))

    print(
        f"rows={n_rows} scores_keys={len(scores)} nll_keys={len(nll_out)}"
    )


if __name__ == "__main__":
    main()
