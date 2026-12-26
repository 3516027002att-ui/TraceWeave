"""离线读取 Qwen3.5-0.8B-Base 第 4 块注意力位置的 q/k 与读数。

用法: python -B -X utf8 read_keys.py request.json <空输出目录>
只新建 q.npy、k.npy、result.json，不覆盖已有文件。
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"

import sys

if not __debug__:
    raise SystemExit("必须启用 __debug__，不要使用 -O")

sys.dont_write_bytecode = True

from collections import Counter
from hashlib import sha256, file_digest
import json
import math
from pathlib import Path
import time
import types

import numpy as np
import psutil


QWEN_FOLDER = "Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
QWEN_WEIGHT_SHA256 = (
    "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
)
ORIGINAL_SHA256 = (
    "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"
)
MODEL_ROOT = Path("D:/model/OpenO1")
MAX_TOKENS = 1536
MAX_ROWS = 96
MIN_FREE_START_MIB = 800.0
MIN_FREE_LAYER_MIB = 400.0
PEAK_WORKING_SET_LIMIT = 650 * 2**20


def compute_scores(q, k, q_pos, k_pos, rows, divisor=16.0):
    """独立纯函数：按原程序分组计算请求读数。

    q: (查询位置数, 查询头数, 头宽)
    k: (键位置数, 键头数, 头宽)
    每个查询头 h 对应键头 h // (查询头数 // 键头数)；
    对八个查询头等权平均 (q_r - q_s) 与对应 k_i 的点积，再除以 divisor。
    输入不被修改，输出按 rows 与 keys 的原始顺序排列。
    """
    q_arr = np.asarray(q)
    k_arr = np.asarray(k)
    if q_arr.ndim != 3 or k_arr.ndim != 3:
        raise ValueError("q 和 k 必须是三维数组")
    if q_arr.shape[2] != k_arr.shape[2]:
        raise ValueError("q 和 k 头宽不一致")
    heads = int(q_arr.shape[1])
    k_heads = int(k_arr.shape[1])
    if heads <= 0 or k_heads <= 0 or heads % k_heads != 0:
        raise ValueError("查询头数必须为正且能整除键头数")
    if len(q_pos) != q_arr.shape[0] or len(k_pos) != k_arr.shape[0]:
        raise ValueError("位置列表与 q/k 行数不一致")
    q_pos = tuple(q_pos)
    k_pos = tuple(k_pos)
    if len(set(q_pos)) != len(q_pos) or len(set(k_pos)) != len(k_pos):
        raise ValueError("q_pos 或 k_pos 有重复位置")
    if not isinstance(divisor, (int, float)) or isinstance(divisor, bool):
        raise ValueError("divisor 必须是数")
    divisor = float(divisor)
    if not math.isfinite(divisor) or divisor == 0.0:
        raise ValueError("divisor 必须是非零有限数")

    q64 = np.asarray(q_arr, dtype=np.float64)
    k64 = np.asarray(k_arr, dtype=np.float64)
    if not np.isfinite(q64).all() or not np.isfinite(k64).all():
        raise ValueError("q 或 k 含非有限值")

    q_index = {int(pos): i for i, pos in enumerate(q_pos)}
    k_index = {int(pos): i for i, pos in enumerate(k_pos)}
    group = heads // k_heads
    out = []
    for row in rows:
        row_id = row["row"]
        s = row["s"]
        r = row["r"]
        if int(s) not in q_index or int(r) not in q_index:
            raise ValueError(f"行 {row_id} 的 s 或 r 不在 q_pos 中")
        diff = q64[q_index[int(r)]] - q64[q_index[int(s)]]
        for source, i in row["keys"]:
            if int(i) not in k_index:
                raise ValueError(f"行 {row_id} 的位置 i={i} 不在 k_pos 中")
            kval = k64[k_index[int(i)]]
            total = 0.0
            for h in range(heads):
                total += float(np.dot(diff[h], kval[h // group]))
            score = float((total / heads) / divisor)
            if not math.isfinite(score):
                raise ValueError("读数非有限")
            out.append(
                {
                    "row": row_id,
                    "source": source,
                    "s": s,
                    "r": r,
                    "i": i,
                    "score": score,
                }
            )
    return out


class MemoryGuard:
    def __init__(self):
        self.process = psutil.Process()
        self.min_available_mib = float("inf")
        self.peak_working_set_bytes = 0

    def _refresh_peak(self):
        info = self.process.memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is None:
            peak = getattr(info, "rss", None)
        if peak is None:
            raise RuntimeError("无法取得进程峰值工作集")
        peak = int(peak)
        if peak > self.peak_working_set_bytes:
            self.peak_working_set_bytes = peak
        return self.peak_working_set_bytes

    def check(self, min_available_mib, where):
        avail_bytes = psutil.virtual_memory().available
        avail_mib = float(avail_bytes / 2**20)
        if not math.isfinite(avail_mib):
            raise MemoryError(f"停止：无法取得可用内存（{where}）")
        if avail_mib < self.min_available_mib:
            self.min_available_mib = avail_mib
        peak = self._refresh_peak()
        if peak > PEAK_WORKING_SET_LIMIT:
            raise MemoryError(
                f"停止：进程峰值工作集 {peak} 字节超过 650 MiB（{where}）"
            )
        if avail_mib < min_available_mib:
            raise MemoryError(
                f"停止：系统可用内存 {avail_mib:.1f} MiB 低于 "
                f"{min_available_mib:.1f} MiB（{where}）"
            )
        return avail_mib, peak


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复字段 {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(value):
    raise ValueError(f"不允许 JSON 常量 {value}")


def _bad_request(message):
    raise SystemExit("请求非法: " + message)


def load_request(path):
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"无法读取请求文件 {path}: {exc}") from None
    digest = sha256(data).hexdigest()
    try:
        text = data.decode("utf-8")
        obj = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except Exception as exc:
        raise SystemExit(f"请求非法: JSON 解析失败: {exc}") from None
    if type(obj) is not dict or set(obj.keys()) != {"ids", "rows"}:
        _bad_request("顶层必须且只能含 ids 与 rows")

    ids = obj["ids"]
    if type(ids) is not list:
        _bad_request("ids 必须是数组")
    if not 1 <= len(ids) <= MAX_TOKENS:
        _bad_request(f"ids 长度必须在 1..{MAX_TOKENS}")
    for idx, token in enumerate(ids):
        if not _is_int(token) or token < 0:
            _bad_request(f"ids[{idx}] 必须是非负整数")
    length = len(ids)

    raw_rows = obj["rows"]
    if type(raw_rows) is not list:
        _bad_request("rows 必须是数组")
    if not 1 <= len(raw_rows) <= MAX_ROWS:
        _bad_request(f"rows 长度必须在 1..{MAX_ROWS}")
    rows = []
    seen_rows = set()
    for ri, raw_row in enumerate(raw_rows):
        if type(raw_row) is not dict or set(raw_row.keys()) != {
            "row",
            "s",
            "r",
            "keys",
        }:
            _bad_request(f"rows[{ri}] 必须且只能含 row、s、r、keys")
        row_id = raw_row["row"]
        s = raw_row["s"]
        r = raw_row["r"]
        if not _is_int(row_id):
            _bad_request(f"rows[{ri}].row 必须是整数")
        if row_id in seen_rows:
            _bad_request(f"行标识重复: {row_id}")
        seen_rows.add(row_id)
        if not _is_int(s) or not _is_int(r):
            _bad_request(f"行 {row_id} 的 s 与 r 必须是整数")
        raw_keys = raw_row["keys"]
        if type(raw_keys) is not list or not 1 <= len(raw_keys) <= 8:
            _bad_request(f"行 {row_id} 的 keys 必须是含 1..8 项的数组")
        keys = []
        seen_sources = set()
        for ki, raw_pair in enumerate(raw_keys):
            if type(raw_pair) is not list or len(raw_pair) != 2:
                _bad_request(f"行 {row_id} 第 {ki + 1} 个键必须是 [编号, 位置]")
            source, i = raw_pair
            if not _is_int(source):
                _bad_request(f"行 {row_id} 第 {ki + 1} 个键的早动作编号必须是整数")
            if not _is_int(i):
                _bad_request(f"行 {row_id} 第 {ki + 1} 个键的位置必须是整数")
            if source in seen_sources:
                _bad_request(f"行 {row_id} 的早动作编号重复: {source}")
            seen_sources.add(source)
            if not (0 <= i < s < r < length):
                _bad_request(
                    f"行 {row_id} 第 {ki + 1} 个键不满足 "
                    f"0 <= i({i}) < s({s}) < r({r}) < 全文长({length})"
                )
            keys.append((source, i))
        rows.append({"row": row_id, "s": s, "r": r, "keys": keys})

    return {
        "ids": list(ids),
        "rows": rows,
        "sha256": digest,
        "tokens": length,
    }


def load_original(path):
    try:
        source = path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"无法读取原实现 {path}: {exc}") from None
    digest = sha256(source).hexdigest()
    if digest != ORIGINAL_SHA256:
        raise SystemExit(
            f"four_readers.py SHA-256 不匹配: 期望 {ORIGINAL_SHA256}，实际 {digest}"
        )

    # 原实现只在 PrefixTree 中使用 tokenizers；本入口不用 PrefixTree。
    stub_tokenizers = None
    if "tokenizers" not in sys.modules:
        stub_tokenizers = types.ModuleType("tokenizers")
        stub_tokenizers.Tokenizer = None
        sys.modules["tokenizers"] = stub_tokenizers

    module = types.ModuleType("four_readers")
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules["four_readers"] = module
    try:
        exec(compile(source.decode("utf-8"), str(path), "exec"), module.__dict__)
    finally:
        if (
            stub_tokenizers is not None
            and sys.modules.get("tokenizers") is stub_tokenizers
        ):
            del sys.modules["tokenizers"]
    return module, digest


class LinearTree:
    """按请求 ids 建立单链、无分叉的前缀树。"""

    def __init__(self, ids):
        self.ids = np.asarray(ids, dtype=np.int64)
        n = int(self.ids.shape[0])
        self.pos = np.arange(n, dtype=np.int64)
        self.parent = np.arange(-1, n - 1, dtype=np.int64)
        self.uses = Counter(self.parent.tolist())
        self.forbidden = np.triu(np.ones((n, n), dtype=bool), k=1)


def main():
    t_start = time.perf_counter()
    if len(sys.argv) != 3:
        raise SystemExit(
            "用法: python -B -X utf8 read_keys.py request.json <空输出目录>"
        )
    request_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])

    guard = MemoryGuard()
    guard.check(MIN_FREE_START_MIB, "开始")

    if not out_dir.exists() or not out_dir.is_dir():
        raise SystemExit(f"输出目录不存在或不是目录: {out_dir}")
    if any(out_dir.iterdir()):
        raise SystemExit(f"输出目录不是空目录: {out_dir}")

    request = load_request(request_path)
    ids = request["ids"]
    rows = request["rows"]
    original_path = Path(__file__).with_name("four_readers.py")
    original, original_sha = load_original(original_path)
    if original.FOLDERS["qwen"] != QWEN_FOLDER:
        raise SystemExit("原实现中的 qwen 本地路径与预期不一致")
    if original.HASH["qwen"] != QWEN_WEIGHT_SHA256:
        raise SystemExit("原实现中的 qwen 权重摘要与预期不一致")

    folder = MODEL_ROOT / original.FOLDERS["qwen"]
    if not folder.is_dir():
        raise SystemExit(f"模型目录不存在: {folder}")
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"配置文件不存在: {cfg_path}")
    try:
        cfg_bytes = cfg_path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"无法读取配置文件 {cfg_path}: {exc}") from None
    cfg_sha = sha256(cfg_bytes).hexdigest()
    try:
        raw_cfg = json.loads(cfg_bytes.decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"配置非法: {exc}") from None
    cfg = raw_cfg.get("text_config", raw_cfg)
    if not isinstance(cfg, dict):
        raise SystemExit("配置非法: text_config 不是对象")
    if cfg.get("num_hidden_layers") != 24:
        raise SystemExit("配置非法: num_hidden_layers 不是 24")
    if not cfg.get("tie_word_embeddings") or cfg.get("hidden_act") != "silu":
        raise SystemExit("配置非法: 需 tie_word_embeddings 且 hidden_act=silu")
    if cfg.get("linear_conv_kernel_dim") != 4:
        raise SystemExit("配置非法: linear_conv_kernel_dim 不是 4")
    eps = cfg.get("rms_norm_eps")
    if eps != 1e-6:
        raise SystemExit("配置非法: rms_norm_eps 不是 1e-6")
    rope = cfg.get("rope_parameters")
    if not isinstance(rope, dict):
        raise SystemExit("配置非法: rope_parameters 不是对象")
    if rope.get("partial_rotary_factor") != 0.25:
        raise SystemExit("配置非法: partial_rotary_factor 不是 0.25")
    if rope.get("rope_theta") != 1e7:
        raise SystemExit("配置非法: rope_theta 不是 1e7")
    expected_layer_types = (
        ["linear_attention"] * 3 + ["full_attention"]
    ) * 6
    if cfg.get("layer_types") != expected_layer_types:
        raise SystemExit("配置非法: layer_types 不符合每四层三线性一完整注意力")

    tok_path = folder / "tokenizer.json"
    if not tok_path.is_file():
        raise SystemExit(f"tokenizer.json 不存在: {tok_path}")
    try:
        with tok_path.open("rb") as fh:
            tok_sha = file_digest(fh, "sha256").hexdigest()
    except OSError as exc:
        raise SystemExit(f"无法读取 {tok_path}: {exc}") from None

    weight_paths = sorted(folder.glob("*.safetensors"))
    if len(weight_paths) != 1 or not weight_paths[0].is_file():
        raise SystemExit("模型目录中的 *.safetensors 必须恰好有一个文件")
    weight_path = weight_paths[0]

    try:
        program_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError as exc:
        raise SystemExit(f"无法读取本程序以计算摘要: {exc}") from None

    guard.check(MIN_FREE_LAYER_MIB, "权重验证前")
    with weight_path.open("rb") as weight_file:
        weight_sha = file_digest(weight_file, "sha256").hexdigest()
        if weight_sha != original.HASH["qwen"]:
            raise SystemExit(
                f"权重 SHA-256 不匹配: 期望 {original.HASH['qwen']}，实际 {weight_sha}"
            )
        weight_file.seek(0)
        weights = original.Weights(weight_file, "qwen")
        if weights.vocab != cfg.get("vocab_size"):
            raise SystemExit(
                f"词表大小不一致: Weights={weights.vocab} config={cfg.get('vocab_size')}"
            )
        for pos, token in enumerate(ids):
            if token >= weights.vocab:
                _bad_request(
                    f"ids[{pos}]={token} 超出词表范围 0..{weights.vocab - 1}"
                )

        tree = LinearTree(ids)
        unique_ids, inverse = np.unique(tree.ids, return_inverse=True)
        embed_rows = [
            weights(weights.embed, int(token), 1) for token in unique_ids
        ]
        embed = np.vstack(embed_rows)
        x = embed[inverse]
        del embed_rows, embed, unique_ids
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise SystemExit("嵌入结果非 float32 或含非有限值")
        guard.check(MIN_FREE_LAYER_MIB, "嵌入后")

        layer_seconds = []
        captured_q = None
        captured_k = None
        for layer in range(4):
            guard.check(MIN_FREE_LAYER_MIB, f"第 {layer + 1} 层前")
            prefix = f"layers.{layer}."

            def get(key, current_prefix=prefix):
                return weights(current_prefix + key)

            layer_start = time.perf_counter()
            if layer < 3:
                original_gated = original.gated

                def gated_checked(
                    tree_arg,
                    x_arg,
                    get_arg,
                    _original=original_gated,
                    _layer=layer,
                ):
                    guard.check(
                        MIN_FREE_LAYER_MIB, f"第 {_layer + 1} 层线性块前"
                    )
                    result = _original(tree_arg, x_arg, get_arg)
                    guard.check(
                        MIN_FREE_LAYER_MIB, f"第 {_layer + 1} 层线性块后"
                    )
                    return result

                original.gated = gated_checked
                try:
                    x = original.decoder_block(tree, x, get, True, True, eps)
                finally:
                    original.gated = original_gated
            else:
                original_attention = original.attention
                captured = {}

                def attention_checked(
                    tree_arg,
                    q_arg,
                    k_arg,
                    v_arg,
                    bloom_arg=False,
                    _original=original_attention,
                    _captured=captured,
                ):
                    if _captured:
                        raise RuntimeError("第 4 块 attention 被调用超过一次")
                    guard.check(MIN_FREE_LAYER_MIB, "第 4 层注意力前")
                    _captured["q"] = q_arg
                    _captured["k"] = k_arg
                    result = _original(
                        tree_arg, q_arg, k_arg, v_arg, bloom_arg
                    )
                    guard.check(MIN_FREE_LAYER_MIB, "第 4 层注意力后")
                    return result

                original.attention = attention_checked
                try:
                    x = original.decoder_block(tree, x, get, True, False, eps)
                finally:
                    original.attention = original_attention
                if set(captured.keys()) != {"q", "k"}:
                    raise RuntimeError("第 4 块 attention 未捕获 q/k")
                captured_q = captured.pop("q")
                captured_k = captured.pop("k")
                if captured:
                    raise RuntimeError("第 4 块 attention 捕获残留")

            layer_time = time.perf_counter() - layer_start
            if not math.isfinite(layer_time):
                raise RuntimeError("层耗时非有限")
            layer_seconds.append(float(layer_time))
            guard.check(MIN_FREE_LAYER_MIB, f"第 {layer + 1} 层后")
            if x.dtype != np.float32 or not np.isfinite(x).all():
                raise SystemExit(f"第 {layer + 1} 层结果非有限或非 float32")

        if (
            captured_q is None
            or captured_k is None
            or captured_q.ndim != 3
            or captured_k.ndim != 3
        ):
            raise RuntimeError("未取得第 4 块注意力 q/k")
        length = len(ids)
        if (
            captured_q.shape[0] != length
            or captured_k.shape[0] != length
            or captured_q.shape[1] != 8
            or captured_q.shape[2] != 256
            or captured_k.shape[2] != 256
        ):
            raise RuntimeError(
                f"第 4 块注意力形状异常: q={captured_q.shape}, k={captured_k.shape}"
            )
        k_heads = int(captured_k.shape[1])
        if k_heads <= 0 or 8 % k_heads != 0:
            raise RuntimeError(f"第 4 块键头数异常: {k_heads}")
        if captured_q.dtype != np.float32 or captured_k.dtype != np.float32:
            raise RuntimeError("第 4 块 q/k 不是 float32")
        if not np.isfinite(captured_q).all() or not np.isfinite(captured_k).all():
            raise RuntimeError("第 4 块 q/k 含非有限值")

        allowed_prefixes = tuple(
            weights.prefix + f"layers.{j}." for j in range(4)
        )
        embed_key = weights.prefix + weights.embed
        if embed_key not in weights.read:
            raise RuntimeError("未读取嵌入权重")
        for key in weights.read:
            if key == embed_key:
                continue
            if not key.startswith(allowed_prefixes):
                raise RuntimeError(f"读取了第 4 块之后的权重: {key}")
        weight_bytes_read = int(weights.count)

    q_positions = sorted(
        {row["s"] for row in rows} | {row["r"] for row in rows}
    )
    k_positions = sorted(
        {pos for row in rows for _, pos in row["keys"]}
    )
    q_out = np.ascontiguousarray(captured_q[q_positions], dtype=np.float32)
    k_out = np.ascontiguousarray(captured_k[k_positions], dtype=np.float32)
    if not np.isfinite(q_out).all() or not np.isfinite(k_out).all():
        raise RuntimeError("保存的 q/k 含非有限值")
    scores = compute_scores(q_out, k_out, q_positions, k_positions, rows)
    if len(scores) != sum(len(row["keys"]) for row in rows):
        raise RuntimeError("读数条数不一致")
    del captured_q, captured_k, x, tree

    guard.check(MIN_FREE_LAYER_MIB, "写出前")
    total_seconds = float(time.perf_counter() - t_start)
    min_available_mib = float(guard.min_available_mib)
    peak_bytes = int(guard._refresh_peak())
    if (
        not math.isfinite(total_seconds)
        or not math.isfinite(min_available_mib)
        or not all(math.isfinite(t) for t in layer_seconds)
    ):
        raise RuntimeError("元数据含非有限值")

    meta = {
        "model": "qwen",
        "revision": original.FOLDERS["qwen"],
        "request_sha256": request["sha256"],
        "program_sha256": program_sha,
        "original_sha256": original_sha,
        "weight_file_sha256": weight_sha,
        "config_file_sha256": cfg_sha,
        "tokenizer_file_sha256": tok_sha,
        "weight_bytes_read": weight_bytes_read,
        "request_token_count": int(len(ids)),
        "layer_seconds": layer_seconds,
        "total_seconds": total_seconds,
        "peak_working_set_bytes": peak_bytes,
        "min_available_mib": min_available_mib,
        "query_heads": int(q_out.shape[1]),
        "key_heads": int(k_out.shape[1]),
        "head_dim": int(q_out.shape[2]),
        "attention_group": int(q_out.shape[1] // k_out.shape[1]),
        "score_divisor": 16.0,
    }
    result = {
        "q_pos": [int(p) for p in q_positions],
        "k_pos": [int(p) for p in k_positions],
        "scores": scores,
        "meta": meta,
    }

    q_path = out_dir / "q.npy"
    k_path = out_dir / "k.npy"
    result_path = out_dir / "result.json"
    for target in (q_path, k_path, result_path):
        if target.exists():
            raise FileExistsError(target)
    with q_path.open("xb") as fh:
        np.save(fh, q_out, allow_pickle=False)
    with k_path.open("xb") as fh:
        np.save(fh, k_out, allow_pickle=False)
    payload = (
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    with result_path.open("xb") as fh:
        fh.write(payload)


if __name__ == "__main__":
    main()
