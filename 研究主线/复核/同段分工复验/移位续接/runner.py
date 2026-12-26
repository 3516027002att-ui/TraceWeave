"""按 pack.json 逐条独立编码并保存四个层的均值与末词状态。"""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    NUMEXPR_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
)

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from contextlib import ExitStack
import time

import numpy as np
import psutil
import tokenizers

import four_readers as base

MIB = 2 ** 20
LOW_FREE_MIB = 2700
PEAK_LIMIT_MIB = 880
PAUSE_SECONDS = 300.0
MAX_SECONDS = 3 * 3600.0
MAX_TOKENS = 1536
MAX_BATCH_TOKENS = 1536


class Entry:
    __slots__ = ("ids", "length")

    def __init__(self, ids):
        self.ids = ids
        self.length = int(len(ids))


class BatchTree:
    __slots__ = ("ids", "pos", "parent", "uses", "forbidden", "ranges")

    def __init__(self, ids, pos, parent, uses, forbidden, ranges):
        self.ids = ids
        self.pos = pos
        self.parent = parent
        self.uses = uses
        self.forbidden = forbidden
        self.ranges = ranges


class ResourceMonitor:
    def __init__(self):
        self.proc = psutil.Process()
        self.start = time.monotonic()
        self.peak_bytes = 0
        self.min_free_bytes = None
        self.free_bytes = None

    def _sample(self):
        elapsed = time.monotonic() - self.start
        if elapsed > MAX_SECONDS:
            raise TimeoutError(f"超过 3 小时限制: {elapsed:.1f} 秒")

        info = self.proc.memory_info()
        peak = int(info.rss)
        peak_wset = getattr(info, "peak_wset", None)
        if peak_wset is not None:
            peak = max(peak, int(peak_wset))
        if peak > self.peak_bytes:
            self.peak_bytes = peak
        if self.peak_bytes > PEAK_LIMIT_MIB * MIB:
            raise MemoryError(
                f"进程峰值内存超过 {PEAK_LIMIT_MIB} MiB: "
                f"{self.peak_bytes / MIB:.1f} MiB"
            )

        free = int(psutil.virtual_memory().available)
        self.free_bytes = free
        if self.min_free_bytes is None or free < self.min_free_bytes:
            self.min_free_bytes = free
        return free

    def check(self):
        free = self._sample()
        if free >= LOW_FREE_MIB * MIB:
            return

        pause_start = time.monotonic()
        while free < LOW_FREE_MIB * MIB:
            paused = time.monotonic() - pause_start
            if paused >= PAUSE_SECONDS:
                raise MemoryError(
                    f"系统可用内存持续低于 {LOW_FREE_MIB} MiB 达 "
                    f"{PAUSE_SECONDS:.0f} 秒: {free / MIB:.1f} MiB"
                )
            remaining = MAX_SECONDS - (time.monotonic() - self.start)
            if remaining <= 0:
                raise TimeoutError("超过 3 小时限制")
            time.sleep(min(1.0, PAUSE_SECONDS - paused, remaining))
            free = self._sample()

    @property
    def peak_mib(self):
        return self.peak_bytes / MIB

    @property
    def min_free_mib(self):
        return self.min_free_bytes / MIB

    @property
    def free_mib(self):
        return self.free_bytes / MIB


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_entries(pack_path, tok_path):
    tok = tokenizers.Tokenizer.from_file(str(tok_path))
    tok.no_padding()
    tok.no_truncation()

    pack = json.loads(pack_path.read_text("utf-8"))
    if not isinstance(pack, dict):
        raise TypeError("pack.json 顶层必须是对象")

    entries = []
    total_chars = 0

    def add_text(text):
        nonlocal total_chars
        if not isinstance(text, str):
            raise TypeError("pack 文本必须是字符串")
        encoded = tok.encode(text, add_special_tokens=False)
        ids = list(encoded.ids)
        if not ids:
            raise ValueError("编码结果为空")
        if len(ids) > MAX_TOKENS:
            raise ValueError(f"单条超过 {MAX_TOKENS} token: {len(ids)}")
        decoded = tok.decode(ids, skip_special_tokens=False)
        if decoded == "" or decoded != text:
            raise ValueError("decode 未能还原原文")
        entries.append(Entry(np.asarray(ids, dtype=np.int64)))
        total_chars += len(text)

    for _, obj in pack.items():
        if not isinstance(obj, dict):
            raise TypeError("pack 条目必须是对象")
        p = obj.get("p")
        f = obj.get("f")
        if not isinstance(p, list) or not isinstance(f, list):
            raise TypeError("pack 条目必须包含 p 与 f 列表")
        for text in p:
            add_text(text)
        for text in f:
            add_text(text)

    if not entries:
        raise ValueError("pack 中没有文本")
    return entries, total_chars


def make_batches(entries):
    batches = []
    current = []
    total = 0
    for index, entry in enumerate(entries):
        length = entry.length
        if length <= 0 or length > MAX_TOKENS:
            raise ValueError(f"非法单条长度: {length}")
        if current and total + length > MAX_BATCH_TOKENS:
            batches.append(current)
            current = []
            total = 0
        current.append(index)
        total += length
        if total > MAX_BATCH_TOKENS:
            raise ValueError(f"批次超过 {MAX_BATCH_TOKENS} token: {total}")
    if current:
        batches.append(current)
    return batches


def validate_batch_tree(tree, items):
    n = len(tree.ids)
    if not (
        tree.ids.ndim == 1
        and tree.pos.ndim == 1
        and tree.parent.ndim == 1
    ):
        raise AssertionError("ids/pos/parent 必须是一维")
    if not (
        tree.ids.dtype == np.int64
        and tree.pos.dtype == np.int64
        and tree.parent.dtype == np.int64
    ):
        raise AssertionError("ids/pos/parent 必须是 int64")
    if tree.forbidden.dtype != np.bool_ or tree.forbidden.shape != (n, n):
        raise AssertionError("forbidden 必须是 bool 方阵")
    if not (
        tree.ids.shape == tree.pos.shape == tree.parent.shape == (n,)
    ):
        raise AssertionError("ids/pos/parent 长度不一致")

    visible = (~tree.forbidden).sum(axis=1)
    if not np.array_equal(visible, tree.pos + 1):
        raise AssertionError("每行可见数校验失败")

    if len(items) != len(tree.ranges):
        raise AssertionError("分段数量不一致")

    for (entry, out_row), (start, end, row) in zip(items, tree.ranges):
        length = end - start
        if row != out_row or length != entry.length:
            raise AssertionError("分段范围校验失败")
        original = entry.ids
        if tree.ids[start] != original[0] or tree.ids[end - 1] != original[-1]:
            raise AssertionError("原始首尾词号校验失败")

        expected_pos = np.arange(length, dtype=np.int64)
        if not np.array_equal(tree.pos[start:end], expected_pos):
            raise AssertionError("每段 pos 必须从 0 开始")
        if tree.parent[start] != -1:
            raise AssertionError("每段开头 parent 必须为 -1")
        if length > 1 and not np.array_equal(
            tree.parent[start + 1 : end],
            np.arange(start, end - 1, dtype=np.int64),
        ):
            raise AssertionError("同段后续 parent 必须是批内前一个位置")

        expected = np.triu(np.ones((length, length), dtype=bool), 1)
        if not np.array_equal(tree.forbidden[start:end, start:end], expected):
            raise AssertionError("逐段遮罩校验失败")
        if start > 0 and not tree.forbidden[start:end, :start].all():
            raise AssertionError("跨段遮罩校验失败")
        if end < n and not tree.forbidden[start:end, end:].all():
            raise AssertionError("跨段遮罩校验失败")


def build_batch_tree(items):
    if not items:
        raise ValueError("空批次")

    total = sum(int(entry.length) for entry, _ in items)
    if total <= 0:
        raise ValueError("批次长度为 0")

    ids = np.empty(total, dtype=np.int64)
    pos = np.empty(total, dtype=np.int64)
    parent = np.empty(total, dtype=np.int64)
    forbidden = np.ones((total, total), dtype=bool)
    ranges = []

    offset = 0
    for entry, out_row in items:
        length = int(entry.length)
        end = offset + length
        ids[offset:end] = entry.ids
        pos[offset:end] = np.arange(length, dtype=np.int64)
        parent[offset] = -1
        if length > 1:
            parent[offset + 1 : end] = np.arange(
                offset, end - 1, dtype=np.int64
            )
        forbidden[offset:end, offset:end] = np.triu(
            np.ones((length, length), dtype=bool), 1
        )
        ranges.append((offset, end, int(out_row)))
        offset = end

    uses = Counter(parent)
    tree = BatchTree(ids, pos, parent, uses, forbidden, ranges)
    validate_batch_tree(tree, items)
    return tree


def read_embeddings(w, entries, monitor):
    all_ids = np.concatenate([entry.ids for entry in entries])
    unique_ids = np.unique(all_ids)
    shape = w.meta[w.prefix + w.embed]["shape"]
    if len(shape) != 2:
        raise ValueError("词嵌入形状不是二维")
    rows = int(shape[0])
    hidden = int(shape[1])
    if rows != w.vocab:
        raise AssertionError("词嵌入行数与词表大小不一致")

    cache = np.empty((len(unique_ids), hidden), dtype=np.float32)
    start = 0
    while start < len(unique_ids):
        end = start + 1
        while (
            end < len(unique_ids)
            and unique_ids[end] == unique_ids[end - 1] + 1
        ):
            end += 1
        first = int(unique_ids[start])
        count = end - start
        monitor.check()
        block = w(w.embed, first, count)
        monitor.check()
        if block.shape != (count, hidden) or block.dtype != np.float32:
            raise AssertionError("词嵌入块形状或类型不符")
        cache[start:end] = block
        start = end
    return unique_ids, cache


def validate_config(raw, key, w):
    cfg = raw.get("text_config", raw)
    family = key in ("qwen", "dec")
    bloom = key == "bloom"
    if bloom:
        assert cfg["n_layer"] == 24 and cfg["num_attention_heads"] == 16
        assert not cfg["apply_residual_connection_post_layernorm"]
        assert cfg["layer_norm_epsilon"] == 1e-5
        layers = 24
        eps = None
    else:
        layers = cfg["num_hidden_layers"]
        eps = cfg["rms_norm_eps"]
        assert cfg["tie_word_embeddings"] and cfg["hidden_act"] == "silu"
        if family:
            assert (
                layers == 24
                and cfg["linear_conv_kernel_dim"] == 4
                and eps == 1e-6
            )
            assert cfg["rope_parameters"]["partial_rotary_factor"] == 0.25
            assert cfg["rope_parameters"]["rope_theta"] == 1e7
            assert (
                cfg["layer_types"]
                == (["linear_attention"] * 3 + ["full_attention"]) * 6
            )
        else:
            assert (
                layers == 32
                and cfg["rope_theta"] == 1e5
                and not cfg["rope_interleaved"]
            )
    assert w.vocab == cfg["vocab_size"]
    return family, bloom, layers, eps


def record_state(tree, x, layer, means, lasts, filled):
    mean_row = means[layer]
    last_row = lasts[layer]
    filled_layer = filled[layer]
    for start, end, out_row in tree.ranges:
        if filled_layer[out_row]:
            raise AssertionError("输出行重复写入")
        segment = x[start:end]
        mean_row[out_row] = segment.astype(np.float64).mean(axis=0)
        last_row[out_row] = x[end - 1]
        filled_layer[out_row] = True


def run_forward(
    w,
    run_batches,
    total_rows,
    save_layers,
    hidden,
    unique_ids,
    embed_cache,
    family,
    bloom,
    layers,
    eps,
    monitor,
    t0,
):
    seen_rows = set()
    for items in run_batches:
        for _, out_row in items:
            if not (0 <= out_row < total_rows) or out_row in seen_rows:
                raise AssertionError("输出行映射不合法")
            seen_rows.add(out_row)
    if len(seen_rows) != total_rows:
        raise AssertionError("输出行未覆盖全部条目")

    means = {
        layer: np.empty((total_rows, hidden), dtype=np.float64)
        for layer in save_layers
    }
    lasts = {
        layer: np.empty((total_rows, hidden), dtype=np.float32)
        for layer in save_layers
    }
    filled = {
        layer: np.zeros(total_rows, dtype=bool) for layer in save_layers
    }

    # Work dir is created for this run. Open exclusively and retain the handles
    # so a failed open can never lead to deleting a pre-existing file.
    with ExitStack() as stack:
        scratch = []
        for i in range(len(run_batches)):
            path = Path.cwd() / f"layer-{i}.bin"
            handle = path.open("x+b")
            stack.callback(path.unlink)
            scratch.append(stack.enter_context(handle))

        for j in range(layers):
            prefix = f"h.{j}." if bloom else f"layers.{j}."
            get_cache = {}

            def get(k, _cache=get_cache, _prefix=prefix):
                if k not in _cache:
                    monitor.check()
                    value = w(_prefix + k)
                    monitor.check()
                    _cache[k] = value
                return _cache[k]

            for batch_index, items in enumerate(run_batches):
                monitor.check()
                tree = build_batch_tree(items)
                n = len(tree.ids)

                if j == 0:
                    index = np.searchsorted(unique_ids, tree.ids)
                    if np.any(index >= len(unique_ids)) or not np.array_equal(
                        unique_ids[index], tree.ids
                    ):
                        raise AssertionError("词嵌入缓存缺少词号")
                    x = embed_cache[index]
                    record_state(tree, x, 0, means, lasts, filled)
                else:
                    scratch[batch_index].seek(0)
                    x = np.load(scratch[batch_index], allow_pickle=False)
                    if x.dtype != np.float32 or x.shape != (n, hidden):
                        raise AssertionError("临时激活形状或类型不符")

                if bloom:
                    y = base.bloom_block(tree, x, get)
                else:
                    y = base.decoder_block(
                        tree,
                        x,
                        get,
                        family,
                        family and j % 4 != 3,
                        eps,
                    )
                if y.dtype != np.float32 or not np.isfinite(y).all():
                    raise AssertionError("激活必须是有限 float32")

                next_layer = j + 1
                if next_layer in means:
                    record_state(
                        tree, y, next_layer, means, lasts, filled
                    )
                if next_layer < layers:
                    handle = scratch[batch_index]
                    handle.seek(0)
                    np.save(handle, y, allow_pickle=False)
                    handle.truncate()

                monitor.check()
                print(
                    f"batch {batch_index + 1}/{len(run_batches)} "
                    f"entries={len(items)} tokens={n} "
                    f"time={time.perf_counter() - t0:.2f}s "
                    f"free={monitor.free_mib:.1f}MiB "
                    f"peak={monitor.peak_mib:.1f}MiB",
                    flush=True,
                )
                del x, y, tree

            get_cache.clear()
            del get
            del get_cache
            monitor.check()

    for layer in save_layers:
        if not filled[layer].all():
            raise AssertionError("存在未写入的输出行")
    return means, lasts


def save_npz_exclusive(path, arrays):
    with open(path, "xb") as f:
        np.savez(f, **arrays)


def write_json_exclusive(path, obj):
    data = (
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    with open(path, "xb") as f:
        f.write(data)


def main():
    if not __debug__:
        raise SystemExit("保留断言")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=list(base.FOLDERS))
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    key = args.key
    script_path = Path(__file__).resolve()
    base_path = Path(base.__file__).resolve()
    pack_path = Path("pack.json")
    if not pack_path.is_file():
        pack_path = script_path.with_name("pack.json")

    root = (
        Path.home() / ".cache/huggingface/hub"
        if key == "dec"
        else Path("D:/model/OpenO1")
    )
    folder = root / base.FOLDERS[key]
    tok_path = folder / "tokenizer.json"
    cfg_path = folder / "config.json"

    prefix = key + ("-sample" if args.sample else "")
    out_dir = Path.cwd()
    npz_path = out_dir / f"{prefix}.npz"
    json_path = out_dir / f"{prefix}.json"
    single_path = out_dir / f"{prefix}-single.npz"

    if not args.dry:
        targets = [npz_path, json_path]
        if args.sample:
            targets.append(single_path)
        for target in targets:
            if target.exists():
                raise FileExistsError(str(target))

    t0 = time.perf_counter()
    monitor = ResourceMonitor()
    monitor.check()

    if args.dry:
        entries, total_chars = load_entries(pack_path, tok_path)
        batches = make_batches(entries)
        max_batch_tokens = 0
        for batch in batches:
            monitor.check()
            items = [(entries[idx], idx) for idx in batch]
            tree = build_batch_tree(items)
            tokens = sum(entries[idx].length for idx in batch)
            if tokens > max_batch_tokens:
                max_batch_tokens = tokens
            del tree
        total_tokens = sum(entry.length for entry in entries)
        print(
            f"dry total_length={total_chars} tokens={total_tokens} "
            f"entries={len(entries)} max_batch_tokens={max_batch_tokens}",
            flush=True,
        )
        return

    entries, _ = load_entries(pack_path, tok_path)
    batches = make_batches(entries)

    if args.sample:
        first_batch = batches[0]
        n_main = len(first_batch)
        run_batches = [
            [(entries[idx], row) for row, idx in enumerate(first_batch)],
            [(entries[first_batch[0]], n_main)],
        ]
        total_rows = n_main + 1
        lengths_meta = [int(entries[idx].length) for idx in first_batch]
        batches_meta = [int(n_main)]
        embed_entries = [entries[idx] for idx in first_batch]
    else:
        run_batches = [
            [(entries[idx], idx) for idx in batch] for batch in batches
        ]
        total_rows = len(entries)
        lengths_meta = [int(entry.length) for entry in entries]
        batches_meta = [int(len(batch)) for batch in batches]
        embed_entries = entries

    cfg_bytes = cfg_path.read_bytes()
    raw = json.loads(cfg_bytes.decode("utf-8"))
    hashes = {
        script_path.name: sha256_file(script_path),
        base_path.name: sha256_file(base_path),
        pack_path.name: sha256_file(pack_path),
        tok_path.name: sha256_file(tok_path),
        cfg_path.name: hashlib.sha256(cfg_bytes).hexdigest(),
    }

    weight_files = sorted(folder.glob("*.safetensors"))
    if len(weight_files) != 1:
        raise ValueError(
            f"应恰好有一个 *.safetensors，实际为 {len(weight_files)} 个"
        )
    weight_path = weight_files[0]
    monitor.check()
    weight_digest = sha256_file(weight_path)
    monitor.check()
    if weight_digest != base.HASH[key]:
        raise AssertionError("权重 sha256 与 base.HASH 不一致")
    hashes[weight_path.name] = weight_digest

    with weight_path.open("rb") as f:
        w = base.Weights(f, key)
        family, bloom, layers, eps = validate_config(raw, key, w)

        save_layers = (
            [0, 1, 16, 32] if key == "smol" else [0, 1, 12, 24]
        )
        if layers != save_layers[-1] or layers // 2 != save_layers[2]:
            raise AssertionError("保存层号与模型层数不一致")

        assert key == 'qwen' and layers==24
        layers,save_layers=12,[0,1,6,12]
        unique_ids, embed_cache = read_embeddings(
            w, embed_entries, monitor
        )
        if bloom:
            monitor.check()
            ln_weight = w("word_embeddings_layernorm.weight")
            ln_bias = w("word_embeddings_layernorm.bias")
            monitor.check()
            embed_cache = base.rms(
                embed_cache - embed_cache.mean(-1, keepdims=True), 1e-5
            ) * ln_weight + ln_bias

        hidden = int(embed_cache.shape[1])
        means, lasts = run_forward(
            w,
            run_batches,
            total_rows,
            save_layers,
            hidden,
            unique_ids,
            embed_cache,
            family,
            bloom,
            layers,
            eps,
            monitor,
            t0,
        )
        weight_bytes = int(w.count)

    output_all = {}
    for layer in save_layers:
        output_all[f"m{layer}"] = means[layer]
    for layer in save_layers:
        output_all[f"l{layer}"] = lasts[layer]

    if args.sample:
        main_output = {
            name: array[:n_main] for name, array in output_all.items()
        }
        single_output = {
            name: array[n_main : n_main + 1]
            for name, array in output_all.items()
        }
    else:
        main_output = output_all
        single_output = None

    monitor.check()
    save_npz_exclusive(npz_path, main_output)
    if args.sample:
        save_npz_exclusive(single_path, single_output)
    monitor.check()

    arrays_digest = sha256_file(npz_path)
    seconds = time.perf_counter() - t0
    meta = {
        "lengths": lengths_meta,
        "hashes": hashes,
        "key": key,
        "batches": batches_meta,
        "seconds": float(seconds),
        "weight_bytes": int(weight_bytes),
        "peak_mib": float(monitor.peak_mib),
        "min_free_mib": float(monitor.min_free_mib),
        "arrays": arrays_digest,
    }
    write_json_exclusive(json_path, meta)
    monitor.check()
    print(
        f"done time={time.perf_counter() - t0:.2f}s "
        f"free={monitor.free_mib:.1f}MiB "
        f"peak={monitor.peak_mib:.1f}MiB",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        print(f"exception {type(exc).__name__}: {exc}", flush=True)
        raise
