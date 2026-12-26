"""复用 pool.main 的单次前向输出，同时流式导出 qwen 第 0、12 层的原生词片向量。"""

import hashlib
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import pool
import runner as r

KEY = "qwen"
DIM = 1024
VALUE_BYTES = 4
TOKEN_BYTES = DIM * VALUE_BYTES
TAP_LAYERS = (0, 12)
TAP_FILES = {0: "qwen-h0.bin", 12: "qwen-h12.bin"}
WRITE_CHUNK = 4 * 1024 * 1024
F32LE = np.dtype("<f4")


def _little_f32(segment, seg_index):
    if segment.ndim != 2 or segment.shape[1] != DIM:
        raise AssertionError(
            f"第 {seg_index} 段激活维数不符: {segment.shape}"
        )
    if segment.dtype != F32LE:
        converted = segment.astype(F32LE, copy=True)
        restored = converted.astype(segment.dtype)
        if not np.array_equal(restored, segment):
            raise AssertionError(
                f"第 {seg_index} 段原生类型 {segment.dtype} "
                "转 float32 存在精度损失"
            )
        arr = converted
    else:
        arr = segment
    arr = np.ascontiguousarray(arr, dtype=F32LE)
    if arr.shape != segment.shape or not arr.flags.c_contiguous:
        raise AssertionError("无法得到 C 顺序小端 float32")
    return arr


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    if len(sys.argv) != 2 or sys.argv[1] != KEY:
        raise SystemExit("用法: python -B -X utf8 emit.py qwen")

    pack_path = Path("pack.json")
    plan, starts, lengths = pool.index(KEY, pack_path)
    if len(lengths) != len(plan) or len(starts) != len(plan) + 1:
        raise AssertionError("pool.index 返回结构不一致")
    lengths = [int(v) for v in lengths]
    if any(v <= 0 for v in lengths):
        raise AssertionError("存在非正词片数")
    if starts[0] != 0 or starts[-1] != sum(len(p) for p in plan):
        raise AssertionError("pool.index 累计行下标不一致")

    offsets = [0]
    for i, length in enumerate(lengths):
        for group in plan[i]:
            for token_index in group:
                if not 0 <= int(token_index) < length:
                    raise AssertionError(f"第 {i} 段词片下标越界")
        offsets.append(offsets[-1] + length)

    total_tokens = offsets[-1]
    expected_bytes = total_tokens * TOKEN_BYTES
    for name in (*TAP_FILES.values(), "tap.json"):
        if Path(name).exists():
            raise FileExistsError(name)

    seen = {layer: np.zeros(len(lengths), dtype=bool) for layer in TAP_LAYERS}
    hashers = {layer: hashlib.sha256() for layer in TAP_LAYERS}
    next_byte = {layer: 0 for layer in TAP_LAYERS}
    handles = {}
    original_record = r.record_state

    def tap_record(tree, x, layer, means, lasts, filled):
        original_record(tree, x, layer, means, lasts, filled)
        if layer not in TAP_LAYERS:
            return
        layer_seen = seen[layer]
        layer_hasher = hashers[layer]
        handle = handles[layer]
        for start, end, seg_index in tree.ranges:
            seg_index = int(seg_index)
            if not 0 <= seg_index < len(lengths):
                raise AssertionError("分段行号越界")
            if layer_seen[seg_index]:
                raise AssertionError(
                    f"第 {seg_index} 段第 {layer} 层重复写入"
                )
            seg_len = int(end - start)
            if seg_len != lengths[seg_index]:
                raise AssertionError(
                    f"第 {seg_index} 段词片数不符: "
                    f"{seg_len} != {lengths[seg_index]}"
                )
            if x.ndim != 2 or x.shape[1] != DIM:
                raise AssertionError(
                    f"第 {seg_index} 段激活维数不符: {x.shape}"
                )
            segment = x[start:end]
            if segment.shape != (seg_len, DIM):
                raise AssertionError(
                    f"第 {seg_index} 段形状不符: {segment.shape}"
                )
            arr = _little_f32(segment, seg_index)

            byte_offset = offsets[seg_index] * TOKEN_BYTES
            if byte_offset != next_byte[layer]:
                raise AssertionError(
                    f"第 {seg_index} 段第 {layer} 层写入位置不连续: "
                    f"{byte_offset} != {next_byte[layer]}"
                )
            handle.seek(byte_offset)
            if handle.tell() != byte_offset:
                raise AssertionError(
                    f"第 {seg_index} 段第 {layer} 层 seek 位置不符"
                )

            raw = arr.view(np.uint8).reshape(-1)
            view = memoryview(raw)
            written = 0
            while written < len(view):
                part = view[written : written + WRITE_CHUNK]
                count = handle.write(part)
                if count != len(part):
                    raise AssertionError("写入字节数不符")
                layer_hasher.update(part)
                written += count

            expected_end = byte_offset + seg_len * TOKEN_BYTES
            if handle.tell() != expected_end:
                raise AssertionError(
                    f"第 {seg_index} 段第 {layer} 层写入后位置不符"
                )
            next_byte[layer] = expected_end
            layer_seen[seg_index] = True

    with ExitStack() as stack:
        for layer in TAP_LAYERS:
            handles[layer] = stack.enter_context(
                Path(TAP_FILES[layer]).open("xb")
            )
        r.record_state = tap_record
        pool.main()
        for handle in handles.values():
            handle.flush()

    digests = {}
    for layer in TAP_LAYERS:
        if not seen[layer].all():
            raise AssertionError(f"第 {layer} 层未覆盖全部输入段")
        if next_byte[layer] != expected_bytes:
            raise AssertionError(f"第 {layer} 层写入字节数不符")
        path = Path(TAP_FILES[layer])
        if path.stat().st_size != expected_bytes:
            raise AssertionError(f"{path.name} 文件大小不符")
        digest = r.sha256_file(path)
        if digest != hashers[layer].hexdigest():
            raise AssertionError(f"{path.name} 流式 hash 与磁盘不符")
        digests[path.name] = digest

    digests[Path(__file__).name] = r.sha256_file(Path(__file__))

    info = r.psutil.Process().memory_info()
    peak_bytes = max(
        int(info.rss), int(getattr(info, "peak_wset", 0))
    )
    tap = {
        "offsets": offsets,
        "dim": DIM,
        "dtype": "float32",
        "sha256": digests,
        "peak_mib": peak_bytes / (2 ** 20),
    }
    r.write_json_exclusive(Path("tap.json"), tap)
    print(
        f"tapped tokens={total_tokens} segments={len(lengths)} "
        f"bytes={expected_bytes} peak={tap['peak_mib']:.1f}MiB",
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
