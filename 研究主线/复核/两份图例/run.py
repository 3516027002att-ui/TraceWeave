"""四个本地检查点的批量前缀树实验程序。"""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import psutil
import tokenizers

import four_readers as base


CORE_HASH = "7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3"
MAX_NODES = 2000
AB_LIST = ("00", "01", "10", "11")
CD_LIST = ("00", "01", "10", "11")


def sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_core():
    digest = sha256_file(Path(base.__file__))
    if digest != CORE_HASH:
        raise SystemExit(
            f"four_readers.py 摘要不符：{digest}，期望 {CORE_HASH}"
        )
    return digest


def model_folder(key):
    root = (
        Path.home() / ".cache/huggingface/hub"
        if key == "dec"
        else Path("D:/model/OpenO1")
    )
    return root / base.FOLDERS[key]


def config_layers(key, raw):
    cfg = raw.get("text_config", raw)
    if key == "bloom":
        return 24
    return int(cfg["num_hidden_layers"])


def available_mib():
    return float(psutil.virtual_memory().available) / 2**20


def load_inputs():
    path = Path(__file__).with_name("inputs.json")
    raw_bytes = path.read_bytes()
    digest = sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, list) or len(data) != 16:
        raise ValueError("inputs.json 必须是16行 JSON 数组")
    expected_ids = ["".join(bits) for bits in product("01", repeat=4)]
    if [row.get("id") for row in data] != expected_ids:
        raise ValueError("inputs.json 行 id 或顺序不是 0000 至 1111")
    expected_item_ids = {"p00", "p01", "p10", "p11"}
    for f in "01":
        for e in "012":
            expected_item_ids.update((f + e + "s", f + e + "0", f + e + "1"))
    for row in data:
        if set(row) != {"id", "t", "tails", "items"}:
            raise ValueError(f"行字段异常: {row.get('id')}")
        t = row["t"]
        if not isinstance(t, str) or not t:
            raise ValueError(f"t 异常: {row['id']}")
        tails = row["tails"]
        if not isinstance(tails, list) or len(tails) != 6:
            raise ValueError(f"tails 数量异常: {row['id']}")
        for tail in tails:
            if (
                not isinstance(tail, str)
                or not tail.startswith(t)
                or len(tail) <= len(t)
                or not tail.endswith(".")
            ):
                raise ValueError(f"tail 异常: {row['id']}")
        items = row["items"]
        if not isinstance(items, list) or len(items) != 22:
            raise ValueError(f"items 数量异常: {row['id']}")
        item_ids = []
        for item in items:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"item 结构异常: {row['id']}")
            item_id, prompt, choices = item
            if (
                not isinstance(item_id, str)
                or not isinstance(prompt, str)
                or not isinstance(choices, list)
            ):
                raise ValueError(f"item 类型异常: {row['id']}")
            if len(choices) not in (2, 3) or not all(
                isinstance(choice, str) and choice for choice in choices
            ):
                raise ValueError(f"choices 异常: {row['id']} {item_id}")
            if not prompt.startswith(t):
                raise ValueError(f"prompt 未以 t 开头: {row['id']} {item_id}")
            item_ids.append(item_id)
        if len(set(item_ids)) != 22 or set(item_ids) != expected_item_ids:
            raise ValueError(f"item 题号异常: {row['id']}")
    return data, digest


def batch_rows(data, ab):
    rows = [row for row in data if row["id"][:2] == ab]
    rows.sort(key=lambda row: row["id"][2:])
    ids = [row["id"] for row in rows]
    if ids != [ab + cd for cd in CD_LIST]:
        raise ValueError(f"批次 {ab} 四段不完整: {ids}")
    return rows


class PrefixTree:
    """通用多 token 候选前缀树，只允许节点读取自己及祖先。"""

    def __init__(self, tokenizer, rows):
        self.index = {}
        self.records = []
        self.targets = {}
        self.tail_nodes = []

        def enc(text):
            return tuple(tokenizer.encode(text, add_special_tokens=False).ids)

        dot = enc(".")
        if not dot:
            raise AssertionError("句号编码为空")
        self.period_id = dot[-1]

        def add_prefix(prefix):
            if prefix not in self.index:
                if len(self.index) >= MAX_NODES:
                    raise RuntimeError(
                        f"前缀树不同节点将超过 {MAX_NODES}，安全停止"
                    )
                self.index[prefix] = len(self.index)

        for row in rows:
            row_id = row["id"]
            tails = row["tails"]
            if len(tails) != 6:
                raise AssertionError(f"tails 数量不是6: {row_id}")
            for tail in tails:
                if not tail.endswith("."):
                    raise AssertionError(f"tail 未以句号结束: {row_id}")
                seq = enc(tail)
                if not seq or seq[-1] != self.period_id:
                    raise AssertionError(f"最后 token 不是共同句号: {row_id}")
                for i in range(1, len(seq) + 1):
                    add_prefix(seq[:i])
                self.tail_nodes.append(self.index[seq])
            for item_id, prompt_text, choices in row["items"]:
                if not choices:
                    raise AssertionError(f"choices 为空: {row_id} {item_id}")
                prompt = enc(prompt_text)
                if not prompt:
                    raise AssertionError(f"prompt 编码为空: {row_id} {item_id}")
                paths = []
                for word in choices:
                    full = enc(prompt_text + word)
                    if (
                        len(full) <= len(prompt)
                        or full[: len(prompt)] != prompt
                    ):
                        raise AssertionError(
                            "prompt 与 prompt+choice 的 token 前缀不一致: "
                            f"{row_id} {item_id} {word!r}"
                        )
                    for i in range(1, len(full)):
                        add_prefix(full[:i])
                    path = []
                    for i in range(len(prompt), len(full)):
                        node = self.index[full[:i]]
                        token = full[i]
                        path.append((node, token))
                        if node not in self.targets:
                            self.targets[node] = len(self.targets)
                    paths.append(path)
                self.records.append(
                    [row_id, item_id, len(prompt), paths]
                )

        n = len(self.index)
        if n > MAX_NODES:
            raise RuntimeError(
                f"前缀树不同节点 {n} 超过 {MAX_NODES}，安全停止"
            )
        if len(self.tail_nodes) != 24:
            raise AssertionError(
                f"末尾句号节点数不是24: {len(self.tail_nodes)}"
            )
        entries = list(self.index.items())
        if any(idx != i for i, (_, idx) in enumerate(entries)):
            raise AssertionError("节点编号不连续")
        self.ids = np.array(
            [prefix[-1] for prefix, _ in entries], dtype=np.int64
        )
        self.pos = np.array(
            [len(prefix) - 1 for prefix, _ in entries], dtype=np.int64
        )
        self.parent = np.array(
            [self.index.get(prefix[:-1], -1) for prefix, _ in entries],
            dtype=np.int64,
        )
        if not bool((self.parent < np.arange(n)).all()):
            raise AssertionError("节点未保证父先于子")
        self.uses = Counter(int(parent) for parent in self.parent)
        self.forbidden = np.ones((n, n), dtype=bool)
        for prefix, node in entries:
            allowed = [
                self.index[prefix[:j]] for j in range(1, len(prefix) + 1)
            ]
            self.forbidden[node, allowed] = False
        if not bool(
            (self.forbidden.sum(axis=1) == n - self.pos - 1).all()
        ):
            raise AssertionError("前缀树掩码未满足只读自己及祖先")
        if not bool(
            (self.ids[self.tail_nodes] == self.period_id).all()
        ):
            raise AssertionError("末尾 token 不是共同句号")


class MemoryWatch:
    def __init__(self):
        self.proc = psutil.Process()
        self.max_wset = 0

    def current_wset(self):
        info = self.proc.memory_info()
        value = getattr(info, "wset", None)
        if value is None:
            value = info.rss
        return int(value)

    def reset_batch(self):
        self.max_wset = 0

    def sample(self):
        value = self.current_wset()
        if value > self.max_wset:
            self.max_wset = value
        return value

    def peak(self):
        info = self.proc.memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is None:
            peak = self.max_wset
        return int(max(int(peak), self.max_wset, self.current_wset()))


def make_geometry_writer(out_dir, ab, layer_list, check):
    written = []

    def geometry(tree, x):
        index = len(written)
        if index >= len(layer_list):
            raise AssertionError("geometry 调用次数超过四个层点")
        layer = layer_list[index]
        nodes = tree.tail_nodes
        if len(nodes) != 24:
            raise AssertionError(f"末尾句号节点数不是24: {len(nodes)}")
        if not bool((tree.ids[nodes] == tree.period_id).all()):
            raise AssertionError("最后 token 不是共同句号")
        if len(x.shape) != 2 or x.shape[0] != len(tree.ids):
            raise AssertionError(f"状态形状异常: {x.shape}")
        arr = np.ascontiguousarray(x[nodes], dtype=np.float32)
        if arr.dtype != np.dtype("float32") or arr.shape != (24, x.shape[1]):
            raise AssertionError(
                f"状态输出形状异常: {arr.shape} {arr.dtype}"
            )
        if not bool(np.isfinite(arr).all()):
            raise AssertionError("状态含非有限值")
        path = out_dir / f"{ab}_{layer}.npy"
        with path.open("xb") as fh:
            np.save(fh, arr, allow_pickle=False)
        written.append(layer)
        check()
        return {
            "layer": int(layer),
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": "float32",
        }

    return geometry, written


def augment_answers(entries):
    if len(entries) != 88:
        raise AssertionError(f"answers 数量不是88: {len(entries)}")
    for entry in entries:
        logp = entry["logp"]
        if len(logp) == 3:
            entry["difference3"] = float(
                sum(logp[2]) - sum(logp[0])
            )
        elif len(logp) != 2:
            raise AssertionError(f"候选数异常: {len(logp)}")
    return entries


def dry_run(key, data):
    folder = model_folder(key)
    tokenizer_path = folder / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    total_nodes = 0
    for ab in AB_LIST:
        rows = batch_rows(data, ab)
        tree = PrefixTree(tokenizer, rows)
        if len(tree.records) != 88:
            raise AssertionError(
                f"records 数量不是88: {len(tree.records)}"
            )
        nodes = len(tree.ids)
        positions = len(tree.targets)
        input_positions = int(
            sum(n for _, _, n, _ in tree.records)
        )
        total_nodes += nodes
        print(
            f"dry {key} {ab} nodes={nodes} positions={positions} "
            f"input_positions={input_positions} "
            f"records={len(tree.records)} tails={len(tree.tail_nodes)}"
        )
    print(f"dry {key} ok total_nodes={total_nodes}")


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=tuple(base.FOLDERS))
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    key = args.key
    core_hash = verify_core()
    data, inputs_hash = load_inputs()
    if args.dry:
        dry_run(key, data)
        return

    free = available_mib()
    if free < 500.0:
        raise MemoryError(
            f"安全停止：第一个批次前可用内存 {free:.1f} MiB < 500 MiB"
        )
    folder = model_folder(key)
    tokenizer_path = folder / "tokenizer.json"
    config_path = folder / "config.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    config_hash = sha256_file(config_path)
    raw = json.loads(config_path.read_text("utf8"))
    layer_count = config_layers(key, raw)
    layer_list = [0, 1, layer_count // 2, layer_count]
    if len(set(layer_list)) != 4:
        raise AssertionError(f"层点异常: {layer_list}")
    program_hash = sha256_file(Path(__file__))
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    weight_files = sorted(folder.glob("*.safetensors"))
    if len(weight_files) != 1:
        raise ValueError(
            f"权重文件数量异常: {[str(p) for p in weight_files]}"
        )
    weight_path = weight_files[0]
    with weight_path.open("rb") as wf:
        weight_hash = file_digest(wf, "sha256").hexdigest()
    if weight_hash != base.HASH[key]:
        raise SystemExit(
            f"权重摘要不符 {key}: {weight_hash}，期望 {base.HASH[key]}"
        )

    out_dir = Path(key)
    out_dir.mkdir(exist_ok=True)
    watch = MemoryWatch()
    with weight_path.open("rb") as wf:
        weights = base.Weights(wf, key)
        for ab in AB_LIST:
            t0 = time.perf_counter()
            if ab == "00":
                free = available_mib()
                if free < 500.0:
                    raise MemoryError(
                        "安全停止：第一个批次前可用内存 "
                        f"{free:.1f} MiB < 500 MiB"
                    )
            expected_outputs = [out_dir / f"{ab}.json"] + [
                out_dir / f"{ab}_{layer}.npy" for layer in layer_list
            ]
            for path in expected_outputs:
                if path.exists():
                    raise FileExistsError(path)

            free_samples = []
            watch.reset_batch()

            def check():
                free_now = available_mib()
                free_samples.append(free_now)
                ws = watch.sample()
                if free_now < 300.0:
                    raise MemoryError(
                        "安全停止：运行层间可用内存 "
                        f"{free_now:.1f} MiB < 300 MiB（批次 {ab}）"
                    )
                if ws > 650 * 2**20:
                    raise MemoryError(
                        "安全停止：本进程工作集 "
                        f"{ws / 2**20:.1f} MiB > 650 MiB（批次 {ab}）"
                    )

            check()
            rows = batch_rows(data, ab)
            tree = PrefixTree(tokenizer, rows)
            if len(tree.records) != 88:
                raise AssertionError(
                    f"records 数量不是88: {len(tree.records)}"
                )
            if ab == "00":
                free = available_mib()
                if free < 500.0:
                    raise MemoryError(
                        "安全停止：第一个批次前可用内存 "
                        f"{free:.1f} MiB < 500 MiB"
                    )

            weights.count = 0
            weights.read.clear()
            geometry_fn, written_layers = make_geometry_writer(
                out_dir, ab, layer_list, check
            )
            base.geometry = geometry_fn
            _, observations = base.run_model(
                weights, tree, key, raw, check
            )
            if written_layers != layer_list:
                raise AssertionError(
                    f"层点输出不完整: {written_layers} != {layer_list}"
                )
            check()
            answers = augment_answers(observations)
            nodes = len(tree.ids)
            positions = len(tree.targets)
            input_positions = int(
                sum(n for _, _, n, _ in tree.records)
            )
            seconds = float(time.perf_counter() - t0)
            meta = dict(
                nodes=nodes,
                input_positions=input_positions,
                positions=positions,
                weight_bytes=int(weights.count),
                seconds=seconds,
                peak_bytes=int(watch.peak()),
                min_free_mib=float(min(free_samples)),
                weight_hash=weight_hash,
                tokenizer_hash=tokenizer_hash,
                config_hash=config_hash,
                program_hash=program_hash,
                inputs_hash=inputs_hash,
                core_hash=core_hash,
                revision=base.FOLDERS[key],
            )
            output = (
                json.dumps(
                    {"meta": meta, "answers": answers},
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            out_path = out_dir / f"{ab}.json"
            with out_path.open("x", encoding="utf-8") as f:
                f.write(output)
            print(
                f"完成批次 {key} {ab} nodes={nodes} "
                f"positions={positions} "
                f"input_positions={input_positions} "
                f"weight_bytes={meta['weight_bytes']} "
                f"seconds={seconds:.3f} "
                f"peak_bytes={meta['peak_bytes']} "
                f"min_free_mib={meta['min_free_mib']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
