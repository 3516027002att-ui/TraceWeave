import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import hashlib
import json
import math
import re
import sys
import time

import psutil

START_TIME = time.perf_counter()
FREE_LIMIT_BYTES = 1750 * 1024 * 1024
PEAK_LIMIT_BYTES = 600 * 1024 * 1024
MAX_CHUNK_TOKENS = 254
HIDDEN_SIZE = 384
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
CODE_PATTERN = re.compile(r"^[A-Za-z0-9]+$")


class MemoryGuard:
    def __init__(self):
        self.process = psutil.Process()
        self.min_free_bytes = None
        self.peak_bytes = 0

    @staticmethod
    def _process_peak_bytes(memory_info):
        peak = getattr(memory_info, "peak_wset", None)
        if peak is None:
            if sys.platform == "win32":
                peak = int(memory_info.rss)
            else:
                import resource

                max_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                peak = max_rss if sys.platform == "darwin" else max_rss * 1024
        return max(int(peak), int(memory_info.rss))

    def check(self):
        available = int(psutil.virtual_memory().available)
        memory_info = self.process.memory_info()
        peak = self._process_peak_bytes(memory_info)
        if self.min_free_bytes is None or available < self.min_free_bytes:
            self.min_free_bytes = available
        if peak > self.peak_bytes:
            self.peak_bytes = peak
        if available < FREE_LIMIT_BYTES:
            raise MemoryError("available physical memory below 1750 MiB")
        if self.peak_bytes > PEAK_LIMIT_BYTES:
            raise MemoryError("process peak memory above 600 MiB")

    @property
    def min_free_mib(self):
        if self.min_free_bytes is None:
            raise RuntimeError("memory guard was not sampled")
        return self.min_free_bytes / (1024 * 1024)

    @property
    def peak_mib(self):
        return self.peak_bytes / (1024 * 1024)


guard = MemoryGuard()
guard.check()

import numpy as np

guard.check()
from tokenizers import Tokenizer

guard.check()
import onnxruntime as ort

guard.check()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            guard.check()
    return digest.hexdigest()


def tokenize_text(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty input text")
    encoding = tokenizer.encode(text, add_special_tokens=False)
    token_ids = encoding.ids
    if not token_ids:
        raise ValueError("empty token sequence")
    return [int(token_id) for token_id in token_ids]


def cosine_matrix(p_matrix, f_matrix):
    if p_matrix.ndim != 2 or f_matrix.ndim != 2:
        raise ValueError("item vectors must be two-dimensional")
    if p_matrix.shape[1] != HIDDEN_SIZE or f_matrix.shape[1] != HIDDEN_SIZE:
        raise ValueError("unexpected item vector dimension")
    if p_matrix.shape[0] == 0 or f_matrix.shape[0] == 0:
        raise ValueError("empty vector matrix")
    p_norms = np.linalg.norm(p_matrix, axis=1)
    f_norms = np.linalg.norm(f_matrix, axis=1)
    if not np.all(np.isfinite(p_norms)) or not np.all(np.isfinite(f_norms)):
        raise ValueError("non-finite vector norm")
    p_unit = np.zeros_like(p_matrix, dtype=np.float64)
    f_unit = np.zeros_like(f_matrix, dtype=np.float64)
    p_nonzero = p_norms != 0.0
    f_nonzero = f_norms != 0.0
    p_unit[p_nonzero] = p_matrix[p_nonzero] / p_norms[p_nonzero, None]
    f_unit[f_nonzero] = f_matrix[f_nonzero] / f_norms[f_nonzero, None]
    cos = p_unit @ f_unit.T
    if cos.shape != (p_matrix.shape[0], f_matrix.shape[0]):
        raise ValueError("unexpected cosine matrix shape")
    if not np.all(np.isfinite(cos)):
        raise ValueError("non-finite cosine matrix")
    return cos.astype(np.float64, copy=False)


class ChunkEncoder:
    def __init__(self, session, input_names, output_name, cls_id, sep_id):
        self.session = session
        self.input_names = set(input_names)
        self.output_name = output_name
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.calls = 0

    def encode_chunk(self, chunk_ids):
        if not chunk_ids or len(chunk_ids) > MAX_CHUNK_TOKENS:
            raise ValueError("invalid chunk token count")
        input_id_list = [self.cls_id] + list(chunk_ids) + [self.sep_id]
        n = len(input_id_list)
        input_ids = np.asarray([input_id_list], dtype=np.int64)
        attention_mask = np.ones((1, n), dtype=np.int64)
        token_type_ids = np.zeros((1, n), dtype=np.int64)
        feed = {}
        if "input_ids" in self.input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = token_type_ids
        if set(feed.keys()) != self.input_names:
            raise RuntimeError("model input feed mismatch")
        guard.check()
        outputs = self.session.run([self.output_name], feed)
        self.calls += 1
        guard.check()
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise RuntimeError("unexpected session output count")
        hidden = np.asarray(outputs[0], dtype=np.float64)
        if hidden.shape != (1, n, HIDDEN_SIZE):
            raise ValueError("unexpected last hidden state shape")
        if not np.all(np.isfinite(hidden)):
            raise ValueError("non-finite hidden state")
        chunk_mean = hidden[0].mean(axis=0, dtype=np.float64)
        if chunk_mean.shape != (HIDDEN_SIZE,) or not np.all(np.isfinite(chunk_mean)):
            raise ValueError("non-finite chunk mean")
        return chunk_mean

    def encode_item(self, token_ids):
        if not token_ids:
            raise ValueError("empty token sequence")
        chunk_means = []
        weights = []
        for start in range(0, len(token_ids), MAX_CHUNK_TOKENS):
            chunk_ids = token_ids[start : start + MAX_CHUNK_TOKENS]
            chunk_mean = self.encode_chunk(chunk_ids)
            chunk_means.append(chunk_mean)
            weights.append(len(chunk_ids))
        total_weight = sum(weights)
        if total_weight != len(token_ids) or total_weight <= 0:
            raise ValueError("invalid chunk weights")
        item_vector = np.zeros(HIDDEN_SIZE, dtype=np.float64)
        for chunk_mean, weight in zip(chunk_means, weights):
            item_vector += chunk_mean * float(weight)
        item_vector /= float(total_weight)
        if not np.all(np.isfinite(item_vector)):
            raise ValueError("non-finite item vector")
        return item_vector, chunk_means


def select_output_node(output_nodes):
    if not output_nodes:
        raise RuntimeError("model has no outputs")
    for node in output_nodes:
        if node.name == "last_hidden_state":
            return node
    for node in output_nodes:
        shape = getattr(node, "shape", None)
        if isinstance(shape, (list, tuple)) and len(shape) == 3:
            return node
    return output_nodes[0]


def main():
    guard.check()
    for out_filename in ("result.npz", "log.json"):
        if os.path.lexists(out_filename):
            raise FileExistsError(out_filename + " already exists")

    with open("pack.json", "r", encoding="utf-8") as handle:
        pack = json.load(handle)
    guard.check()
    if not isinstance(pack, dict) or len(pack) == 0:
        raise ValueError("pack.json must be a non-empty object")

    tokenizer = Tokenizer.from_file("tokenizer.json")
    guard.check()
    tokenizer.no_padding()
    tokenizer.no_truncation()
    cls_id = tokenizer.token_to_id(CLS_TOKEN)
    sep_id = tokenizer.token_to_id(SEP_TOKEN)
    if cls_id is None or sep_id is None:
        raise ValueError("tokenizer lacks [CLS] or [SEP]")
    cls_id = int(cls_id)
    sep_id = int(sep_id)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.enable_cpu_mem_arena = False
    session_options.enable_mem_pattern = False
    session_options.log_severity_level = 3

    session = ort.InferenceSession(
        "model.onnx",
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    guard.check()
    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise RuntimeError("only CPUExecutionProvider is allowed")

    input_nodes = list(session.get_inputs())
    input_names = [node.name for node in input_nodes]
    input_name_set = set(input_names)
    if len(input_names) != len(input_name_set):
        raise RuntimeError("duplicate model input names")
    allowed_inputs = {"input_ids", "attention_mask", "token_type_ids"}
    if "input_ids" not in input_name_set:
        raise RuntimeError("model does not require input_ids")
    if input_name_set - allowed_inputs:
        raise RuntimeError("unexpected model input names")

    output_node = select_output_node(list(session.get_outputs()))
    output_name = output_node.name
    if not isinstance(output_name, str) or not output_name:
        raise RuntimeError("invalid output node name")

    chunk_encoder = ChunkEncoder(
        session=session,
        input_names=input_names,
        output_name=output_name,
        cls_id=cls_id,
        sep_id=sep_id,
    )

    arrays = {}
    inputs_log = {}
    total_tokens = 0

    for code, entry in pack.items():
        if not isinstance(code, str) or CODE_PATTERN.fullmatch(code) is None:
            raise ValueError("invalid code in pack.json")
        if not isinstance(entry, dict) or "p" not in entry or "f" not in entry:
            raise ValueError("invalid entry in pack.json")
        p_list = entry["p"]
        f_list = entry["f"]
        if not isinstance(p_list, list) or not isinstance(f_list, list):
            raise ValueError("p and f must be lists")
        if len(p_list) == 0 or len(f_list) == 0:
            raise ValueError("empty input list")
        for text in p_list:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty input text")
        for text in f_list:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty input text")

        p_vectors = []
        f_vectors = []
        parts = []
        counts = []

        for text in p_list:
            guard.check()
            token_ids = tokenize_text(tokenizer, text)
            guard.check()
            counts.append(len(token_ids))
            total_tokens += len(token_ids)
            item_vector, chunk_means = chunk_encoder.encode_item(token_ids)
            p_vectors.append(item_vector)
            parts.extend(chunk_means)
            guard.check()

        for text in f_list:
            guard.check()
            token_ids = tokenize_text(tokenizer, text)
            guard.check()
            counts.append(len(token_ids))
            total_tokens += len(token_ids)
            item_vector, chunk_means = chunk_encoder.encode_item(token_ids)
            f_vectors.append(item_vector)
            parts.extend(chunk_means)
            guard.check()

        p_matrix = np.stack(p_vectors, axis=0).astype(np.float64, copy=False)
        f_matrix = np.stack(f_vectors, axis=0).astype(np.float64, copy=False)
        parts_matrix = np.stack(parts, axis=0).astype(np.float64, copy=False)
        if p_matrix.shape != (len(p_list), HIDDEN_SIZE):
            raise ValueError("unexpected p matrix shape")
        if f_matrix.shape != (len(f_list), HIDDEN_SIZE):
            raise ValueError("unexpected f matrix shape")
        if parts_matrix.ndim != 2 or parts_matrix.shape[1] != HIDDEN_SIZE:
            raise ValueError("unexpected parts matrix shape")
        cos = cosine_matrix(p_matrix, f_matrix)
        for array in (p_matrix, f_matrix, parts_matrix, cos):
            if not np.all(np.isfinite(array)):
                raise ValueError("non-finite output array")

        inputs_log[code] = counts
        arrays[code + "_p"] = p_matrix
        arrays[code + "_f"] = f_matrix
        arrays[code + "_parts"] = parts_matrix
        arrays[code + "_cos"] = cos
        guard.check()

    if len(inputs_log) != len(pack) or len(arrays) != 4 * len(pack):
        raise RuntimeError("incomplete result entries")
    if total_tokens <= 0 or chunk_encoder.calls <= 0:
        raise RuntimeError("no tokens or calls were processed")

    guard.check()
    with open("result.npz", "xb") as result_handle:
        np.savez(result_handle, **arrays)
    guard.check()

    hashes = {}
    for filename in ("pack.json", "model.onnx", "tokenizer.json"):
        hashes[filename] = sha256_file(filename)
    hashes["result.npz"] = sha256_file("result.npz")
    guard.check()

    seconds = time.perf_counter() - START_TIME
    min_free_mib = guard.min_free_mib
    peak_mib = guard.peak_mib
    for value in (seconds, min_free_mib, peak_mib):
        if not math.isfinite(value):
            raise ValueError("non-finite timing or memory value")

    log_data = {
        "inputs": inputs_log,
        "tokens": int(total_tokens),
        "calls": int(chunk_encoder.calls),
        "seconds": float(seconds),
        "min_free_mib": float(min_free_mib),
        "peak_mib": float(peak_mib),
        "output_name": output_name,
        "sha256": hashes,
    }
    with open("log.json", "x", encoding="utf-8", newline="\n") as log_handle:
        json.dump(log_data, log_handle, ensure_ascii=False, indent=2, allow_nan=False)
        log_handle.write("\n")
    guard.check()

    print("result.npz")
    print("log.json")


if __name__ == "__main__":
    main()
