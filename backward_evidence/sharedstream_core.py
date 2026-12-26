"""Independent workers, shared immutable root, exact sibling and suffix reuse."""
from __future__ import annotations

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import chain
from threading import Barrier, Lock, get_native_id
from time import perf_counter_ns as ns, process_time_ns as cpu
from array import array
from functools import lru_cache

from seam_core import Stream, encode, Root


def pack(triples):
    return array("I", chain.from_iterable(triples)).tobytes()


def check_text(tk, triples, text):
    decoded = tk.decode([z[0] for z in triples], skip_special_tokens=False)
    assert decoded == tk.normalizer.normalize_str(text)
    return int(decoded != text)


class Calls:
    """Coalesce simultaneous encode() calls, returning *relative* spans only."""
    def __init__(self):
        self.active = {}
        self.lock = Lock()

    def lookup(self, s, tk, op):
        with self.lock:
            promise = self.active.get(s)
            leader = promise is None
            if leader:
                promise = self.active[s] = Future()
        if leader:
            try:
                output = tuple(encode(tk, s))
            except BaseException as exc:
                promise.set_exception(exc)
                raise
            promise.set_result(output)
            if op is not None:
                op.update(calls=1, encoded_chars=len(s), encoded_bytes=len(s.encode()),
                          encoded_ids=len(output))
            return output
        if op is not None:
            op["call_hits"] += 1
        return promise.result()


class Branch(Stream):
    __slots__ = ("memo", "events")

    def __init__(self, tk, ctrl, root=Root(), counts=None, width=2):
        super().__init__(tk, ctrl, "join", root, counts, width)
        self.memo = self.events = None

    def clone(self):
        # A parent is still quiescent here. Only copy its divergent suffix.
        branch = Branch(self.tk, self.ctrl, self.root, width=self.width)
        branch.limit = self.limit
        branch.text = self.text.copy()
        branch.tail = self.tail.copy()
        branch.n, branch.floor = self.n, self.floor
        branch.letters, branch.fallback, branch.lt = self.letters, self.fallback, self.lt
        return branch

    def _encode(self, a, s):
        if self.memo is None:
            z = super()._encode(a, s)
        else:
            z = [(k, lo+a, hi+a) for k, lo, hi in self.memo.lookup(s, self.tk, self.counts)]
        if self.events is not None:
            self.events.append((s, len(z), a))
        return z


class Wave:
    """Batch requests at a barrier. One owner mutates each distinct parent.

    Grouping reads only the current requests, never future continuation text.
    At an actual split the other owners receive independent copies of the live
    local suffix. Older branch revisions are not retained as persistent roots.
    """
    def __init__(self, n, mode, measure):
        self.n = n
        self.mode = mode
        self.measure = measure
        self.starts = [0] * n
        self.ends = [0] * n
        self.inputs = [None] * n
        self.results = [None] * n
        self.roots = [None] * n
        self.owners = list(range(n))
        self.ops = Counter()
        self.ready = Barrier(n, timeout=40)
        self.route = Barrier(n, action=self.schedule, timeout=40)
        self.done = Barrier(n, timeout=40)
        self.memo = None

    def schedule(self):
        if self.mode in ("lookup", "both"):
            self.memo = Calls()
        if self.mode not in ("siblings", "both"):
            return
        groups = {}
        assigned = set()
        for i, (parent, chunk) in enumerate(self.inputs):
            key = parent, chunk
            if key in groups:
                self.owners[i] = groups[key]
                if self.measure:
                    self.ops["sibling_hits"] += 1
            else:
                groups[key] = self.owners[i] = i
                if parent in assigned:
                    if self.measure:
                        self.ops.update(fork_copies=1, copied_chars=len(parent.text),
                                        copied_tail_ids=len(parent.tail))
                    self.inputs[i] = parent.clone(), chunk
                else:
                    assigned.add(parent)

    def abort(self):
        for b in (self.ready, self.route, self.done):
            b.abort()


def sum_ops(ops):
    out = Counter()
    for row in ops:
        for k, v in row.items():
            if k.startswith("max_"):
                out[k] = max(out[k], v)
            else:
                out[k] += v
    return out


def run(tk, ctrl, root_text, seqs, mode, width=2, reference=None):
    """A fixed real OS thread per stream, barrier at every append step.

    Audited runs check full output, every patch, and all call strings. Timed
    runs return minimal patches only and retain neither references nor logs.
    """
    assert mode in ("private", "root", "siblings", "lookup", "both")
    n = len(seqs)
    rounds = len(seqs[0])
    assert all(len(v) == rounds for v in seqs)
    measure = reference is not None
    wave = Wave(n, mode, measure)

    def lane(i):
        op = Counter() if measure else None
        init = Counter() if measure else None
        events = [] if measure else None
        tid = get_native_id()
        try:
            wave.ready.wait()
            wave.starts[i] = ns()
            if i == 0 or mode == "private":
                stream = Branch(tk, ctrl, counts=init, width=width)
                stream.append(root_text)
                root = stream.snapshot()
                wave.roots[i] = Branch(tk, ctrl, root, width=width)
                del stream
            wave.ready.wait()
            state = wave.roots[i] if mode == "private" else wave.roots[0]
            if mode in ("root", "lookup") and i:
                state = Branch(tk, ctrl, state.root, width=width)
            if measure:
                source = root_text
                rebuilt = list(state.root.tokens)
                assert pack(rebuilt) == reference["root"]
                assert check_text(tk, rebuilt, source) == reference["root_drift"]
            volume = retract = 0
            for r, chunk in enumerate(seqs[i]):
                wave.inputs[i] = state, chunk
                wave.route.wait()
                j = wave.owners[i]
                if j == i:
                    live, part = wave.inputs[i]
                    live.counts = op
                    live.memo = wave.memo
                    live.events = [] if measure else None
                    remove, push = live.append(part)
                    wave.results[i] = live, remove, push, live.events
                    live.memo = live.events = live.counts = None
                wave.done.wait()
                state, remove, push, trace = wave.results[j]
                volume += len(push)
                retract += remove
                if measure:
                    events.append(tuple(trace))
                    source += chunk
                    assert 0 <= remove <= len(rebuilt)
                    if remove:
                        # Existing and new first replaced triples must differ.
                        assert not push or rebuilt[-remove] != push[0]
                        del rebuilt[-remove:]
                    rebuilt.extend(push)
                    expected = reference["rows"][i, r]
                    assert pack(rebuilt) == expected and tuple(rebuilt) == state.materialize()
                    assert state.suffix(0) == source
                    op["normalized_text_diffs"] += check_text(tk, rebuilt, source)
                    op["verified_appends"] += 1
                    op["root_reopened_updates"] += int(state.limit < len(state.root.tokens))
                    op["delivered_patches"] += len(push)
                    op["delivered_pops"] += remove
            wave.ends[i] = ns()
            if measure:
                assert pack(state.root.tokens) == reference["root"]
            return tid, state, init, op, events, (state.size(), state.item(state.size()-1), volume, retract)
        except BaseException:
            wave.abort()
            raise

    a = cpu()
    with ThreadPoolExecutor(max_workers=n) as pool:
        lanes = list(pool.map(lane, range(n)))
    work = (cpu()-a)/1e6
    elapsed = (max(wave.ends)-min(wave.starts))/1e6
    assert len({line[0] for line in lanes}) == n
    sig = tuple(line[5] for line in lanes)
    if not measure:
        return sig, elapsed, work
    roots = {id(l[1].root): l[1].root for l in lanes}
    live = {id(l[1]): l[1] for l in lanes}
    assert len(roots) == (n if mode == "private" else 1)
    root_cost = sum_ops(l[2] for l in lanes)
    tail_cost = sum_ops([wave.ops, *(l[3] for l in lanes)])
    result = dict(threads=n, roots=len(roots), distinct_final_states=len(live),
                  resident_root_ids=sum(len(x.tokens) for x in roots.values()),
                  resident_local_ids=sum(len(x.tail) for x in live.values()),
                  root=root_cost, tails=tail_cost,
                  physical=sum_ops([root_cost, tail_cost]))
    return sig, result, [line[4] for line in lanes]


# ByteLevel maps each byte to a unique Unicode character. Reconstruct original
# code-point offsets for complete, canonical, NFC-normalized plain ID streams.
def byte_decoder():
    safe = [*range(33, 127), *range(161, 173), *range(174, 256)]
    result = {chr(b): b for b in safe}
    for j, b in enumerate(b for b in range(256) if b not in safe):
        result[chr(256+j)] = b
    assert len(result) == 256
    return result


INVERSE = byte_decoder()


def lookup_bytes(tk):
    specials = frozenset(tk.get_added_tokens_decoder())
    @lru_cache(maxsize=8192)
    def read(i):
        assert i not in specials
        return bytes(INVERSE[x] for x in tk.id_to_token(i))
    return read


def spans_from_ids(ids, start, read):
    """One chunk ends at a Unicode scalar boundary, but an ID need not."""
    output = []
    text = bytearray()
    count = start
    for tok in ids:
        word = read(tok)
        lo = count - int(word[0] & 0xC0 == 0x80)
        count += sum((x & 0xC0) != 0x80 for x in word)
        output.append((tok, lo, count))
        text.extend(word)
    s = text.decode("utf-8")
    assert count == start + len(s)
    return output, s
