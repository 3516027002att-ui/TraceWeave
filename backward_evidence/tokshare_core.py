"""Exact ASCII slot templates for one pinned tokenizer. No pre-scan of the stream."""
import json
import re
from pathlib import Path

TK_SHA = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
REV = "1ea54127d3bd52f6d753d9257b32a6380b873907"
TOKENIZER = (Path.home()/".cache/huggingface/hub/models--Mapika--decider-0.8b"
             /"snapshots"/REV/"tokenizer.json")
SLOT = re.compile("[A-Za-z]+[.,]?")
PIECE = re.compile(r" ?[A-Za-z]+|[,.]")
VALID = re.compile(r"[A-Za-z]+(?:,? [A-Za-z]+)*\.(?: [A-Za-z]+(?:,? [A-Za-z]+)*\.)*")
LIMIT = 4096


def native(tk, text):
    enc = tk.encode(text, add_special_tokens=False)
    return enc.ids, enc.offsets


class PieceCache:
    """A strengthened version of integrated_logic.Native.words, avoiding generators."""
    def __init__(self, tk):
        self.tk, self.memo = tk, {}

    def __call__(self, text):
        if not VALID.fullmatch(text):
            return native(self.tk, text)
        ids, offsets = [], []
        for match in PIECE.finditer(text):
            key = match[0]
            seq = self.memo.get(key)
            if seq is None:
                z, loc = native(self.tk, key)
                seq = list(zip(z, loc))
                if len(self.memo) == LIMIT:
                    self.memo.clear()
                self.memo[key] = seq
            a = match.start()
            for i, (x, y) in seq:
                ids.append(i)
                offsets.append((a + x, a + y))
        return ids, offsets


class Slots:
    """Both modes produce two fresh lists. Only unseen slots require a syntax test.

    The dictionaries include tokens and relative end positions. Start positions
    are exactly the preceding ends, including across slot boundaries. Never
    insert an unvalidated slot. Fallback always receives the original full text.
    """
    def __init__(self, tk=None, frozen=None):
        self.tk = tk
        self.frozen = frozen is not None
        self.head, self.tail = frozen if self.frozen else ({}, {})
        self.fallbacks = self.encodes = self.new_ids = 0

    def _insert(self, table, key, prefix):
        if self.frozen or len(key) > 128 or not SLOT.fullmatch(key):
            return None
        block = prefix + key
        ids, spans = native(self.tk, block)
        self.encodes += 1
        self.new_ids += len(ids)
        assert spans and spans[0][0] == 0 and spans[-1][1] == len(block)
        assert all(v[0] < v[1] for v in spans)
        assert all(i[1] == j[0] for i, j in zip(spans, spans[1:]))
        if len(self.head) + len(self.tail) >= LIMIT:
            self.head.clear()
            self.tail.clear()
        table[key] = value = tuple((i, b) for i, (_, b) in zip(ids, spans))
        return value

    def _fallback(self, text):
        self.fallbacks += 1
        if self.tk is None:
            raise KeyError("input outside frozen support, native tokenizer required")
        return native(self.tk, text)

    def __call__(self, text):
        words = iter(text.split(" "))
        first = next(words)
        seq = self.head.get(first)
        if seq is None:
            seq = self._insert(self.head, first, "")
            if seq is None:
                return self._fallback(text)
        ids, offsets = [], []
        previous = 0
        for token, end in seq:
            ids.append(token)
            offsets.append((previous, end))
            previous = end
        tail = self.tail
        for word in words:
            seq = tail.get(word)
            if seq is None:
                seq = self._insert(tail, word, " ")
                if seq is None:
                    return self._fallback(text)
            base = previous
            for token, end in seq:
                ids.append(token)
                previous, lo = base + end, previous
                offsets.append((lo, previous))
        return ids, offsets

    def export(self):
        return json.dumps({"tokenizer_sha256": TK_SHA, "version": 1,
                           "tables": [self.head, self.tail]},
                          sort_keys=True, separators=(",", ":")).encode()


def restore(blob):
    pack = json.loads(blob)
    if pack["version"] != 1 or pack["tokenizer_sha256"] != TK_SHA:
        raise ValueError("tokenizer/table mismatch")
    return tuple({word: tuple(map(tuple, seq)) for word, seq in table.items()}
                 for table in pack["tables"])
