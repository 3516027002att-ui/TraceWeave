"""只保留已见 NatLang 报文有可能触达的 BPE 词条，流读固定分词表。"""
import json
from hashlib import file_digest
from pathlib import Path
import re
import regex
from tokenizers import Tokenizer
from natbudget_wire import header, line, queryline, LETTERS
from natrewrite_logic import split

TOK = (Path.home() / '.cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots'
       / '1ea54127d3bd52f6d753d9257b32a6380b873907' / 'tokenizer.json')
ID_HASH = '06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523'


def documents(path):
    with path.open('rb') as f:
        for raw in f:
            yield json.loads(raw)


def pieces(rx, text):
    assert text.isascii() and '<' not in text and all(c == '\n' or 32 <= ord(c) <= 126 for c in text)
    pre = rx.findall(text)
    assert ''.join(pre) == text
    return (x.replace(' ', 'Ġ').replace('\n', 'Ċ') for x in pre)


def terms_for(rx, files):
    terms = {'Ġ' + x for x in LETTERS}
    for f in files:
        for row in documents(f):
            text = row['theory']
            fields = [header(text), text, 'EV3' + header(text)[3:], 'T ' + text + '\n']
            for i, p in enumerate(split(text)):
                fields.extend((p.text, line(p,i)))
            for i, q in enumerate(row['questions'].values()):
                fields.extend((q['question'], queryline(i,q['question'],0), queryline(i,q['question'],1)))
            for field in fields:
                terms.update(pieces(rx, field))
    return terms


def small_bpe(terms, spec):
    possible = {w[i:j] for w in terms for i in range(len(w)) for j in range(i+1, len(w)+1)}
    vocab, merges = {}, {}
    with TOK.open(encoding='utf8') as f:
        for line0 in f:
            if '"vocab": {' in line0:
                break
        for line0 in f:
            if '"merges": [' in line0:
                break
            m = re.fullmatch(r' +"([^"\\]+)": ([0-9]+),?\n', line0)
            if m and m[1] in possible:
                vocab[m[1]] = int(m[2])
        for rank, line0 in enumerate(f):
            if line0.strip() != '[':
                break
            a, b = next(f).strip()[1:-2], next(f).strip()[1:-1]
            assert next(f).strip() in (']', '],')
            if a + b in possible:
                assert a in vocab and b in vocab and a+b in vocab
                merges[a, b] = rank
    assert all('"' not in t and chr(92) not in t for t in terms)
    assert all(c in vocab for t in terms for c in t)
    compact = {word: j for j, word in enumerate(vocab)}
    original = list(vocab.values())
    spec['model'].update(vocab=compact, merges=list(merges))
    short = Tokenizer.from_str(json.dumps(spec))
    def codes(term):
        parts = list(term)
        while True:
            match = [(merges[k], j) for j, k in enumerate(zip(parts,parts[1:])) if k in merges]
            if not match:
                break
            _, j = min(match)
            parts[j:j+2] = [''.join(parts[j:j+2])]
        return tuple(vocab[w] for w in parts)
    return short, original, {t: codes(t) for t in terms}, len(merges)


class Native:
    def __init__(self, files):
        with TOK.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest() == ID_HASH
        with TOK.open(encoding='utf8') as f:
            lead = f.read(20000).split('"vocab": {')[0]
        spec = json.loads(lead + '"vocab":{},"merges":[]}}')
        assert all(x['content'].startswith('<') for x in spec['added_tokens'])
        spec['added_tokens'] = []
        assert spec['normalizer']['type'] == 'NFC'
        layout = spec['pre_tokenizer']['pretokenizers']
        assert len(layout) == 2 and layout[0]['behavior'] == 'Isolated'
        assert layout[1]['type'] == 'ByteLevel' and not layout[1]['use_regex'] and not layout[1]['add_prefix_space']
        self.rx = regex.compile(layout[0]['pattern']['Regex'])
        self.short, self.lookup, self.code, n = small_bpe(terms_for(self.rx, files), spec)
        self.meta = dict(terms=len(self.code), vocab_kept=len(self.lookup), merges_kept=n,
                         tokenizer_sha256=ID_HASH)

    def ids(self, s):
        return tuple(k for t in pieces(self.rx, s) for k in self.code[t])

    def size(self, s):
        return len(self.ids(s)), len(s.encode('utf8'))

    def verify(self, s):
        raw = self.short.encode(s, add_special_tokens=False)
        ids = tuple(self.lookup[k] for k in raw.ids)
        assert ids == self.ids(s) and self.short.decode(raw.ids, skip_special_tokens=False) == s
        return len(ids), len(s.encode('utf8'))

    def spans(self, text, parts):
        ids = self.short.encode(text, add_special_tokens=False)
        assert self.verify(text)[0] == len(ids.ids)
        assert ids.offsets[0][0] == 0 and ids.offsets[-1][1] == len(text)
        assert all(a[1] == b[0] for a,b in zip(ids.offsets, ids.offsets[1:]))
        out = []
        j = 0
        for p in parts:
            start, end = p.span
            while j < len(ids.ids) and ids.offsets[j][1] <= start:
                j += 1
            a = j
            while j < len(ids.ids) and ids.offsets[j][0] < end:
                j += 1
            assert a < j and ids.offsets[j-1][1] == end and ids.offsets[a][0] <= start
            first = ids.offsets[a][0]
            assert not text[first:start].strip() and text[start:end] == p.text
            assert self.short.decode(ids.ids[a:j], skip_special_tokens=False) == text[first:end]
            out.append((a, j, first, end))
        return tuple(out)
