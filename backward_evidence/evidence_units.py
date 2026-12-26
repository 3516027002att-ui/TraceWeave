"""Frozen historical source replay. No neural model inference. Python 3.12.
Indices are zero-based code point offsets in the normalized body, end exclusive.
The pointer is kept OUTSIDE the retrieval and attribution functions.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns as ns
from tokenizers import Tokenizer
from probe import DEFAULT, REV
import os, re, json, math, sys
import natural_ref as nr
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE = Path(__file__).resolve().parent
TOKENIZER = DEFAULT / "tokenizer.json"
ROWS = BASE / "natural_ref_rows.json"
CN = re.compile(r"[\u4e00-\u9fff]+")
END = re.compile(r"[。！？\n]")

def fingerprints(*names):
    return {str(Path(n).name): nr.sha((BASE / n).read_bytes()) for n in names}

def load():
    manifest = json.loads(nr.MANIFEST.read_text(encoding="utf8"))
    assert nr.sha(Path(nr.__file__).read_bytes()) == manifest["script_sha256"]
    refs = defaultdict(list)
    for row in json.loads(ROWS.read_text(encoding="utf8"))["rows"]:
        refs[row["doc"], row["src"]].append(row)
    assert sum(map(len, refs.values())) == 243
    for j, meta in enumerate(manifest["sources"]):
        raw = nr.getraw(meta["url"], meta["cache_name"])
        bodies = nr.parse(raw)
        assert nr.body_hash(bodies) == meta["text_sha256"]
        yield j, meta, bodies, {k: refs[j,k] for k in bodies if (j,k) in refs}

def cuts(body, row):
    a = row["offset"] + len(row["literal"])
    assert body[row["offset"]:a] == row["literal"]
    m = END.search(body, a)
    b = m.end() if m else len(body)
    for key, cut in zip(nr.TIMES, (a,b)):
        assert nr.sha(nr.mask(body[:cut]).encode()) == row[key]["query_signature"]
    return a,b

def aligned(text):
    """Preserve character indices while removing the same terms as nr.mask."""
    return nr.MASK.sub(lambda m: " " * (m.end()-m.start()), text)

def starts(text):
    """Dictionary of each eligible bigram to all its start offsets."""
    out = {}
    for match in CN.finditer(text):
        for start in range(match.start(), match.end()-1):
            t = text[start:start+2]
            if t not in nr.COMMON:
                out.setdefault(t, []).append(start)
    return out

@dataclass(slots=True)
class Units:
    # ends, first native ID index and count are derivable from these spans
    spans: list
    ids: list
    owner: list
    def describe(self, text, j):
        a,b,i,k = self.spans[j]
        return {"text":text[a:b], "span":[a,b], "native_ids":self.ids[i:k],
                "token_interval":[i,k]}

def tokenize(tk, text):
    enc = tk.encode(text, add_special_tokens=False)
    ids = enc.ids
    spans = []
    owner = []
    for i,(a,b) in enumerate(enc.offsets):
        assert 0 <= a < b and a <= len(owner) <= b
        if a < len(owner):
            p,_,j,_ = spans[-1]
            assert p <= a
            spans[-1] = (p,b,j,i+1)
        else:
            spans.append((a,b,i,i+1))
        owner.extend([len(spans)-1]*(b-len(owner)))
    assert len(owner) == len(text)
    return Units(spans,ids,owner)

def weights(ix, terms):
    n = len(ix.tf)
    order = sorted((x for x in terms if x in ix.post), key=lambda x:(len(ix.post[x]),x))
    return {x:math.log1p((n-len(ix.post[x])+.5)/(len(ix.post[x])+.5)) for x in order}

def norm(length,avg):
    return 1.2*(.25+.75*length/avg)

def local(w,f,c):
    return w*f*2.2/(f+c)

def exact_scores(ix, w):
    """Posting accumulator with original BM25 summation order."""
    avg = ix.total / len(ix.tf) or 1
    scores = {}
    for x,idf in w.items():
        for i in ix.post[x]:
            f = ix.tf[i][x]
            scores[i] = scores.get(i,0.) + idf*f*2.2/(f+1.2*(.25+.75*ix.dl[i]/avg))
    return scores

def top(ix, scores, k=8):
    import heapq
    ranked = heapq.nlargest(k,scores,key=lambda j:(scores[j],j))
    if len(ranked) < k:
        for j in reversed(range(len(ix.tf))):
            if j not in scores:
                ranked.append(j)
                if len(ranked)==k:
                    break
    return ranked

def desc_rank(scores, i, n):
    s = scores.get(i,0.)
    if not s:
        return n-i+sum(j<i for j in scores if scores[j]>0.)
    return 1+sum((x,j)>(s,i) for j,x in scores.items())

def index_bytes(rows, sizes):
    """Illustrative packed unsigned payload only; NOT Python heap size."""
    return {k:rows[k]*b for k,b in sizes.items()}

def articles_with_positions(bodies):
    for key, s in bodies.items():
        clean = aligned(s)
        pos = starts(clean)
        assert Counter({t:len(v) for t,v in pos.items()}) == nr.terms(nr.mask(s))
        yield key,s,clean,pos

def term_cuts(pos, owner, q):
    """Per matched term, per touched native unit, number of destroyed occurrences."""
    for x in q:
        if x not in pos:
            continue
        touched = {}
        for p in pos[x]:
            a,b = owner[p],owner[p+1]
            touched[a] = touched.get(a,0) + 1
            if a!=b:
                touched[b] = touched.get(b,0) + 1
        yield x, touched

def delta(pos, units, q, c):
    """Loss-only sparse map. No re-tokenization, document scan or disjointness assumption."""
    values = {}
    for t, touched in term_cuts(pos, units.owner, q):
        f = len(pos[t])
        v = q[t]*2.2*c/(f+c)
        for j,r in touched.items():
            values[j] = values.get(j,0.) + v*r/(f-r+c)
    return values

def union_delta(pos, units, q, c, chosen):
    d = {}
    for t,w in q.items():
        if t not in pos:
            continue
        f = len(pos[t])
        r = sum(units.owner[i] in chosen or units.owner[i+1] in chosen for i in pos[t])
        if r:
            d[t] = w*2.2*c*r/((f+c)*(f-r+c))
    return d

def redact(clean, units, chosen):
    s = list(clean)
    for j in chosen:
        a,b,*_ = units.spans[j]
        s[a:b] = " "*(b-a)
    return "".join(s)
