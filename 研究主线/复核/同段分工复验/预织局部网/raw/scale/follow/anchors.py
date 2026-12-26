"""Blind extension of ranker.py for fixed-count address proposals. No reference inputs."""
from pathlib import Path
from collections import defaultdict
from bisect import bisect_right
import hashlib
import json
import math
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ranker as old
import numpy as np
from sklearn.base import clone

KEYS = ('anchor', 'native', 'native12', 'nativeend')
H = re.compile(r'(?i)\b(?:H|hypothesis)[ \t]*([1-9]\d?[a-f]?)\b')
QUANTITY = re.compile(
    r'(?i)(?<!\w)(?:p(?:[- ]?value)?|t(?:[- ]?(?:value|statistic))?|z(?:[- ]?(?:value|score))?|'
    r'f|r(?:²|\^?2)?|b|β|beta|coefficient|estimate|effect|se|s\.e\.|standard error|'
    r'sd|s\.d\.|std|ci|confidence interval|llci|ulci|lower|upper|or|cr|ave|alpha|α|mean)(?!\w)')
ALIASES = {'β':'beta', 'b':'beta', 'coefficient':'beta', 'estimate':'beta',
           'pvalue':'p', 'tvalue':'t', 'tstatistic':'t', 'zscore':'z', 'zvalue':'z',
           'standarderror':'se', 'confidenceinterval':'ci', 'llci':'lower', 'ulci':'upper',
           'α':'alpha', 'r²':'r2'}


def tests(s):
    labels = []
    for m in QUANTITY.finditer(s):
        word = re.sub(r'[- \t.^]', '', m[0].casefold())
        labels.append(ALIASES.get(word, word))
    return labels


def codes(s):
    return [m[1].lower() for m in H.finditer(s)]


def last(v):
    return v[-1] if v else None


def similarity(x, y):
    common = len(x & y)
    return [common, common/max(1, len(x)), common/max(1, len(y))]


class Past:
    """Build tabular coordinates solely from characters preceding the target number."""
    def __init__(self, prefix, spans):
        self.text = prefix
        self.lines = prefix.split('\n')
        starts = [0]
        for line in self.lines[:-1]:
            starts.append(starts[-1]+len(line)+1)
        self.current = len(self.lines)-1
        self.last_line = self.lines[-1]
        self.fields = [line.split('\t') for line in self.lines]
        self.blocks = []
        for r, line in enumerate(self.lines):
            if '\t' not in line:
                self.blocks.append(-1)
            else:
                self.blocks.append(self.blocks[-1] if r and self.blocks[-1] >= 0 else r)
        self.row = {}
        self.col = {}
        self.val = {}
        self.position = {}
        self.by_row = defaultdict(list)
        self.by_value = defaultdict(list)
        self.previous = []
        for i, (lo, hi) in spans.items():
            assert 0 <= lo < hi <= len(prefix)
            r = self.row[i] = bisect_right(starts, lo)-1
            c = self.col[i] = prefix.count('\t', starts[r], lo)
            assert c < len(self.fields[r])
            v = self.val[i] = prefix[lo:hi]
            self.position[i] = len(self.by_row[r])
            self.by_row[r].append(i)
            if r == self.current:
                self.previous.append(i)
            elif self.blocks[r] >= 0:
                self.by_value[v].append(i)
        self.anchors = [(i, self.by_value[self.val[i]]) for i in self.previous
                        if self.val[i] in self.by_value]
        self.current_h = codes(self.last_line)
        self.current_tests = tests(self.last_line[-160:])
        self.names = old.name(self.last_line)
        self.near = old.name(self.last_line[-160:])
        self.abbr = old.ident(self.last_line[-160:])
        self.row_text = {}
        self.column_text = {}

    def row_features(self, r):
        if r not in self.row_text:
            line = self.lines[r]
            head = self.fields[r][0]
            names, head_names = old.name(line), old.name(head)
            hs = set(codes(line))
            current = last(self.current_h)
            self.row_text[r] = [
                len(self.fields[r]), len(self.by_row[r]), len(self.current_h),
                len(hs), len(hs & set(self.current_h)), int(current in hs),
                int(bool(hs) and bool(current) and current not in hs),
                *similarity(names, self.names), *similarity(names, self.near),
                *similarity(head_names, self.near), *similarity(old.ident(head), self.abbr),
            ]
        return self.row_text[r]

    def column_features(self, r, c):
        if (r, c) not in self.column_text:
            block = self.blocks[r]
            # First line of tab-separated block and nearest preceding nonnumeric row.
            rows = []
            if 0 <= block < r:
                rows.append(block)
                header = next((t for t in range(r-1, block, -1)
                               if not self.by_row[t] and c < len(self.fields[t])), None)
                if header is not None:
                    rows.append(header)
            title = ' '.join(self.fields[t][c] for t in rows if c < len(self.fields[t]))
            labels = set(tests(title))
            cue = last(self.current_tests)
            self.column_text[r, c] = [
                int(bool(title)), len(labels), int(cue in labels),
                int(bool(labels) and bool(cue) and cue not in labels),
                len(set(self.current_tests) & labels),
                *similarity(old.name(title), self.near),
                *similarity(old.name(title), self.names),
                *similarity(old.ident(title), self.abbr),
            ]
        return self.column_text[r, c]

    def continuation(self, i):
        """Two axes: continue across a row, or down a column in the same block."""
        r, c = self.row[i], self.col[i]
        block = self.blocks[r]
        # One observation per preceding printed number, even if it has many sources.
        within, same_row, same_col = 0, [], []
        last_links = []
        for p, matches in self.anchors:
            lag = len(self.previous) - self.position[p]
            coords = [(r-self.row[k], c-self.col[k], self.position[i]-self.position[k])
                      for k in matches if self.blocks[self.row[k]] == block]
            if not coords:
                continue
            within += 1
            if any(dr == 0 for dr, dc, di in coords):
                same_row.append(lag)
            if any(dc == 0 for dr, dc, di in coords):
                same_col.append(lag)
            for dr, dc, di in coords:
                last_links.append((lag, dr, dc, di, len(matches)))
        # Keep every possible link. Minima reflect the closest compatible row or column.
        recent = min((z[0] for z in last_links), default=-1)
        links = [z for z in last_links if z[0] == recent]
        v = [int(block >= 0), r-block if block >= 0 else -1, c, self.position[i],
             len(self.previous), len(self.anchors), within, len(same_row), len(same_col),
             min(same_row, default=-1), min(same_col, default=-1), recent, len(links),
             links[0][4] if links else 0, int(bool(links) and links[0][4] == 1)]
        for axis in ('row', 'col', 'ordinal'):
            def deltas(link):
                lag, dr, dc, di, _ = link
                return (dr, dc) if axis == 'row' else (dc, dr) if axis == 'col' else (dr, di)
            aligned = [(z[0], deltas(z)[1]) for z in links if deltas(z)[0] == 0]
            v.extend([int(bool(aligned)), int(any(d == 1 for lag, d in aligned)),
                      int(any(d == lag for lag, d in aligned)),
                      min((abs(d-lag) for lag, d in aligned), default=-1),
                      min((abs(d) for lag, d in aligned), default=-1),
                      int(any(d > 0 for lag, d in aligned)),
                      len({z[0] for z in last_links if deltas(z) == (0, z[0])})])
        return v

    def features(self, i):
        r, c = self.row[i], self.col[i]
        return self.row_features(r) + self.column_features(r, c) + self.continuation(i)


class VisibleOutput:
    """At q, teacher-forced logp/rank index q would disclose the next token."""
    def __init__(self, o, spans, dots, idx, vocab, z, q):
        self.q = q
        self.idx, self.vocab, self.z = idx, vocab, z
        self.best = o['best'][:q+1]
        self.logz = o['logz'][:q+1]
        self.maxlogit = o['maxlogit'][:q+1]
        self.tokens = o['ids'][:q+1]
        self.logp = o['logp'][:q]
        self.rank = o['rank'][:q]
        self.spans = spans
        self.dots = {i: dots[i] for i in spans if i in dots}
        assert all(0 <= c <= d <= q for c, d in spans.values())
        assert all(0 < t <= q for t in self.dots.values())
        self.history = list(self.dots)
        self.cache = {}

    def predicted(self, f, piece):
        assert 0 <= f <= self.q
        return float(self.z[self.idx[f], self.vocab[piece]]) - self.logz[f]

    def prior(self, i):
        # All queried observed-token likelihoods are strictly pre-cut.
        c, d = self.spans[i]
        f = self.dots.get(i, c)-1
        start = max(0, c-1)
        lps = self.logp[start:d]
        ranks = self.rank[start:d]
        if not lps or f < 0:
            return [0.]*9
        return [1., self.logp[f], math.log(self.rank[f]), int(self.rank[f] == 1),
                self.maxlogit[f]-self.logz[f], sum(lps)/len(lps),
                min(lps), sum(r == 1 for r in ranks)/len(ranks), math.log(max(ranks))]

    def history_of(self, piece):
        if piece not in self.cache:
            q = self.q
            now = self.predicted(q, piece)
            values = [self.predicted(self.dots[i]-1, piece) for i in self.history]
            recent = values[-8:]
            high = self.maxlogit[q]-self.logz[q]
            self.cache[piece] = [now, high, high-now, int(piece == self.best[q]),
                                 max(values), sum(values)/len(values), values[-1],
                                 max(recent), sum(recent)/len(recent), now-max(values)]
        return self.cache[piece]

    def features(self, i, past):
        source = self.prior(i)
        prior = self.prior(past.previous[-1]) if past.previous else [0.]*9
        out = source + prior
        if i not in self.dots:
            return out + [0.]*17
        piece = self.tokens[self.dots[i]]
        history = self.history_of(piece)
        now = history[0]
        same = (self.predicted(self.dots[j]-1, piece) for j in self.history if j < i)
        previous = max(same, default=-100.)
        later = [self.predicted(self.dots[j]-1, piece) for j in self.history if j > i]
        return out + history + [1., now-source[1], source[1]-prior[1], previous,
                                max(later, default=-100.), sum(later)/len(later) if later else -100.,
                                sum(v >= source[1] for v in later)]


def enrich(data, row, features):
    text, out, spans, nums, idx, voc, _, _, _, z, dots, _, _ = data
    j = row['j']
    start, _, _, first = spans[j][:4]
    earlier = [i for i in nums if i < j and spans[i][4] < first]
    past = Past(text[:start], {i: tuple(spans[i][:2]) for i in earlier})
    if row['mode'] == 'pre':
        row['has_anchor'] = bool(past.anchors)
    if features is None:
        assert len(row['top']) == 1
        return None
    q = row['t'] - int(row['mode'] == 'pre')
    visible = VisibleOutput(out, {i: tuple(spans[i][3:5]) for i in earlier}, dots, idx, voc, z, q)
    rows = []
    for i, old_row in zip(row['top'], features, strict=True):
        anchor = past.features(i)
        native = visible.features(i, past)
        rows.append(old_row[:-6] + anchor + native + old_row[-6:])
    return rows, len(anchor), len(native)


def examples(path, training):
    data = old.dat(path)
    for row, features, labels in old.examples(path, training):
        yield row, features, labels, enrich(data, row, features)


def subsets(x, native_dim):
    return [('anchor', x[:, :-(6+native_dim)]), ('native', x[:, :-6]),
            ('native12', x[:, :-3]), ('nativeend', np.c_[x[:, :-6], x[:, -3:]])]


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def fit():
    models, rec = old.fit()
    X, y, weights = [], [], []
    groups = {}
    for path in sorted(Path('train').iterdir()):
        trace = []
        for row, base, labs, (extra, na, nn) in examples(path, True):
            assert len(labs) >= 2 and sum(labs) == 1
            trace.append([row['j'], row['top'], labs])
            X.extend(extra)
            y.extend(labs)
            weights.extend(.5 if t else .5/(len(labs)-1) for t in labs)
        groups[path.name] = [len(trace), hashlib.sha256(json.dumps(trace).encode()).hexdigest()]
    assert groups == rec['windows']
    x = np.asarray(X, dtype='f8')
    del X
    y = np.asarray(y, dtype=int)
    weights = np.asarray(weights)*len(weights)/sum(weights)
    assert np.isfinite(x).all() and x.shape == (rec['rows'], rec['text_dim']+na+nn+6)
    baseline = np.c_[x[:, :rec['text_dim']], x[:, -6:]]
    assert [digest(a) for a in (baseline, y, weights)] == rec['inputs']
    del baseline
    rec['anchor_run'] = dict(anchor_added=na, native_added=nn, features=digest(x))
    for name, subset in subsets(x, nn):
        models[name] = clone(models['tree']).fit(subset, y, sample_weight=weights)
    return models, rec


def predict(models, root):
    original = old.predict(models, root)
    features, pending = [], []
    for result, (row, _, _, enriched) in zip(original, examples(root, False), strict=True):
        if row['mode'] == 'pre':
            result['has_anchor'] = row['has_anchor']
        assert all(result[k] == v for k, v in row.items() if k != 'picks')
        assert all(result['picks'][k] == v for k, v in row['picks'].items())
        if enriched is None:
            result['picks'].update(dict.fromkeys(KEYS, row['top'][0]))
            continue
        extra, na, nn = enriched
        pending.append((result, len(features), len(features)+len(extra)))
        features.extend(extra)
    if pending:
        x = np.asarray(features, dtype='f8')
        assert np.isfinite(x).all()
        for key, subset in subsets(x, nn):
            p = models[key].predict_proba(subset)[:, 1]
            assert np.isfinite(p).all()
            for result, start, end in pending:
                result['picks'][key] = old.pick(result['top'], p[start:end])
    return original


def main():
    assert __debug__ and len(sys.argv) == 1
    assert len(list(Path('train').iterdir())) == 158
    models, rec = fit()
    old.put(Path('out/train.json'), rec)
    for path in sorted(Path('test').iterdir()):
        assert path.name not in rec['windows'] and old.psutil.virtual_memory().available > 1850*2**20
        rows = predict(models, path)
        old.put(Path('out')/(path.name+'.json'), rows)
        print(path.name[:10], len(rows), flush=True)


if __name__ == '__main__':
    main()
