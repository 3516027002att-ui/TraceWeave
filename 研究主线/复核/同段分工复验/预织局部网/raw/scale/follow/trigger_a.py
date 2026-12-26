"""Blind integer-dot probes. No graph, model code, training, or downstream proposals."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ranker as old
from tokenizers import Tokenizer

# Same left boundary and integer grammar as old.PAT. No lookahead after the dot.
PREFIX = re.compile(r'(?<![\w.−+\-])[+−-]?[0-9]+\.')
DIGITS = re.compile(r'[0-9]+')
COUNTS = """
prefixes unaligned aligned no_prior no_match no_piece pool native_in_pool native_out
projection_missing invalid aligned_invalid pool_invalid native_invalid legal legal_aligned
legacy legacy_unaligned legacy_aligned pool_legal_no_legacy pool_legal_no_repeat
native_legal_no_repeat native_digit native_digit_invalid projection_available
pool_legal native_legal legacy_compatible legacy_diff legacy_no_piece legacy_no_prior
legacy_no_match legacy_no_source_piece invalid_no_digit invalid_one_digit
invalid_word_tail invalid_dot_digit unaligned_invalid unaligned_legal
""".split()


def digest(rows):
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


def prefix_sources(s, start, ids, offsets):
    """Use only the retokenized prefix. Span addresses are character coordinates."""
    left = next(t for t, (a,b) in enumerate(offsets) if b > start and b > a)
    at = {}
    for t, (a,b) in enumerate(offsets[:left]):
        if b > a and DIGITS.fullmatch(s[a:b]):
            at.setdefault(a, (b, ids[t]))
    n, same, pool = 0, 0, []
    prefix = s[start:]
    for m in old.PAT.finditer(s):
        a, b = m.span()
        if b > start or b > offsets[left][0]:
            continue
        n += 1
        point = s.index('.', a, b)+1
        if s[a:point] != prefix:
            continue
        same += 1
        item = at.get(point)
        if item is not None and item[0] <= b:
            pool.append([a, b, item[1]])
    return n, same, pool


def trigger(prefix, start, tk, out):
    """Read only the observed character prefix, matching ID slice, and the native top at q."""
    enc = tk.encode(prefix, add_special_tokens=False)
    t = len(enc.ids)
    cut = len(prefix)
    row = dict(a=start, cut=cut, q=None, status='unaligned', pool=[],
               native=None, native_in_pool=False, native_digit=False,
               prior=None, same=None, align_reason=None)
    if t == 0 or enc.offsets[-1][1] != cut:
        row['align_reason'] = 'prefix_end'
    elif out['ids'][:t] != enc.ids:
        row['align_reason'] = 'ids'
    elif [tuple(v) for v in out['offsets'][:t]] != enc.offsets:
        row['align_reason'] = 'offsets'
    if row['align_reason']:
        return row
    prior, same, pool = prefix_sources(prefix, start, enc.ids, enc.offsets)
    best = out['best'][t-1]
    row.update(q=t-1, prior=prior, same=same, pool=pool, native=best,
               status='pool' if pool else 'no_prior' if not prior else 'no_match' if not same else 'no_piece',
               native_in_pool=any(k == best for a,b,k in pool),
               native_digit=bool(DIGITS.fullmatch(tk.decode([best], skip_special_tokens=False))))
    return row


def scan(s, tk, out):
    return [trigger(s[:m.end()], m.start(), tk, out) for m in PREFIX.finditer(s)]


def invalid_reason(s, cut):
    m = DIGITS.match(s, cut)
    if m is None:
        return 'no_digit'
    if len(m[0]) == 1:
        return 'one_digit'
    if re.match(r'\w', s[m.end():]):
        return 'word_tail'
    assert re.match(r'\.[0-9]', s[m.end():])
    return 'dot_digit'


def replay(j, data):
    """Reconstruct old pre proposal membership and top set after freezing all triggers."""
    s, out, spans, nums, idx, voc, _, _, _, z, dots, values, starts = data
    earlier = [k for k in nums if k < j and spans[k][4] < spans[j][3]]
    sources = [k for k in earlier if starts[k] == starts[j]]
    pool = [k for k in sources if k in dots]
    if j not in dots:
        return 'no_piece', [], []
    if not earlier:
        return 'no_prior', [], []
    if not sources:
        return 'no_match', [], []
    if not pool:
        return 'no_source_piece', [], []
    labels = [[*spans[k][:2], out['ids'][dots[k]]] for k in pool]
    logits = [float(z[idx[dots[j]-1],voc[k]]) for a,b,k in labels]
    maximum = max(logits)
    top = [k for k,v in zip(pool, logits) if maximum-v <= old.EPS]
    assert top
    return 'proposed', labels, top


def classify(rows, data):
    """Only this second pass can inspect suffixes and future-dependent sparse coverage."""
    s, out, spans, nums, idx, voc, _, _, _, z, dots, values, starts = data
    targets = {spans[j][0]: j for j in nums}
    counts = Counter(dict.fromkeys(COUNTS, 0))
    final = []
    for row in rows:
        start, cut, q = row['a'], row['cut'], row['q']
        aligned = q is not None
        pool = row['pool']
        native = row['native_in_pool']
        counts['prefixes'] += 1
        counts[row['status']] += 1
        counts['aligned'] += aligned
        counts['native_digit'] += row['native_digit']
        if pool:
            counts['native_in_pool' if native else 'native_out'] += 1
        # Projection availability depends on old offline scan. It cannot gate a trigger.
        pieces = sorted({v[2] for v in pool})
        projection, projected = None, []
        if pool:
            projection = q in idx and all(t in voc for t in pieces)
            counts['projection_available' if projection else 'projection_missing'] += 1
            if projection:
                logits = [float(z[idx[q], voc[t]]) for t in pieces]
                assert all(map(math.isfinite, logits))
                high = max(logits)
                projected = [t for t, v in zip(pieces, logits) if high-v <= old.EPS]
        j = targets.pop(start, None)
        post = dict(j=j, legal=j is not None, end=None, invalid=None, legacy=False,
                    legacy_reason=None, legacy_top=[], pool_repeat=None, native_repeat=None,
                    projection=projection, projected_ids=projected)
        if j is None:
            why = invalid_reason(s, cut)
            post.update(invalid=why, legacy_reason='not_legal')
            counts['invalid'] += 1
            counts['invalid_'+why] += 1
            counts['aligned_invalid' if aligned else 'unaligned_invalid'] += 1
            counts['pool_invalid'] += bool(pool)
            counts['native_invalid'] += native
            counts['native_digit_invalid'] += row['native_digit']
        else:
            assert spans[j][0] + len(starts[j]) == cut
            reason, old_pool, top = replay(j, data)
            post.update(end=spans[j][1], legacy=bool(top), legacy_reason=reason, legacy_top=top)
            counts['legal'] += 1
            counts['legal_aligned' if aligned else 'unaligned_legal'] += 1
            if top:
                counts['legacy'] += 1
                counts['legacy_aligned' if aligned else 'legacy_unaligned'] += 1
                compatible = aligned and dots[j] == q+1 and pool == old_pool
                counts['legacy_compatible' if compatible else 'legacy_diff'] += 1
                post['same_pool_and_cut'] = compatible
                if compatible:
                    assert projection and projected == sorted({out['ids'][dots[k]] for k in top})
            else:
                counts['legacy_'+reason] += 1
            if pool:
                repeat = [k for a,b,k in pool if s[a:b] == values[j]]
                post.update(pool_repeat=bool(repeat), native_repeat=row['native'] in repeat)
                counts['pool_legal'] += 1
                counts['pool_legal_no_legacy'] += not top
                counts['pool_legal_no_repeat'] += not repeat
                counts['native_legal'] += native
                counts['native_legal_no_repeat'] += native and row['native'] not in repeat
        final.append(dict(row, post=post))
    assert not targets and set(counts) == set(COUNTS)
    assert counts['prefixes'] == counts['aligned']+counts['unaligned'] == counts['invalid']+counts['legal']
    assert counts['aligned'] == sum(counts[k] for k in ('pool','no_prior','no_match','no_piece'))
    assert counts['pool'] == counts['pool_invalid']+counts['pool_legal']
    assert counts['pool'] == counts['projection_available']+counts['projection_missing']
    assert counts['native_in_pool'] == counts['native_invalid']+counts['native_legal']
    assert counts['legacy'] == counts['legacy_compatible']+counts['legacy_diff']
    return dict(counts=dict(counts), rows=final)


def process(path, tk):
    s = (path/'input.txt').read_bytes().decode()
    out = old.read(path/'output.json')
    assert old.sha(path/'input.txt') == path.name
    rows = scan(s, tk, out)
    seal = digest(rows)
    data = old.dat(path)
    assert data[0] == s and data[1] == out
    result = classify(rows, data)
    assert digest([{k:v for k,v in r.items() if k != 'post'} for r in result['rows']]) == seal
    return dict(hash=path.name, prefix_sha=seal, **result)


def main():
    assert __debug__ and len(sys.argv) == 1 and not Path('train').exists()
    tk = Tokenizer.from_file('tokenizer.json')
    tk.no_padding()
    tk.no_truncation()
    for path in sorted(Path('test').iterdir()):
        result = process(path, tk)
        old.put(Path('out')/(path.name+'.json'), result)
        print(path.name[:10], len(result['rows']), flush=True)


if __name__ == '__main__':
    main()
