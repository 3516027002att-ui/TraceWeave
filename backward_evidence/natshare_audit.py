"""从已有 NatLang 原问句回溯原文和 token。默认只读比较，--write 仅写 natshare_results.json。"""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from random import Random
import json
import os
import sys
import tempfile
import psutil

P = psutil.Process()
P.nice(psutil.IDLE_PRIORITY_CLASS if os.name == 'nt' else 15)
P.cpu_affinity([P.cpu_affinity()[0]])
assert len(P.cpu_affinity()) == 1
if psutil.virtual_memory().available < 225 * 2**20:
    raise MemoryError('整机可用内存过低')

from natshare_native import Native, documents
from natbudget_wire import make, decode, line, header, queryline
from natrewrite_logic import Graph, split, query, order, bm25
from natrewrite_eval import align, extract, references, replay

D = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / 'openo1-proofext-181233-ba19'
FILES = {sp: CACHE / ('OWA-NatLang-meta-' + sp + '.jsonl') for sp in ('dev', 'test')}
OUT = D / 'natshare_results.json'
SEED = 'natbudget-20261218-v1'
LOADS = (1, 4, 8, 12, 'all')


def load(name):
    return json.loads((D/name).read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def files():
    h = load('natrelation_results.json')['files']
    for name in ['natrewrite_logic.py', 'natrewrite_eval.py', 'natrewrite_model.json',
                 'natbudget_wire.py', 'natbudget_audit.py', 'proofext_logic.py',
                 'natbudget_audit_dev.json', 'natbudget_audit_test.json']:
        assert h[name] == digest(D/name), name
    out = {}
    for sp, path in FILES.items():
        source = load('natbudget_audit_' + sp + '.json')
        assert source['seed'] == SEED and source['source']['sha256'] == digest(path)
        out[path.name] = digest(path)
    for name in ['natshare_audit.py', 'natshare_native.py', 'natrewrite_logic.py', 'natrewrite_eval.py',
                 'natrewrite_model.json', 'proofext_logic.py', 'natbudget_wire.py', 'natbudget_audit.py',
                 'natbudget_once_test.json', 'natbudget_once_dev.json', 'natbudget_audit_dev.json',
                 'natbudget_audit_test.json', 'natrelation_results.json']:
        out[name] = digest(D/name)
    return out


class Search:
    """沿结论或无向关联取候选规则，再按正向语义推导。每个主体内每条规则只取一次。"""
    def __init__(self, graph):
        self.g = graph
        self.adj = defaultdict(list)
        self.roots = defaultdict(lambda: defaultdict(list))
        for i, (kind, key, values) in enumerate(graph.units):
            if kind == 'rule':
                for a in sorted(values | {key}):
                    self.adj[a].append(i)
            elif kind == 'fact':
                for a in values:
                    self.roots[key][a].append(i)

    def cone(self, who, goals, undirected):
        entries = self.adj if undirected else self.g.heads
        worklist = list(goals)
        expanded, rules = set(), set()
        links = 0
        for a in worklist:
            if a in expanded:
                continue
            expanded.add(a)
            if a in self.roots[who]:
                continue
            for i in entries.get(a, ()):
                links += 1
                if i in rules:
                    continue
                rules.add(i)
                _, head, body = self.g.units[i]
                worklist.extend(sorted(body | {head} if undirected else body))
        return rules, links

    def prove(self, who, rules):
        """与冻结方法同序择优。保存原文来源、父结点、规则与事实归属。"""
        proofs = {}
        for a, choices in self.roots[who].items():
            i = min(choices, key=lambda j:(len(self.g.groups[j]), self.g.groups[j]))
            proofs[a] = 0, self.g.groups[i], i, ()
        evaluations = 0
        while True:
            extra = {}
            for j in sorted(rules):
                _, head, body = self.g.units[j]
                if head in proofs:
                    continue
                evaluations += 1
                if not all(a in proofs for a in body):
                    continue
                src = set(self.g.groups[j])
                for a in body:
                    src.update(proofs[a][1])
                proposal = (max(proofs[a][0] for a in body)+1, tuple(sorted(src)), j, tuple(sorted(body)))
                old = extra.get(head)
                if old is None or (len(src), proposal[1], j) < (len(old[1]), old[1], old[2]):
                    extra[head] = proposal
            if not extra:
                break
            proofs.update(extra)
        return proofs, evaluations

    def walk(self, who, target, proofs):
        if target not in proofs:
            return set(), set(), ()
        todo, nodes, rule_reads, parts = [target], set(), set(), set()
        for a in todo:
            if (who,a) in nodes:
                continue
            nodes.add((who,a))
            depth, _, i, body = proofs[a]
            parts.update(self.g.groups[i])
            if body:
                assert all(proofs[u][0] < depth for u in body)
                rule_reads.add((who,i))
                todo.extend(body)
        assert tuple(sorted(parts)) == proofs[target][1]
        return nodes, rule_reads, tuple(sorted(parts))


def infer(search, items, directed):
    data = []
    for who, a, sign in items:
        cone, links = search.cone(who, [a], not directed)
        proofs, tests = search.prove(who, cone)
        ans = search.walk(who, a, proofs)
        assert (proofs[a][:2] if a in proofs else None) == search.g.prove((who,a,sign))
        data.append((cone, links, tests, ans))
    return data


def combine(search, items, individual, directed, ct):
    grouped = defaultdict(list)
    reads = set()
    rule_templates = set()
    for (s,a,_), (cone, links, tests, _) in zip(items, individual, strict=True):
        ct.update(individual_rules=len(cone), individual_links=links, individual_tests=tests)
        grouped[s].append(a)
    for s, targets in grouped.items():
        pool, links = search.cone(s, targets, not directed)
        separate = set().union(*(row[0] for who,row in zip(items,individual) if who[0] == s))
        assert separate == pool
        proofs, tests = search.prove(s, pool)
        for item, row in zip(items, individual):
            if item[0] == s:
                assert search.walk(s,item[1],proofs) == row[3]
        reads.update((s,i) for i in pool)
        rule_templates.update(pool)
        ct.update(shared_links=links, shared_tests=tests)
    ct.update(shared_rules=len(reads), source_templates=len(rule_templates), subject_runs=len(grouped))
    return reads


def score(q, item, chosen, official, parts, weights, cache):
    key = chosen, item[:2]
    if key not in cache:
        retained = frozenset(chosen)
        claim = False
        if retained:
            graph = Graph(split(' '.join(parts[i].text for i in chosen)), weights)
            claim = bool(graph.prove(item))
        formal = item[1] in replay(official, retained, item[0])
        cache[key] = claim, formal
    claim, formal = cache[key]
    known = q['answer'] != 'Unknown'
    covered = any(x <= frozenset(chosen) for x in references(q, official))
    assert not covered or formal
    return dict(proved=int(known), unknown=int(not known), covered=int(known and covered),
                formally_entailed=int(known and formal), surface_proved=int(claim and known),
                strict=int(known and formal and covered and claim), spurious=int(not known and claim),
                answered=int(claim), no_evidence=int(not chosen), uncovered_claim=int(claim and not covered))


def budget_baseline(graph, item, slots, prices):
    """按同一问题有向证据行的双上限，贪心装入无向排序的原文片段。"""
    if not slots:
        return ()
    cap1, cap2 = map(sum, zip(*(prices[i] for i in slots)))
    cap1 += len(slots)
    cap2 += 2*len(slots)
    selected = []
    for i in order(graph, item, 'undirected', bm25(graph.parts, item)):
        n,b = prices[i]
        if n+1 <= cap1 and b+2 <= cap2:
            cap1 -= n+1
            cap2 -= b+2
            selected.append(i)
    return tuple(sorted(selected))


def packet_cost(text, parts, questions, plan, prices, native, duplicated):
    masks = [sum(1<<j for j in src) for src in plan]
    packet = make(text, parts, questions, masks, duplicated)
    n,b = native.verify(packet)
    fingerprint, records, qs, seen = decode(packet)
    assert fingerprint == sha256(text.encode()).hexdigest() and qs == questions and seen == plan
    for name,(lo,hi,s) in records.items():
        assert s == text[lo:hi] == parts[ord(name)-65].text
    baseline = header(text) + ''.join(queryline(i,q,0) for i,q in enumerate(questions))
    fn,fb = native.size(baseline)
    all_rows = [i for nodes in plan for i in nodes]
    sources = all_rows if duplicated else sorted(set(all_rows))
    assert n == fn + sum(prices[i][0] for i in sources) + len(all_rows)
    assert b == fb + sum(prices[i][1] for i in sources) + 2*len(all_rows)
    return n,b,fn,fb


def vint(x):
    assert x >= 0
    out = bytearray()
    while x > 127:
        out.append((x & 127) | 128)
        x >>= 7
    out.append(x)
    return bytes(out)


def field(s):
    b = s.encode('utf8')
    return vint(len(b)) + b


def unpack_binary(packet, source=None):
    """本地模式从原生 token 对应的字符串表还原，独立模式仅从报文解码。"""
    f = BytesIO(packet)
    def take(n):
        b = f.read(n)
        assert len(b) == n
        return b
    def uint():
        n = 0
        for j in range(10):
            b = take(1)[0]
            n |= (b & 127) << (7*j)
            if b < 128:
                return n
        raise ValueError('无效整数')
    def string():
        return take(uint()).decode('utf8')
    def record():
        begin, length, left, right = uint(), uint(), uint(), uint()
        if source is None:
            text = string()
        else:
            assert 0 < length <= len(source) - begin
            s = ''.join(source[begin:begin+length])
            assert left + right < len(s)
            text = s[left:len(s)-right]
        return begin, length, left, right, text
    mode = take(4)
    digest0 = take(32)
    questions = [string() for _ in range(uint())]
    if mode == b'NS1F':
        result = string()
        assert sha256(result.encode()).digest() == digest0
    else:
        assert (source is None) == (mode in (b'NS1S',b'NS1D'))
        if source is not None:
            assert sha256(''.join(source).encode()).digest() == digest0
        if mode in (b'NS1S',b'NS1I'):
            table = [record() for _ in range(uint())]
            result = []
            for q in questions:
                mask = uint()
                assert mask.bit_length() <= len(table)
                result.append(tuple(v for j,v in enumerate(table) if (1<<j) & mask))
        else:
            assert mode in (b'NS1R',b'NS1D')
            result = [tuple(record() for _ in range(uint())) for q in questions]
    assert f.read() == b''
    return digest0, questions, result


def binary_cost(text, parts, questions, plan, spans, source, ct):
    """同一二进制外壳。I/R 只传索引，S/D 另含证据，F 另含全文。"""
    digest0 = sha256(text.encode()).digest()
    head = digest0 + vint(len(questions)) + b''.join(map(field,questions))
    unique = sorted({i for chosen in plan for i in chosen})
    slots = {v:k for k,v in enumerate(unique)}
    records = {}
    codes = {}
    for i in unique:
        a,b,lo,hi = spans[i]
        left,right = parts[i].span[0]-lo,hi-parts[i].span[1]
        records[i] = a,b-a,left,right,parts[i].text
        codes[i] = b''.join(map(vint,records[i][:4]))
    rows = [tuple(records[i] for i in chosen) for chosen in plan]
    lookup = b''.join(vint(sum(1 << slots[i] for i in s)) for s in plan)
    # 如果调用方只有原文，直接用 UTF-8 区间避免提前分词。当前语料是 ASCII。
    assert text.isascii()
    addr = {i:vint(parts[i].span[0])+vint(len(parts[i].text)) for i in unique}
    rawindex = vint(len(unique))+b''.join(addr.values())+lookup
    stream = BytesIO(rawindex)
    def nextnum():
        value = 0
        for shift in range(0,70,7):
            (b,) = stream.read(1)
            value |= (b & 127)<<shift
            if b < 128:
                return value
        raise ValueError('越界')
    ranges = [(nextnum(),nextnum()) for _ in range(nextnum())]
    for row in plan:
        mask = nextnum()
        assert mask.bit_length() <= len(ranges)
        read = tuple((start,text[start:start+length]) for j,(start,length) in enumerate(ranges) if mask & (1<<j))
        assert read == tuple((parts[i].span[0],parts[i].text) for i in row)
    assert stream.read() == b''
    def dat(i,embedded):
        return codes[i] + (field(parts[i].text) if embedded else b'')
    packets = {b'NS1F':field(text)}
    for embedded,dup,share in ((False,b'NS1R',b'NS1I'),(True,b'NS1D',b'NS1S')):
        packets[dup] = b''.join(vint(len(s))+b''.join(dat(i,embedded) for i in s) for s in plan)
        packets[share] = vint(len(unique)) + b''.join(dat(i,embedded) for i in unique) + lookup
    for mode, body in packets.items():
        src = source if mode in (b'NS1I',b'NS1R') else None
        got = unpack_binary(mode + head + body,src)
        assert got == (digest0, questions, text if mode == b'NS1F' else rows)
    fixed = 4 + len(head)
    repeated,shared = len(packets[b'NS1R']),len(packets[b'NS1I'])
    full, send = len(packets[b'NS1F']),len(packets[b'NS1S'])
    ct.update(fixed_bytes=fixed, index_repeated=repeated, index_shared=shared,
              byte_index_shared=len(rawindex), byte_local_shared=fixed+len(rawindex),
              table_bytes=shared-len(lookup), lookup_bytes=len(lookup),
              local_repeated=fixed+repeated, local_shared=fixed+shared,
              embedded_repeated=fixed+len(packets[b'NS1D']), embedded_shared=fixed+send,
              embedded_sources=send-shared, full=fixed+full,
              shared_index_cheaper=int(shared < repeated), embedded_cheaper=int(send < full),
              indexed_full=fixed+full+shared)


def aggregate(text, graph, qs, plan, prices, spans, native, acc):
    parts = graph.parts
    queries = [v['question'] for v in qs]
    u = set()
    cum = byte = uses = 0
    for src in plan:
        cum += sum(spans[i][1]-spans[i][0] for i in src)
        byte += sum(len(parts[i].text.encode()) for i in src)
        uses += len(src)
        u.update(src)
    once = sum(spans[i][1]-spans[i][0] for i in u)
    unique_b = sum(len(parts[i].text.encode()) for i in u)
    n,b,fn,fb = packet_cost(text,parts,queries,plan,prices,native,True)
    y,z,tn,tb = packet_cost(text,parts,queries,plan,prices,native,False)
    assert (tn,tb) == (fn,fb) and y <= n and z <= b
    acc.update(repeated_fragments=uses, unique_fragments=len(u), original_ids_repeated=cum,
               original_ids_once=once, original_bytes_repeated=byte, original_bytes_once=unique_b,
               repeated_ids=n, repeated_bytes=b, shared_ids=y, shared_bytes=z,
               fixed_ids=fn, fixed_bytes=fb, repeated_mapping_ids=uses, mapping_bytes=uses*2)
    return y,z


def source_ancestors(items, individual, spans, graph, ct):
    nodes, instanced, per_subject, all_parts = set(), set(), set(), set()
    for (s,a,_), (_,_,_,(path,rules,chosen)) in zip(items, individual, strict=True):
        ct.update(ancestors_separate=len(path), proof_rules_separate=len(rules))
        nodes.update(path)
        instanced.update(rules)
        per_subject.update((s,i) for i in chosen)
        all_parts.update(chosen)
    all_rules = {i for _,i in instanced}
    assert all(all(x in all_parts for x in graph.groups[i]) for i in all_rules)
    ct.update(ancestors_shared=len(nodes), proof_rules_shared=len(instanced),
              proof_rule_sources=len(all_rules), subject_fragments=len(per_subject),
              subject_token_ids=sum(spans[i][1]-spans[i][0] for _,i in per_subject))


def forward_control(parts, model, items, direct, ct):
    """复用前一轮冻结的正向闭包及直接命中/无结论短路。"""
    for method in ('indexed','routed'):
        g = Graph(parts,model)
        for item,row in zip(items,direct,strict=True):
            ans = g.prove(item,method)
            assert (ans[1] if ans else ()) == row[3][2]
        for key,value in g.op.items():
            ct[method+'_'+key] += value


def local_token_check(native, text, parts, spans, ct):
    """只给选中的句子取一个左邻空格，不预分词其余原文。完整序列仅作核验。"""
    full = native.ids(text)
    windows = []
    for part,(a,b,lo,hi) in zip(parts,spans,strict=True):
        start,end = part.span
        left = start-int(start > 0 and text[start-1] == ' ')
        window = text[left:end]
        count,nbytes = native.verify(window)
        assert native.ids(window) == full[a:b] and lo == left and hi == end
        bare = native.ids(part.text)
        ct.update(local_exact=1, bare_mismatch=int(bare != full[a:b]),
                  bare_different_length=int(len(bare)!=b-a))
        windows.append((count,nbytes))
    return windows


def example(text, graph, spans, items, rows, names):
    uses = Counter(i for _,_,_,(_,_,parts) in rows for i in parts)
    shared = sorted(i for i,n in uses.items() if n>1)
    multi = [i for i in shared if len({s for (s,a,sign),z in zip(items,rows) if i in z[3][2]})>1]
    if not multi:
        return None
    idx = multi[0]
    source = graph.parts[idx]
    return dict(part=idx, raw=source.text, char_span=source.span, token_span=spans[idx][:2],
        decoded_char_span=spans[idx][2:], queries=[dict(question=names[k]['question'], pieces=row[3][2],
             subject=items[k][0], target=items[k][1]) for k,row in enumerate(rows) if idx in row[3][2]],
        clauses=[dict(pieces=g, role=t, key=k, attrs=sorted(v)) for g,(t,k,v) in zip(graph.groups,graph.units)
                 if any(i in r[3][2] for r in rows if idx in r[3][2] for i in g)])


def collect(sp, model, native):
    totals = {str(k): defaultdict(Counter) for k in LOADS}
    totals0, chosen, trace = Counter(), {}, sha256()
    previous = load('natbudget_audit_' + sp + '.json')['cells']['middle']['distinct12']['full']
    previous2 = load('natbudget_once_' + sp + '.json')['counts']['distinct12_middle_pool']
    actual = load('natrelation_results.json')[sp]
    for doc in documents(FILES[sp]):
        text = doc['theory']
        parts = split(text)
        graph = Graph(parts,model)
        search = Search(graph)
        spans = native.spans(text,parts)
        windows = local_token_check(native,text,parts,spans,totals0)
        source = tuple(native.short.decode([i],skip_special_tokens=False) for i in
                       native.short.encode(text,add_special_tokens=False).ids)
        assert ''.join(source) == text
        prices = [native.verify(line(p,i)) for i,p in enumerate(parts)]
        qs = list(doc['questions'].values())
        Random(SEED+doc['id']).shuffle(qs)
        uniq = {}
        for q in qs:
            item = query(q['question'])
            uniq.setdefault(item[:2], (item,q))
        items, qs = map(list, zip(*uniq.values()))
        assert 12 <= len(items) <= 26
        direct = infer(search, items, True)
        undirected = infer(search, items, False)
        assert all(a[3] == b[3] and a[0] <= b[0] for a,b in zip(direct,undirected))
        plan = [x[3][2] for x in direct]
        baseline = [budget_baseline(graph,t,ss,prices) for t,ss in zip(items,plan)]
        # 正文有向与无向选择结束后才读取外部标签。
        units,_,report = align(doc,parts)
        assert report['valid']
        official = extract(doc,units)
        assert len(official) == len(doc['triples'])+len(doc['rules'])
        scores, ctrls, cache = [], [], {}
        for q,t,a,b in zip(qs,items,plan,baseline,strict=True):
            scores.append(score(q,t,a,official,parts,model,cache))
            ctrls.append(score(q,t,b,official,parts,model,cache))
        totals0.update(docs=1, raw_segments=len(parts), rules=len(graph.rules),
                       raw_ids=len(native.ids(text)), raw_bytes=len(text.encode()), distinct=len(items),
                       id_left_space=sum(a<part.span[0] for (_,_,a,_),part in zip(spans,parts)))
        twelve = [q['question'] for q in qs[:12]]
        base = header(text) + ''.join(queryline(i,q,0) for i,q in enumerate(twelve))
        fixed_ids, fixed_bytes = native.verify(base)
        full = 'EV3' + header(text)[3:] + 'T ' + text + '\n' + ''.join(queryline(i,q,0) for i,q in enumerate(twelve))
        n,b = native.verify(full)
        totals0.update(fixed_ids=fixed_ids, fixed_bytes=fixed_bytes, full_ids=n, full_bytes=b,
                       cost_all_rows_ids=fixed_ids + sum(x[0] for x in prices))
        for k in LOADS:
            n = len(items) if k == 'all' else k
            ct = totals[str(k)]
            forward_control(parts,model,items[:n],direct[:n],ct['forward'])
            unique = {i for row in plan[:n] for i in row}
            ct['local_bpe'].update(full_once=len(source), full_for_each=n*len(source),
               local_input_bytes=sum(windows[i][1] for i in unique),
               local_ids=sum(windows[i][0] for i in unique), sources=len(unique))
            a = combine(search, items[:n], direct[:n], True, ct['directed_search'])
            z = combine(search, items[:n], undirected[:n], False, ct['undirected_search'])
            assert a <= z
            source_ancestors(items[:n], direct[:n], spans, graph, ct['ancestors'])
            mn,mb = aggregate(text,graph,qs[:n],plan[:n],prices,spans,native,ct['directed_wire'])
            binary_cost(text,parts,[q['question'] for q in qs[:n]],plan[:n],spans,source,ct['binary'])
            un,ub = aggregate(text,graph,qs[:n],baseline[:n],prices,spans,native,ct['undirected_wire'])
            base_n,base_b = native.verify('EV3'+header(text)[3:]+'T '+text+'\n'+
                                    ''.join(queryline(i,q['question'],0) for i,q in enumerate(qs[:n])))
            ct['full_wire'].update(ids=base_n, nbytes=base_b, shorter_ids=int(mn<base_n), shorter_bytes=int(mb<base_b))
            ct['counts'].update(docs=1, queries=n, distinct_subjects=len({x[0] for x in items[:n]}),
                          complete_same=int(plan[:n]==baseline[:n]), full_rule_index=len(graph.rules),
                          directed_more_shared_ids=int(mn>un), directed_more_shared_bytes=int(mb>ub))
            for method,sc in [('directed', scores), ('undirected', ctrls)]:
                for r in sc[:n]:
                    ct[method].update(r)
            for i,(item,res,s) in enumerate(zip(items[:n],direct[:n],scores[:n])):
                by = ct['proved_search' if s['proved'] else 'unknown_search']
                by.update(queries=1, independent_rules=len(res[0]), independent_tests=res[2],
                          proved=int(bool(res[3][2])), proof_rules=len(res[3][1]))
            if k == 8 and 'shared' not in chosen and all(z['strict'] or z['unknown'] for z in scores[:n]):
                ex = example(text,graph,spans,items[:n],direct[:n],qs[:n])
                if ex:
                    chosen['shared'] = dict(id=doc['id'], **ex)
        for typ, criterion in [('missing',lambda s:s['proved'] and not s['strict']),
                               ('spurious',lambda s:s['spurious'])]:
            if typ in chosen:
                continue
            for q,t,s,p in zip(qs,items,scores,plan):
                if criterion(s):
                    chosen[typ] = dict(id=doc['id'], question=q['question'], result=s, fragments=p,
                        official_sets=sorted(sorted(x) for x in references(q,official)))
                    break
        trace.update(json.dumps([doc['id'], items, plan, baseline, spans, scores, ctrls],
                                sort_keys=True, separators=(',',':')).encode())
        if totals0['docs']%50 == 0:
            assert P.memory_info().rss < 90 * 2**20 and psutil.virtual_memory().available > 180 * 2**20
    for k,v in [('fixed_ids','fixed_ids'),('fixed_bytes','fixed_bytes'),('full_ids','ids'),('full_bytes','wire_bytes')]:
        assert totals0[k] == previous[v], (k, totals0[k],previous[v])
    assert totals0['cost_all_rows_ids'] == previous2['original_units_tokenized'] - previous2['native_ids']
    for k in LOADS:
        c = totals[str(k)]
        assert c['local_bpe']['local_ids']==c['directed_wire']['original_ids_once']
        assert c['local_bpe']['sources']==c['directed_wire']['unique_fragments']
        oracle = actual['errors']['distinct_all' if k=='all' else 'natbudget_k'+str(k)]
        assert c['counts']['queries']==oracle['n']
        assert c['directed']['proved']==oracle['proved'] and c['directed']['unknown']==oracle['unknown']
        assert c['directed']['no_evidence'] == oracle['unknown']+oracle['lost']-oracle['spurious']
        for f in ('ids','bytes'):
            assert c['undirected_wire']['repeated_'+f] <= c['directed_wire']['repeated_'+f]
    return dict(base=totals0, by_load=totals, illustrations=chosen, trace_sha256=trace.hexdigest())


def main():
    if not __debug__:
        raise RuntimeError('必须启用 Python 断言')
    hashes = files()
    native = Native(FILES.values())
    model = load('natrewrite_model.json')['model']
    out = dict(files=hashes, native=native.meta, seed=SEED, scope='已见 NatLang，只计运算次数和成本，固定正文与逐问证据。')
    for sp in FILES:
        out[sp] = collect(sp,model,native)
        print(sp,out[sp]['base'],flush=True)
    encoded = json.dumps(out,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
    if sys.argv[1:] == ['--write']:
        OUT.write_text(encoded, encoding='utf8')
    elif not sys.argv[1:]:
        assert OUT.read_text(encoding='utf8') == encoded
    else:
        raise ValueError('默认只读核验。--write 仅写本实验结果。')
    peak = getattr(P.memory_info(),'peak_wset',P.memory_info().rss)
    assert peak < 90*2**20
    print('核验通过，工作集峰值 MiB', round(peak/2**20,2), '处理器',P.cpu_affinity())


if __name__ == '__main__':
    main()
