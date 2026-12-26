"""BMJ 第86段的局部开发复核。只处理一段，使用既有解析或本地 UDPipe。
python -B check_bmj_mentions.py pmc.json paragraph.conllu wordnet.zip [tokenizer.json]
第二个参数也可传 english-ewt-ud-2.5-191206.udpipe，须先配置 ufal.udpipe 1.4.0.1。
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from sys import argv
from zipfile import ZipFile
import json
import re


def verified(file, sha):
    data = file.read_bytes()
    if sha256(data).hexdigest() != sha:
        raise ValueError("版本不符 " + str(file))
    return data


def parse(text, file):
    if file.suffix == ".udpipe":
        from ufal.udpipe import Pipeline, Model, ProcessingError
        verified(file, "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957")
        model = Model.load(str(file))
        pipe = Pipeline(model, "tokenize", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
        error = ProcessingError()
        data = pipe.process(text, error).encode()
        if error.occurred():
            raise RuntimeError(error.message)
    else:
        data = file.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(data).hexdigest() == "834959d3506530d5318454c87bf9bed69e72ed3798ead16c5042ae4449e3b53a"
    sents = [[l.split("\t") for l in g.splitlines() if l and l[0].isdigit()]
             for g in data.decode().strip().split("\n\n")]
    offsets, a = {}, 0
    for i, sent in enumerate(sents):
        for j, row in enumerate(sent, 1):
            assert str(j) == row[0]
            left = text.index(row[1], a)
            assert not text[a:left].strip()
            a = left + len(row[1])
            offsets[i, j] = left, a
    assert not text[a:].strip()
    return sents, offsets


def child(sent, h):
    return [r for r in sent if r[6] == str(h)]


def objheads(sents):
    for t, sent in enumerate(sents):
        for r in sent:
            if (r[7] == "obj" and r[3] == "NOUN" and
                    any(z[7] == "det" and "PronType=Dem" in z[5] for z in child(sent, r[0]))):
                yield t, r, sent[int(r[6])-1]


def wn_for_targets(fn, heads):
    """只读所指词条自身的派生边。其动词释义只取分号前第一段。"""
    targets = {r[2].lower().encode() for t, r, v in heads}
    out, ids = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    with ZipFile(fn) as z:
        for line in z.open("wordnet/data.noun"):
            if line.startswith(b" ") or not any(n in line for n in targets):
                continue
            arr = line.decode().split("|", 1)[0].split()
            stop = 4 + 2*int(arr[3], 16)
            words = arr[4:stop:2]
            for j in range(stop+1, stop+1+int(arr[stop])*4, 4):
                sym, idv, pos, idx = arr[j:j+4]
                if sym == "+" and pos == "v":
                    word = words[int(idx[:2], 16)-1]
                    if word.encode() in targets:
                        ids[idv].append((word, arr[0], int(idx[2:], 16)-1))
        for line in z.open("wordnet/data.verb"):
            key = line[:8].decode()
            if key not in ids:
                continue
            fields, gloss = line.decode().split("|", 1)
            a = fields.split()
            words = a[4:4+2*int(a[3], 16):2]
            for w, n, j in ids[key]:
                out[w][words[j]].append((n, key, "+"))
                for verb in re.findall("[a-z]+", gloss.lower().split(";")[0]):
                    out[w][verb].append((n, key, "gloss"))
    return out


def propose(sents, fn):
    heads = list(objheads(sents))
    words = wn_for_targets(fn, heads)
    for t, r, v in heads:
        meanings, objects, count = [], [], 0
        for i, sent in enumerate(sents[:t]):
            for a in sent:
                if a[3] != "VERB":
                    continue
                count += 1
                if a[2] in words[r[2]]:
                    meanings.append((i, int(a[0]), a[2], words[r[2]][a[2]]))
                if a[2] == v[2]:
                    objects.extend((i, int(a[0]), int(z[0]), z[2])
                                   for z in child(sent, a[0]) if z[7] == "obj")
        yield t, int(r[0]), r[2], v[2], count, meanings, objects


def coordinated(sents):
    for t, sent in enumerate(sents):
        by_head = defaultdict(list)
        for r in sent:
            if r[7] != "mark":
                continue
            pred = sent[int(r[6])-1]
            # EWT 这份输出未给 not 标 Polarity。两种入口均保留。
            neg = [int(c[0]) for c in child(sent, pred[0])
                   if "Polarity=Neg" in c[5] or (c[7] == "advmod" and c[2] == "not")]
            by_head[pred[6], r[2]].append((int(r[0]), int(pred[0]), neg))
        for (head, mark), group in by_head.items():
            if len(group) > 1:
                yield (t, int(head), mark, group)


def tokens(text, offsets, path):
    from tokenizers import Tokenizer
    verified(path, "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927")
    tok = Tokenizer.from_file(str(path))
    enc = tok.encode(text, add_special_tokens=False)
    assert len(enc.ids) == 373
    coords = {(1, 8): (26, 27), (2, 8): (43, 44), (5, 7): (142, 143), (5, 20): (156, 157),
              (5, 27): (163, 164), (5, 30): (166, 167), (5, 32): (168, 169),
              (7, 5): (261, 262), (8, 6): (280, 281), (8, 8): (282, 284),
              (10, 7): (328, 329), (11, 23): (371, 372)}
    for key, (left, right) in coords.items():
        a, b = offsets[key]
        assert (enc.char_to_token(a), enc.char_to_token(b-1)+1) == (left, right)
        print(key, text[a:b], (a, b), (left, right))
    # 字面替换的共同前缀，非等义或单属性干预保证。
    variants = []
    for change1, change2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        new = list(text)
        for do, j in [(change1, 7), (change2, 20)]:
            a, b = offsets[5, j]
            if do:
                assert text[a:b] == "not"
                new[a:b] = "now"
        ids = tok.encode("".join(new), add_special_tokens=False).ids
        assert len(ids) == len(enc.ids)
        assert [i for i, (a, b) in enumerate(zip(enc.ids, ids)) if a != b] == (
            [142]*change1 + [156]*change2)
        variants.append(tuple(ids))
    for h in (142, 143, 156, 157, 274, 284, 373):
        print("所见长度、不同前缀", h, len({row[:h] for row in variants}))
    # t 从零开始，用前 t 个位置预测 t 处的真实 token。
    for end in (157, 284, 373):
        count = sum(len({row[:h] for row in variants}) - 1 for h in range(end))
        assert count == {157: 14, 284: 395, 373: 662}[end]
        print("至不含、额外前缀读数", end, count)


def main():
    f, dep, fn, *other = map(Path, argv[1:])
    raw = verified(f, "7b2d271ad0a9fcd4c2ef7e3c77b9d7bf3b55d66c073bc03999cb4d1be59b416c")
    verified(fn, "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59")
    text = json.loads(raw)[0]["documents"][0]["passages"][86]["text"]
    sents, offsets = parse(text, dep)
    assert (len(text), len(sents), len(offsets)) == (2032, 12, 353)
    rows = list(propose(sents, fn))
    for item in rows:
        print(item)
    assert [r[:5] for r in rows] == [
        (2, 8, "strengthening", "achieve", 6), (8, 8, "procrastination", "overcome", 35),
        (11, 23, "role", "play", 44)]
    assert [[m[:3] for m in u[-2]] for u in rows] == [[(1, 8, "strengthen")], [(5, 32, "delay")], []]
    assert [u[-1] for u in rows] == [[(1, 12, 16, "goal")], [(5, 27, 30, "tendency")], []]
    assert rows[1][-2][0][-1] == [("05062370", "02642610", "gloss")]
    groups = list(coordinated(sents))
    assert groups == [(5, 2, "that", [(3, 8, [7]), (17, 21, [20])])]
    print("同一中心的重复从属标记", groups)
    if other:
        tokens(text, offsets, other[0])


if __name__ == "__main__":
    main()
