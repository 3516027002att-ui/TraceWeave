"""静态读取两版正文与四条改号指令。Python 3.12、BeautifulSoup。
python -B check_changes.py old.html changes.md [new.html] [tokenizer.json]
指定材料和句型的开发检查。不能用于法律解释或任意版本合并。
"""
import hashlib
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize
from bs4 import BeautifulSoup


def cn(n):
    digits = "零一二三四五六七八九"
    if n >= 100:
        tens, unit = divmod(n-100, 10)
        return "一百" + (digits[tens] + "十" if tens else ("零" if unit else "")) + (digits[unit] if unit else "")
    if n < 10:
        return digits[n]
    return ("" if n < 20 else digits[n // 10]) + "十" + (digits[n % 10] if n % 10 else "")


CH = {cn(n): n for n in range(1, 151)}
NUM = r"[一二三四五六七八九十百零]+"
ARTICLE = re.compile(f"第({NUM})条(.*)")
ITEM = re.compile(rf"\(({NUM})\)(.*)")
SECTION = re.compile(f"第({NUM})节(.*)")
HASH = "feac97c663c6361b2ead1f0c2dfc6596401bd7f3ca0e06e68733426ff16c7480"


def compact(x):
    return re.sub(r"\s+", "", normalize("NFKC", x))


def paragraphs(path):
    page = BeautifulSoup(path.read_bytes().decode("utf-8"), "html.parser")
    return [compact(p.get_text()) for p in page.select("p") if p.get_text(strip=True)]


def one(xs):
    if len(xs) != 1:
        raise ValueError(f"期望唯一段落，得到 {len(xs)} 处")
    return xs[0]


def subitems(paras, article):
    first = one([i for i, s in enumerate(paras) if s.startswith("第" + cn(article) + "条")])
    records = {}
    for line in paras[first+1:]:
        m = ITEM.fullmatch(line)
        if not m:
            break
        k = CH[m[1]]
        assert k == len(records) + 1
        records[k] = m[2]
    return records


def tail(paras, first, last, *, first_pass=False):
    start = one([i for i, s in enumerate(paras) if s.startswith("第" + cn(first) + "条")])
    result = {}
    for s in paras[start:]:
        if re.match(f"第{NUM}(节|章)", s):
            continue
        m = ARTICLE.fullmatch(s)
        if m:
            k = CH[m[1]]
            assert k == first + len(result)
            result[k] = m[2]
        elif k < last or not first_pass:
            result[k] += s
    assert list(result) == list(range(first, last + 1))
    return result


def body(rows):
    # 本文两个指定版本都以这条独段条文结尾，剔除网页页脚。
    i = one([i for i, s in enumerate(rows) if re.fullmatch(f"第{NUM}条中华人民共和国首都是北京。", s)])
    return rows[:i+1]


def predict(old, f, *, first_pass=False, infer=False):
    if hashlib.sha256(f.read_bytes()).hexdigest() != HASH:
        raise ValueError("修正案转录本版本不符")
    lines = [compact(s) for s in f.read_text(encoding="utf-8").splitlines() if s.strip()]
    if infer:
        # 在目标反查之前，删除每条“相应改为”所在的整段编号指令。
        lines = [re.sub(r'[,，]第[^,，。]*相应改为.*$', '', s)
                 for s in lines if not s.startswith("第七节相应改为")]
        assert all("相应改为" not in s for s in lines if s.startswith(("第四十一条","第四十二条","第四十四条","第五十二条")))
    predicted, touched = {}, []
    for k in (41, 42, 44):
        line = one([s for s in lines if s.startswith("第" + cn(k) + "条宪法")])
        art = CH[re.search(f"宪法第({NUM})条", line)[1]]
        ins = re.search(rf'增加一项,作为第({NUM})项"\(({NUM})\)([^"]+)"', line)
        assert ins and ins[1] == ins[2]
        slot = CH[ins[1]]
        rows = subitems(old, art)
        if infer:
            assert not line[ins.end():]
            new = {i + int(i >= slot): val for i, val in rows.items()}
        else:
            before, after = line[ins.end():].split("相应改为")
            src, dst = [[CH[n] for n in re.findall(f"第({NUM})项", s)] for s in (before, after)]
            assert src == [slot, len(rows)] and dst == [slot+1, len(rows)+1]
            assert ("至" in before and "至" in after) or len(rows) == slot + 1
            move = dict(zip(range(src[0], src[1]+1), range(dst[0], dst[1]+1), strict=True))
            new = {move.get(i, i): val for i, val in rows.items()}
        new[slot] = ins[3] + ";"
        replace = re.search(rf'第({NUM})项"\(({NUM})\)([^"]+)"修改为"\(({NUM})\)([^"]+)"', line)
        if replace:
            assert replace[1] == replace[2] == replace[4]
            j = CH[replace[1]]
            assert j < slot and new[j] == replace[3] + ";"
            new[j] = replace[5] + ";"
            touched.append((art, j))
        assert sorted(new) == list(range(1, len(rows)+2))
        predicted[art] = new
        if not (infer or first_pass):
            print(f"第 {art} 条", "增项", slot, "原位内容移至", slot+1,
              "迁移项数", len(rows)+1-slot, "原位旧内容", rows[slot][:17])
    assert touched == [(67, 6)]
    head = one([i for i, x in enumerate(lines) if x.startswith("第五十二条宪法")])
    ending = lines[-1]
    sec = re.search(rf'作为第({NUM})节"([^"]+)"', lines[head])
    new_section = CH[sec[1]]
    assert lines[head+1] == f"第{sec[1]}节{sec[2]}"
    source_section, target_section = ((new_section, new_section+1) if infer else
                                      [CH[x] for x in re.findall(f"第({NUM})节", ending)])
    assert new_section == source_section and target_section == source_section+1
    old_header = one(list({s for s in old if s.startswith(f"第{sec[1]}节")}))
    sections = {new_section: sec[2], target_section: SECTION.fullmatch(old_header)[2]}
    i, j = [CH[x] for x in re.findall(f"第({NUM})条", lines[head].split("宪法")[1])]
    if infer:
        a, b = i, CH[ARTICLE.fullmatch(old[-1])[1]]
        c, d = j+1, b+(j-i+1)
    else:
        a, b, c, d = [CH[x] for x in re.findall(f"第({NUM})条", ending)]
    assert a == i and c-a == d-b == j-i+1
    add = tail(lines[head+1:] if infer else lines[head+1:-1], i, j, first_pass=first_pass)
    earlier = tail(old, a, b)
    predicted_tail = {**add, **{n+(c-a): body for n, body in earlier.items()}}
    assert list(predicted_tail) == list(range(i, d+1))
    if not (infer or first_pass):
        print("两节", sections, "新增", (i, j), "旧条迁移", (a, b), "到", (c, d))
        print("旧条到新条", [(n, n+c-a, earlier[n][:21]) for n in (a, b-2, b)])
    return predicted, sections, predicted_tail, lines[head:]


def fingerprint(out):
    data = tuple(tuple(sorted(d.items())) for d in [*out[0].values(), out[1], out[2]])
    return hashlib.sha256(repr(data).encode()).hexdigest()


def tok_test(f, tokenizer):
    from tokenizers import Tokenizer
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927":
        raise ValueError("分词器修订不符")
    tok = Tokenizer.from_file(str(tokenizer))
    raw = f.read_text(encoding="utf-8")
    block = raw[raw.index("　　第五十二条"):].strip()
    e = tok.encode(block, add_special_tokens=False)
    assert (len(block), len(e.ids)) == (573, 291)
    for word, expected in [
        ("第七节", [(14, 16), (38, 40), (269, 271)]),
        ("第一百二十三条", [(26, 29), (46, 49), (276, 279)]),
        ("相应改为", [(271, 273), (282, 284)]),
        ("监察机关办理", [(241, 244)]),
    ]:
        spans = []
        for m in re.finditer(word, block):
            ids = [i for i, (a, b) in enumerate(e.offsets) if b > m.start() and a < m.end()]
            spans.append((min(ids), max(ids) + 1))
        assert spans == expected
        print(word, spans)


def check(oldfile, changes, newfile=None, tokenizer=None):
    old = body(paragraphs(oldfile))
    out = predict(old, changes)
    first = predict(old, changes, first_pass=True)
    guessed = predict(old, changes, infer=True)
    assert fingerprint(first) == "37b938700508b821ec258a845d6057b2ce2d453392e7b8bccb687f7abdb2cd4b"
    assert fingerprint(out) == "f8c726a32faf20d4ac8789d016c2d1334f88aa01c6d902813c659847cdc39d63"
    assert out[:3] == guessed[:3]
    print("删去明示改号指令，按插入后保序顺推，预测仍相同")
    if tokenizer:
        tok_test(changes, tokenizer)
    if newfile is None:
        return
    new = body(paragraphs(newfile))
    actual_items = {art: subitems(new, art) for art in out[0]}
    actual_tail = tail(new, 123, 143)
    assert [i for i, v in actual_tail.items() if first[2][i] != v] == [127]
    assert actual_tail[127].startswith(first[2][127]) and "监察机关办理" not in first[2][127]
    assert out[0] == actual_items and actual_tail == out[2]
    for section, heading in out[1].items():
        label = f"第{cn(section)}节{heading}"
        assert new.count(label) == 2
        assert any(s == label and new[i+1].startswith("第" + cn(123 if section == 7 else 128) + "条")
                   for i, s in enumerate(new))
    # 从正文反向按内容配对，独立于指令指定的位移。去掉了标题编号，句末标点仍然保留。
    moved = 0
    for art, current in actual_items.items():
        before = subitems(old, art)
        for pos, line in before.items():
            ids = [n for n, val in current.items() if val == line]
            if (art, pos) == (67, 6):
                assert not ids
                continue
            dest = one(ids)
            assert dest == pos + int(pos >= {62: 7, 63: 4, 67: 11}[art])
            moved += int(dest != pos)
    earlier = tail(old, 123, 138)
    for pos, line in earlier.items():
        assert one([n for n, v in actual_tail.items() if v == line]) == pos + 5
    assert moved == 22
    print("比对 44 项、21 条、2 节标题。首遍漏 127 条第二款，修正后全部相符。按内容反查 22 项、16 条迁移")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (3, 4, 5):
        raise SystemExit("请启用断言。用法 check_changes.py old.html changes.md [new.html] [tokenizer.json]")
    check(*map(Path, argv[1:]))
