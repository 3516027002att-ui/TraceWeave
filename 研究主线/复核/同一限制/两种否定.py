"""麦迪逊第十篇，重放旧检查并核对给定的反例。只用标准库，不覆盖旧记录。"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
D = HERE.parent / "立论与回顾"


def load(rel):
    return json.loads((D / rel).read_bytes())


def check(index, rel):
    digest = hashlib.sha256((D / rel).read_bytes()).hexdigest()
    assert digest == load(index + ".json")["files"][rel], rel
    return digest


def unique_address(s, sub):
    assert s.count(sub) == 1
    start = s.index(sub)
    return [start, start + len(sub)]


def path_ranges(proposal):
    # 此处仅解析第一份中明写的步骤范围，保留所有原话供核对。
    rows = []
    ids = {s["id"] for s in proposal["steps"]}
    for text in proposal["paths"]:
        m = re.search(r"（s(\d+)(?:[–至-]s(\d+))?）", text)
        assert m, text
        start = int(m[1])
        stop = int(m[2] or m[1])
        ref = {"s" + str(i) for i in range(start, stop + 1)}
        assert ref and ref <= ids
        rows.append(ref)
    return rows


def run():
    check("切分封存", "second.json")
    check("切分封存", "second_lines.json")
    check("原件封存", "原件/papers.txt")
    doc = load("second.json")
    lines = (D / "原件/papers.txt").read_text(encoding="utf-8-sig").splitlines()
    offsets = load("second_lines.json")
    assert len(doc) == len(offsets) == 23
    for i, (a, b) in enumerate(offsets, 1):
        assert doc[str(i)] == " ".join(t.strip() for t in lines[a - 1:b])
    sent = "The second expedient is as impracticable as the first would be unwise."
    cond = "the connection subsists between his reason and his self-love"
    effect = "his opinions and his passions will have a reciprocal influence on each other"
    words = [sent, "impracticable", "unwise", cond, effect]
    positions = {t: unique_address(doc["6"], t) for t in words}
    assert doc["6"].startswith(sent) and positions[cond][1] < positions[effect][0]
    versions = {}
    for name, src in [("第二首读", "second.json"), ("重读3", "3.json"),
                      ("重读4", "4.json"), ("重读5b", "5b.json")]:
        check(name + "前", src)
        check(name + "前", "../断点两边/自由提议.txt")
        rel = name + "/proposal.json"
        h = check(name + "封存", rel)
        alt = load(src)
        assert alt.keys() == doc.keys()
        changed = [k for k in doc if alt[k] != doc[k]]
        assert changed == (["20"] if name in ("重读4", "重读5b") else [])
        sub = load(rel)
        quotes = [(s["id"], q) for s in sub["steps"] for p, q in s["evidence"] if p == "6"]
        hits = [i for i, q in quotes if sent in q]
        assert len(hits) == 1 and all(doc["6"].count(q) == 1 for i, q in quotes)
        s, = [s for s in sub["steps"] if s["id"] == hits[0]]
        versions[name] = dict(sha256=h, changed=changed, step=s["id"],
                              exact_quotes_in_p6=len(quotes), comparison_copied=True,
                              claim=s["claim"], uses=s["uses"],
                              quotes_both_halves_of_influence=all(
                                  any(t in q for _, q in quotes) for t in [cond, effect]))
    before = load("第二首读/proposal.json")
    spans = path_ranges(before)
    contained = [[i, j] for i, a in enumerate(spans, 1)
                 for j, b in enumerate(spans, 1) if a < b]
    assert contained == [[6, 1]]
    assert spans[-1] == {"s4", "s5", "s6"}
    assert set.union(*spans) == set.union(*spans[:-1])
    ids = {s["id"]: s for s in before["steps"]}
    assert {"s5", "s6"} <= {edge[0] for edge in ids["s10"]["uses"]}
    assert "理性与自爱相互影响" in ids["s6"]["claim"]
    assert "同样不可行" in versions["重读3"]["uses"][0][2]
    assert "同样不可行" in versions["重读5b"]["claim"]
    # 旧检查的任务是地址与连接端点。两份局部改动只在内存中比较，不能冒充重读。
    sys.path.insert(0, str(D))
    from check_read import audit, main as old_main
    baseline = load("首读核对.json")
    assert old_main()["首读核对.json"] == baseline
    obs = audit(doc, before)
    # main 另附四处原文改动 challenges。这里保持原文和所有短引不变。
    assert dict(obs[0], challenges=baseline["second"]["challenges"]) == baseline["second"]
    repair = deepcopy(before)
    step, = [s for s in repair["steps"] if s["id"] == "s6"]
    step["claim"] = step["claim"].replace("理性与自爱相互影响", "理性与自爱相连时，意见和激情相互影响")
    assert repair != before and audit(doc, repair) == obs
    swapped = deepcopy(before)
    s10, = [s for s in swapped["steps"] if s["id"] == "s10"]
    refs = {src: k for k, (src, _, _) in enumerate(s10["uses"])}
    for k, text, new in [("s5", "比疾病更糟", "不可行"), ("s6", "不可行", "比疾病更糟")]:
        link = s10["uses"][refs[k]]
        assert link[1].count(text) == 1
        link[1] = link[1].replace(text, new)
    assert swapped != before and audit(doc, swapped) == obs
    # 直接移去末尾摘要，工作、使用、地址和原文逐字保留。
    short = deepcopy(before)
    short["paths"].pop()
    shrunk = audit(doc, short)
    assert obs[0]["counts"]["paths"] - shrunk[0]["counts"]["paths"] == 1
    shrunk[0]["counts"]["paths"] += 1
    assert shrunk == obs
    return dict(original_lines=offsets[5], paragraph_6=positions, versions=versions,
                path_rows=before["paths"], strict_subset_rows=contained,
                indexed_step_counts=[len(set.union(*r)) for r in (spans, spans[:-1])],
                mentions=[sum(map(len,r)) for r in (spans, spans[:-1])],
                first_audit=obs[0]["counts"], old_diagnostics_equal={
                    "repair_subjects": True, "exchange_grounds": True,
                    "drop_last_path_except_path_count": True},
                note="地址、引用和所列范围的复核。改动仅为诊断，不判断任意自然语言等义。")


if __name__ == "__main__":
    assert __debug__
    out = run()
    path = HERE / "两种否定.json"
    if "--check" in sys.argv:
        assert out == json.loads(path.read_bytes())
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(out["first_audit"], out["strict_subset_rows"], out["indexed_step_counts"], out["mentions"])
