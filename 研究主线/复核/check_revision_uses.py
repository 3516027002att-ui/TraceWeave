"""Hu、Peng、Sui 的 5 份同版 PDF 与 Rmd，按文本列出的两项比较寻找调用。
python -B -X utf8 check_revision_uses.py 历史目录 成稿.pdf 同版.rmd [tokenizer.json]
历史目录沿用 check_revision_medians 的文件布局。仅对已见特定版本作静态核对。
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from sys import argv

import fitz
from check_hu import checked
from check_hu_roles import read, rectangle
from check_hu_six import blocks
from check_named_effect import token_span
from check_revision_medians import BASE, DIGESTS

BATCH = ("3a", "3b", "6b")
A, B = ("4a",), ("4b",)
EXP = re.compile(
    r"\bexperiments? (?:\d{3} )?\d[a-z](?:,? (?:\d{3} )?(?:and )?\d[a-z])*", re.I
)
WORDS = re.compile(r"\bthe difference between (them|these differences)\b", re.I)


@dataclass(frozen=True)
class Claim:
    keys: tuple  # 相减的对象按照角色保序，两项比较之间允许换序
    scope: tuple
    page: int
    sites: tuple
    tail: str
    tail_site: tuple


def parse_pdf(path, tk, with_scope=True):
    with fitz.open(path) as pdf:
        pages, terms, _ = read(pdf)
    ((_, _, cells),) = rectangle(pages)
    labels = sorted(set(v for cell in cells for v in cell), key=lambda x: (-len(x), x))
    term = "(" + "|".join(map(re.escape, labels)) + ")"
    rx = re.compile(
        r"\(" + term + "−" + term + r"\)" + term + "|" + term + term + "−" + term + term
    )
    seen, results, raw = [], [], []
    prefix, prefixes = "", {}
    for n, page in pages.items():
        prefixes[n] = prefix
        for m in rx.finditer(page):
            if m[1]:
                lhs, rhs = (m[1], m[3]), (m[2], m[3])
            else:
                lhs, rhs = (m[4], m[5]), (m[6], m[7])
            assert lhs in cells and rhs in cells
            fixed = [x for x, y in zip(lhs, rhs) if x == y]
            (axis,) = [(x, y) for x, y in zip(lhs, rhs) if x != y]
            assert len(fixed) == 1
            seen.append((n, fixed[0], *axis))
            # 仅按同页内的公式间隙分组。范围词、条件编号不参与。
            if (
                not raw
                or raw[-1][0] != n
                or not re.fullmatch(
                    r"(?:and|vs|[\d,.\s])*", page[raw[-1][1][-1][1] : m.start()], re.I
                )
            ):
                raw.append((n, []))
            raw[-1][1].append((m.start(), m.end(), (lhs, rhs)))
        prefix += page + " "
    assert seen == terms  # 用 PDF 版式下标和独立抽取的字符式互查
    for n, records in raw:
        assert len(records) >= 2
        page = pages[n]
        scope = ()
        if with_scope:
            titles = list(EXP.finditer(prefixes[n] + page[: records[0][0]]))
            scope = tuple(re.findall(r"\d[a-z]\b", titles[-1][0].lower()))
        tail = page[records[-1][1] :].split(".", 1)[0]
        suffix = WORDS.search(tail)
        intervals = tuple(
            token_span(tk, page, lo, hi) if tk else (lo, hi) for lo, hi, _ in records
        )
        location = ()
        if suffix:
            lo, hi = [records[-1][1] + v for v in suffix.span()]
            location = token_span(tk, page, lo, hi) if tk else (lo, hi)
        results.append(
            Claim(
                tuple(t[2] for t in records),
                scope,
                n,
                intervals,
                suffix[1] if suffix else "",
                location,
            )
        )
    return pages, results


def indices(s):
    """只处理这里出现的列号区间及明确列表。"""
    if s.startswith("c(") and s.endswith(")"):
        s = s[2:-1]
    result = []
    for bit in s.split(","):
        pair = list(map(int, bit.strip().split(":")))
        assert 1 <= len(pair) <= 2 and 0 < pair[0] <= pair[-1]
        result.extend(range(pair[0], pair[-1] + 1))
    return tuple(result)


@dataclass(frozen=True)
class Call:
    line: int
    scope: tuple
    metric: str
    selected: tuple
    names: tuple
    ops: dict
    rows: dict

    def anchors(self):
        """只暴露原量直接相减的操作数，对其他字段不作配对计分。"""
        keys = {}
        for name in self.names:
            left, right = self.ops[name]
            if left in self.ops or right in self.ops:
                continue
            pair = []
            for x in (left, right):
                m = re.fullmatch(r"\w+_(Self|Other)_(\w+)", x)
                if not m:
                    break
                pair.append((m[2].lower(), m[1].lower()))
            if len(pair) == 2:
                assert tuple(pair) not in keys
                keys[tuple(pair)] = name
        return keys

    def coeff(self, name):
        if name not in self.ops:
            return Counter({name: 1})
        x, y = self.ops[name]
        result = self.coeff(x)
        result.subtract(self.coeff(y))
        return result

    def inspect(self, pair):
        """实际取名后的直接引用与同一原量域上的系数一致分别检查。"""
        a, b = [self.anchors()[key] for key in pair]
        signs = self.coeff(a)
        signs.subtract(self.coeff(b))
        direct = tuple(self.rows[o] for o in self.names if self.ops[o] == (a, b))
        reverse = tuple(self.rows[o] for o in self.names if self.ops[o] == (b, a))
        equal = tuple(self.rows[o] for o in self.names if self.coeff(o) == signs)
        assert set(direct) <= set(equal)
        return direct, reverse, equal


def active_lines(lines):
    """只识别这些稿中的顶层 R 块与 eval 设置，保留 1 起的行号。
    results='hide' 与 echo=FALSE 不禁用计算，child 文件、运行环境不在核查内。
    """
    src = [""] * len(lines)
    active = False
    for i, s in enumerate(lines):
        if s.strip().startswith(chr(96) * 3):
            active = bool(re.match(chr(96) * 3 + r"\{r\b", s.strip()))
            if active and re.search(r"\beval\s*=", s):
                assert re.search(r"\beval\s*=\s*FALSE\b", s)
                active = False
        elif active:
            src[i] = s.partition("#")[0].strip()
    assert not any("opts_chunk" in s and "eval" in s for s in src)
    return src


def tables(src):
    groups = blocks(src, True)
    assert len(groups) == 8
    lookup = {}
    for n, group in groups.items():
        intro = next(k for k in range(n, 0, -1) if re.match(r"^\w+\s*<-", src[k]))
        table = src[intro].split("<-")[0].strip()
        assert table not in lookup
        ops = {o: (a, b) for i, o, a, b in group}
        rows = {o: i for i, o, _, _ in group}
        assert len(ops) == len(group)
        assert all(rows.get(x, 0) < rows[o] for o, pair in ops.items() for x in pair)
        k = group[-1][0] + 1
        cols = re.search(r"dplyr::select\(([^)]+)\)", " ".join(src[k : k + 9]))[1]
        cols = [s.strip().strip(chr(96)) for s in cols.split(",") if s.strip()]
        header = [".chain", ".iteration", ".draw"]
        if cols[0] == "condition":
            header.insert(0, "condition")
        assert cols[: len(header)] == header
        rest = cols[len(header) :]
        if len(rest) == 1:
            assert rest == [next(iter(ops)) + ":" + next(reversed(ops))]
        else:
            assert rest == list(ops)
        lookup[table] = (intro, header + list(ops), ops, rows)
    return lookup


def parse_rmd(lines):
    src = active_lines(lines)
    lookup = tables(src)
    calls = []
    for j, line in enumerate(src):
        if "sexit(" not in line.lower():
            continue
        m = re.fullmatch(
            r"(?:\w+\s*<-\s*)?bayestestR::sexit\((\w+)\[,\s*([0-9:, c()]+)\]\)", line
        )
        if not m:
            m = re.fullmatch(
                r"(?:\w+\s*<-\s*)?bayestestR::sexit\((\w+)\[([0-9:]+)\]\)", line
            )
        assert m, (j, line)
        table = m[1]
        intro, cols, ops, rows = lookup[table]
        assert intro < j and not any(
            re.match(re.escape(table) + r"\s*<-", s) for s in src[intro + 1 : j]
        )
        selected = indices(m[2])
        names = tuple(cols[p - 1] for p in selected)
        assert set(names) <= ops.keys()
        # 以下实验号、测量均仅交给复核端。
        exp = re.match(r"df_exp(\d[a-z])_", table)
        if exp:
            start = next(
                i for i in range(intro, 0, -1) if src[i].startswith("exp_name <-")
            )
            assert src[start] == "exp_name <- '" + exp[1] + "'"
            assert src[start + 1].startswith("exp" + exp[1] + "_")
            scope = (exp[1],)
        elif table.startswith("df_ms_"):
            start = next(
                i
                for i in range(intro, 0, -1)
                if src[i].startswith("df_ms <- dplyr::bind_rows(")
            )
            scope = tuple(
                re.findall(r"df(\d[a-z])\.v_meta", " ".join(src[start : start + 3]))
            )
            assert scope == BATCH
        else:
            scope = ()
        metric = "sdt" if "_sdt_" in table else "rt"
        calls.append(Call(j, scope, metric, selected, names, ops, rows))
    return calls


def match(pair, records):
    """配对函数只看两个有向比较。传入一串完全匿名的二元组，行号只在返回后解开。"""
    return [
        k
        for k, candidate in enumerate(records)
        if frozenset(pair) == frozenset(candidate)
    ]


def alternatives(keys, calls, ordered=False):
    # ordered 为有意保留的弱对照，只读按所选列次序找到的前两个直接原量减式。
    hidden = [
        (u, pair)
        for u, c in enumerate(calls)
        for pair in (
            combinations(c.anchors(), 2) if not ordered else [tuple(c.anchors())[:2]]
        )
        if len(pair) == 2
    ]
    if ordered:
        return [u for u, pair in hidden if pair == keys]
    offered = [pair for _, pair in hidden]
    return [hidden[k][0] for k in match(keys, offered)]


def named_start(src, name, end):
    (i,) = [
        i for i, s in enumerate(src[:end]) if re.match(re.escape(name) + r"\s*<-", s)
    ]
    return i


def trace_submissions(k, lines, pages, pair, tk):
    """追踪指定差量的二次汇总和数值槽。只断言源文件明写的关系。"""
    src = active_lines(lines)
    data = tables(src)
    sexit = parse_rmd(lines)
    first = k < 2
    expr = "diff_diff_GN"
    batches = [name for name in data if name.startswith("df_ms_")]
    assert len(batches) == 2
    for table in batches:
        intro, cols, ops, rows = data[table]
        is_rt = "_rt_" in table
        metric = "rt" if is_rt else "sdt"
        assert cols[:4] == ["condition", ".chain", ".iteration", ".draw"]
        assert cols[11:] == [expr, "diff_diff_BN"]
        parent = src[intro].split()[2]
        orig = named_start(src, parent, intro)
        end = next(i for i in range(orig + 1, intro) if re.match(r"^\w+\s*<-", src[i]))
        origin = " ".join(src[orig:end])
        assert "condition = 'Overall'" in origin
        update = re.search(r"bind_rows\(\., (\w+)\)", origin)[1]
        keyed = named_start(src, update, orig)
        assert re.search(
            r"""by = c\('term',\s*'\.chain',\s*'\.iteration',\s*'\.draw'\)""",
            " ".join(src[keyed:orig]),
        )
        assert re.findall(r'"(Exp\d[a-z]_\w+|Overall)"', origin) == [
            "Exp3a_THU",
            "Exp3b_WZU",
            "Exp6b_THU",
            "Overall",
        ]
        assert not any(
            "filter(" in s for s in src[orig:end] + src[intro : rows[expr] + 1]
        )
        assert "pivot_wider" in " ".join(src[intro : rows[expr]])
        assert named_start(src, table, len(src)) == intro
        full = Call(intro, BATCH, metric, (), tuple(ops), ops, rows)
        assert full.inspect(pair) == ((rows[expr],), (), (rows[expr],))
        direct = [c for c in sexit if c.scope == BATCH and c.metric == metric]
        assert len(direct) == int(not first)
        for c in direct:
            assert c.names == tuple(cols[4:]) and c.selected == tuple(range(5, 14))
            assert c.inspect(pair)[0] == (rows[expr],)
            assert re.search(r"\(" + table + r"\[", src[c.line])
            variable = src[c.line].split()[0]
            assert src[c.line + 1] == variable
            assert not any(chr(96) + "r " + variable in s for s in lines)
        # 在直接取用同一宽表的赋值中定位名字筛选。别的作图过滤不可传到此处。
        choices = []
        for i, s in enumerate(src):
            m = re.fullmatch(r"(\w+)\s*<-\s*" + table + r" %>%", s)
            if m and "filter(str_detect(term_diff, 'diff_diff'))" in src[i + 2]:
                choices.append((i, m[1]))
        assert len(choices) == int(first or is_rt)
        forwarded = []
        for i, summary in choices:
            assert named_start(src, summary, len(src)) == i
            assert f"pivot_longer(cols = {cols[4]}:{cols[-1]}," in src[i + 1]
            assert [name for name in cols[4:] if "diff_diff" in name] == cols[11:]
            assert re.findall(r"'(\w+)'", src[i + 3]) == cols[11:]
            assert src[i + 4] == 'dplyr::filter(condition == "Overall") %>%'
            assert src[i + 5] == "tidyr::pivot_wider(.,"
            assert src[i + 6] == "id_cols = c('.chain', '.iteration', '.draw'),"
            assert src[i + 7] == "names_from = term_diff) %>%"
            assert (
                src[i + 8] == "dplyr::select(-c('.chain', '.iteration', '.draw')) %>%"
            )
            assert src[i + 9 : i + 14] == [
                "bayestestR::describe_posterior(.,",
                "ci = 0.95,",
                "ci_method = 'hdi',",
                'test = c("p_direction", "p_significance"),',
                'centrality = "median")',
            ]
            forwarded.append((i + 4, i + 9))
        (report,) = [
            i
            for i, s in enumerate(lines)
            if s.startswith(
                "For the RTs of matched trials, we also found an interaction"
                if is_rt
                else "For the *d* prime, we found an interaction"
            )
        ]
        assert not src[report]
        paragraph = lines[report].split("However", 1)[0]
        fields = re.findall(chr(96) + r"r (\w+)" + chr(96), paragraph)
        refs = []
        if first:
            assert len(fields) == 3
            for name, field in zip(
                fields, ("Median", "CI_low", "CI_high"), strict=True
            ):
                j = named_start(src, name, report)
                root = choices[0][1]
                assert (
                    src[j]
                    == f"{name} <- {root}$" + f"{field}[{root}$Parameter == '{expr}']"
                )
                assert forwarded[0][1] < j < report
                refs.append(j)
        else:
            assert not fields and chr(96) not in paragraph
        value = (
            ("-155.11" if first else "-148") if is_rt else ("0.52" if first else "0.48")
        )
        if not first:
            assert "$median_{diff}$ = " + value + "," in paragraph
        delim = ";" if first else ","
        (page,) = [
            n
            for n, p in pages.items()
            if "mediandiff= " + value + delim in p
            and re.search(
                r"good-neutral differences.{0,160}?mediandiff= "
                + re.escape(value)
                + delim,
                p,
            )
        ]
        print(
            metric,
            "差式",
            rows[expr],
            "Overall筛选与汇总",
            forwarded,
            "未按条件筛行的送检",
            [c.line for c in direct],
            "取值",
            refs,
            "正文",
            report,
            "PDF",
            page,
            value,
        )
        if tk and k in (1, 4):
            mark = "mediandiff= " + value
            start = pages[page].index(mark)
            print(
                "PDF数值范围",
                token_span(
                    tk, pages[page], start + len("mediandiff= "), start + len(mark)
                ),
            )
            for row, word in [(report, fields[0] if fields else value)] + [
                (f, "Overall") for f, _ in forwarded
            ]:
                start = lines[row].index(word)
                print(
                    "Rmd 单行",
                    row,
                    word,
                    token_span(tk, lines[row], start, start + len(word)),
                )
    # 4a 的辨别力还经长表进入另一份汇总。不能将它的输入范围套到 sexit 上。
    (wide,) = [s for s in data if s.startswith("df_exp4a_sdt_")]
    intro, cols, ops, rows = data[wide]
    long = wide.removesuffix("_wide")
    lo = named_start(src, long, len(src))
    assert src[lo].split()[2] == wide
    assert f"pivot_longer(cols = {cols[3]}:{cols[-1]}," in src[lo + 1]
    assert set(re.findall(r"'(diff_\w+)'", " ".join(src[lo + 2 : lo + 6]))) == set(ops)
    a = named_start(src, "df_exp4a_dprime1_diff_diff", len(src))
    assert (
        src[a].split()[2] == long
        and src[a + 1] == "dplyr::filter(str_detect(term_diff, '_diff_')) %>%"
    )
    assert not src[a + 2] and "filter" in lines[a + 2]
    assert "describe_posterior" in src[a + 11]
    assert [v for v in ops if "_diff_" in v] == [
        "diff_diff_GN_SO",
        "diff_diff_GB_SO",
        "diff_diff_BN_SO",
    ]
    print("4a 辨别力三种差之差的汇总", a + 11)


def plot_paths(lines, pdf, calls, tk):
    """只追踪定版的图 3 E-H。复查四块的来源、筛选、分面与 PDF 上的实际名称。"""
    src = active_lines(lines)
    data = tables(src)
    assemble = src[1927].split(" + ")
    assert src[1923:1927] == ['design <- "', "1234", "5678", '"']
    assert len(assemble) == 10 and assemble[8] == "plot_annotation(tag_levels = 'A')"
    assert assemble[9].startswith("plot_layout(design = design,")
    with fitz.open(pdf) as doc:
        pages = [
            page.number
            for page in doc
            if "Implicit binding between self and good characters" in page.get_text()
        ]
        assert pages == [23]
        words = doc[pages[0]].get_text("words")
        # 该页上排也有同名标签。按下排四个面板字母定位，另排除右端图例。
        tags = sorted((x, y, w) for x, y, _, _, w, *_ in words if w in set("EFGH"))
        assert [w for x, y, w in tags] == list("EFGH")
        assert max(y for x, y, w in tags) - min(y for x, y, w in tags) < 1
        labels = sorted(
            (x, w)
            for x, y, _, _, w, *_ in words
            if tags[0][1] + 5 < y < tags[0][1] + 12
            and x < 500
            and w in ("Bad", "Good", "Neutral", "Self", "Other")
        )
    assert len(labels) == 8
    for num, (panel, (left, _, tag)) in enumerate(
        zip(assemble[4:8], tags, strict=True)
    ):
        j = named_start(src, panel, 1927)
        long = re.fullmatch(r"\w+\s*<-\s*(\w+)\s*%>%", src[j])[1]
        i = named_start(src, long, j)
        table = re.fullmatch(r"\w+\s*<-\s*(\w+)\s*%>%", src[i])[1]
        intro, cols, ops, rows = data[table]
        assert named_start(src, table, len(src)) == intro < i < j
        (c,) = [c for c in calls if c.rows == rows]
        assert (c.scope, c.metric) == (
            A if num < 2 else B,
            "rt" if num % 2 == 0 else "sdt",
        )
        assert f"pivot_longer(cols = {cols[3]}:{cols[-1]}," in src[i + 1]
        end = next(k for k in range(i + 2, j + 1) if src[k].endswith(")))"))
        assert sorted(
            re.findall(r"'(diff_\w+)'", " ".join(src[i + 2 : end + 1]))
        ) == sorted(ops)
        stop = next(k for k in range(j, 1927) if "theme_apa(" in src[k])
        sub = src[j + 1 : stop]
        filters = [k for k in range(j + 1, stop) if "filter(" in src[k]]
        kept = list(ops)
        for k, negation in zip(filters[:2], ["", "!"], strict=True):
            m = re.fullmatch(
                r"dplyr::filter\((!?)str_detect\(term_diff, '([^']+)'\)\) %>%", src[k]
            )
            assert m and m[1] == negation
            kept = [s for s in kept if bool(re.search(m[2], s)) != bool(m[1])]
        assert not any("mutate(term_diff" in line for line in src[j : filters[1]])
        assert len(filters) == 2 + (c.metric == "sdt")
        if len(filters) == 3:
            assert (
                src[filters[2]] == "dplyr::filter((value >= -1.5) & (value <= 1.5)) %>%"
            )
        assert tuple(kept) == c.names[:2] and len(c.names) == 3
        names = ("Self", "Other") if c.scope == A else ("Good", "Neutral")
        facet = "Identity" if c.scope == A else "conditions"
        assert f"facet_wrap( ~ {facet}, nrow = 1) +" in sub
        assert "dplyr::rename(conditions = term_diff) %>%" in sub
        assert any(
            ('levels = c("' + names[0] + '", "' + names[1] + '"') in s for s in sub
        )
        if c.scope == A:
            assert c.selected == (4, 7, 13) and ops[c.names[-1]] == tuple(kept)
            assert all(s[:-7] == "diff_GN" for s in kept)
            assert "str_sub(.$term_diff, end = -8)" in " ".join(sub)
            assert ["_S" in s for s in kept] == [True, False] and "_O" in kept[1]
        else:
            assert c.selected == (10, 11, 12)
            assert [tuple(z.split("_")[-1] for z in ops[s]) for s in c.names] == [
                (name, name) for name in ("Good", "Neutral", "Bad")
            ]
            assert all(
                ops[s][0].split("_")[-2] == "Self"
                and ops[s][1].split("_")[-2] == "Other"
                for s in c.names
            )
            assert ('"Bad"' in " ".join(sub)) == (tag == "H")
        sign = "<" if c.metric == "rt" else ">"
        (fill,) = [k for k in range(j, stop) if f"after_stat(x {sign} 0)" in src[k]]
        pair = labels[2 * num : 2 * num + 2]
        assert tuple(w for _, w in pair) == names
        assert all(left < x < (tags[num + 1][0] if num < 3 else 500) for x, _ in pair)
        print(
            "图3",
            tag,
            "标签",
            names,
            "筛选",
            filters,
            "颜色条件",
            fill,
            sign,
            "画出",
            kept,
            "送检另含",
            c.names[-1],
        )
        if tk:
            for k, part in [
                (filters[1], re.search(r"'([^']+)'", src[filters[1]])[1]),
                (fill, sign),
            ]:
                start = lines[k].index(part)
                print(
                    "Rmd 单行",
                    k,
                    part,
                    token_span(tk, lines[k], start, start + len(part)),
                )
    assert all("diff_diff_SO_GN" in lines[k] and not src[k] for k in (1699, 1705))


def inspect_revision(key, pdf, rmd, tk):
    pages, anonymous = parse_pdf(pdf, tk, with_scope=False)
    src = [""] + rmd.read_text(encoding="utf8").splitlines()
    calls = parse_rmd(src)
    suggested = [alternatives(q.keys[:2], calls) for q in anonymous]
    _, claims = parse_pdf(pdf, None)
    assert [(q.keys, q.page, q.tail) for q in anonymous] == [
        (q.keys, q.page, q.tail) for q in claims
    ]
    print("\n", key, "未注释的 sexit 行", [c.line for c in calls])
    k = list(DIGESTS).index(key) if key in DIGESTS else 4
    assert [c.scope for c in calls] == (
        [A] if k == 0 else ([(), (), BATCH, BATCH] if k >= 2 else []) + [A, A, B, B]
    )
    assert [q.scope for q in claims] == ([BATCH] if k == 0 else [BATCH, A, B])
    assert [q.tail for q in claims] == (
        [""] if k == 0 else ["", "them" if k < 3 else "these differences", "them"]
    )
    assert [c.line for c in calls if c.scope in (A, B)] == [
        [1547],
        [1647, 1885, 2045, 2198],
        [1434, 1674, 1832, 1967],
        [1434, 1674, 1832, 1967],
        [1373, 1613, 1772, 1907],
    ][k]
    if k:
        assert claims[0].keys == claims[1].keys
    for q, blind, cand in zip(claims, anonymous, suggested, strict=True):
        pair = q.keys[:2]
        assert not blind.scope
        assert cand == alternatives(pair[::-1], calls)
        assert len(cand) == len(set(cand))
        assert not alternatives(tuple([pair[0][::-1], pair[1]]), calls)
        numbered = [calls[i] for i in cand if calls[i].scope == q.scope]
        first = alternatives(pair, calls, True)
        print(
            q.scope,
            q.page,
            blind.sites,
            q.tail,
            blind.tail_site,
            "前两项",
            [calls[i].line for i in first],
            "任意次序",
            [(calls[i].line, calls[i].inspect(pair)) for i in cand],
            "有同范围",
            [c.line for c in numbered],
        )
        assert len(first) == (0 if not k else 2)
        assert len(cand) == (1 if not k else 2 if k == 1 else 4)
        assert len(numbered) == (0 if (not k or (q.scope == BATCH and k == 1)) else 2)
        assert {c.metric for c in numbered} == ({"sdt", "rt"} if numbered else set())
        assert all(set(q.keys) <= c.anchors().keys() for c in numbered)
        assert {bool(calls[i].inspect(pair)[0]) for i in cand} == {q.scope != B}
        assert not any(calls[i].inspect(pair)[1] for i in cand)
        if q.scope == B:
            assert len(q.keys) == 3
            for c in numbered:
                assert all(not any(c.inspect(p)) for p in combinations(q.keys, 2))
        if q.scope == A:
            assert all(
                c.inspect(pair)[0] == c.inspect(pair)[2]
                and len(c.inspect(pair)[0]) == 1
                for c in numbered
            )
    # 早稿的显式选列是范围。不能把第一对原量减式当作表头两栏。
    if k == 0:
        assert calls[0].selected == tuple(range(4, 16))
        assert calls[0].inspect(claims[0].keys)[0] == (1540,)
        assert "diff_diff_GN_SO = diff_GN_S_RT_M - diff_GN_O_RT_M" in src[1827]
    trace_submissions(k, src, pages, claims[0].keys, tk)
    if k < 4:
        return
    plot_paths(src, pdf, calls, tk)
    # 同一份正文。定住第 4a 段的全部配对线索，只改变一项计算如何取得相同的 D。
    pair = claims[1].keys

    def snapshot(lines):
        rows = parse_rmd(lines)
        ids = alternatives(pair, rows)
        found = [rows[i] for i in ids if rows[i].scope == A]
        return (
            [(c.line, tuple(c.anchors()), c.names, c.selected) for c in rows],
            tuple(
                (c.line, tuple(bool(item) for item in c.inspect(pair))) for c in found
            ),
        )

    base, yes = snapshot(src)
    mod = src.copy()
    old = "diff_GN_S_RT_M - diff_GN_O_RT_M"
    new = "diff_SO_G_RT_M - diff_SO_N_RT_M"
    assert old in mod[1528]
    mod[1528] = mod[1528].replace(old, new)
    frozen, both = snapshot(mod)
    assert base == frozen
    assert yes == ((1373, (True, False, True)), (1613, (True, False, True)))
    assert both == ((1373, (True, False, True)), (1613, (False, False, True)))
    print("匿名输入、选列、最终系数全同，4a 的两项直接引用", yes, both)
    if tk:
        for n in [1528, 1613]:
            a = old if n == 1528 else "4, 7, 13"
            pos = src[n].index(a)
            print("原件单行操作数/选列", n, token_span(tk, src[n], pos, pos + len(a)))
    # 对照次序。只移送检列，不改表达式，按集合查得相同直接使用。
    perm = src.copy()
    perm[1613] = perm[1613].replace("4, 7, 13", "7, 4, 13")
    shuffled = parse_rmd(perm)
    assert alternatives(pair, shuffled) == alternatives(pair, calls)
    assert snapshot(perm)[1] == yes
    assert len(alternatives(pair, shuffled, True)) == 1
    print("仅换前两列后，按首对顺序配对的候选从 2 变成 1，按全组配对仍为 4")
    # 力量有限的页面复核。印刷行号夹在两项式子中间也保留地址。
    assert "between these differences" in pages[16]


def main(root, pdf, rmd, tokenizer=None):
    if tokenizer:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(checked(tokenizer, 2)))
    else:
        tk = None
    for key, signatures in DIGESTS.items():
        files = tuple(
            root / ("openo1_445_" + key) / (BASE + ext) for ext in (".pdf", ".rmd")
        )
        assert tuple(sha256(f.read_bytes()).hexdigest() for f in files) == signatures
        inspect_revision(key, *files, tk)
    inspect_revision("00a65431", checked(pdf, 1), checked(rmd, 0), tk)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(*map(Path, argv[1:]))
