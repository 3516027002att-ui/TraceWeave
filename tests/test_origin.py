"""只在临时目录组装来源、索引及其收据。XML 与期望文本分别手写。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from traceweave import data, render
from traceweave.__main__ import run
from traceweave.common import Problem


DOI = "10.1234/sample.A"
OTHER = "10.1234/other"
EMPTY = "10.1234/empty"
# 非 BMP 字符占一个码点，分解的重音占两个。不得按字节或 UTF-16 单元定位。
PHRASE = "𝄞e\u0301合成正文"
BODY = (
    "<body><sec><title>序</title><p>  𝄞<italic>e\u0301</italic>合成正文  </p>"
    "<p>第二段</p><disp-formula>式</disp-formula></sec>"
    "<fig id='f'><label>图</label><caption>图注</caption></fig>"
    "<table-wrap id='t'><label>表</label><caption>说明</caption>"
    "<table><tr><th>列</th><td>值</td></tr></table>"
    "<alternatives><table><tr><td>左</td><td>右</td></tr></table></alternatives>"
    "<table-wrap-foot>注</table-wrap-foot></table-wrap>"
    "<fig><label>无编号</label></fig><media><title>忽略</title></media></body>"
)
DIRECT = f"序\n  {PHRASE}  \n第二段\n式\n图\n图注\n表\n说明\n列\t值\n注"
EXPANDED = DIRECT.removesuffix("注") + "左\t右\n注"
PARAGRAPHS = f"  {PHRASE}  \n第二段"
JOINED = "合成正文  \n第二段"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def xml(doi=DOI, rev="A", body=BODY):
    return (f"<article revision='{rev}'><front><article-meta>"
            f"<article-id pub-id-type='doi'>{doi}</article-id>"
            f"</article-meta></front>{body}</article>").encode()


def source(raw, name, doi):
    return dict(xml_sha256=digest(raw), xml_bytes=len(raw), source_path=f"xml/{name}.xml",
                doi=doi, title=f"合成样本 {name}", license="CC0", license_url="urn:license",
                url=f"urn:sample:{name}", authors=["合成作者"])


def position(version, span, **extra):
    return dict(xml_sha256=version, span=span, **extra)


def window(batch, mode, text, *hits):
    return dict(batch=batch, rendering=mode, input=digest(text.encode()), matches=list(hits))


class RenderingTest(unittest.TestCase):
    def test_batches_and_four_renderings(self):
        raw = xml()
        body = render.read_body(raw, source(raw, "a", DOI))
        for mode, batches, expected in (
            ("direct", ("base", "extra"), DIRECT),
            ("expanded", ("roles", "tables", "correct-long"), EXPANDED),
            ("paragraphs", ("pilot", "long-trial"), PARAGRAPHS),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(render.render(body, mode), expected)
                for batch in batches:
                    self.assertEqual(render.rendering(batch), mode)
        self.assertEqual(render.rendering("mediation"), "paragraph")
        self.assertEqual(render.located_text(body, "paragraph", {"paragraph": 0, "span": [2, 9]}), PHRASE)
        self.assertEqual(render.located_text(body, "paragraph", {"paragraph": 1, "span": [0, 3]}), "第二段")
        self.assertEqual(render.located_text(body, "direct", {"span": [4, 7]}), "𝄞e\u0301")

    def test_bounds_and_trimmed_paragraph_must_be_exact(self):
        raw = xml()
        body = render.read_body(raw, source(raw, "a", DOI))
        for mode, hit in (
            ("paragraph", {"paragraph": 2, "span": [0, 1]}),
            ("paragraph", {"paragraph": 0, "span": [2, 8]}),
            ("paragraph", {"paragraph": 0, "span": [0, 11]}),
            ("direct", {"span": [-1, 1]}),
            ("direct", {"span": [4, 4]}),
            ("expanded", {"span": [0, len(EXPANDED) + 1]}),
        ):
            with self.subTest(hit=hit), self.assertRaises(Problem) as ctx:
                render.located_text(body, mode, hit)
            self.assertEqual(ctx.exception.code, "source_mismatch")
        with self.assertRaises(Problem):
            render.located_text(None, "direct", {"span": [0, 1]})
        with self.assertRaises(ValueError):
            render.render(body, "unknown")

    def test_hash_and_doi_checked_independently_of_parsing(self):
        for raw, registered, code in (
            (xml(rev="B"), source(xml(), "a", DOI), "source_mismatch"),
            (xml(), source(xml(), "a", OTHER), "source_mismatch"),
            (b"<broken>", source(b"<broken>", "a", DOI), "invalid_xml"),
        ):
            with self.subTest(code=code), self.assertRaises(Problem) as ctx:
                render.read_body(raw, registered)
            self.assertEqual(ctx.exception.code, code)


class OriginTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tree = self.root / "library"
        (self.tree / "xml").mkdir(parents=True)
        (self.root / "provenance").mkdir()
        articles = []
        for rev, doi, body in (("A", DOI, BODY), ("B", DOI, BODY),
                               ("C", OTHER, "<body><p>另一篇</p></body>"), ("D", EMPTY, "")):
            raw = xml(doi, rev, body)
            src = source(raw, rev, doi)
            (self.tree / src["source_path"]).write_bytes(raw)
            articles.append(src)
        self.a, self.b, self.c, self.d = (s["xml_sha256"] for s in articles)
        self.sources = dict(schema="traceweave.sources.v1", sources=articles)
        i = EXPANDED.index("左")
        self.rows = [
            window("base", "direct", PHRASE, position(self.a, [4, 11])),
            window("extra", "direct", PHRASE, position(self.a, [4, 11]), position(self.b, [4, 11])),
            window("mediation", "paragraph", PHRASE, position(self.b, [2, 9], paragraph=0)),
            window("pilot", "paragraphs", JOINED, position(self.a, [5, len(PARAGRAPHS)])),
            window("tables", "expanded", "左\t右", position(self.b, [i, i + 3])),
            window("roles", "expanded", "另一篇", position(self.c, [0, 3])),
            window("new", "expanded", "未定位"),
        ]
        self.mapping = {"schema": "traceweave.window-sources.v1", "windows": self.rows,
                        "xml_without_body": [self.d], "sources_sha256": digest(encode(self.sources))}
        self.catalog = {}
        for row in self.rows[:-1]:
            batch = row["batch"]
            group = "mediation/old" if batch == "mediation" else batch
            self.catalog[batch + "-demo"] = dict(group=group, inputs=[row["input"]])
        self.enterContext(patch.object(data, "catalog", return_value=self.catalog))
        self.enterContext(patch.object(data, "github", side_effect=AssertionError("离线查询")))
        self.seal("sources", self.sources)
        self.seal("window-sources", self.mapping)

    def seal(self, package, obj):
        rel = f"provenance/{package}.json"
        raw = encode(obj)
        (self.root / rel).write_bytes(raw)
        receipt = {"schema": 1, "package": package, "files": {rel: [len(raw), digest(raw)]}}
        self.catalog[package] = dict(group="provenance", files=1, inputs=[], unpacked=len(raw),
                                     manifest_sha256=digest(encode(receipt)))

    def invoke(self, *args, verify=False, status=0, error=None):
        argv = ["origin", "--root", str(self.root), *args]
        if verify:
            argv.extend(["--xml-root", str(self.tree)])
        code, doc = run(argv)
        self.assertEqual(code, status, doc)
        self.assertEqual(doc["command"], "origin")
        self.assertIs(doc["ok"], not status)
        serialized = json.dumps(doc, ensure_ascii=False, allow_nan=False)
        for marker in ("合成正文", "第二段", "另一篇", "<article"):
            self.assertNotIn(marker, serialized)
        if status:
            self.assertNotIn("result", doc)
            self.assertEqual(doc["error"]["code"], error)
            return doc["error"]
        return doc["result"]

    def test_all_counts_distinguish_inputs_rows_versions_and_positions(self):
        out = self.invoke("--all", verify=True)
        self.assertEqual((out["total"], out["inputs"], out["unique"], out["multiple"], out["unmatched"]),
                         (7, 5, 5, 1, 1))
        self.assertEqual((out["doi_count"], out["xml_versions"], out["registry_versions"],
                          out["xml_without_body"], out["missing_packages"]), (2, 3, 4, 1, 1))
        self.assertEqual(out["verification"], {"xml_versions": 3, "positions": 7})
        self.assertEqual(out["sources_sha256"], digest(encode(self.sources)))
        self.assertEqual(out["mapping_sha256"], digest(encode(self.mapping)))
        self.assertEqual(set(out["sources"]), {self.a, self.b, self.c})
        self.assertNotIn("authors", out["sources"][self.a])

    def test_one_input_reused_in_three_batches_and_multiple_positions(self):
        h = self.rows[0]["input"]
        same = self.invoke("--sha", h[:10].upper(), verify=True)
        self.assertEqual((same["total"], same["inputs"], same["multiple"]), (3, 1, 1))
        self.assertEqual(same["verification"], {"xml_versions": 2, "positions": 4})
        self.assertEqual([r["batch"] for r in same["items"]], ["base", "extra", "mediation"])
        only = self.invoke("--sha", h, "--batch", "mediation", verify=True)
        row, = only["items"]
        self.assertEqual(row["package"], "mediation-demo")
        self.assertEqual(row["matches"], [position(self.b, [2, 9], paragraph=0)])

    def test_doi_returns_both_versions_and_optional_attribution_without_xml(self):
        (self.tree / "xml/A.xml").unlink()
        out = self.invoke("--doi", f" {DOI.swapcase()} ", "--attribution", "--limit", "1")
        self.assertIsNone(out["verification"])
        self.assertEqual((out["total"], out["inputs"], out["doi_count"]), (5, 3, 1))
        self.assertEqual(set(out["sources"]), {self.a, self.b})
        self.assertEqual(out["sources"][self.a]["authors"], ["合成作者"])
        self.assertEqual(len(out["items"]), 1)
        none = self.invoke("--doi", EMPTY, verify=True)
        self.assertEqual((none["total"], none["items"], set(none["sources"])), (0, [], {self.d}))
        self.assertEqual(none["verification"], {"xml_versions": 0, "positions": 0})

    def test_unmatched_input_and_missing_packages_are_not_unknown_keys(self):
        out = self.invoke("--sha", self.rows[-1]["input"], verify=True)
        self.assertEqual((out["total"], out["unmatched"], out["missing_packages"]), (1, 1, 1))
        self.assertIsNone(out["items"][0]["package"])
        self.assertEqual(out["items"][0]["matches"], [])
        self.assertEqual(out["verification"], {"xml_versions": 0, "positions": 0})
        self.invoke("--doi", "10.1234/absent", status=3, error="not_found")
        self.invoke("--sha", "0" * 64, status=3, error="not_found")

    def test_prefix_collision_is_not_reuse_and_can_be_narrowed_by_batch(self):
        # 两个无位置记录模拟相同短前缀。与同一输入在多批次复用分开测试。
        self.rows[-1]["input"] = "abcd1234" + "1" * 56
        other = dict(self.rows[-1], batch="hold", input="abcd1234" + "2" * 56)
        self.rows.append(other)
        self.seal("window-sources", self.mapping)
        self.invoke("--sha", "abcd1234", status=6, error="ambiguous")
        page = self.invoke("--sha", "abcd1234", "--batch", "hold")
        self.assertEqual(page["items"][0]["input"], other["input"])

    def test_pagination_restricts_output_but_checks_every_selected_position(self):
        out = self.invoke("--all", "--limit", "1", "--offset", "2", verify=True)
        self.assertEqual((out["offset"], out["total"], len(out["items"])), (2, 7, 1))
        self.assertEqual(out["items"][0]["batch"], "mediation")
        self.assertEqual(set(out["sources"]), {self.b})
        self.assertEqual(out["verification"]["positions"], 7)
        (self.tree / "xml/C.xml").unlink()
        self.invoke("--all", "--limit", "1", "--offset", "2", verify=True, status=4, error="integrity")
        self.assertEqual(self.invoke("--doi", DOI, verify=True)["verification"]["positions"], 6)

    def test_same_doi_equal_size_wrong_xml_revision_is_rejected(self):
        a, b = self.tree / "xml/A.xml", self.tree / "xml/B.xml"
        self.assertEqual(a.stat().st_size, b.stat().st_size)
        self.assertNotEqual(a.read_bytes(), b.read_bytes())
        a.write_bytes(b.read_bytes())
        self.invoke("--all", "--batch", "base", verify=True, status=4, error="source_mismatch")

    def test_separately_sealed_metadata_versions_cannot_be_mixed(self):
        self.sources["sources"][0]["title"] = "另一版登记"
        self.seal("sources", self.sources)
        self.invoke("--all", status=4, error="integrity")

    def test_package_ownership_must_be_unique_within_batch(self):
        self.catalog["second-owner"] = deepcopy(self.catalog["base-demo"])
        self.invoke("--all", status=4, error="integrity")

    def test_duplicate_registry_version_and_wrong_schema_rejected_after_resealing(self):
        for change in ("duplicate", "schema"):
            with self.subTest(change=change):
                sources = deepcopy(self.sources)
                if change == "schema":
                    sources["schema"] = "traceweave.sources.v2"
                else:
                    sources["sources"].append(sources["sources"][0])
                self.seal("sources", sources)
                self.seal("window-sources", dict(self.mapping, sources_sha256=digest(encode(sources))))
                self.invoke("--all", status=4, error="integrity")

    def test_doi_casing_does_not_multiply_papers(self):
        src = deepcopy(self.sources)
        src["sources"][1]["doi"] = DOI.lower()
        self.seal("sources", src)
        self.seal("window-sources", dict(self.mapping, sources_sha256=digest(encode(src))))
        result = self.invoke("--doi", DOI.upper(), verify=True)
        self.assertEqual((result["doi_count"], result["xml_versions"]), (1, 2))

    def test_missing_required_fields_are_integrity_errors(self):
        for key in ("title", "source_path", "license", "authors"):
            with self.subTest(key=key):
                src = deepcopy(self.sources)
                del src["sources"][1][key]
                self.seal("sources", src)
                self.seal("window-sources", dict(self.mapping, sources_sha256=digest(encode(src))))
                self.invoke("--all", status=4, error="integrity")

    def test_metadata_missing_or_modified_without_length_change(self):
        for slug in ("sources", "window-sources"):
            with self.subTest(package=slug):
                path = self.root / f"provenance/{slug}.json"
                raw = path.read_bytes()
                path.write_bytes(b" " + raw[1:])
                self.invoke("--all", status=4, error="integrity")
                path.unlink()
                error = self.invoke("--all", status=3, error="not_found")
                self.assertEqual(error["detail"]["package"], slug)
                path.write_bytes(raw)
                with patch.dict(self.catalog):
                    del self.catalog[slug]
                    self.invoke("--all", status=3, error="not_found")

    def test_resealed_duplicate_bad_or_unregistered_index_rows_are_rejected(self):
        for fault in ("row", "position", "rendering", "foreign", "absent", "paragraph", "range", "missing"):
            with self.subTest(fault=fault):
                mapping = deepcopy(self.mapping)
                rows = mapping["windows"]
                first = rows[0]["matches"][0]
                if fault == "row":
                    rows.append(rows[0])
                elif fault == "position":
                    rows[0]["matches"].append(first)
                elif fault == "rendering":
                    rows[0]["rendering"] = "expanded"
                elif fault == "foreign":
                    first["xml_sha256"] = "f" * 64
                elif fault == "absent":
                    first["xml_sha256"] = self.d
                elif fault == "paragraph":
                    del rows[2]["matches"][0]["paragraph"]
                elif fault == "range":
                    first["span"] = [True, 2]
                else:
                    rows.pop(0)
                self.seal("window-sources", mapping)
                self.invoke("--all", status=4, error="integrity")

    def test_resealed_shifted_window_fails_only_at_xml_verification(self):
        self.rows[0]["matches"][0]["span"] = [3, 10]
        self.seal("window-sources", self.mapping)
        self.assertIsNone(self.invoke("--all")["verification"])
        self.invoke("--all", verify=True, status=4, error="integrity")

    def test_argument_exclusivity_and_limits(self):
        for options in ((), ("--all", "--doi", DOI), ("--sha", "abc", "--all"), ("--all", "--batch", "x")):
            with self.subTest(options=options):
                self.invoke(*options, status=2, error="usage")
        for options in (("--doi", "10.1234/"), ("--sha", "abc"), ("--all", "--limit", "0"),
                        ("--all", "--limit", "501"), ("--all", "--offset", "-1")):
            with self.subTest(options=options):
                self.invoke(*options, status=2, error="invalid_argument")
