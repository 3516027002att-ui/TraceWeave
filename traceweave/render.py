"""按历史采集批次复现 XML 到 Unicode 字符的映射，不读取提议或参考图。"""
from xml.etree import ElementTree as ET
import hashlib

from .common import Problem

DIRECT = "direct"
EXPANDED = "expanded"
PARAGRAPHS = "paragraphs"
SINGLE = "paragraph"


def rendering(batch):
    if batch in ("base", "extra"):
        return DIRECT
    if batch in ("pilot", "long-trial"):
        return PARAGRAPHS
    if batch == "mediation":
        return SINGLE
    return EXPANDED


def read_body(raw, source):
    """先核对归档字节，版本相同才解析和复算。"""
    if len(raw) != source["xml_bytes"] or hashlib.sha256(raw).hexdigest() != source["xml_sha256"]:
        raise Problem("source_mismatch", "XML 大小或 SHA-256 不符", 4, {"doi": source["doi"]})
    try:
        article = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise Problem("invalid_xml", "XML 无法解析") from exc
    doi = article.findtext("front/article-meta/article-id[@pub-id-type='doi']", "")
    if doi.strip().casefold() != source["doi"].casefold():
        raise Problem("source_mismatch", "XML DOI 与来源登记不同", 4, {"doi": source["doi"]})
    return article.find("body")


def text(element):
    return "".join(element.itertext())


def render(body, mode):
    """direct 和 expanded 区别是 table-wrap/alternatives 中的表是否参与渲染。"""
    if mode == PARAGRAPHS:
        return "\n".join(map(text, body.iter("p")))
    if mode not in (DIRECT, EXPANDED):
        raise ValueError("未知全文渲染方式")
    out = []

    def emit(e, separator="\n"):
        if out:
            out.append(separator)
        out.append(text(e))

    def flow(e):
        if e.tag in ("p", "title", "disp-formula", "label"):
            emit(e)
        elif e.tag in ("fig", "table-wrap"):
            if not e.get("id"):
                return
            for child in e:
                if mode == EXPANDED and e.tag == "table-wrap" and child.tag == "alternatives":
                    child = child.find("table")
                    if child is None:
                        continue
                if child.tag in ("label", "caption", "table-wrap-foot"):
                    emit(child)
                elif child.tag == "table":
                    for row in child.iter("tr"):
                        for i, cell in enumerate(row):
                            if cell.tag in ("td", "th"):
                                emit(cell, "\t" if i else "\n")
        elif e.tag not in ("graphic", "inline-graphic", "alternatives", "media"):
            for child in e:
                flow(child)

    flow(body)
    return "".join(out)


def located_text(body, mode, hit):
    """半开区间。paragraph 使用 body.iter('p') 零起序号及未经 strip 的段内位置。"""
    if body is None:
        raise Problem("source_mismatch", "对应 XML 缺正文")
    start, stop = hit["span"]
    if mode == SINGLE:
        i = hit["paragraph"]
        p = next((e for j, e in enumerate(body.iter("p")) if j == i), None)
        if p is None:
            raise Problem("source_mismatch", "段落序号越界")
        raw = text(p)
        if raw[start:stop] != raw.strip():
            raise Problem("source_mismatch", "原段内容不匹配")
    else:
        raw = render(body, mode)
    if not 0 <= start < stop <= len(raw):
        raise Problem("source_mismatch", "原文区间越界")
    return raw[start:stop]
