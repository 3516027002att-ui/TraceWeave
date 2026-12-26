# cue.py
import json
import re
import xml.etree.ElementTree as ET

CODE_RE = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b(?![-‐–]\d|\([a-f]\d?\))')
EXCLUDED_ANCESTORS = frozenset((
    'p',
    'table-wrap',
    'table-wrap-foot',
    'caption',
    'table',
    'disp-formula',
    'fig',
))
DOCUMENT_COUNT = 1566


def text_of(node):
    return ''.join(node.itertext()).strip()


def code_occurrences(text):
    return [
        [match.start(), match.end(), match.group(1)]
        for match in CODE_RE.finditer(text)
    ]


def build_document(root):
    body = root.find('body')
    paragraphs = []
    table_wraps = []
    figures = []

    stack = [(body, False)]
    p_index = -1

    while stack:
        node, ancestor_excluded = stack.pop()
        tag = node.tag

        if tag == 'p':
            p_index += 1
            if not ancestor_excluded:
                occurrences = code_occurrences(text_of(node))
                xrefs = []
                for xref in node.iter('xref'):
                    ref_type = xref.get('ref-type')
                    if ref_type == 'table' or ref_type == 'fig':
                        xrefs.append([ref_type, xref.get('rid'), text_of(xref)])
                if occurrences or xrefs:
                    paragraphs.append([p_index, occurrences, xrefs])
        elif tag == 'table-wrap':
            table_wraps.append(node)
        elif tag == 'fig':
            figures.append(node.get('id'))

        excluded_below = ancestor_excluded or tag in EXCLUDED_ANCESTORS
        for position in range(len(node) - 1, -1, -1):
            stack.append((node[position], excluded_below))

    tables = []
    for wrap in table_wraps:
        rows = []
        for tr_index, tr in enumerate(wrap.iter('tr')):
            cell_texts = []
            codes = []
            for column, cell in enumerate(tr):
                cell_text = text_of(cell)
                cell_texts.append(cell_text)
                for start, end, capture in code_occurrences(cell_text):
                    codes.append([column, start, end, capture])
            if codes:
                rows.append([tr_index, cell_texts, codes])
        tables.append([wrap.get('id'), rows])

    document = [paragraphs, tables, figures]
    assert len(document) == 3
    return document


def load_document(path):
    root = ET.parse(path).getroot()
    return build_document(root)


def main():
    with open('cues.json', 'x', encoding='utf-8') as out:
        out.write('[')
        emitted = 0
        for i in range(DOCUMENT_COUNT):
            document = load_document(f'u{i}.xml')
            if emitted:
                out.write(',')
            json.dump(
                document,
                out,
                ensure_ascii=True,
                separators=(',', ':'),
            )
            emitted += 1
            del document
        out.write(']')
        assert emitted == DOCUMENT_COUNT


if __name__ == '__main__':
    main()
