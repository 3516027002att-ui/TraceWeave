# cue.py
import json
import re
import xml.etree.ElementTree as ET

ARROW_RE = re.compile(r'(?:[-–—=]+[>＞]|→|⇒|➔|⟶|⟹|➜|➝|⟾|➞|⟿)')
MEDIATION_RE = re.compile(r'\b(?:mediat[a-z]*|indirect(?:ly)?|intervening)\b', re.IGNORECASE)
EXCLUDED_ANCESTORS = frozenset((
    'p', 'table-wrap', 'table-wrap-foot', 'caption', 'table', 'disp-formula', 'fig',
))

with open('cues.json', 'x', encoding='utf-8') as out:
    out.write('[')
    for file_index in range(1566):
        root = ET.parse(f'u{file_index}.xml').getroot()
        body = root.find('body')

        rows = []
        if body is not None:
            for wrap_index, wrap in enumerate(body.iter('table-wrap')):
                for tr_index, tr in enumerate(wrap.iter('tr')):
                    cells = [
                        ''.join(child.itertext()).strip()
                        for child in tr
                    ]
                    hits = []
                    for cell_index, cell in enumerate(cells):
                        for match in ARROW_RE.finditer(cell):
                            hits.append([cell_index, match.start(), match.end()])
                    if hits:
                        rows.append([wrap_index, tr_index, cells, hits])

        paragraphs = []
        if body is not None:
            parents = {}
            for parent in body.iter():
                for child in parent:
                    parents[child] = parent

            for p_index, p in enumerate(body.iter('p')):
                ancestor = parents.get(p)
                excluded = False
                while ancestor is not None:
                    if ancestor.tag in EXCLUDED_ANCESTORS:
                        excluded = True
                        break
                    ancestor = parents.get(ancestor)
                if excluded:
                    continue

                text = ''.join(p.itertext()).strip()
                matches = [
                    [match.start(), match.end()]
                    for match in MEDIATION_RE.finditer(text)
                ]
                if not matches:
                    continue

                refs = [
                    q.get('rid')
                    for q in p.iter('xref')
                    if q.get('ref-type') == 'table'
                ]
                paragraphs.append([p_index, matches, refs])

        if file_index:
            out.write(',')
        out.write(json.dumps([rows, paragraphs], ensure_ascii=True))
    out.write(']')
