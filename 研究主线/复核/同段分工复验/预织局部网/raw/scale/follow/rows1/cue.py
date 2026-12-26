# cue.py
import re
import json
import xml.etree.ElementTree as ET

H_RE = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
SUFFIX_RE = re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
DEC_RE = re.compile(r'(?:not\s+)?(?:accept(?:ed)?|support(?:ed)?|reject(?:ed)?|yes|no|confirmed|valid(?:ated)?)\.?', re.IGNORECASE)
NUM_RE = re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
PATH_RE = re.compile(r'→|->|⇒|➔')
P_RE = re.compile(r'p(?:[\s\-]*values?)?\.?', re.IGNORECASE)


def process_file(path, out):
    tree = ET.parse(path)
    root = tree.getroot()
    body = root.find('body')
    if body is None:
        out.write('[]')
        return

    out.write('[')
    first_row = True

    for wrap_index, wrap in enumerate(body.iter('table-wrap')):
        header = None
        for row_index, row in enumerate(wrap.iter('tr')):
            cells = [''.join(c.itertext()).strip() for c in row]
            if row_index == 0:
                header = cells

            if not any(H_RE.search(cell) for cell in cells):
                continue

            codes = []
            decisions = []
            numbers = []
            paths = []

            for column, cell in enumerate(cells):
                for m in H_RE.finditer(cell):
                    sub = SUFFIX_RE.match(cell[m.end():]) is not None
                    codes.append([column, m.start(), m.end(), m.group(1), int(sub)])

                if DEC_RE.fullmatch(cell):
                    decisions.append([column, cell])

                for m in NUM_RE.finditer(cell):
                    numbers.append([column, m.start(), m.end(), m.group(0)])

                if PATH_RE.search(cell):
                    paths.append(column)

            if len(header) == len(cells):
                ptest = [
                    [column, header_text, cells[column]]
                    for column, header_text in enumerate(header)
                    if P_RE.fullmatch(header_text)
                ]
            else:
                ptest = []

            record = [
                wrap_index,
                row_index,
                len(cells),
                codes,
                decisions,
                numbers,
                paths,
                ptest
            ]

            if not first_row:
                out.write(',')
            out.write(json.dumps(record, ensure_ascii=True, separators=(',', ':')))
            first_row = False

    out.write(']')


def main():
    with open('cues.json', 'x', encoding='utf-8') as out:
        out.write('[')
        for i in range(1042):
            if i:
                out.write(',')
            process_file('u' + str(i) + '.xml', out)
        out.write(']')


if __name__ == '__main__':
    main()
