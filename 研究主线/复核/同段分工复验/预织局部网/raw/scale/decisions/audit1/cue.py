# cue.py
import re
import json
import xml.etree.ElementTree

CODE_RE = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
SUB_RE = re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
DECISION_RE = re.compile(
    r'(?:not\s+)?(?:accept(?:ed)?|support(?:ed)?|reject(?:ed)?|yes|no|confirmed|valid(?:ated)?)\.?',
    re.IGNORECASE,
)


def rows_for_file(path):
    root = xml.etree.ElementTree.parse(path).getroot()
    body = root.find('body')
    assert body is not None

    rows = []
    for wrap_idx, wrap in enumerate(body.iter('table-wrap')):
        for row_idx, row in enumerate(wrap.iter('tr')):
            codes = []
            decisions = []

            for child_idx, child in enumerate(row):
                text = ''.join(child.itertext()).strip()

                for match in CODE_RE.finditer(text):
                    subflag = 1 if SUB_RE.match(text, match.end()) else 0
                    codes.append([
                        child_idx,
                        match.start(),
                        match.end(),
                        match.group(1),
                        subflag,
                    ])

                if DECISION_RE.fullmatch(text):
                    decisions.append([child_idx, text])

            if codes or decisions:
                rows.append([wrap_idx, row_idx, codes, decisions])

    return rows


with open('cues.json', 'x', encoding='utf-8') as out:
    out.write('[')
    for file_idx in range(788):
        if file_idx:
            out.write(',')
        file_rows = rows_for_file('u%d.xml' % file_idx)
        out.write(json.dumps(file_rows, ensure_ascii=True))
    out.write(']')
