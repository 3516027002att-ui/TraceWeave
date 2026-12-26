import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

_OUTPUT = "audit.json"
_MIN_AVAILABLE_BYTES = 1600 * 1024 * 1024


def _local_name(tag):
    if isinstance(tag, str):
        if tag.startswith("{"):
            end = tag.find("}")
            if end != -1:
                return tag[end + 1:]
        return tag
    return ""


def _get_attr(elem, name):
    value = elem.get(name)
    if value is not None:
        return value
    for key, val in elem.attrib.items():
        if _local_name(key) == name:
            return val
    return None


def _direct_title_text(sec):
    for child in sec:
        if _local_name(child.tag) == "title":
            return "".join(child.itertext())
    return ""


def _available_memory_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.ullAvailPhys)

    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        pages = None
        page_size = None
    if pages is not None and page_size is not None and pages >= 0 and page_size > 0:
        return int(pages) * int(page_size)

    with open("/proc/meminfo", "r", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) >= 2:
                    return int(fields[1]) * 1024
    raise RuntimeError("unable to determine available memory")


def _ensure_memory():
    if _available_memory_bytes() < _MIN_AVAILABLE_BYTES:
        raise MemoryError("available memory is below 1600 MiB")


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _find_xml_files():
    files = [path for path in Path(".").glob("*.xml") if path.is_file()]
    files.sort(key=lambda path: (path.stem, path.name))
    return files


def _write_article_marks(out, path):
    root = ET.parse(path).getroot()

    body = None
    body_pos = 0
    for pos, child in enumerate(root):
        if _local_name(child.tag) == "body":
            body = child
            body_pos = pos
            break
    if body is None:
        return

    counts = {}
    for elem in body.iter():
        tag = _local_name(elem.tag)
        if tag == "fig" or tag == "table-wrap":
            ident = _get_attr(elem, "id")
            if ident is not None:
                key = (tag, ident)
                counts[key] = counts.get(key, 0) + 1

    tag_stack = []
    path_stack = []
    p_stack = []
    sec_stack = []
    p_counter = 0
    xref_index = 0
    first_mark = True

    def enter(elem, child_pos):
        nonlocal p_counter, xref_index, first_mark
        tag = _local_name(elem.tag)
        path_stack.append(child_pos)

        if tag == "p":
            p_stack.append(p_counter)
            p_counter += 1
        elif tag == "sec":
            sec_stack.append(_direct_title_text(elem))

        if tag == "xref":
            ref_type = _get_attr(elem, "ref-type")
            if ref_type == "fig" or ref_type == "table":
                raw_rid = _get_attr(elem, "rid")
                ids = []
                if raw_rid:
                    seen = set()
                    for token in raw_rid.split():
                        if token not in seen:
                            seen.add(token)
                            ids.append(token)

                target_tag = "fig" if ref_type == "fig" else "table-wrap"
                matches = [counts.get((target_tag, ident), 0) for ident in ids]
                mark = {
                    "i": xref_index,
                    "type": ref_type,
                    "ids": ids,
                    "text": "".join(elem.itertext()),
                    "ancestors": list(tag_stack),
                    "p": p_stack[-1] if p_stack else -1,
                    "path": list(path_stack),
                    "heading": sec_stack[-1] if sec_stack else "",
                    "matches": matches,
                }

                if first_mark:
                    first_mark = False
                else:
                    out.write(",")
                out.write(_json_text(mark))
                xref_index += 1

        tag_stack.append(tag)
        return tag

    body_tag = enter(body, body_pos)
    frames = [[body, 0, body_tag]]
    while frames:
        frame = frames[-1]
        elem = frame[0]
        next_child = frame[1]
        if next_child < len(elem):
            child = elem[next_child]
            frame[1] = next_child + 1
            child_tag = enter(child, next_child)
            frames.append([child, 0, child_tag])
        else:
            frames.pop()
            tag = frame[2]
            if tag == "p":
                p_stack.pop()
            elif tag == "sec":
                sec_stack.pop()
            tag_stack.pop()
            path_stack.pop()


def main():
    _ensure_memory()
    files = _find_xml_files()

    out = None
    created = False
    try:
        out = open(_OUTPUT, "x", encoding="utf-8", newline="\n")
        created = True
        out.write("{")
        for index, path in enumerate(files):
            _ensure_memory()
            if index:
                out.write(",")
            out.write(_json_text(path.stem))
            out.write(":[")
            _write_article_marks(out, path)
            out.write("]")
        out.write("}")
        out.close()
        out = None
    except BaseException:
        if out is not None:
            try:
                out.close()
            except OSError:
                pass
        if created:
            try:
                os.remove(_OUTPUT)
            except OSError:
                pass
        raise

    print(len(files))


if __name__ == "__main__":
    main()
