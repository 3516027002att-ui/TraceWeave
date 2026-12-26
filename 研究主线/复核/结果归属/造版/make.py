import hashlib
import json


H = "for each unit’s treatment history"
F = "fit a marginal structural model (MSM) for the outcome as a function of the treatment history"
G = "assess balance at each time point"
ORDINARY = "ordinary weights"
STABILIZED = "stabilized weights"

TEMPLATES = {
    0: "{A} are estimated {H} and used to {U}, while {B} are estimated {H} and used to {V}",
    1: "analysts estimate {A} {H} and use them to {U}. They estimate {B} {H} and use them to {V}",
    2: "to {U}, analysts use the {A} estimated {H}. To {V}, they use the {B} estimated {H}",
    3: "analysts estimate {A} and {B} {H}. They use the latter to {V} and the former to {U}",
    4: "analysts estimate {A} and {B} {H}. They use the former to {U} and the latter to {V}",
    5: "{A} are estimated {H} but not used to {U}, while {B} are estimated {H} and used to {V}",
    6: "{A} are estimated {H} and might be used to {U}, while {B} are estimated {H} and used to {V}",
}


def a_status(form):
    if form == 5:
        return "deny"
    if form == 6:
        return "possible"
    return "assert"


def make_edges(form, a, b, u, v, replacement, global_start):
    def span(text, local_start):
        return [global_start + local_start, global_start + local_start + len(text)]

    a_pos = replacement.index(a)
    b_pos = replacement.index(b)
    u_pos = replacement.index(u)
    v_pos = replacement.index(v)

    edge_a = {
        "kind": "ordinary" if a == ORDINARY else "stabilized",
        "use": "fit" if u == F else "assess",
        "status": a_status(form),
        "source": span(a, a_pos),
        "receiver": span(u, u_pos),
    }
    edge_b = {
        "kind": "ordinary" if b == ORDINARY else "stabilized",
        "use": "fit" if v == F else "assess",
        "status": "assert",
        "source": span(b, b_pos),
        "receiver": span(v, v_pos),
    }
    return [edge_a, edge_b]


def main():
    with open("text.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)

    paragraphs = data["text"]
    original = paragraphs[2]
    start_marker = "weights are estimated for each"
    tail_marker = " (Robins et al. 2000"
    start = original.find(start_marker)
    tail = original.find(tail_marker)

    if len(paragraphs) != 11 or start < 0 or tail < 0 or start >= tail:
        raise RuntimeError("unexpected text.json structure")

    offset_before_paragraph_2 = sum(len(p) + 1 for p in paragraphs[:2])
    global_replacement_start = offset_before_paragraph_2 + start

    cases = {}
    metadata = {}

    for a, b in ((ORDINARY, STABILIZED), (STABILIZED, ORDINARY)):
        for u, v in ((F, G), (G, F)):
            for form in range(7):
                replacement = TEMPLATES[form].format(
                    A=a, B=b, H=H, U=u, V=v
                )
                if not (
                    replacement.count(a) == 1
                    and replacement.count(b) == 1
                    and replacement.count(u) == 1
                    and replacement.count(v) == 1
                ):
                    raise RuntimeError("replacement placeholder ambiguity")

                new_paragraph = original[:start] + replacement + original[tail:]
                new_text = list(paragraphs)
                new_text[2] = new_paragraph
                full_text = "\n".join(new_text)
                key = hashlib.sha256(full_text.encode("utf-8")).hexdigest()

                if key in cases:
                    raise RuntimeError("duplicate anonymous key")

                cases[key] = {"text": new_text}
                metadata[key] = {
                    "form": form,
                    "edges": make_edges(
                        form, a, b, u, v, replacement,
                        global_replacement_start,
                    ),
                }

    if len(cases) != 28 or len(metadata) != 28:
        raise RuntimeError("unexpected case count")

    ordered_keys = sorted(cases)
    cases_out = {key: cases[key] for key in ordered_keys}
    metadata_out = {key: metadata[key] for key in ordered_keys}

    with open("cases.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cases_out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    with open("key.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(metadata_out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
