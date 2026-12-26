import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import gc
import json
import re

import numpy as np


ROOT = os.path.dirname(os.path.abspath(__file__))
INPUTS_PATH = os.path.join(ROOT, "inputs.json")
OUTPUT_PATH = os.path.join(ROOT, "cross.json")
MODELS = ("dec", "qwen", "bloom", "smol")
BATCH_NAMES = tuple(f"{i:02d}" for i in range(34))

STATE_RE = re.compile(
    r"In (North Carolina|Texas), the state with the "
    r"(fifth|sixth)-largest growth in personal income, "
    r"(professional, scientific, and technical services|finance and insurance) "
    r"was the leading contributor to the increase in earnings\."
)

RANK_INDEX = {"fifth": 0, "sixth": 1}
INDUSTRY_INDEX = {
    "professional, scientific, and technical services": 0,
    "finance and insurance": 1,
}

# Cell bits are (rank_match, industry_match), in 00, 01, 10, 11 order.
ATT_NEG = -1
ATT_UNSAID = 0
ATT_POS = 1
OTHER_ATTITUDES = (ATT_NEG, ATT_UNSAID, ATT_POS)

SCORE_EPS = 1e-4
DENOM_EPS = 1e-12


def parse_state_segment(segment):
    if "A reviewer proposed" in segment:
        style = 1
        if "The report rejected this explanation" in segment:
            attitude = ATT_NEG
        elif "The report accepted this explanation" in segment:
            attitude = ATT_POS
        else:
            raise ValueError("review clause without accept/reject")
        return style, attitude
    if "The report states" in segment:
        style = 0
        if "was not the reason" in segment:
            attitude = ATT_NEG
        elif "was the reason" in segment:
            attitude = ATT_POS
        else:
            raise ValueError("report clause without stance")
        return style, attitude
    return None, ATT_UNSAID


def parse_inputs():
    with open(INPUTS_PATH, encoding="utf-8") as f:
        inputs = json.load(f)
    if len(inputs) != 136:
        raise ValueError(f"expected 136 inputs, got {len(inputs)}")

    id_to_row = {}
    for row, item in enumerate(inputs):
        ident = str(item["id"])
        if ident in id_to_row:
            raise ValueError(f"duplicate input id {ident}")
        id_to_row[ident] = row

    arrangements = []
    arrangement_index = {}

    for row, item in enumerate(inputs):
        body = item["body"]
        matches = list(STATE_RE.finditer(body))
        if len(matches) != 2:
            raise ValueError(f"row {row}: expected two state sentences")

        states = []
        explicit_styles = set()
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            segment = body[match.end():end]
            style, attitude = parse_state_segment(segment)
            if style is not None:
                explicit_styles.add(style)
            state_name, rank_word, industry_phrase = match.groups()
            states.append(
                {
                    "name": state_name,
                    "rank": RANK_INDEX[rank_word],
                    "industry": INDUSTRY_INDEX[industry_phrase],
                    "attitude": attitude,
                }
            )

        if len(explicit_styles) > 1:
            raise ValueError(f"row {row}: mixed styles")
        styles = (next(iter(explicit_styles)),) if explicit_styles else (0, 1)

        state_order = tuple(s["name"] for s in states)
        assignments = tuple((s["rank"], s["industry"]) for s in states)
        key = (state_order, assignments)
        if key not in arrangement_index:
            arrangement_index[key] = len(arrangements)
            arrangements.append(
                {
                    "states": tuple(
                        {
                            "name": s["name"],
                            "rank": s["rank"],
                            "industry": s["industry"],
                        }
                        for s in states
                    ),
                    "lookup": {},
                }
            )
        arr = arrangements[arrangement_index[key]]
        attitudes = tuple(s["attitude"] for s in states)
        for style in styles:
            lookup_key = (style, attitudes)
            if lookup_key in arr["lookup"]:
                raise ValueError(f"row {row}: duplicate body condition {lookup_key}")
            arr["lookup"][lookup_key] = row

    if len(arrangements) != 8:
        raise ValueError(f"expected 8 arrangements, got {len(arrangements)}")

    records_meta = []
    for style in (0, 1):
        for arr in arrangements:
            states = arr["states"]
            for which in (0, 1):
                target = states[which]
                other = states[1 - which]
                for other_att in OTHER_ATTITUDES:
                    att_lo = [0, 0]
                    att_lo[which] = ATT_NEG
                    att_lo[1 - which] = other_att
                    att_hi = [0, 0]
                    att_hi[which] = ATT_POS
                    att_hi[1 - which] = other_att
                    lo = arr["lookup"].get((style, tuple(att_lo)))
                    hi = arr["lookup"].get((style, tuple(att_hi)))
                    if lo is None or hi is None:
                        raise ValueError(
                            f"missing pair style={style} which={which} other={other_att}"
                        )
                    for ask in (1, 2):
                        group_base = 4 if ask == 1 else 8
                        cols = []
                        for cell in range(4):
                            rank_bit = (cell >> 1) & 1
                            industry_bit = cell & 1
                            rank_idx = target["rank"] if rank_bit else other["rank"]
                            industry_idx = (
                                target["industry"] if industry_bit else other["industry"]
                            )
                            cols.append(group_base + rank_idx * 2 + industry_idx)
                        records_meta.append(
                            {
                                "lo": lo,
                                "hi": hi,
                                "which": which,
                                "ask": ask,
                                "cols": tuple(cols),
                                "style": style,
                            }
                        )

    if len(records_meta) != 192:
        raise ValueError(f"expected 192 records, got {len(records_meta)}")
    return id_to_row, records_meta


def load_model_answers(model, id_to_row):
    ans_diff = {}
    batch_orders = []
    model_dir = os.path.join(ROOT, model)
    for batch in BATCH_NAMES:
        path = os.path.join(model_dir, f"{batch}.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        answers = data["answers"]
        if len(answers) != 48:
            raise ValueError(f"{model}/{batch}.json: expected 48 answers")
        order = []
        seen = set()
        for answer in answers:
            row = id_to_row[str(answer["row"])]
            if row not in seen:
                seen.add(row)
                order.append(row)
            col = int(answer["col"])
            value = float(answer["difference"])
            ans_diff.setdefault(row, {})[col] = value
        if len(order) != 4:
            raise ValueError(f"{model}/{batch}.json: expected four segments")
        batch_orders.append(tuple(order))

    for row in range(136):
        cols = ans_diff.get(row)
        if cols is None or len(cols) != 12:
            raise ValueError(f"{model}: incomplete answer columns for row {row}")
    return ans_diff, batch_orders


def make_answer_records(records_meta, ans_diff):
    records = []
    for meta in records_meta:
        lo = meta["lo"]
        hi = meta["hi"]
        ask = meta["ask"]
        direction = 1.0 if ask == 1 else -1.0
        lo_ans = ans_diff[lo]
        hi_ans = ans_diff[hi]
        four = [
            float((hi_ans[col] - lo_ans[col]) * direction)
            for col in meta["cols"]
        ]
        best = bool(
            four[3] > SCORE_EPS
            and min(
                four[3] - four[2],
                four[3] - four[1],
                four[3] - four[0],
            )
            > SCORE_EPS
        )
        extra = bool(
            (four[3] - four[2] - four[1] + four[0]) > SCORE_EPS
        )
        records.append(
            {
                "lo": lo,
                "hi": hi,
                "which": meta["which"],
                "ask": ask,
                "four": four,
                "raw_interaction": None,
                "best": best,
                "extra": extra,
                "style": meta["style"],
            }
        )
    return records


def get_layer_keys(model):
    path = os.path.join(ROOT, model, f"{BATCH_NAMES[0]}.npz")
    with np.load(path, allow_pickle=False) as npz:
        keys = [str(k) for k in npz.files]

    def sort_key(value):
        if value.isdigit():
            return (0, int(value), value)
        return (1, 0, value)

    return sorted(keys, key=sort_key)


def load_layer_vectors(model, layer_key, batch_orders):
    vectors = {}
    model_dir = os.path.join(ROOT, model)
    for batch_idx, batch in enumerate(BATCH_NAMES):
        path = os.path.join(model_dir, f"{batch}.npz")
        with np.load(path, allow_pickle=False) as npz:
            if layer_key not in npz.files:
                raise ValueError(f"{model}/{batch}.npz: missing layer {layer_key}")
            array = np.asarray(npz[layer_key])
            if array.shape[0] != 52:
                raise ValueError(
                    f"{model}/{batch}.npz layer {layer_key}: bad shape {array.shape}"
                )
            by_segment = array.reshape(4, 13, -1)
            order = batch_orders[batch_idx]
            for seg_idx, row in enumerate(order):
                vectors[row] = by_segment[seg_idx]
    if len(vectors) != 136:
        raise ValueError(f"{model} layer {layer_key}: expected 136 segments")
    return vectors


def make_vector_records(records_meta, vectors):
    records = []
    for meta in records_meta:
        lo = meta["lo"]
        hi = meta["hi"]
        lo_rows = vectors[lo]
        hi_rows = vectors[hi]
        four = []
        diffs = []
        for col in meta["cols"]:
            obs = 1 + col
            diff = (
                np.asarray(hi_rows[obs], dtype=np.float64)
                - np.asarray(lo_rows[obs], dtype=np.float64)
            )
            diffs.append(diff)
            four.append(float(np.dot(diff, diff)))

        total = four[0] + four[1] + four[2] + four[3]
        if total > DENOM_EPS:
            normalized = [value / total for value in four]
            best = bool(
                min(
                    normalized[3] - normalized[2],
                    normalized[3] - normalized[1],
                    normalized[3] - normalized[0],
                )
                > SCORE_EPS
            )
            extra = bool(
                (
                    normalized[3]
                    - normalized[2]
                    - normalized[1]
                    + normalized[0]
                )
                > SCORE_EPS
            )
            interaction = diffs[3] - diffs[2] - diffs[1] + diffs[0]
            raw_interaction = float(np.dot(interaction, interaction) / total)
        else:
            best = False
            extra = False
            raw_interaction = 0.0

        records.append(
            {
                "lo": lo,
                "hi": hi,
                "which": meta["which"],
                "ask": meta["ask"],
                "four": four,
                "raw_interaction": raw_interaction,
                "best": best,
                "extra": extra,
                "style": meta["style"],
            }
        )
    return records


def main():
    id_to_row, records_meta = parse_inputs()
    output = {}
    for model in MODELS:
        ans_diff, batch_orders = load_model_answers(model, id_to_row)
        model_output = {"answer": make_answer_records(records_meta, ans_diff)}
        for layer_key in get_layer_keys(model):
            vectors = load_layer_vectors(model, layer_key, batch_orders)
            model_output[layer_key] = make_vector_records(records_meta, vectors)
            del vectors
            gc.collect()
        output[model] = model_output

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
