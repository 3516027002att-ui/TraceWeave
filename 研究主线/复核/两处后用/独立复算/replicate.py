import json
import re
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from pathlib import Path


BASE = Path(__file__).resolve().parent
INPUT_PATH = BASE / "input.json"
OUTPUT_PATH = BASE / "result.json"
NUM = r"[+-]?\d+(?:\.\d+)?"


def get_cell(cells, cell_id):
    key = str(cell_id)
    if key not in cells:
        raise ValueError(f"missing cell {cell_id}")
    cell = cells[key]
    if not isinstance(cell, dict) or "source" not in cell or "output" not in cell:
        raise ValueError(f"cell {cell_id} lacks source/output")
    if not isinstance(cell["source"], str) or not isinstance(cell["output"], str):
        raise ValueError(f"cell {cell_id} source/output is not text")
    return cell["source"], cell["output"]


def parse_confusion(output, cell_id):
    rows = {}
    for label in ("Survived", "Recidivated"):
        match = re.search(
            rf"(?m)^[ \t]*{label}[ \t]+(\d+)[ \t]+(\d+)\b", output
        )
        if not match:
            raise ValueError(f"cell {cell_id}: cannot parse {label} row")
        rows[label] = (int(match.group(1)), int(match.group(2)))
    tn, fp = rows["Survived"]
    fn, tp = rows["Recidivated"]
    if min(tn, fp, fn, tp) <= 0:
        raise ValueError(f"cell {cell_id}: confusion counts must be positive")
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def reduced_pair(value):
    value = Fraction(value)
    if value <= 0:
        raise ValueError("rate ratio must be positive")
    return [value.numerator, value.denominator]


def compute_rates(cells):
    pairs = [(75, 77), (84, 83), (89, 90)]
    result = []
    for black_id, white_id in pairs:
        black = parse_confusion(get_cell(cells, black_id)[1], black_id)
        white = parse_confusion(get_cell(cells, white_id)[1], white_id)

        def totals(group):
            tn, fp, fn, tp = (group[k] for k in ("tn", "fp", "fn", "tp"))
            grand = tn + fp + fn + tp
            fp_denominators = [fp + tn, grand, fp + tp]
            fn_denominators = [fn + tp, grand, fn + tn]
            return fp_denominators, fn_denominators

        b_fp_den, b_fn_den = totals(black)
        w_fp_den, w_fn_den = totals(white)

        fp_ratios = [
            reduced_pair(
                Fraction(black["fp"], b_den) / Fraction(white["fp"], w_den)
            )
            for b_den, w_den in zip(b_fp_den, w_fp_den)
        ]
        fn_ratios = [
            reduced_pair(
                Fraction(white["fn"], w_den) / Fraction(black["fn"], b_den)
            )
            for b_den, w_den in zip(b_fn_den, w_fn_den)
        ]
        result.append([fp_ratios, fn_ratios])

    if len(result) != 3 or any(
        len(pair) != 2
        or any(len(metric) != 3 for metric in pair)
        or any(len(p) != 2 for metric in pair for p in metric)
        for pair in result
    ):
        raise ValueError("rates must have shape 3 x 2 x 3 of pairs")
    return result


def compute_printed(cells):
    result = []
    for cell_id in (79, 82, 92, 94):
        source, _ = get_cell(cells, cell_id)
        match = re.search(rf"(?<![\d.])({NUM})\s*/\s*({NUM})(?![\d.])", source)
        if not match:
            raise ValueError(f"cell {cell_id}: cannot parse decimal division")
        numerator = float(match.group(1))
        denominator = float(match.group(2))
        if denominator == 0.0:
            raise ValueError(f"cell {cell_id}: zero denominator")
        quotient = numerator / denominator
        result.append(100.0 * (quotient - 1.0))
    if len(result) != 4:
        raise ValueError("printed must contain four numbers")
    return result


def parse_hazard_formulas(source, cell_id):
    pattern = re.compile(
        r'print\(\s*"(?P<label>[^"]+?):\s*%\.2f"\s*%\s*'
        r'\(\s*math\.exp\((?P<expr>[^)]*)\)\s*\)\s*\)'
    )
    formulas = {}
    for match in pattern.finditer(source):
        label_match = re.fullmatch(
            r"(White|Black)\s+(High|Medium)\s+Hazard", match.group("label").strip()
        )
        if not label_match:
            raise ValueError(f"cell {cell_id}: unrecognized formula label")
        key = (label_match.group(1), label_match.group(2))
        if key in formulas:
            raise ValueError(f"cell {cell_id}: duplicate formula for {key}")
        literals = [
            Decimal(text)
            for text in re.findall(rf"{NUM}", match.group("expr"))
        ]
        if not literals:
            raise ValueError(f"cell {cell_id}: formula has no numeric literals")
        formulas[key] = literals
    expected = {
        ("White", "High"),
        ("Black", "High"),
        ("White", "Medium"),
        ("Black", "Medium"),
    }
    if set(formulas) != expected:
        raise ValueError(f"cell {cell_id}: incomplete hazard formulas")
    return formulas


def level_coefficients(formulas, level):
    white_literals = formulas[("White", level)]
    black_literals = formulas[("Black", level)]
    if len(white_literals) != 1 or len(black_literals) != 2:
        raise ValueError(f"unexpected {level} formula structure")
    main = white_literals[0]
    positions = [i for i, value in enumerate(black_literals) if value == main]
    if len(positions) != 1:
        raise ValueError(f"{level} main coefficient is not shared exactly once")
    interaction = black_literals[1 - positions[0]]
    return main, interaction


def round2_string(value):
    rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    if rounded == 0:
        rounded = Decimal("0.00")
    return format(rounded, "f")


def compute_hazards(cells):
    source, _ = get_cell(cells, 52)
    formulas = parse_hazard_formulas(source, 52)
    main_high, interaction_high = level_coefficients(formulas, "High")
    main_medium, interaction_medium = level_coefficients(formulas, "Medium")
    shifts = [
        (Decimal("0"), Decimal("0")),
        (Decimal("-0.0005"), Decimal("0")),
        (Decimal("0"), Decimal("0.0005")),
        (Decimal("-0.0005"), Decimal("0.0005")),
    ]
    grid = []
    with localcontext() as ctx:
        ctx.prec = 60
        for high_shift, medium_shift in shifts:
            shifted_high = main_high + high_shift
            shifted_medium = main_medium + medium_shift
            exponents = [
                shifted_high,
                interaction_high + shifted_high,
                shifted_medium,
                interaction_medium + shifted_medium,
            ]
            values = [exponent.exp() for exponent in exponents]
            grid.append([round2_string(value) for value in values])
    if len(grid) != 4 or any(len(row) != 4 for row in grid):
        raise ValueError("grid must have shape 4 x 4")
    return grid


def first_table_exp_coefficients(output, cell_id):
    start = re.search(
        r"(?m)^[ \t]*coef[ \t]+exp\(coef\)[ \t]+se\(coef\)", output
    )
    if not start:
        raise ValueError(f"cell {cell_id}: first coefficient table not found")
    remainder = output[start.end():]
    end = re.search(r"(?m)^[ \t]*---", remainder)
    table = remainder[: end.start()] if end else remainder
    coefficients = {}
    for match in re.finditer(
        rf"(?m)^[ \t]*score_factor(High|Medium)[ \t]+({NUM})[ \t]+({NUM})\b",
        table,
    ):
        level = match.group(1)
        if level in coefficients:
            raise ValueError(f"cell {cell_id}: duplicate {level} exp(coef)")
        coefficients[level] = Decimal(match.group(3))
    if set(coefficients) != {"High", "Medium"}:
        raise ValueError(f"cell {cell_id}: incomplete exp(coef) entries")
    return coefficients


def compute_separate(cells):
    white = first_table_exp_coefficients(get_cell(cells, 60)[1], 60)
    black = first_table_exp_coefficients(get_cell(cells, 61)[1], 61)
    values = [
        white["High"],
        black["High"],
        white["Medium"],
        black["Medium"],
    ]
    with localcontext() as ctx:
        ctx.prec = 60
        result = [
            float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
            for value in values
        ]
    if len(result) != 4:
        raise ValueError("separate must contain four values")
    return result


def parse_control_intercept(source, cell_id):
    match = re.search(
        rf"(?m)^[ \t]*control[ \t]*<-[ \t]*exp\([ \t]*({NUM})[ \t]*\)"
        rf"[ \t]*/[ \t]*\([ \t]*1[ \t]*\+[ \t]*exp\([ \t]*({NUM})[ \t]*\)[ \t]*\)",
        source,
    )
    if not match:
        raise ValueError(f"cell {cell_id}: cannot parse logistic intercept")
    if Decimal(match.group(1)) != Decimal(match.group(2)):
        raise ValueError(f"cell {cell_id}: inconsistent logistic intercept")
    return Decimal(match.group(1))


def parse_b(source, cell_id):
    match = re.search(
        rf"exp\([ \t]*({NUM})[ \t]*\)[ \t]*/[ \t]*"
        rf"\([ \t]*1[ \t]*-[ \t]*control[ \t]*\+[ \t]*"
        rf"\([ \t]*control[ \t]*\*[ \t]*exp\([ \t]*({NUM})[ \t]*\)[ \t]*\)[ \t]*\)",
        source,
    )
    if not match:
        raise ValueError(f"cell {cell_id}: cannot parse b expression")
    if Decimal(match.group(1)) != Decimal(match.group(2)):
        raise ValueError(f"cell {cell_id}: inconsistent b values")
    return Decimal(match.group(1))


def compute_age(cells):
    intercepts = [
        parse_control_intercept(get_cell(cells, 23)[0], 23),
        parse_control_intercept(get_cell(cells, 39)[0], 39),
    ]
    bs = [
        parse_b(get_cell(cells, 27)[0], 27),
        parse_b(get_cell(cells, 41)[0], 41),
    ]
    matrix = []
    with localcontext() as ctx:
        ctx.prec = 60
        for b_value in bs:
            row = []
            exp_b = b_value.exp()
            for intercept in intercepts:
                control = Decimal(1) / (Decimal(1) + (-intercept).exp())
                ratio = exp_b / (
                    Decimal(1) - control + control * exp_b
                )
                row.append(str(+ratio))
            matrix.append(row)
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("age must have shape 2 x 2")
    return matrix


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("cells"), dict):
        raise ValueError("input.json must contain a cells object")
    cells = data["cells"]
    result = {
        "rates": compute_rates(cells),
        "printed": compute_printed(cells),
        "grid": compute_hazards(cells),
        "separate": compute_separate(cells),
        "age": compute_age(cells),
    }
    if list(result) != ["rates", "printed", "grid", "separate", "age"]:
        raise ValueError("unexpected output keys")
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print("replicate.py result.json")


if __name__ == "__main__":
    main()
