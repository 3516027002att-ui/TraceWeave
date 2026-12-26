import json
from fractions import Fraction


def fs(x):
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def affine_open_interval(base, slope, left, right):
    # Strict inequalities: left < base + slope*t < right.
    if slope == 0:
        return None, None, (left < base < right)
    if slope > 0:
        return (left - base) / slope, (right - base) / slope, True
    return (right - base) / slope, (left - base) / slope, True


def fixed_decimal(n, places):
    if n == 0:
        return "0." + "0" * places
    sign = "-" if n < 0 else ""
    value = abs(n)
    scale = 10 ** places
    whole = value // scale
    frac = value % scale
    return f"{sign}{whole}.{str(frac).zfill(places)}"


with open("groups.json", "r", encoding="utf-8") as fh:
    data = json.load(fh, parse_float=Fraction, parse_int=Fraction)

p_raw = data["p"]
b = data["b"]

p_total = sum(p_raw, Fraction(0))
p = [value / p_total for value in p_raw]

codes = [f"{i:03b}" for i in range(8)]
A1 = [int(code[0]) for code in codes]
A2 = [int(code[1]) for code in codes]
A3 = [int(code[2]) for code in codes]

u = [
    Fraction(1) if (A1[i] + A2[i] + A3[i]) % 2 == 0 else Fraction(-1)
    for i in range(8)
]


def contrast(q, xbits, y):
    den1 = sum(
        (q[i] for i in range(8) if xbits[i] == 1), Fraction(0)
    )
    den0 = sum(
        (q[i] for i in range(8) if xbits[i] == 0), Fraction(0)
    )
    num1 = sum(
        (q[i] * y[i] for i in range(8) if xbits[i] == 1), Fraction(0)
    )
    num0 = sum(
        (q[i] * y[i] for i in range(8) if xbits[i] == 0), Fraction(0)
    )
    return num1 / den1 - num0 / den0


def compute_D(q, baseline):
    return [
        contrast(q, A2, A1),
        contrast(q, A3, A2),
        contrast(q, A3, A1),
        contrast(q, A1, baseline),
        contrast(q, A3, baseline),
    ]


def compute_derivative(baseline):
    def contrast_derivative(xbits, y):
        den1 = sum(
            (p[i] for i in range(8) if xbits[i] == 1), Fraction(0)
        )
        den0 = sum(
            (p[i] for i in range(8) if xbits[i] == 0), Fraction(0)
        )
        num1 = sum(
            (u[i] * y[i] for i in range(8) if xbits[i] == 1), Fraction(0)
        )
        num0 = sum(
            (u[i] * y[i] for i in range(8) if xbits[i] == 0), Fraction(0)
        )
        return num1 / den1 - num0 / den0

    return [
        contrast_derivative(A2, A1),
        contrast_derivative(A3, A2),
        contrast_derivative(A3, A1),
        contrast_derivative(A1, baseline),
        contrast_derivative(A3, baseline),
    ]


def joint_masses(q):
    def pair_masses(xbits, ybits):
        values = []
        for xv in (0, 1):
            for yv in (0, 1):
                mass = sum(
                    (
                        q[i]
                        for i in range(8)
                        if xbits[i] == xv and ybits[i] == yv
                    ),
                    Fraction(0),
                )
                values.append(mass)
        return values

    return {
        "A1A2": pair_masses(A1, A2),
        "A1A3": pair_masses(A1, A3),
        "A2A3": pair_masses(A2, A3),
    }


d0 = compute_D(p, b)
derivative = compute_derivative(b)

printed = [
    Fraction(13, 100),
    Fraction(77, 500),
    Fraction(3, 40),
    Fraction(-9, 500),
    Fraction(9, 1000),
]
tolerance = Fraction(1, 2000)

constraints = []
positivity_records = []

for i in range(8):
    if u[i] > 0:
        lower = -p[i]
        upper = None
        source = f"positivity: q[{codes[i]}]={fs(p[i])}+t>0"
    else:
        lower = None
        upper = p[i]
        source = f"positivity: q[{codes[i]}]={fs(p[i])}-t>0"
    constraints.append((lower, upper, source))
    positivity_records.append(
        {
            "group": codes[i],
            "u": fs(u[i]),
            "p": fs(p[i]),
            "source": source,
            "lower": fs(lower) if lower is not None else None,
            "upper": fs(upper) if upper is not None else None,
        }
    )

printed_records = []
for j in range(5):
    left = printed[j] - tolerance
    right = printed[j] + tolerance
    lower, upper, possible = affine_open_interval(
        d0[j], derivative[j], left, right
    )
    if not possible:
        raise RuntimeError(
            f"printed restriction impossible for D[{j}]: {fs(d0[j])}"
        )
    source = f"printed: |D[{j}]-{fs(printed[j])}|<{fs(tolerance)}"
    constraints.append((lower, upper, source))
    printed_records.append(
        {
            "index": j,
            "printed": fs(printed[j]),
            "tolerance": fs(tolerance),
            "d0": fs(d0[j]),
            "derivative": fs(derivative[j]),
            "source": source,
            "lower": fs(lower) if lower is not None else None,
            "upper": fs(upper) if upper is not None else None,
        }
    )

lo = None
hi = None
lower_sources = []
upper_sources = []

for lower, upper, source in constraints:
    if lower is not None:
        if lo is None or lower > lo:
            lo = lower
            lower_sources = [source]
        elif lower == lo:
            lower_sources.append(source)
    if upper is not None:
        if hi is None or upper < hi:
            hi = upper
            upper_sources = [source]
        elif upper == hi:
            upper_sources.append(source)

if lo is None or hi is None:
    raise RuntimeError("feasible interval is not finite")
if lo >= hi:
    raise RuntimeError(
        f"empty feasible open interval: lo={fs(lo)}, hi={fs(hi)}"
    )


def make_example(t):
    q = [p[i] + t * u[i] for i in range(8)]
    for i in range(8):
        if q[i] <= 0:
            raise RuntimeError(
                f"nonpositive mass at t={fs(t)}, group {codes[i]}: {fs(q[i])}"
            )
    d = compute_D(q, b)
    for j in range(5):
        if not abs(d[j] - printed[j]) < tolerance:
            raise RuntimeError(
                f"printed value mismatch at t={fs(t)}, D[{j}]={fs(d[j])}"
            )
    masses = joint_masses(q)
    result = {
        "t": fs(t),
        "q": [fs(value) for value in q],
        "d": [fs(value) for value in d],
        "M": {
            key: [fs(value) for value in values]
            for key, values in masses.items()
        },
    }
    return result, masses


example_lo, masses_lo = make_example(lo / 2)
example_hi, masses_hi = make_example(hi / 2)

if masses_lo != masses_hi:
    raise RuntimeError("pairwise joint masses differ between examples")


def rounded_values_and_endpoints():
    rounded_rational = {}
    rounded_decimal = {}
    endpoints = []

    for places in range(3, 9):
        scale = 10 ** places
        rounded_ints = []
        decimals = []
        for j in range(5):
            scaled = d0[j] * scale
            twice = scaled * 2
            if twice.denominator == 1 and twice.numerator % 2 != 0:
                raise RuntimeError(
                    f"exact half-integer at d0[{j}] for {places} decimals: "
                    f"{fs(d0[j])}"
                )
            shifted = scaled + Fraction(1, 2)
            rounded_int = shifted.numerator // shifted.denominator
            rounded_ints.append(rounded_int)
            decimals.append(fixed_decimal(rounded_int, places))

        rounded_rational[str(places)] = [
            fs(Fraction(value, scale)) for value in rounded_ints
        ]
        rounded_decimal[str(places)] = decimals

        interval_lo = None
        interval_hi = None
        for j in range(5):
            center = Fraction(rounded_ints[j], scale)
            half_cell = Fraction(1, 2 * scale)
            lower, upper, possible = affine_open_interval(
                d0[j],
                derivative[j],
                center - half_cell,
                center + half_cell,
            )
            if not possible:
                raise RuntimeError(
                    f"empty rounding cell constraint at {places} decimals "
                    f"for D[{j}]"
                )
            if lower is not None:
                if interval_lo is None or lower > interval_lo:
                    interval_lo = lower
            if upper is not None:
                if interval_hi is None or upper < interval_hi:
                    interval_hi = upper

        if (
            interval_lo is None
            or interval_hi is None
            or interval_lo >= interval_hi
            or not (interval_lo < 0 < interval_hi)
        ):
            raise RuntimeError(
                f"invalid rounded feasible interval at {places} decimals"
            )
        endpoints.append([fs(interval_lo), fs(interval_hi)])

    return rounded_rational, rounded_decimal, endpoints


rounded_rational, rounded_decimal, endpoints = (
    rounded_values_and_endpoints()
)

result = {
    "lo": fs(lo),
    "hi": fs(hi),
    "d0": [fs(value) for value in d0],
    "derivative": [fs(value) for value in derivative],
    "bounds": {
        "strict": True,
        "positivity": positivity_records,
        "printed": printed_records,
        "feasible": {
            "open": True,
            "lower": fs(lo),
            "upper": fs(hi),
            "lower_sources": lower_sources,
            "upper_sources": upper_sources,
        },
    },
    "examples": [example_lo, example_hi],
    "rounded": rounded_rational,
    "rounded_decimal": rounded_decimal,
    "endpoints": endpoints,
}

with open("rounded.json", "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
