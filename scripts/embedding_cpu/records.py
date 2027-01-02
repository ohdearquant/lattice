"""The same checks apply to timing output and to the download-free fixture."""
import math
from statistics import median


class Incomplete(ValueError):
    pass


class Unfinished(Incomplete):
    pass


class Different(ValueError):
    pass


def compare(left, right):
    if len(left) != 384 or len(right) != len(left):
        raise Different("vector dimensions")
    a, b = math.hypot(*left), math.hypot(*right)
    if not (abs(a - 1) < 0.001 and abs(b - 1) < 0.001):
        raise Different("non-finite or non-unit vector")
    score = math.fsum(x * y for x, y in zip(left, right)) / (a * b)
    if not score >= 0.9999:
        raise Different(f"cosine {score:.9g} below 0.9999")
    return score


def parse(stream, cases, count, *, inner=False):
    rows = {}
    for key, n in cases.items():
        line = stream.readline()
        if not line:
            raise Incomplete(f"missing case {key}")
        times = list(map(int, line.split()))
        if len(times) != count or any(t <= 0 for t in times):
            raise Incomplete(f"sample count or duration for {key}")
        forwards = None
        if inner:
            line = stream.readline()
            if not line:
                raise Incomplete(f"missing forward times for {key}")
            forwards = list(map(int, line.split()))
            if len(forwards) != count or any(not 0 < x <= t for x, t in zip(forwards, times)):
                raise Incomplete(f"invalid nested timing for {key}")
        vectors = []
        for _ in range(n):
            row = stream.readline()
            if not row:
                raise Incomplete(f"missing vector for {key}")
            vectors.append(list(map(float, row.split())))
        rows[key] = (times, vectors, forwards)
    if stream.read(1):
        raise Incomplete("unexpected output")
    return rows


def check(rows, reference, cases):
    if rows.keys() != cases.keys():
        raise Incomplete("case list differs")
    floors = {}
    for key, n in cases.items():
        actual = rows[key][1]
        baseline = reference[key.split(":")[1]]
        if len(actual) != n or len(baseline) != n:
            raise Incomplete(f"batch size differs for {key}")
        try:
            floors[key] = min(compare(a, b) for a, b in zip(actual, baseline, strict=True))
        except Different as exc:
            raise Different(f"{key}: {exc}") from exc
    return floors


def medians(samples, schedule, rounds):
    expected = {(engine, t, key) for (engine, t), cases in schedule.items() for key in cases}
    if set(samples) != expected:
        raise Incomplete("missing or extra timing row")
    result = {}
    for row, values in samples.items():
        if set(values) != set(range(rounds)):
            raise Incomplete(f"round count differs for {row}")
        result[row] = median(median(group) for group in values.values())
    return result


def paired(samples, base):
    if not base or samples.keys() != base.keys():
        raise Incomplete("unpaired rounds")
    return [median(samples[i]) / median(base[i]) for i in sorted(base)]


def verdict(ratios, copy):
    if len(ratios) != 8 or len(copy) != 8:
        return "draft"
    if max(ratios) < min(1, *copy):
        return "faster"
    if min(ratios) > max(1, *copy):
        return "slower"
    return "no clear difference"


def covered(intervals):
    """Wall time in at least one forward call, even when peers overlap."""
    total = end = 0
    for start, stop in sorted(intervals):
        if stop <= start:
            raise Incomplete("empty forward interval")
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def outside_forward(whole, inner):
    elapsed, shares = [], []
    for i, group in whole.items():
        pairs = list(zip(group, inner[i], strict=True))
        elapsed.append(median(total - part for total, part in pairs))
        shares.append(median(100 * (total - part) / total for total, part in pairs))
    share = median(shares)
    return [median(elapsed) / 1e6, share, int(share > 5)]


def rotation(items, index, rounds):
    # Each pair visits every arm in both orders, even for a two-round sweep.
    start = (index // 2) * len(items) // ((rounds + 1) // 2)
    order = items[start:] + items[:start]
    return order[::-1] if index % 2 else order


def control(pairs, limits):
    ratios = [b / a for a, b in pairs]
    lo, hi, low, high = limits
    return {"median": median(ratios), "ratios": ratios, "limits": limits,
            "within_limits": lo <= median(ratios) <= hi and all(low <= r <= high for r in ratios)}
