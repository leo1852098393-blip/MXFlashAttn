"""The cost model of the decode: what the fixed cost of a batch really is.

The traffic model (``decode_traffic_model.py``) says that the decode is DRAM
bound: the compulsory traffic of the KV cache explains the time.  That model
leaves one term unexplained - the cost that does not grow with the length of
the KV cache.  The fit of that term says that our fixed cost grows with the
batch (about 40 us at one request, about 300 us at sixty four) while the
vendor's does not (about 54 us at every batch).  The gap is the largest
unexplained lever left in the decode.

There are two ways to pay a cost that does not grow with the length of the KV
cache:

* the **shape** pays it - the kernel launch, the grid ramp, the tail - and the
  vendor pays it too;
* the **implementation** pays it - the split partials that the decode kernel
  writes and the merge kernel reads back are traffic that grows with the batch
  and with the number of splits, and not with the length of the KV cache.

The partial traffic is the second kind, and it is measurable from the source:
the decode kernel writes, for every (split, batch, kv head, query head), a
vector of ``D`` floats and four floats of log-sum-exp; the merge reads them
back.  The bytes are therefore

    partial = 2 * (B * Hkv * GQ * splits * (D * 4 + 4 * 4))

for the write and the read back, and they are constant over the length of the
KV cache.  Inside one series that constant is collinear with the intercept,
so a fit over the length of the KV cache cannot separate the two.  Over the
whole sweep it can: the partial traffic changes with the batch and with the
number of splits while the compulsory traffic changes with the length of the
KV cache.

So this script does four things, in this order:

1. fit every (batch, gqa, splits, variant) series over the length of the KV
   cache, which gives the fixed cost of that shape;
2. subtract the fixed cost of the vendor for the same shape, which leaves the
   cost that only this implementation pays;
3. regress that excess on the partial traffic - if the excess is the partial
   traffic, the excess is proportional to its bytes and the implied bandwidth
   is a real one;
4. build the model that predicts the time of a shape for a number of splits
   that was never measured, and check that the model picks the number of
   splits that the measurement picked where it was measured.

The last point matters: the sweep probed the splits 8, 16, 32 and 64.  The
model says where the optimum of a large batch is, and if that optimum is
outside the probed range then the sweep never looked at it.

This needs no device.  It reads the sweeps of the faithful instrument.

usage:
    python decode_cost_model.py --sweep docs/results/route_table_d128.json \
        --sweep docs/results/route_table_b1_full.json \
        --output docs/results/decode_cost_model.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

# The measured peak of the device: the read_sum kernel of the bandwidth probe
# moved 2 GiB in 1.3327 ms.
PEAK_GBS = 1611.4

VENDOR = "vendor"
PROBED_SPLITS = (8, 16, 32, 64)


def _median(samples):
    return statistics.median(samples)


def _merge_case(base, other):
    """The union of the arms of two sweeps that measured the same shape.

    A shape that two sweeps measured has two sets of arms, and the later
    sweep only says something about the arms it measured.  Replacing the case
    would throw the arms of the first sweep away, and the model would never
    see the 64 splits of the old build next to the 128 and 256 splits of the
    new one.
    """
    for field in ("timing_samples_ms", "quality"):
        target = base.setdefault(field, {})
        for key, value in (other.get(field) or {}).items():
            target[key] = value
    return base


def load_cases(paths):
    """The measured cases of the sweeps, keyed by the shape.

    The arms of two sweeps of the same shape are merged, and the arm that
    both sweeps measured is taken from the later one.
    """
    cases = {}
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for case in payload.get("cases", []):
            key = (
                int(case["batch"]),
                int(case["seqlen"]),
                int(case["gq"]),
                int(case["head_dim"]),
            )
            if key in cases:
                _merge_case(cases[key], case)
            else:
                cases[key] = case
    return cases


def parse_arm(label):
    """The splits and the variant of an arm label, or None for the vendor."""
    if label == VENDOR:
        return None
    if not label.startswith("mma_s"):
        return None
    splits, _, variant = label[5:].partition("_")
    try:
        return int(splits), variant
    except ValueError:
        return None


def traffic(case, splits):
    """The traffic of one shape, in bytes.

    ``compulsory`` is the KV cache: every key of every KV head is read once,
    for K and for V, in fp16.

    ``partial`` is the split traffic: the decode kernel writes a vector of
    ``D`` floats and four floats of log-sum-exp for every (split, batch, kv
    head, query head), and the merge reads them back.

    ``groups`` is the number of merge warps, one per (batch, kv head, query
    head).  ``decode_ctas`` is the grid of the decode kernel, one CTA per
    (batch, kv head, split).
    """
    batch = int(case["batch"])
    keys = int(case["seqlen"])
    gqa = int(case["gq"])
    kv_heads = int(case.get("kv_heads", 8))
    q_heads = int(case.get("q_heads", kv_heads * gqa))
    head_dim = int(case["head_dim"])

    compulsory = batch * kv_heads * keys * head_dim * 2 * 2
    groups = batch * kv_heads * gqa
    partial_one_way = groups * splits * (head_dim * 4 + 4 * 4)
    partial = 2 * partial_one_way
    query = batch * q_heads * head_dim * 2
    output = batch * q_heads * head_dim * 2
    return {
        "batch": batch,
        "seqlen": keys,
        "gqa": gqa,
        "splits": splits,
        "head_dim": head_dim,
        "kv_heads": kv_heads,
        "q_heads": q_heads,
        "groups": groups,
        "decode_ctas": batch * kv_heads * splits,
        "merge_ctas": groups,
        "compulsory_bytes": compulsory,
        "partial_bytes": partial,
        "query_bytes": query,
        "output_bytes": output,
    }


def _solve(matrix, rhs):
    """The solution of a square system, with partial pivoting."""
    n = len(matrix)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-18:
            raise ValueError("the regressors are collinear")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col] / a[col][col]
            for k in range(col, n + 1):
                a[row][k] -= factor * a[col][k]
    return [a[i][n] / a[i][i] for i in range(n)]


def _inverse(matrix):
    """The inverse of a square matrix."""
    n = len(matrix)
    columns = []
    for i in range(n):
        unit = [1.0 if j == i else 0.0 for j in range(n)]
        columns.append(_solve(matrix, unit))
    return [
        [columns[j][i] for j in range(n)] for i in range(n)
    ]


def fit(rows, terms, time_key="time_us"):
    """A least squares fit of the time on the given traffic terms.

    The regressors are the traffic in gigabytes and the time is in
    microseconds, so the slope of a traffic term is the inverse of the
    bandwidth in gigabytes per second and the intercept is the fixed cost in
    microseconds.
    """
    names = ["fixed"] + list(terms)
    xs = []
    ys = []
    for row in rows:
        vector = [1.0]
        for term in terms:
            vector.append(row[term + "_bytes"] / 1e9)
        xs.append(vector)
        ys.append(row[time_key])
    n = len(xs)
    m = len(names)
    if n <= m:
        raise ValueError("not enough rows for %d terms" % m)

    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m
    for x, y in zip(xs, ys):
        for i in range(m):
            atb[i] += x[i] * y
            for j in range(m):
                ata[i][j] += x[i] * x[j]
    beta = _solve(ata, atb)

    fitted = [sum(b * x for b, x in zip(beta, x)) for x in xs]
    residuals = [y - f for y, f in zip(ys, fitted)]
    mean_y = sum(ys) / n
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    sigma2 = ss_res / max(1, n - m)
    inverse = _inverse(ata)

    out = {
        "terms": names,
        "coefficients": beta,
        "fixed_cost_us": beta[0],
        "n": n,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
        "residual_rms_us": (sum(r * r for r in residuals) / n) ** 0.5,
        "max_abs_residual_us": max(abs(r) for r in residuals),
    }
    for i, name in enumerate(names):
        if name == "fixed":
            continue
        slope = beta[i]
        # slope is us per GB, so 1e6 / slope is GB per second
        out[name + "_gb_s"] = (1e6 / slope) if slope > 0 else None
        stderr = math.sqrt(max(0.0, sigma2 * inverse[i][i]))
        out[name + "_stderr"] = stderr
        if stderr > 0:
            out[name + "_t"] = beta[i] / stderr
    out["fixed_cost_stderr_us"] = math.sqrt(max(0.0, sigma2 * inverse[0][0]))
    return out


def collect_ours(cases, variants=None, quality_gate=1e-2):
    """Every measured arm of this implementation, with its traffic.

    An arm whose output is wrong is not data.  The merge of v7 keeps the
    maxima and the sums of the splits in sixty four shared floats, so an arm
    that asks for more splits than that silently drops the rest and returns
    a wrong answer that still has a time.  The quality that the sweep
    recorded against the vendor is the gate, and an arm that fails it is
    left out instead of being regressed.
    """
    rows = []
    for case in cases.values():
        timing = case.get("timing_samples_ms", {})
        quality = case.get("quality", {})
        for label, samples in timing.items():
            if not samples:
                continue
            parsed = parse_arm(label)
            if parsed is None:
                continue
            splits, variant = parsed
            if variants is not None and variant not in variants:
                continue
            verdict = quality.get(label)
            if verdict is not None:
                error = verdict.get("max_abs_err_vs_vendor")
                if verdict.get("all_finite") is False:
                    continue
                if error is not None and error > quality_gate:
                    continue
            row = traffic(case, splits)
            row["arm"] = label
            row["variant"] = variant
            row["time_us"] = _median(samples) * 1000.0
            rows.append(row)
    return rows


def collect_vendor(cases):
    """Every measured arm of the vendor, with its traffic."""
    rows = []
    for case in cases.values():
        timing = case.get("timing_samples_ms", {})
        samples = timing.get(VENDOR)
        if not samples:
            continue
        row = traffic(case, 0)
        row["arm"] = VENDOR
        row["variant"] = VENDOR
        row["time_us"] = _median(samples) * 1000.0
        rows.append(row)
    return rows


def series_fit(rows):
    """The fit of every (batch, gqa, splits, variant) series over the length.

    Inside one series the compulsory traffic is the only thing that changes
    with the length of the KV cache, so the intercept is the fixed cost of
    that shape and the slope is the bandwidth.
    """
    groups = {}
    for row in rows:
        key = (row["batch"], row["gqa"], row["splits"], row["variant"])
        groups.setdefault(key, []).append(row)
    out = []
    for (batch, gqa, splits, variant), group in sorted(groups.items()):
        if len(group) < 3:
            continue
        fitted = fit(group, ["compulsory"])
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "splits": splits,
                "variant": variant,
                "keys": len(group),
                "fixed_cost_us": round(fitted["fixed_cost_us"], 2),
                "fixed_cost_stderr_us": round(fitted["fixed_cost_stderr_us"], 2),
                "bandwidth_gb_s": (
                    round(fitted["compulsory_gb_s"], 1)
                    if fitted["compulsory_gb_s"] else None
                ),
                "r2": round(fitted["r2"], 5),
                "residual_rms_us": round(fitted["residual_rms_us"], 2),
                "groups": group[0]["groups"],
                "decode_ctas": group[0]["decode_ctas"],
                "kv_heads": group[0]["kv_heads"],
                "head_dim": group[0]["head_dim"],
                "partial_bytes": group[0]["partial_bytes"],
                "compulsory_bytes": group[0]["compulsory_bytes"],
            }
        )
    return out


def excess_over_vendor(ours, vendor):
    """The fixed cost of this implementation over the fixed cost of the vendor.

    The vendor's fixed cost for a shape is the part of the cost that the
    shape itself pays; what is left is what only this implementation pays.
    """
    base = {}
    for entry in vendor:
        base[(entry["batch"], entry["gqa"])] = entry["fixed_cost_us"]
    out = []
    for entry in ours:
        reference = base.get((entry["batch"], entry["gqa"]))
        if reference is None:
            continue
        out.append(
            {
                "batch": entry["batch"],
                "gqa": entry["gqa"],
                "splits": entry["splits"],
                "variant": entry["variant"],
                "fixed_cost_us": entry["fixed_cost_us"],
                "vendor_fixed_cost_us": reference,
                "excess_us": round(entry["fixed_cost_us"] - reference, 2),
                "partial_bytes": entry["partial_bytes"],
                "groups": entry["groups"],
                "decode_ctas": entry["decode_ctas"],
            }
        )
    return out


def fit_excess(excess):
    """Is the excess the partial traffic?

    The excess is regressed on the partial traffic alone.  If the partial
    traffic is the cause, the fit goes through the origin with a slope that
    is the inverse of the bandwidth the partials are served at; the standard
    error of the slope says whether the term is there at all.
    """
    rows = []
    for row in excess:
        rows.append(
            {
                "time_us": row["excess_us"],
                "partial_bytes": row["partial_bytes"],
            }
        )
    if len(rows) < 3:
        return None
    try:
        fitted = fit(rows, ["partial"])
    except ValueError:
        return None
    return {
        "r2": round(fitted["r2"], 5),
        "fixed_us": round(fitted["fixed_cost_us"], 2),
        "partial_gb_s": (
            round(fitted["partial_gb_s"], 1)
            if fitted["partial_gb_s"] else None
        ),
        "partial_t": round(fitted["partial_t"], 2)
        if fitted.get("partial_t") is not None else None,
        "residual_rms_us": round(fitted["residual_rms_us"], 2),
        "n": fitted["n"],
    }


def fit_fixed_structure(ours):
    """The structure of the fixed cost across the number of splits.

    Inside one (batch, gqa, variant) the fixed cost changes with the number
    of splits for two reasons: the partial traffic grows with the number of
    splits, and the grid of the decode kernel grows with it, which buys the
    parallelism that hides the memory latency.  The model is

        fixed = shape + beta * partial_bytes + gamma * log2(decode_ctas)

    with one intercept per (batch, gqa, variant), so ``beta`` is the price of
    the partial traffic and ``gamma`` the price of a doubling of the grid.
    The intercepts are removed by demeaning inside each group, which leaves
    two regressors and every series contributes.
    """
    groups = {}
    for entry in ours:
        key = (entry["batch"], entry["gqa"], entry["variant"])
        groups.setdefault(key, []).append(entry)
    design = []
    for key, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        mean_fixed = sum(e["fixed_cost_us"] for e in group) / len(group)
        mean_partial = sum(e["partial_bytes"] for e in group) / len(group)
        mean_ctas = sum(
            math.log2(e["decode_ctas"]) for e in group
        ) / len(group)
        for entry in group:
            design.append(
                {
                    "time_us": entry["fixed_cost_us"] - mean_fixed,
                    "partial_bytes": entry["partial_bytes"] - mean_partial,
                    "log2_ctas": math.log2(entry["decode_ctas"]) - mean_ctas,
                }
            )
    if len(design) < 3:
        return None

    n = len(design)
    m = 2
    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m
    for row in design:
        x = [row["partial_bytes"], row["log2_ctas"]]
        for i in range(m):
            atb[i] += x[i] * row["time_us"]
            for j in range(m):
                ata[i][j] += x[i] * x[j]
    beta = _solve(ata, atb)
    fitted = [
        beta[0] * row["partial_bytes"] + beta[1] * row["log2_ctas"]
        for row in design
    ]
    residuals = [
        row["time_us"] - f for row, f in zip(design, fitted)
    ]
    mean_y = sum(row["time_us"] for row in design) / n
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((row["time_us"] - mean_y) ** 2 for row in design)
    sigma2 = ss_res / max(1, n - m)
    inverse = _inverse(ata)
    stderr = [
        math.sqrt(max(0.0, sigma2 * inverse[i][i])) for i in range(m)
    ]
    return {
        "partial_us_per_byte": beta[0],
        # beta is us per byte, so 1e-3 / beta is GB per second
        "partial_gb_s": (1e-3 / beta[0]) if beta[0] > 0 else None,
        "partial_t": (beta[0] / stderr[0]) if stderr[0] > 0 else None,
        "us_per_grid_octave": beta[1],
        "grid_t": (beta[1] / stderr[1]) if stderr[1] > 0 else None,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
        "residual_rms_us": (sum(r * r for r in residuals) / n) ** 0.5,
        "n": n,
    }


def predict_series(ours, structure):
    """The time the model predicts for a shape and a number of splits.

    The fixed cost of a number of splits that was never measured comes from
    the structure model; the compulsory traffic is served at the bandwidth
    that the series of that variant reached.
    """
    table = {}
    for entry in ours:
        key = (entry["batch"], entry["gqa"], entry["variant"])
        table.setdefault(key, []).append(entry)

    groups = {}
    for entry in ours:
        key = (entry["batch"], entry["gqa"], entry["variant"])
        groups.setdefault(key, []).append(entry)

    out = {}
    for key, group in sorted(groups.items()):
        batch, gqa, variant = key
        mean_fixed = sum(e["fixed_cost_us"] for e in group) / len(group)
        mean_partial = sum(e["partial_bytes"] for e in group) / len(group)
        mean_ctas = sum(math.log2(e["decode_ctas"]) for e in group) / len(group)
        bandwidth = None
        for entry in group:
            if entry["bandwidth_gb_s"]:
                bandwidth = entry["bandwidth_gb_s"]
        if bandwidth is None:
            continue
        for splits in (1, 2, 4, 8, 16, 32, 64):
            # the partial bytes are rebuilt from the shape, not from the
            # series, because the number of splits changes
            partial = 2 * (batch * _kv_heads(group) * gqa * splits
                           * (group[0]["head_dim"] * 4 + 16))
            ctas = batch * _kv_heads(group) * splits
            fixed = mean_fixed
            if structure is not None:
                fixed += structure["partial_us_per_byte"] * (
                    partial - mean_partial
                )
                fixed += structure["us_per_grid_octave"] * (
                    math.log2(ctas) - mean_ctas
                )
            out[(batch, gqa, variant, splits)] = {
                "fixed_cost_us": fixed,
                "bandwidth_gb_s": bandwidth,
            }
    return out


def _kv_heads(group):
    return group[0]["kv_heads"] if "kv_heads" in group[0] else 8


def choose_splits(rows, predictions):
    """Does the model pick the number of splits that the measurement picked?

    For every shape the fastest number of splits of the measurement is
    compared with the fastest number of splits of the model.  A model that
    cannot choose the splits is not a model.
    """
    by_shape = {}
    for row in rows:
        key = (row["batch"], row["gqa"], row["seqlen"], row["variant"])
        by_shape.setdefault(key, []).append(row)

    agree = 0
    total = 0
    detail = []
    for key, group in sorted(by_shape.items()):
        batch, gqa, seqlen, variant = key
        measured = {}
        for row in group:
            measured.setdefault(row["splits"], []).append(row["time_us"])
        measured_best = min(
            measured, key=lambda s: sum(measured[s]) / len(measured[s])
        )
        model = {}
        for splits, samples in measured.items():
            entry = predictions.get((batch, gqa, variant, splits))
            if entry is None:
                continue
            compulsory = group[0]["compulsory_bytes"]
            model[splits] = (
                entry["fixed_cost_us"]
                + compulsory / (entry["bandwidth_gb_s"] * 1000.0)
            )
        if not model:
            continue
        model_best = min(model, key=lambda s: model[s])
        total += 1
        hit = measured_best == model_best
        agree += 1 if hit else 0
        detail.append(
            {
                "batch": batch,
                "gqa": gqa,
                "seqlen": seqlen,
                "variant": variant,
                "measured_best_splits": measured_best,
                "model_best_splits": model_best,
                "hit": hit,
                "measured_us": {
                    str(s): round(sum(v) / len(v), 2) for s, v in
                    measured.items()
                },
                "model_us": {str(s): round(v, 2) for s, v in model.items()},
            }
        )
    return {
        "shapes": total,
        "agreement": agree,
        "agreement_rate": (agree / total) if total else None,
        "detail": detail,
    }


def predict_optimum(rows, predictions, splits_grid=(1, 2, 4, 8, 16, 32, 64)):
    """The number of splits the model would choose, where it was not measured.

    For every shape the model is asked which number of splits is the fastest,
    and the answer is compared with the number that was measured.  The splits
    1, 2 and 4 were never in the sweep, so the answer outside of them is a
    prediction and not a measurement.
    """
    by_shape = {}
    for row in rows:
        key = (row["batch"], row["gqa"], row["seqlen"], row["variant"])
        by_shape.setdefault(key, []).append(row)

    out = []
    for key, group in sorted(by_shape.items()):
        batch, gqa, seqlen, variant = key
        compulsory = group[0]["compulsory_bytes"]
        model = {}
        for splits in splits_grid:
            entry = predictions.get((batch, gqa, variant, splits))
            if entry is None:
                continue
            model[splits] = (
                entry["fixed_cost_us"]
                + compulsory / (entry["bandwidth_gb_s"] * 1000.0)
            )
        if not model:
            continue
        best = min(model, key=lambda s: model[s])
        measured = {}
        for row in group:
            measured.setdefault(row["splits"], []).append(row["time_us"])
        measured_best = None
        if measured:
            measured_best = min(
                measured, key=lambda s: sum(measured[s]) / len(measured[s])
            )
        probed = best in PROBED_SPLITS
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "seqlen": seqlen,
                "variant": variant,
                "model_best_splits": best,
                "model_best_us": round(model[best], 2),
                "measured_best_splits": measured_best,
                "in_probed_range": probed,
                "model_us": {str(s): round(v, 2) for s, v in model.items()},
            }
        )
    return out


def polyfit(xs, ys, degree):
    """A least squares polynomial fit, by the normal equations."""
    m = degree + 1
    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m
    for x, y in zip(xs, ys):
        powers = [x ** k for k in range(m)]
        for i in range(m):
            atb[i] += powers[i] * y
            for j in range(m):
                ata[i][j] += powers[i] * powers[j]
    return _solve(ata, atb)


def bandwidth_curve(ours_series):
    """The bandwidth as a function of the number of CTAs.

    The measurement says that the bandwidth of the decode depends on the
    number of CTAs and on nothing else: the decode kernel has one CTA per
    (batch, kv head, split), and two shapes with the same number of CTAs
    reach the same bandwidth whether they got there with a larger batch or
    with more splits.  The curve is measured over the whole sweep, and it is
    interpolated in log and log between the measured points.
    """
    points = {}
    for entry in ours_series:
        if not entry["bandwidth_gb_s"]:
            continue
        ctas = entry["decode_ctas"]
        points.setdefault(ctas, []).append(entry["bandwidth_gb_s"])
    curve = sorted(
        (ctas, sum(values) / len(values)) for ctas, values in points.items()
    )

    def at(ctas):
        if not curve:
            return None
        if ctas <= curve[0][0]:
            return curve[0][1]
        if ctas >= curve[-1][0]:
            return curve[-1][1]
        for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
            if x0 <= ctas <= x1:
                if x1 == x0:
                    return y1
                t = (math.log(ctas) - math.log(x0)) / (
                    math.log(x1) - math.log(x0)
                )
                return math.exp(
                    math.log(y0) + t * (math.log(y1) - math.log(y0))
                )
        return curve[-1][1]

    return {
        "points": [{"ctas": c, "bandwidth_gb_s": round(b, 1)} for c, b in curve],
        "at": at,
    }


def _growing_range(beta, grid):
    """The range of number of splits over which the fitted fixed cost grows.

    The fixed cost of a shape is a cost: more splits cost more, because the
    partial traffic grows with them and the chain of the merge grows with
    them.  A quadratic that turns over has left the regime it was fitted in,
    and every number it gives past the turn is an artefact and not a
    prediction.  The range is where the fit still grows, and the value at the
    low end of the range has to be positive for the range to mean anything.
    """
    a, b, c = beta
    lo, hi = float(min(grid)), float(max(grid))
    if c < 0.0:
        # opens downward: the vertex is a maximum, so the growth stops there
        if b <= 0.0:
            return None
        hi = min(hi, -b / (2.0 * c))
    elif c > 0.0:
        # opens upward: a negative slope means the fit dips before it grows
        if b < 0.0:
            lo = max(lo, -b / (2.0 * c))
    elif b < 0.0:
        # a straight line that goes down is not a cost
        return None
    if lo > hi:
        return None
    value_lo = a + b * lo + c * lo * lo
    value_hi = a + b * hi + c * hi * hi
    if min(value_lo, value_hi) < 0.0:
        return None
    return lo, hi


def fixed_cost_model(ours_series):
    """The fixed cost of a shape as a function of the number of splits.

    Inside one (batch, gqa, variant) the fixed cost is fitted with a
    quadratic in the number of splits: a part that does not depend on it, a
    part that grows with it (the partial traffic and the grid), and a part
    that grows with its square (the dependent chain of the merge, which walks
    the splits one after the other).

    The fit is an interpolation between the measured numbers of splits and
    an extrapolation outside of them, and the extrapolation is only made
    where the fit still grows: a number of splits is a cost, and a fit that
    turns over says that a cost that was measured to grow would shrink.
    """
    groups = {}
    for entry in ours_series:
        key = (entry["batch"], entry["gqa"], entry["variant"])
        groups.setdefault(key, []).append(entry)
    out = {}
    for key, group in sorted(groups.items()):
        if len(group) < 3:
            continue
        xs = [float(e["splits"]) for e in group]
        ys = [e["fixed_cost_us"] for e in group]
        try:
            beta = polyfit(xs, ys, 2)
        except ValueError:
            continue
        grid = tuple(range(1, 257))
        valid = _growing_range(beta, grid)
        if valid is None:
            # the fit is already negative at the smallest number of splits:
            # there is no range of it that can be used.
            continue
        lo, hi = valid
        out[key] = {
            "coefficients": beta,
            "measured_splits": sorted({int(x) for x in xs}),
            "valid_splits": [lo, hi],
            "at": lambda splits, beta=beta: (
                max(0.0, beta[0] + beta[1] * splits + beta[2] * splits * splits)
            ),
            "valid": lambda splits, lo=lo, hi=hi: lo <= splits <= hi,
        }
    return out


def _valid_splits(model, grid):
    """The numbers of splits the model is allowed to talk about.

    The fit of the fixed cost is an interpolation between the measured numbers
    of splits and an extrapolation inside the range where it still grows.  Past
    that range the model has a probe and not a prediction, so every caller
    that asks the model for a time has to go through here.
    """
    return [splits for splits in grid if model["valid"](splits)]


def optimize_splits(ours, ours_series, vendor=None,
                    grid=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    """The number of splits that the model would choose for every shape.

    The time of a shape is the fixed cost of its number of splits plus the
    compulsory traffic over the bandwidth that the number of CTAs reaches.
    The fixed cost of a number of splits that was never measured comes from
    the quadratic of the shape, and the bandwidth comes from the curve of the
    CTA count.

    The comparison that matters is against the vendor and not against the
    best arm of the same build: the routing table routes a shape to the
    vendor when this implementation is slower, so an improvement against
    another arm of the same build says nothing about the decision.  The
    best arm over every build is reported as well, because it is the number
    the campaign has to beat.
    """
    curve = bandwidth_curve(ours_series)
    fixed = fixed_cost_model(ours_series)

    vendor_time = {}
    if vendor is not None:
        for row in vendor:
            key = (row["batch"], row["gqa"], row["seqlen"])
            vendor_time[key] = row["time_us"]

    by_shape = {}
    for row in ours:
        key = (row["batch"], row["gqa"], row["seqlen"], row["variant"])
        by_shape.setdefault(key, []).append(row)

    # the best arm of every shape over every build
    overall = {}
    for row in ours:
        key = (row["batch"], row["gqa"], row["seqlen"])
        arm = (row["splits"], row["variant"])
        if key not in overall or row["time_us"] < overall[key][1]:
            overall[key] = (arm, row["time_us"])

    out = []
    for key, group in sorted(by_shape.items()):
        batch, gqa, seqlen, variant = key
        model = fixed.get((batch, gqa, variant))
        if model is None:
            continue
        kv_heads = group[0]["kv_heads"]
        compulsory = group[0]["compulsory_bytes"]
        predicted = {}
        for splits in grid:
            if not model["valid"](splits):
                # outside the range where the fit still grows, the model has
                # no prediction to make; it has a probe.
                continue
            ctas = batch * kv_heads * splits
            bandwidth = curve["at"](ctas)
            if bandwidth is None:
                continue
            predicted[splits] = model["at"](splits) + (
                compulsory / (bandwidth * 1000.0)
            )
        if not predicted:
            continue
        best = min(predicted, key=lambda s: predicted[s])
        measured_splits = set(model["measured_splits"])
        extrapolated = best not in measured_splits
        measured = {}
        for row in group:
            measured.setdefault(row["splits"], []).append(row["time_us"])
        measured_best = None
        measured_us = None
        if measured:
            measured_best = min(
                measured, key=lambda s: sum(measured[s]) / len(measured[s])
            )
            measured_us = sum(measured[measured_best]) / len(
                measured[measured_best]
            )
        gain = None
        if measured_us is not None and best in predicted:
            gain = 100.0 * (measured_us - predicted[best]) / measured_us

        reference = vendor_time.get((batch, gqa, seqlen))
        vs_vendor = None
        if reference:
            vs_vendor = 100.0 * (reference - predicted[best]) / reference
        best_overall = overall.get((batch, gqa, seqlen))
        best_overall_pct = None
        if reference and best_overall:
            best_overall_pct = 100.0 * (
                reference - best_overall[1]
            ) / reference
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "seqlen": seqlen,
                "variant": variant,
                "model_best_splits": best,
                "model_best_us": round(predicted[best], 2),
                "measured_best_splits": measured_best,
                "measured_best_us": round(measured_us, 2) if measured_us else None,
                "predicted_gain_percent": round(gain, 2) if gain else None,
                "vendor_us": round(reference, 2) if reference else None,
                "predicted_vs_vendor_percent": round(vs_vendor, 2)
                if vs_vendor is not None else None,
                "measured_best_arm": (
                    "%s/%s" % (best_overall[0][0], best_overall[0][1])
                    if best_overall else None
                ),
                "measured_best_vs_vendor_percent": round(best_overall_pct, 2)
                if best_overall_pct is not None else None,
                "supported_by_merge": best <= 64,
                "model_best_is_extrapolated": extrapolated,
                "predicted_us": {str(s): round(v, 2) for s, v in
                                 predicted.items()},
            }
        )
    return out


def propose_classes(ours, ours_series, vendor, cases,
                    grid=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                    minimum_improvement_pct=5.0):
    """The routing table that the model would build.

    The routing table of the served request is keyed by (batch, gqa, head
    dim, kv heads, page size) and not by the length of the KV cache: the
    number of splits is baked into the captured graph, so a class can name
    one number of splits and the score of that number is the worst profile
    over the KV lengths of the class.  The model can fill the table with a
    number of splits that was never measured, because it predicts the time of
    every shape for every number of splits.

    So this is the decision the table actually makes, with the predictions
    of the model instead of the measurements, and it is reported against the
    vendor, which is the other arm of the decision.
    """
    curve = bandwidth_curve(ours_series)
    fixed = fixed_cost_model(ours_series)

    vendor_time = {}
    for row in vendor:
        vendor_time[(row["batch"], row["gqa"], row["seqlen"])] = row["time_us"]

    # the classes of the sweep
    classes = {}
    for case in (cases.values() if hasattr(cases, "values") else cases):
        key = (
            int(case["batch"]),
            int(case["gq"]),
            int(case["head_dim"]),
            int(case.get("kv_heads", 8)),
            int(case.get("page_size", 16)),
        )
        entry = classes.setdefault(key, {"kv_lens": set(), "arms": set()})
        entry["kv_lens"].add(int(case["seqlen"]))
        for label in case.get("timing_samples_ms", {}):
            parsed = parse_arm(label)
            if parsed:
                entry["arms"].add(parsed)

    # the measured arm of every shape, to say what the table says today
    measured_by_shape = {}
    for row in ours:
        key = (row["batch"], row["gqa"], row["seqlen"], row["variant"])
        arm = measured_by_shape.setdefault(key, {})
        current = arm.get(row["splits"])
        if current is None or row["time_us"] < current:
            arm[row["splits"]] = row["time_us"]

    out = []
    for key in sorted(classes):
        batch, gqa, head_dim, kv_heads, page_size = key
        kv_lens = sorted(classes[key]["kv_lens"])
        variants = sorted({variant for _, variant in classes[key]["arms"]})
        proposals = []
        for variant in variants:
            model = fixed.get((batch, gqa, variant))
            if model is None:
                continue
            for splits in grid:
                if not model["valid"](splits):
                    # outside the range where the fit still grows there is no
                    # prediction, only a probe
                    continue
                ctas = batch * kv_heads * splits
                bandwidth = curve["at"](ctas)
                if bandwidth is None:
                    continue
                improvements = {}
                for seqlen in kv_lens:
                    reference = vendor_time.get((batch, gqa, seqlen))
                    if not reference:
                        continue
                    compulsory = (
                        batch * kv_heads * seqlen * head_dim * 2 * 2
                    )
                    time_us = model["at"](splits) + (
                        compulsory / (bandwidth * 1000.0)
                    )
                    improvements[seqlen] = 100.0 * (
                        reference - time_us
                    ) / reference
                if not improvements:
                    continue
                worst = min(improvements.values())
                proposals.append(
                    {
                        "variant": variant,
                        "splits": splits,
                        "worst_improvement_percent": round(worst, 2),
                        "best_improvement_percent": round(
                            max(improvements.values()), 2
                        ),
                        "measured": any(
                            splits in measured_by_shape.get(
                                (batch, gqa, seqlen, variant), {}
                            )
                            for seqlen in kv_lens
                        ),
                        "by_kv_len": {
                            str(s): round(v, 2) for s, v in
                            improvements.items()
                        },
                    }
                )
        if not proposals:
            continue
        proposals.sort(
            key=lambda p: (p["worst_improvement_percent"], p["splits"]),
            reverse=True,
        )
        best = proposals[0]
        measured_best = None
        for variant in variants:
            for splits in measured_by_shape.get(
                (batch, gqa, kv_lens[0], variant), {}
            ):
                values = []
                for seqlen in kv_lens:
                    arm = measured_by_shape.get(
                        (batch, gqa, seqlen, variant), {}
                    )
                    if splits not in arm:
                        values = []
                        break
                    reference = vendor_time.get((batch, gqa, seqlen))
                    if not reference:
                        values = []
                        break
                    values.append(
                        100.0 * (reference - arm[splits]) / reference
                    )
                if len(values) == len(kv_lens) and values:
                    measured_best = (
                        max(measured_best, min(values))
                        if measured_best is not None else min(values)
                    )
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "head_dim": head_dim,
                "kv_heads": kv_heads,
                "page_size": page_size,
                "kv_lens": kv_lens,
                "proposed_variant": best["variant"],
                "proposed_splits": best["splits"],
                "proposed_worst_improvement_percent":
                    best["worst_improvement_percent"],
                "proposed_best_improvement_percent":
                    best["best_improvement_percent"],
                "proposed_is_measured": best["measured"],
                "proposed_by_kv_len": best["by_kv_len"],
                "measured_best_worst_improvement_percent": (
                    round(measured_best, 2) if measured_best is not None else None
                ),
                "route": "mma" if (
                    best["worst_improvement_percent"] >= minimum_improvement_pct
                ) else "vendor",
                "all_proposals": proposals[:6],
            }
        )
    return out


def _interpolate(points, x):
    """The value of a series at x, linearly between the measured points."""
    if not points:
        return 0.0
    points = sorted(points)
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def class_trajectory(ours, ours_series, vendor, cases, profiles,
                     grid=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                     minimum_improvement_pct=5.0):
    """The routing table of a served request, and the price of its class.

    The table keys a class by (batch, gqa, head dim, kv heads, page size) and
    not by the length of the KV cache, because the number of splits is baked
    into the captured graph.  One served request runs a decode step at every
    KV length from P+1 to P+T, so the score of an arm is its improvement over
    that whole trajectory, weighted by the time of every step, and the score
    of the class is its worst profile.

    The model can also answer a question the table cannot: what the same
    class would score if the number of splits could follow the length of the
    KV cache.  That is the price of the class key, and it is the size of the
    prize of a table that re-captures.
    """
    curve = bandwidth_curve(ours_series)
    fixed = fixed_cost_model(ours_series)

    vendor_series = {}
    for row in vendor:
        key = (row["batch"], row["gqa"])
        vendor_series.setdefault(key, []).append(
            (row["seqlen"], row["time_us"])
        )

    measured_series = {}
    for row in ours:
        key = (row["batch"], row["gqa"], row["variant"], row["splits"])
        measured_series.setdefault(key, []).append(
            (row["seqlen"], row["time_us"])
        )

    classes = {}
    for case in (cases.values() if hasattr(cases, "values") else cases):
        key = (
            int(case["batch"]),
            int(case["gq"]),
            int(case["head_dim"]),
            int(case.get("kv_heads", 8)),
            int(case.get("page_size", 16)),
        )
        entry = classes.setdefault(key, {"variants": set()})
        for label in case.get("timing_samples_ms", {}):
            parsed = parse_arm(label)
            if parsed:
                entry["variants"].add(parsed[1])

    out = []
    for key in sorted(classes):
        batch, gqa, head_dim, kv_heads, page_size = key
        reference = vendor_series.get((batch, gqa))
        if not reference:
            continue
        variants = sorted(classes[key]["variants"])

        def vendor_at(kv):
            return _interpolate(reference, kv)

        def trajectory(values_at):
            """The improvement over every profile, and the worst of them."""
            scores = []
            for prompt_len, generate_tokens in profiles:
                vendor_total = 0.0
                arm_total = 0.0
                for kv in range(prompt_len + 1, prompt_len + generate_tokens + 1):
                    vendor_us = vendor_at(kv)
                    arm_us = values_at(kv)
                    if vendor_us <= 0.0:
                        continue
                    vendor_total += vendor_us
                    arm_total += arm_us
                if vendor_total <= 0.0:
                    continue
                scores.append(
                    (vendor_total - arm_total) / vendor_total * 100.0
                )
            if not scores:
                return None, []
            return min(scores), scores

        arms = []
        # every arm that the ceiling may use: the arms the model predicts and
        # the arms that were measured.  A number of splits outside the range
        # where the fit still grows is not a candidate at all.
        candidates = []
        for variant in variants:
            model = fixed.get((batch, gqa, variant))
            if model is None:
                continue
            for splits in grid:
                if not model["valid"](splits):
                    continue
                ctas = batch * kv_heads * splits
                bandwidth = curve["at"](ctas)
                if bandwidth is None:
                    continue

                def predicted_at(kv, model=model, splits=splits,
                                 bandwidth=bandwidth):
                    compulsory = batch * kv_heads * kv * head_dim * 2 * 2
                    return model["at"](splits) + (
                        compulsory / (bandwidth * 1000.0)
                    )

                candidates.append(predicted_at)
                score, scores = trajectory(predicted_at)
                if score is None:
                    continue
                arms.append(
                    {
                        "variant": variant,
                        "splits": splits,
                        "source": "model",
                        "trajectory_improvement_percent": round(score, 2),
                        "by_profile": [round(s, 2) for s in scores],
                        "measured_elsewhere": bool(
                            measured_series.get(
                                (batch, gqa, variant, splits)
                            )
                        ),
                    }
                )

            # the measured arms of this variant
            for splits in sorted({
                s for (b, g, v, s) in measured_series
                if (b, g, v) == (batch, gqa, variant)
            }):
                series = measured_series[(batch, gqa, variant, splits)]

                def measured_at(kv, series=series):
                    return _interpolate(series, kv)

                candidates.append(measured_at)
                score, scores = trajectory(measured_at)
                if score is None:
                    continue
                arms.append(
                    {
                        "variant": variant,
                        "splits": splits,
                        "source": "measured",
                        "trajectory_improvement_percent": round(score, 2),
                        "by_profile": [round(s, 2) for s in scores],
                        "measured_elsewhere": True,
                    }
                )

        if not arms:
            continue

        # the upper bound: the number of splits follows the KV length
        def best_at(kv):
            best = None
            for candidate in candidates:
                value = candidate(kv)
                if best is None or value < best:
                    best = value
            return best if best is not None else 0.0

        ceiling, ceiling_profiles = trajectory(best_at)

        measured_arms = [a for a in arms if a["source"] == "measured"]
        model_arms = [a for a in arms if a["source"] == "model"]
        best_measured = (
            max(measured_arms,
                key=lambda a: a["trajectory_improvement_percent"])
            if measured_arms else None
        )
        best_any = (
            max(model_arms,
                key=lambda a: a["trajectory_improvement_percent"])
            if model_arms else None
        )

        # how far the model is from the measurement, arm by arm
        by_key = {
            (a["variant"], a["splits"]): a for a in model_arms
        }
        pairs = []
        for arm in measured_arms:
            predicted = by_key.get((arm["variant"], arm["splits"]))
            if predicted is None:
                continue
            pairs.append(
                {
                    "variant": arm["variant"],
                    "splits": arm["splits"],
                    "measured": arm["trajectory_improvement_percent"],
                    "predicted": predicted["trajectory_improvement_percent"],
                    "error": round(
                        predicted["trajectory_improvement_percent"]
                        - arm["trajectory_improvement_percent"], 2
                    ),
                }
            )
        fidelity = {
            "arms": len(pairs),
            "mean_absolute_error": (
                round(
                    sum(abs(p["error"]) for p in pairs) / len(pairs), 2
                ) if pairs else None
            ),
            "max_absolute_error": (
                round(max(abs(p["error"]) for p in pairs), 2)
                if pairs else None
            ),
            "model_picks_the_measured_arm": (
                best_measured is not None and best_any is not None
                and (best_any["variant"], best_any["splits"])
                == (best_measured["variant"], best_measured["splits"])
            ),
            "pairs": pairs,
        }
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "head_dim": head_dim,
                "kv_heads": kv_heads,
                "page_size": page_size,
                "profiles": [list(p) for p in profiles],
                "measured_best": best_measured,
                "model_best": best_any,
                "model_best_is_measured": (
                    best_any["measured_elsewhere"] if best_any else None
                ),
                "ceiling_with_a_kv_aware_table": (
                    round(ceiling, 2) if ceiling is not None else None
                ),
                "price_of_the_class_key": (
                    round(ceiling - best_any["trajectory_improvement_percent"], 2)
                    if ceiling is not None else None
                ),
                "route_today": (
                    "mma" if best_measured is not None and
                    best_measured["trajectory_improvement_percent"] >=
                    minimum_improvement_pct else "vendor"
                ),
                "route_by_the_model": (
                    "mma" if best_any["trajectory_improvement_percent"] >=
                    minimum_improvement_pct else "vendor"
                ),
                "route_by_a_kv_aware_table": (
                    "mma" if ceiling is not None and
                    ceiling >= minimum_improvement_pct else "vendor"
                ),
                "fidelity": fidelity,
            }
        )
    return out


def class_banded_trajectory(ours, ours_series, vendor, cases, profiles,
                            grid=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                            include_model_arms=True):
    """The table that could follow the length of the KV cache.

    The class of the table is keyed without the length of the KV cache,
    because the number of splits is baked into the captured graph.  A graph
    that is captured again when the KV length crosses a band does not have
    that restriction, and the price of the class key is the difference
    between the two tables.

    The bands are the swept KV lengths: inside a band the arm is fixed, and
    between two bands the graph is captured again.  The arm of a band is
    chosen greedily, by the worst profile of that band, which is the rule
    the table uses for a class; the exact optimum of the bands together is a
    joint choice and is not searched.

    Two tables are computed: one with the arms that were measured, and one
    with the arms of the model as well, which is the ceiling of a table that
    could use a number of splits that was never measured.
    """
    curve = bandwidth_curve(ours_series)
    fixed = fixed_cost_model(ours_series)

    vendor_series = {}
    for row in vendor:
        vendor_series.setdefault(
            (row["batch"], row["gqa"]), []
        ).append((row["seqlen"], row["time_us"]))

    measured_series = {}
    for row in ours:
        measured_series.setdefault(
            (row["batch"], row["gqa"], row["variant"], row["splits"]), []
        ).append((row["seqlen"], row["time_us"]))

    classes = {}
    for case in (cases.values() if hasattr(cases, "values") else cases):
        key = (
            int(case["batch"]),
            int(case["gq"]),
            int(case["head_dim"]),
            int(case.get("kv_heads", 8)),
            int(case.get("page_size", 16)),
        )
        entry = classes.setdefault(key, {"variants": set(), "kv_lens": set()})
        entry["kv_lens"].add(int(case["seqlen"]))
        for label in case.get("timing_samples_ms", {}):
            parsed = parse_arm(label)
            if parsed:
                entry["variants"].add(parsed[1])

    out = []
    for key in sorted(classes):
        batch, gqa, head_dim, kv_heads, page_size = key
        reference = vendor_series.get((batch, gqa))
        if not reference:
            continue
        swept = sorted(classes[key]["kv_lens"])
        variants = sorted(classes[key]["variants"])

        def vendor_at(kv):
            return _interpolate(reference, kv)

        # the arms: the measured ones, and the ones the model predicts
        arms = []
        for variant in variants:
            for (b, g, v, s), series in measured_series.items():
                if (b, g, v) != (batch, gqa, variant):
                    continue
                series = sorted(series)
                arms.append(
                    {
                        "variant": variant,
                        "splits": s,
                        "source": "measured",
                        "at": lambda kv, series=series: _interpolate(series, kv),
                    }
                )
            if not include_model_arms:
                continue
            model = fixed.get((batch, gqa, variant))
            if model is None:
                continue
            for splits in grid:
                if not model["valid"](splits):
                    continue
                ctas = batch * kv_heads * splits
                bandwidth = curve["at"](ctas)
                if bandwidth is None:
                    continue

                def at(kv, model=model, splits=splits, bandwidth=bandwidth):
                    compulsory = batch * kv_heads * kv * head_dim * 2 * 2
                    return model["at"](splits) + (
                        compulsory / (bandwidth * 1000.0)
                    )

                arms.append(
                    {
                        "variant": variant,
                        "splits": splits,
                        "source": "model",
                        "at": at,
                    }
                )
        if not arms:
            continue

        def band_of(kv):
            index = 0
            for i, edge in enumerate(swept):
                if kv >= edge:
                    index = i
            return index

        def score_with_bands(arms_pool):
            """The score of the table that re-captures at every band."""
            band_arms = {}
            for index in range(len(swept)):
                best = None
                for arm in arms_pool:
                    totals = []
                    for prompt_len, generate_tokens in profiles:
                        vendor_total = 0.0
                        arm_total = 0.0
                        for kv in range(prompt_len + 1,
                                        prompt_len + generate_tokens + 1):
                            if band_of(kv) != index:
                                continue
                            vendor_us = vendor_at(kv)
                            vendor_total += vendor_us
                            arm_total += arm["at"](kv)
                        if vendor_total <= 0.0:
                            continue
                        totals.append(
                            (vendor_total - arm_total) / vendor_total * 100.0
                        )
                    if not totals:
                        continue
                    value = min(totals)
                    if best is None or value > best[0]:
                        best = (value, arm)
                if best is not None:
                    band_arms[index] = best[1]
            if not band_arms:
                return None, None, {}
            scores = []
            for prompt_len, generate_tokens in profiles:
                vendor_total = 0.0
                arm_total = 0.0
                for kv in range(prompt_len + 1, prompt_len + generate_tokens + 1):
                    vendor_total += vendor_at(kv)
                    arm = band_arms.get(band_of(kv))
                    arm_total += arm["at"](kv) if arm else vendor_at(kv)
                if vendor_total <= 0.0:
                    continue
                scores.append(
                    (vendor_total - arm_total) / vendor_total * 100.0
                )
            if not scores:
                return None, None, {}
            return min(scores), scores, {
                str(i): "%s/%s" % (a["variant"], a["splits"])
                for i, a in band_arms.items()
            }

        banded, banded_profiles, band_arms = score_with_bands(arms)
        measured_pool = [a for a in arms if a["source"] == "measured"]
        banded_measured, _, band_arms_measured = score_with_bands(
            measured_pool
        )

        def single_arm(pool):
            """The best one arm for the whole class, over a pool of arms."""
            best = None
            for arm in pool:
                scores = []
                for prompt_len, generate_tokens in profiles:
                    vendor_total = 0.0
                    arm_total = 0.0
                    for kv in range(prompt_len + 1,
                                    prompt_len + generate_tokens + 1):
                        vendor_total += vendor_at(kv)
                        arm_total += arm["at"](kv)
                    if vendor_total <= 0.0:
                        continue
                    scores.append(
                        (vendor_total - arm_total) / vendor_total * 100.0
                    )
                if not scores:
                    continue
                value = min(scores)
                if best is None or value > best[0]:
                    best = (value, arm)
            return best

        # the table of today: one measured arm for the whole class
        single = single_arm(measured_pool)
        if single is None:
            continue
        # what the model would build with one arm, extrapolations included
        single_model = single_arm(arms)
        out.append(
            {
                "batch": batch,
                "gqa": gqa,
                "head_dim": head_dim,
                "kv_heads": kv_heads,
                "page_size": page_size,
                "kv_lens": swept,
                "one_arm_score": round(single[0], 2),
                "one_arm": "%s/%s" % (
                    single[1]["variant"], single[1]["splits"]
                ),
                "one_arm_score_model": (
                    round(single_model[0], 2) if single_model else None
                ),
                "one_arm_model": (
                    "%s/%s" % (single_model[1]["variant"], single_model[1]["splits"])
                    if single_model else None
                ),
                "banded_score": round(banded, 2) if banded is not None else None,
                "banded_score_measured_arms": (
                    round(banded_measured, 2)
                    if banded_measured is not None else None
                ),
                "band_arms": band_arms,
                "band_arms_measured": band_arms_measured,
                "gain_of_a_band_table": (
                    round(banded_measured - single[0], 2)
                    if banded_measured is not None else None
                ),
                "gain_of_a_band_table_with_the_model": (
                    round(banded - single_model[0], 2)
                    if banded is not None and single_model else None
                ),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--variant", action="append", default=None,
                        help="only this variant, e.g. v7b8")
    parser.add_argument("--request", action="append", default=None,
                        metavar="PROMPT:TOKENS",
                        help="one served request profile of the lifetime rule: "
                             "the prompt length and the number of generated "
                             "tokens, separated by a colon (repeatable)")
    args = parser.parse_args()

    profiles = []
    for spec in args.request or []:
        prompt, _, tokens = spec.partition(":")
        profiles.append((int(prompt), int(tokens)))

    cases = load_cases(args.sweep)
    variants = set(args.variant) if args.variant else None
    ours = collect_ours(cases, variants=variants)
    vendor = collect_vendor(cases)

    ours_series = series_fit(ours)
    vendor_series = series_fit(vendor)
    excess = excess_over_vendor(ours_series, vendor_series)
    excess_fit = fit_excess(excess)
    structure = fit_fixed_structure(ours_series)
    predictions = predict_series(ours_series, structure)

    selection = choose_splits(ours, predictions)
    optimum = predict_optimum(ours, predictions)

    optimized = optimize_splits(ours, ours_series, vendor)
    classes = propose_classes(ours, ours_series, vendor, cases)
    trajectories = (
        class_trajectory(ours, ours_series, vendor, cases, profiles)
        if profiles else []
    )
    banded = (
        class_banded_trajectory(ours, ours_series, vendor, cases, profiles)
        if profiles else []
    )
    campaign = [
        row for row in optimized
        if row["model_best_splits"] not in PROBED_SPLITS
        or (row["predicted_gain_percent"] or 0.0) > 2.0
    ]

    outside = [
        row for row in optimum if not row["in_probed_range"]
    ]

    payload = {
        "schema_version": 1,
        "kind": "c500_decode_cost_model",
        "instrument": "regression on the sweeps of the faithful instrument, "
                      "no device involved",
        "peak_gb_s": PEAK_GBS,
        "probed_splits": list(PROBED_SPLITS),
        "arms": len(ours),
        "shapes": len(cases),
        "vendor_model": fit(vendor, ["compulsory"]),
        "per_series": ours_series,
        "vendor_per_series": vendor_series,
        "excess_over_vendor": excess,
        "excess_vs_partial": excess_fit,
        "fixed_cost_structure": structure,
        "split_selection": selection,
        "predicted_optimum": optimum,
        "predicted_outside_probed_range": outside,
        "bandwidth_curve": bandwidth_curve(ours_series)["points"],
        "optimized_splits": optimized,
        "campaign_shapes": campaign,
        "class_proposal": classes,
        "class_trajectory": trajectories,
        "class_banded_trajectory": banded,
    }

    print("arms: %d, shapes: %d" % (len(ours), len(cases)))
    vendor_model = payload["vendor_model"]
    print("vendor: R2 %.5f  rms %6.2f us  fixed %6.2f us  %.0f GB/s"
          % (vendor_model["r2"], vendor_model["residual_rms_us"],
             vendor_model["fixed_cost_us"], vendor_model["compulsory_gb_s"]))
    print()
    print("excess over the vendor, and the partial traffic:")
    if excess_fit:
        print("  excess = %.2f us + partial / %.0f GB/s   R2 %.5f  t %.1f"
              % (excess_fit["fixed_us"], excess_fit["partial_gb_s"],
                 excess_fit["r2"], excess_fit["partial_t"]))
    if structure:
        print("  fixed = shape + partial / %.0f GB/s + %.2f us per grid octave"
              "   R2 %.5f  t %.1f / %.1f"
              % (structure["partial_gb_s"], structure["us_per_grid_octave"],
                 structure["r2"], structure["partial_t"], structure["grid_t"]))
    print()
    print("the model picks the measured splits in %d/%d shapes"
          % (selection["agreement"], selection["shapes"]))
    print()
    print("the bandwidth is a function of the number of CTAs:")
    for point in payload["bandwidth_curve"]:
        print("  %6d CTAs  %7.0f GB/s" % (point["ctas"],
                                          point["bandwidth_gb_s"]))
    print()
    print("the model chooses the number of splits (the v7b8 arm), against "
          "the vendor:")
    print("%5s %4s %7s %9s %10s %9s %10s %9s %9s"
          % ("batch", "gqa", "keys", "model ns", "model us", "vendor us",
             "model %", "measured ns", "measured %"))
    for row in optimized:
        if row["variant"] != "v7b8":
            continue
        print("%5d %4d %7d %9d %10.1f %9.1f %10s %9s %9s"
              % (row["batch"], row["gqa"], row["seqlen"],
                 row["model_best_splits"], row["model_best_us"],
                 row["vendor_us"] or 0.0,
                 ("%.1f" % row["predicted_vs_vendor_percent"])
                 if row["predicted_vs_vendor_percent"] is not None else "-",
                 row["measured_best_arm"] or "-",
                 ("%.1f" % row["measured_best_vs_vendor_percent"])
                 if row["measured_best_vs_vendor_percent"] is not None else "-"))
    print()
    if trajectories:
        print("the routing table of the served request, scored the way the "
              "table scores it (the trajectory of every profile, the worst "
              "profile wins):")
        print("%5s %4s %22s %22s %9s %8s %8s"
              % ("batch", "gqa", "measured arm", "model arm", "ceiling %",
                 "price", "route"))
        for row in trajectories:
            measured = row["measured_best"] or {}
            model = row["model_best"] or {}
            print("%5d %4d %22s %22s %9s %8s %8s"
                  % (row["batch"], row["gqa"],
                     ("%s/%s %+.2f%%" % (
                         measured.get("variant"), measured.get("splits"),
                         measured["trajectory_improvement_percent"]))
                     if measured else "-",
                     ("%s/%s %+.2f%%" % (
                         model.get("variant"), model.get("splits"),
                         model["trajectory_improvement_percent"]))
                     if model else "-",
                     ("%.2f" % row["ceiling_with_a_kv_aware_table"])
                     if row["ceiling_with_a_kv_aware_table"] is not None
                     else "-",
                     ("%.2f" % row["price_of_the_class_key"])
                     if row["price_of_the_class_key"] is not None else "-",
                     row["route_today"]))
        errors = [
            abs(p["error"]) for row in trajectories
            for p in row["fidelity"]["pairs"]
        ]
        picked = sum(
            1 for row in trajectories
            if row["fidelity"]["model_picks_the_measured_arm"]
        )
        if errors:
            print()
            print("the model against the measurement: %d measured arms, a "
                  "mean absolute error of %.2f points and a maximum of %.2f; "
                  "it picks the measured arm in %d of %d classes"
                  % (len(errors), sum(errors) / len(errors), max(errors),
                     picked, len(trajectories)))
        if banded:
            print()
            print("the price of the class key: the table that re-captures when the "
                  "KV length crosses a band")
            print("%5s %4s %16s %16s %8s %16s"
                  % ("batch", "gqa", "one arm", "banded", "gain",
                     "banded model"))
            for row in banded:
                print("%5d %4d %16s %16s %8s %16s"
                      % (row["batch"], row["gqa"],
                         ("%s %+.2f%%" % (row["one_arm"], row["one_arm_score"])),
                         ("%+.2f%%" % row["banded_score_measured_arms"])
                         if row["banded_score_measured_arms"] is not None else "-",
                         ("%+.2f" % row["gain_of_a_band_table"])
                         if row["gain_of_a_band_table"] is not None else "-",
                         ("%+.2f%%" % row["banded_score"])
                         if row["banded_score"] is not None else "-"))
            print()
    print("the routing table that the model would build (the score of an arm "
          "is its worst profile over the KV lengths of the class):")
    print("%5s %4s %9s %7s %8s %10s %9s %10s %9s"
          % ("batch", "gqa", "variant", "splits", "route", "worst %",
             "best %", "today %", "measured"))
    for row in classes:
        print("%5d %4d %9s %7d %8s %10s %9s %10s %9s"
              % (row["batch"], row["gqa"], row["proposed_variant"],
                 row["proposed_splits"], row["route"],
                 ("%.2f" % row["proposed_worst_improvement_percent"]),
                 ("%.2f" % row["proposed_best_improvement_percent"]),
                 ("%.2f" % row["measured_best_worst_improvement_percent"])
                 if row["measured_best_worst_improvement_percent"] is not None
                 else "-",
                 "yes" if row["proposed_is_measured"] else "no"))
    print()
    print("the campaign: the shapes whose best number of splits was never "
          "measured")
    print("%5s %4s %7s %9s %9s %7s %8s"
          % ("batch", "gqa", "keys", "model ns", "measured ns", "gain",
             "merge ok"))
    for row in sorted(campaign,
                      key=lambda r: -(r["predicted_gain_percent"] or 0.0)):
        if row["variant"] != "v7b8":
            continue
        print("%5d %4d %7d %9d %9s %7s %8s"
              % (row["batch"], row["gqa"], row["seqlen"],
                 row["model_best_splits"], row["measured_best_splits"],
                 ("%.1f%%" % row["predicted_gain_percent"])
                 if row["predicted_gain_percent"] is not None else "-",
                 "yes" if row["supported_by_merge"] else "NO"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("WROTE", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
