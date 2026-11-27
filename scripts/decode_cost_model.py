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


def load_cases(paths):
    """The measured cases of the sweeps, keyed by the shape.

    A case that appears in two sweeps is taken from the later one.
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


def fixed_cost_model(ours_series):
    """The fixed cost of a shape as a function of the number of splits.

    Inside one (batch, gqa, variant) the fixed cost is fitted with a
    quadratic in the number of splits: a part that does not depend on it, a
    part that grows with it (the partial traffic and the grid), and a part
    that grows with its square (the dependent chain of the merge, which walks
    the splits one after the other).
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
        out[key] = {
            "coefficients": beta,
            "at": lambda splits, beta=beta: (
                beta[0] + beta[1] * splits + beta[2] * splits * splits
            ),
        }
    return out


def optimize_splits(ours, ours_series, grid=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    """The number of splits that the model would choose for every shape.

    The time of a shape is the fixed cost of its number of splits plus the
    compulsory traffic over the bandwidth that the number of CTAs reaches.
    The fixed cost of a number of splits that was never measured comes from
    the quadratic of the shape, and the bandwidth comes from the curve of the
    CTA count.
    """
    curve = bandwidth_curve(ours_series)
    fixed = fixed_cost_model(ours_series)

    by_shape = {}
    for row in ours:
        key = (row["batch"], row["gqa"], row["seqlen"], row["variant"])
        by_shape.setdefault(key, []).append(row)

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
                "supported_by_merge": best <= 64,
                "predicted_us": {str(s): round(v, 2) for s, v in
                                 predicted.items()},
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--variant", action="append", default=None,
                        help="only this variant, e.g. v7b8")
    args = parser.parse_args()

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

    optimized = optimize_splits(ours, ours_series)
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
    print("the model chooses the number of splits (the v7b8 arm):")
    print("%5s %4s %7s %9s %10s %11s %10s %7s"
          % ("batch", "gqa", "keys", "model ns", "model us", "measured ns",
             "measured us", "gain"))
    for row in optimized:
        if row["variant"] != "v7b8":
            continue
        print("%5d %4d %7d %9d %10.1f %11s %10s %7s"
              % (row["batch"], row["gqa"], row["seqlen"],
                 row["model_best_splits"], row["model_best_us"],
                 row["measured_best_splits"], row["measured_best_us"],
                 ("%.1f%%" % row["predicted_gain_percent"])
                 if row["predicted_gain_percent"] is not None else "-"))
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
